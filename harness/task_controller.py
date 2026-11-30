"""Managed Task budget and return controller for standalone harness/cli runs."""
import asyncio
import copy
import json
import time

from .context import clean
from .local_map import without_local_map
from .runner import ControllerTransition, Entry, Mode
from .task_conditions import UNKNOWN, assess_conditions, task_return_note


class TaskBudgetController:
    """Tracks active Task contract budgets, injects logical_task, and formats task_return."""

    def __init__(self, default_max_decisions=24, default_max_seconds=300):
        self.default_max_decisions = default_max_decisions
        self.default_max_seconds = default_max_seconds
        self.current = None
        self.latest_state = None
        self.seq = 0

    def _death_stamp(self, state):
        if not isinstance(state, dict):
            return None
        last_death = state.get('last_death')
        return last_death.get('t') if isinstance(last_death, dict) else None

    def start_task(self, payload):
        self.seq += 1
        contract = json.loads(payload) if isinstance(payload, str) else {}
        if not isinstance(contract, dict):
            contract = {}
        budget = contract.get('budget') if isinstance(contract.get('budget'), dict) else {}
        max_decisions = budget.get('max_decisions')
        max_seconds = budget.get('max_seconds')
        max_decisions = min(max_decisions, 64) if isinstance(max_decisions, int) and max_decisions >= 1 else self.default_max_decisions
        max_seconds = min(max_seconds, 600) if isinstance(max_seconds, (int, float)) and max_seconds >= 1 else self.default_max_seconds
        self.current = {
            'task_id': f't{self.seq}',
            'contract': contract,
            'overall_goal': contract.get('overall_goal'),
            'success_conditions': contract.get('success_conditions'),
            'max_decisions': int(max_decisions),
            'max_seconds': float(max_seconds),
            'started_at': time.monotonic(),
            'decisions': 0,
            'entry_death_t': self._death_stamp(self.latest_state),
            'condition_assessment': {'state': UNKNOWN, 'reason': 'not_evaluated', 'conditions': []},
            'status': 'active',
        }
        return self.current

    def time_expired(self):
        task = self.current
        return task is not None and time.monotonic() - task['started_at'] >= task['max_seconds']

    def assess(self, state=None):
        obs = state if isinstance(state, dict) else self.latest_state
        task = self.current
        if not task:
            return {'state': UNKNOWN, 'reason': 'no_active_task', 'conditions': []}
        try:
            assessment = assess_conditions(task['success_conditions'], obs)
        except ValueError as error:
            assessment = {'state': UNKNOWN, 'reason': 'invalid_task_conditions', 'error': str(error), 'conditions': []}
        task['condition_assessment'] = assessment
        return assessment

    def prepare_entry(self, entry, reason):
        if entry.target == Mode.TASK and entry.source != Mode.INTERRUPT:
            self.start_task(entry.payload)
            return entry
        if entry.source == Mode.TASK and entry.target == Mode.THINKING and self.current is not None:
            task = self.current
            assessment = self.assess(self.latest_state)
            report = {
                'kind': 'task_return',
                'overall_goal': task['overall_goal'],
                'task_id': task['task_id'],
                'end_reason': reason,
                'condition_state': assessment.get('state', UNKNOWN),
            }
            note = task_return_note(entry.payload) if reason != 'task_death' else None
            if note:
                report['note'] = note
            self.current = None
            return Entry(entry.source, entry.target, json.dumps(report, ensure_ascii=False, separators=(',', ':')))
        if entry.target == Mode.THINKING:
            self.current = None
        return entry


class _ModelWrapper:
    """Delegates lifecycle methods and extracts latest observation message."""

    def __init__(self, inner):
        self.inner = inner

    def cancellation_metadata(self):
        return self.inner.cancellation_metadata()

    async def prepare_cancellation(self):
        prepare = getattr(self.inner, 'prepare_cancellation', None)
        if prepare:
            await prepare()

    async def close(self):
        await self.inner.close()

    def accept(self):
        fn = getattr(self.inner, 'accept', None)
        if fn:
            fn()

    def discard(self):
        fn = getattr(self.inner, 'discard', None)
        if fn:
            fn()

    @staticmethod
    def _extract_observation(messages):
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if msg.get('role') != 'user' or not isinstance(msg.get('content'), str):
                continue
            try:
                value = json.loads(msg['content'])
            except (TypeError, ValueError):
                continue
            if isinstance(value, dict) and value.get('kind') == 'observation' and isinstance(value.get('state'), dict):
                return idx, value
        return None, None


class ThinkingStateSyncModel(_ModelWrapper):
    """Keeps TaskBudgetController.latest_state synced with Thinking observations so post-death replans never false-trigger task_death."""

    def __init__(self, inner, controller):
        super().__init__(inner)
        self.controller = controller

    async def complete(self, messages, tools):
        _, obs = self._extract_observation(messages)
        state = obs.get('state') if obs else None
        if isinstance(state, dict):
            self.controller.latest_state = copy.deepcopy(state)
        return await self.inner.complete(messages, tools)


class TaskBudgetModel(_ModelWrapper):
    """Wraps Task ChatModel to enforce budget/death returns and inject logical_task."""

    def __init__(self, inner, controller):
        super().__init__(inner)
        self.controller = controller
        self.candidate = None

    def accept(self):
        self.candidate = None
        super().accept()

    def discard(self):
        if self.candidate is not None:
            self.candidate['decisions'] -= 1
            self.candidate = None
        super().discard()

    async def complete(self, messages, tools):
        task = self.controller.current
        idx, obs = self._extract_observation(messages)
        state = obs.get('state') if obs else None
        if isinstance(state, dict):
            self.controller.latest_state = copy.deepcopy(state)
        if task is not None:
            if isinstance(state, dict):
                death_t = self.controller._death_stamp(state)
                if death_t is not None and death_t != task.get('entry_death_t'):
                    raise ControllerTransition(Mode.THINKING, None, 'task_death')
            elapsed = time.monotonic() - task['started_at']
            if task['decisions'] >= task['max_decisions'] or elapsed >= task['max_seconds']:
                raise ControllerTransition(Mode.THINKING, None, 'task_budget_expired')
            assessment = await asyncio.to_thread(self.controller.assess, state)
            if idx is not None and obs is not None:
                updated = copy.deepcopy(messages)
                obs_copy = copy.deepcopy(obs)
                obs_copy['logical_task'] = {
                    'task_id': task['task_id'],
                    'status': 'active',
                    'decisions': task['decisions'],
                    'decisions_remaining': max(0, task['max_decisions'] - task['decisions']),
                    'seconds_remaining': max(0.0, round(task['max_seconds'] - elapsed, 1)),
                    'condition_assessment': assessment,
                }
                updated[idx]['content'] = json.dumps(obs_copy, ensure_ascii=False, separators=(',', ':'))
                messages = updated
            task['decisions'] += 1
            self.candidate = task
        return await self.inner.complete(messages, tools)


class InterruptGuardModel(_ModelWrapper):
    """Bounds combat Interrupt frames by max deaths, turns, and seconds."""

    def __init__(self, inner, *, max_decisions=12, max_deaths=2, max_seconds=90):
        super().__init__(inner)
        self.max_decisions = max_decisions
        self.max_deaths = max_deaths
        self.max_seconds = max_seconds
        self.active_id = None
        self.decisions = 0
        self.deaths = 0
        self.started_at = None
        self.seen_death_t = None

    @staticmethod
    def _entry_death_stamp(messages):
        for msg in messages:
            if msg.get('role') != 'user' or not isinstance(msg.get('content'), str):
                continue
            try:
                outer = json.loads(msg['content'])
            except (TypeError, ValueError):
                continue
            if not isinstance(outer, dict) or outer.get('kind') != 'mode_entry':
                continue
            raw_payload = outer.get('payload')
            try:
                inner = json.loads(raw_payload) if isinstance(raw_payload, str) else raw_payload
            except (TypeError, ValueError):
                inner = None
            if isinstance(inner, dict):
                obs = inner.get('entry_observation')
                if isinstance(obs, dict) and isinstance(obs.get('last_death'), dict):
                    return obs['last_death'].get('t')
        return None

    async def complete(self, messages, tools):
        _, obs = self._extract_observation(messages)
        state = obs.get('state') if obs else None
        interrupt_ctx = obs.get('interrupt') if isinstance(obs, dict) else None
        ctx_id = interrupt_ctx.get('id') if isinstance(interrupt_ctx, dict) else None
        if ctx_id != self.active_id or self.started_at is None:
            self.active_id = ctx_id
            self.decisions = 0
            self.deaths = 0
            self.started_at = time.monotonic()
            entry_t = self._entry_death_stamp(messages)
            self.seen_death_t = entry_t if entry_t is not None else (
                state.get('last_death', {}).get('t') if isinstance(state, dict) and isinstance(state.get('last_death'), dict) else None
            )
        cur_death = state.get('last_death') if isinstance(state, dict) else None
        cur_death_t = cur_death.get('t') if isinstance(cur_death, dict) else None
        if cur_death_t is not None and cur_death_t != self.seen_death_t:
            self.deaths += 1
            self.seen_death_t = cur_death_t
        elapsed = time.monotonic() - self.started_at
        reason = None
        if self.deaths >= self.max_deaths:
            reason = 'interrupt_death_limit'
        elif self.decisions >= self.max_decisions or elapsed >= self.max_seconds:
            reason = 'interrupt_budget_expired'
        if reason is not None:
            payload = json.dumps(clean(without_local_map({
                'kind': 'interrupt_return',
                'interrupt_id': ctx_id,
                'reason': reason,
                'source': interrupt_ctx.get('source') if isinstance(interrupt_ctx, dict) else 'task',
                'task': {'task_id': interrupt_ctx['task_id']} if isinstance(interrupt_ctx, dict) and interrupt_ctx.get('task_id') else None,
                'deaths_in_interrupt': self.deaths,
                'decisions_used': self.decisions,
                'report': f'Controller exited interrupt ({reason}: {self.deaths} deaths, {self.decisions} turns); replan recovery or escape.',
                'report_verified': True,
                'observation': {k: state.get(k) for k in ('position', 'health', 'food', 'dimension', 'is_day', 'alive', 'last_death') if isinstance(state, dict) and k in state} if isinstance(state, dict) else None,
            })), ensure_ascii=False, separators=(',', ':'))
            self.active_id = None
            raise ControllerTransition(Mode.THINKING, payload, reason)
        self.decisions += 1
        return await self.inner.complete(messages, tools)
