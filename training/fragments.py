"""Decision-boundary collection independent of logical Task lifetimes.

The harness and game remain alive between calls. The caller owns scheduling,
world freezing, optimization and durable model checkpoints.
"""
import asyncio
import copy
import json
import math
import time
import uuid

from harness.runner import ControllerTransition, Entry, HarnessError, HarnessState, Mode, TransportError, SWITCH_PAYLOAD_MAX_CHARS, run_harness, validate_message
from training.policy import ContextBudgetError, model_operation
from harness.coordinates import COORDINATE_VERSION, coordinate_contract
from harness.model_coordinates import model_request, resolve_model_message
from harness.task_conditions import assess_conditions, payload_conditions, task_return_note
from harness.runtime_hints import RuntimeHints, CONTEXT_CHARS
from harness.presentation import compact_messages
from .interface import model_tools
from .generation import output_error, normalize_finish
from .reward_evidence import boundary_progress


TASK_RETURN_VERSION = 'current-state-task-return-v2'


def forced_task_return(tasks):
    task = tasks.current
    if not task:
        return None
    if task.get('end_kind') == 'death':
        return 'task_death'
    if task['condition_assessment'].get('reason') == 'invalid_task_conditions':
        return 'invalid_task_conditions'
    if tasks.expired():
        return 'task_budget_expired'
    return tasks.hints.invalidated


async def task_return_note_messages(tasks, messages, reason):
    observation = tasks.latest_observation or {}
    if ((tasks.current or {}).get('end_kind') == 'death'
            or observation.get('alive') is False or observation.get('health', 1) <= 0
            or (tasks.latest_progress or {}).get('recovery')):
        return None
    messages = await tasks.context(messages, Mode.TASK)
    messages[0] = dict(role='system', content=(
        'Your Task has ended. From your Task history, report only brief factual information useful for '
        'the next plan and missing from the final observation. Avoid copying results or claiming success. '
        'There are no tools. Reply with a JSON object containing only a note, or null.'))
    messages.append(dict(role='user', content=json.dumps(dict(kind='task_ended', end_reason=reason))))
    return messages


async def generate_task_return_note(tasks, options, runtime, policy, messages, reason, seed, max_time, log):
    messages = await task_return_note_messages(tasks, messages, reason)
    if messages is None: return None
    if options.coordinate_binding:
        _, messages = model_request(messages, log=log, mode=Mode.TASK.value,
            turn=runtime.turns, identifiers=runtime.identifiers)
    try:
        prompt = policy.encode(messages, [])
    except ContextBudgetError:
        # The optional note request may exceed the remaining model context.
        return None
    if callable(getattr(policy, 'sample_async', None)):
        sample = await policy.sample_async(prompt, [], seed, reference=False, max_time=max_time,
                                           defer_scoring=True)
    else:
        sample = policy.sample(prompt, [], seed, reference=False, max_time=max_time)
    finish = normalize_finish(sample)
    message = sample['message']
    note = None
    if finish in ('completed', 'unknown') and not sample.get('parse_error') and not message.get('tool_calls'):
        note = task_return_note(message.get('content'))
    payload = json.dumps(dict(note=note), ensure_ascii=False) if note else None
    if payload is not None and len(payload) > SWITCH_PAYLOAD_MAX_CHARS:
        payload, note = None, None
    log('task_return_note', dict(task_id=tasks.current['task_id'], end_reason=reason, note=note,
                                 generation_seconds=sample.get('generation_seconds'), finish_reason=finish,
                                 eligible_for_update=False))
    return payload


class FragmentBoundary(Exception):
    pass


class WorldBoundary(Exception):
    """A world stopped without a semantically valid next decision for bootstrap."""


class GameClock:
    def __init__(self, elapsed=0., *, clock=time.monotonic):
        self.clock, self.elapsed, self.started = clock, elapsed, clock()
        self.paused = False

    def now(self):
        return self.elapsed + (0. if self.paused else self.clock() - self.started)

    def pause(self):
        if not self.paused:
            self.elapsed = self.now(); self.paused = True

    def resume(self):
        if self.paused:
            self.started = self.clock(); self.paused = False


class TaskLifecycle:
    def __init__(self, clock, max_decisions=64, max_seconds=600, *, goal=None, on_finish=None, unassigned_evidence=None,
                 runtime_hints=None, log=lambda *_: None):
        self.clock, self.max_decisions, self.max_seconds = clock, max_decisions, max_seconds
        self.goal = goal
        self.current = None
        self.records, self.raw_progress_events = [], []
        self.inventory_high_water = None
        self.pending_death = False
        self.thinking_acceptance = []
        self.latest_observation = self.latest_progress = None
        self.on_finish, self.unassigned_evidence = on_finish, unassigned_evidence
        self.hints = RuntimeHints(runtime_hints, log=log)

    def finish(self, end_kind, reason, *, normal_return=False):
        task = self.current
        if not task or 'end_kind' in task:
            return
        task.update(status='returned', end_kind=end_kind, end_reason=reason,
                    return_reason=reason, normal_return=normal_return,
                    ended_game_seconds=self.clock.now(),
                    elapsed_game_seconds=max(0., self.clock.now()-task['started_game_seconds']),
                    reward_status='pending_external_score',
                    end_progress=boundary_progress(self.latest_progress))
        self.records.append(copy.deepcopy(task))
        self.hints.returned(reason, task)
        if self.on_finish: self.on_finish(task)

    def record_evidence(self, source, contribution_id, fact):
        """Register a grounded contribution; this does not assign it a score."""
        if source not in ('observation', 'tool_result', 'progress_event') or not isinstance(contribution_id, str) or not contribution_id:
            raise ValueError('Invalid environment evidence source or contribution ID')
        if not isinstance(fact, dict) or not fact:
            raise ValueError('Environment evidence requires a fact object')
        json.dumps(fact, allow_nan=False)
        if self.current is None or 'end_kind' in self.current:
            if self.unassigned_evidence: self.unassigned_evidence(source, contribution_id, fact)
            return
        self.current['environment_evidence'].append(dict(evidence_id=uuid.uuid4().hex,
            contribution_id=contribution_id, task_id=self.current['task_id'], source=source,
            fact=copy.deepcopy(fact)))

    async def observe(self, observation):
        if not isinstance(observation, dict):
            return
        task = self.current
        if task and 'end_kind' not in task:
            try:assessment = await asyncio.to_thread(assess_conditions,task['success_conditions'],observation)
            except ValueError as error:
                assessment = dict(state='unknown',reason='invalid_task_conditions',error=str(error),conditions=[])
        # Only pure assessment runs in a worker. Commit lifecycle state on the
        # event loop after the await; cancellation cannot publish a late result.
        self.latest_observation = copy.deepcopy(observation)
        self.hints.observe(observation, task)
        if task and 'end_kind' not in task:
            task.setdefault('initial_observation', copy.deepcopy(observation))
            task['final_observation'] = copy.deepcopy(observation)
            task['progress'] = {k: copy.deepcopy(observation[k]) for k in
                               ('inventory', 'position', 'health', 'dimension') if k in observation}
            task['condition_assessment'] = assessment
        inventory = observation.get('inventory')
        if self.pending_death:
            self.pending_death = False
            self.finish('death', 'death')
        if not isinstance(inventory, dict) or any(not isinstance(name, str) or
                type(count) is not int or count < 0 for name, count in inventory.items()):
            return
        if self.inventory_high_water is None:
            self.inventory_high_water = copy.deepcopy(inventory)
            return
        for name, count in inventory.items():
            previous = self.inventory_high_water.get(name, 0)
            for unit in range(previous+1, count+1):
                self.record_evidence('observation', f'inventory:{name}:{unit}',
                    dict(item=name, inventory_high_water=unit))
            self.inventory_high_water[name] = max(previous, count)

    def accept_thinking(self, decision_id, accepted_at_unix_ms):
        if any(entry['decision_id']==decision_id for entry in self.thinking_acceptance):return
        self.thinking_acceptance.append(dict(decision_id=decision_id,accepted_at_unix_ms=accepted_at_unix_ms))

    def death_owner(self, event):
        if 'occurred_local_time_bounds_ms' in event:
            bounds=event['occurred_local_time_bounds_ms']
            if not isinstance(bounds,list) or len(bounds)!=2:
                raise RuntimeError('Death event requires local occurrence time bounds')
        else:
            occurred=event.get('occurred_at_unix_ms')
            bounds=[occurred,occurred] # Direct same-clock sources; HTTP supplies explicit bounds.
        if any(type(value) not in (int,float) or not math.isfinite(value) for value in bounds) or bounds[0]>bounds[1]:
            raise RuntimeError('Death event has missing or invalid occurrence time')
        def owner_at(occurred):
            return next((entry['decision_id'] for entry in reversed(self.thinking_acceptance)
                         if entry['accepted_at_unix_ms'] < occurred),None)
        before,after=map(owner_at,bounds)
        if before!=after:
            raise RuntimeError('Death occurrence time spans Thinking acceptance; attribution is unresolved')
        return before # None is reserved for a death before the first accepted decision.

    def progress_events(self, events):
        for event in events:
            event = copy.deepcopy(event)
            if event.get('kind')=='death' and event.get('component')=='base':
                event['thinking_decision_id'] = self.death_owner(event)
                if self.current and 'end_kind' not in self.current:
                    event['logical_task_id'] = self.current['task_id']
            self.raw_progress_events.append(event)
        for event in events:
            if event.get('kind') == 'milestone':
                self.record_evidence('progress_event', 'milestone:'+event['id'], event)
            elif event.get('kind') == 'death' and event.get('component') == 'base':
                self.pending_death = True

    def transition(self, event):
        source, target = event['from'], event['to']
        if target == 'task':
            if source == 'interrupt' and self.current and self.current['status'] == 'suspended':
                self.current['status'] = 'active'
                return
            conditions=payload_conditions(event['payload'])
            self.current = dict(task_id=uuid.uuid4().hex, contract=event['payload'], status='active',
                started_game_seconds=self.clock.now(), decisions=0, progress={},
                max_decisions=self.max_decisions, max_seconds=self.max_seconds,
                assignment_id=uuid.uuid4().hex, assigned_by_turn=event.get('turn'), assigned_by_mode=source,
                success_conditions=conditions, environment_evidence=[], environment_results=[],
                condition_assessment=assess_conditions(conditions, None))
            try: contract = json.loads(event['payload'])
            except (TypeError, ValueError): contract = {}
            self.hints.select(event['payload'], self.current)
            # Older model handoffs used resources_limit. Honor both fields so
            # a stated limit cannot silently fall back to the larger defaults.
            for field in ('budget', 'resources_limit'):
                budget = contract.get(field, {}) if isinstance(contract, dict) else {}
                if not isinstance(budget, dict):
                    continue
                for name in ('max_decisions', 'max_seconds'):
                    requested = budget.get(name)
                    if type(requested) is int and requested > 0:
                        self.current[name] = min(requested, self.current[name])
        elif self.current and source == 'task' and target == 'interrupt':
            self.current['status'] = 'suspended'
        elif self.current and target == 'thinking' and source in ('task', 'interrupt'):
            reason = event.get('reason', 'model_handoff')
            exhausted = reason == 'task_budget_expired'
            self.current['return_payload'] = event['payload']
            if source == 'task':
                note = task_return_note(event['payload'])
                if note:
                    self.current['return_note'] = note
            if exhausted:
                self.current['budget_limiter'] = ('decisions' if self.current['decisions'] >=
                    self.current['max_decisions'] else 'time')
            self.finish('budget_exhausted' if exhausted else 'returned', reason,
                        normal_return=source == 'task' and reason == 'model_handoff')
            # A model's outcome label is not environment-verified success.

    def budget_exhausted(self, task):
        return (task['decisions'] >= task['max_decisions'] or
                self.clock.now() - task['started_game_seconds'] >= task['max_seconds'])

    def time_expired(self):
        task = self.current
        return bool(task and task['status'] == 'active' and
                    self.clock.now() - task['started_game_seconds'] >= task['max_seconds'])

    def expired(self):
        task = self.current
        return bool(task and task['status'] == 'active' and self.budget_exhausted(task))

    def interrupt_context(self):
        return {**self.current, 'budget_expired': self.budget_exhausted(self.current)} if self.current else None

    def prepare_entry(self, entry, reason):
        """Keep raw execution evidence in records, outside the planning handoff."""
        task = self.current
        if entry.source != Mode.TASK or entry.target != Mode.THINKING or not task:
            return entry
        report = dict(kind='task_return', overall_goal=self.goal, task_id=task['task_id'],
            end_reason=task.get('end_reason', reason),
            condition_state=task['condition_assessment']['state'])
        note = None if task.get('end_kind') == 'death' else task_return_note(entry.payload)
        if note:
            report['note'] = note
        if task['condition_assessment'].get('reason')=='invalid_task_conditions':
            report['validation_error']=dict(code='invalid_task_conditions',message=task['condition_assessment']['error'])
        return Entry(entry.source, entry.target, json.dumps(report, ensure_ascii=False, separators=(',', ':')))

    async def context(self, messages, mode=Mode.TASK, *, session=None):
        messages = copy.deepcopy(messages)
        task = self.current
        # Replace any saved copy rather than accumulating hints in history/retries.
        for message in reversed(messages) if self.hints.enabled and mode != Mode.INTERRUPT else []:
            if message['role'] != 'user': continue
            try: value = json.loads(message['content'])
            except (TypeError, ValueError): continue
            if isinstance(value, dict) and value.get('kind') == 'observation' and 'state' in value:
                hints = self.hints.render(mode.value, value.get('state'), value.get('global_progress'), task)
                if hints is not None: value['runtime_hints'] = hints
                else: value.pop('runtime_hints', None)
                message['content'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                break
        if not task: return compact_messages(messages)
        for message in reversed(messages):
            if message['role'] != 'user': continue
            try: value = json.loads(message['content'])
            except (TypeError, ValueError): continue
            if isinstance(value, dict) and value.get('kind') == 'observation':
                if mode == Mode.THINKING:
                    # Assess against the very state Thinking sees, without
                    # rewriting the frozen task/reward evidence after return.
                    try: assessment = await asyncio.to_thread(assess_conditions,task['success_conditions'],
                        self.latest_observation if isinstance(self.latest_observation,dict) else value.get('state'))
                    except ValueError as error:
                        assessment = dict(state='unknown',reason='invalid_task_conditions',error=str(error),conditions=[])
                    for entry in messages:
                        if entry['role'] != 'user': continue
                        try:
                            envelope = json.loads(entry['content'])
                            if not isinstance(envelope, dict) or envelope.get('kind') != 'mode_entry': continue
                            report = json.loads(envelope.get('payload'))
                        except (TypeError, ValueError): continue
                        if not isinstance(report, dict) or report.get('kind') != 'task_return' or report.get('task_id') != task['task_id']:
                            continue
                        report['condition_state'] = assessment['state']
                        envelope['payload'] = json.dumps(report, ensure_ascii=False, separators=(',', ':'))
                        entry['content'] = json.dumps(envelope, ensure_ascii=False, separators=(',', ':'))
                        if session is not None:
                            # Reentry history and interrupt source context must
                            # retain the same report that Thinking actually saw.
                            for initial in session.initial:
                                try: prior = json.loads(initial['content'])
                                except (TypeError, ValueError): continue
                                if isinstance(prior, dict) and prior.get('kind') == 'mode_entry':
                                    initial['content'] = entry['content']
                            session.entry_payload = envelope['payload']
                    value.pop('logical_task', None)
                    message['content'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                    break
                value['logical_task'] = {k: copy.deepcopy(task[k]) for k in
                    ('task_id', 'contract', 'status', 'progress', 'condition_assessment')}
                value['logical_task'].update(decisions=task['decisions'],
                    decisions_remaining=max(0, task['max_decisions']-task['decisions']),
                    seconds_remaining=max(0., task['max_seconds']-(self.clock.now()-task['started_game_seconds'])))
                message['content'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                break
        return compact_messages(messages)

    def record(self, result):
        if self.current and self.current['status'] in ('active', 'suspended'):
            self.current['environment_results'].append(copy.deepcopy(result))


class FragmentCollector:
    def __init__(self, options, policies, mode, goal, interface_sha256, *, decisions=8,
                 world_id='natural-survival', seed=0, task_max_decisions=64, task_max_seconds=600,
                 stop=None, pause=None, clock=None, generation_budget=None, defer_behavior_scoring=False,
                 pause_between_fragments=True, finish_action_after_time_budget=False):
        self.options, self.policies, self.mode = options, policies, Mode(mode)
        if self.mode not in (Mode.TASK, Mode.THINKING) or type(decisions) is not int or decisions < 1:
            raise ValueError('Collect Task or Thinking fragments with a positive decision limit')
        if any(peer is policies[self.mode] for name, peer in policies.items() if name != self.mode):
            raise ValueError('The updating role cannot share its policy object with a frozen peer')
        self.goal, self.interface_sha256, self.limit = goal, interface_sha256, decisions
        self.world_id, self.seed = world_id, seed
        self.clock = clock or GameClock()
        self.tasks = TaskLifecycle(self.clock, task_max_decisions, task_max_seconds, goal=goal,
                                   runtime_hints=options.runtime_hints, log=options.log)
        if self.tasks.hints.enabled: options.context_reserve_chars = CONTEXT_CHARS
        options.prepare_entry = self.tasks.prepare_entry
        options.task_time_expired = self.tasks.time_expired
        self.runtime = HarnessState()
        self.stop, self.pause = stop or (lambda: None), pause
        self.generation_budget = generation_budget or (lambda: 110)
        if defer_behavior_scoring and self.mode != Mode.THINKING:
            raise ValueError('Deferred boundary scoring requires terminal Thinking prefix collection')
        self.defer_behavior_scoring = defer_behavior_scoring
        self.pause_between_fragments = pause_between_fragments
        self.finish_action_after_time_budget = finish_action_after_time_budget
        self.reward, self.observation, self.progress = 0., None, None
        self.fragment, self.index, self.sample_index = None, 0, 0
        self.world_episode_id = uuid.uuid4().hex
        self.thinking_steps, self.decision_evidence, self.valid_prefix = [], [], None
        self.behavior_versions = {m.value: p.version for m, p in policies.items()}
        if self.mode == Mode.THINKING:
            self.tasks.on_finish = self._retain_prefix
            self.tasks.unassigned_evidence = self._decision_evidence
        self.world_done, self.stop_reason = False, None
        self.candidate = None
        self.base_log, self.base_progress = options.log, options.progress
        options.log, options.progress = self.log, self.read_progress
        owner = self

        class Model:
            def __init__(self, mode): self.mode = mode
            async def complete(self, messages, tools):
                return await owner.complete(self.mode, messages, tools)
            async def admit_controller_action(self, messages, tools):
                await owner.admit_decision(self.mode, messages, tools)
            async def empty_return_note(self, messages):
                if owner.stop(): return None
                return await generate_task_return_note(owner.tasks, owner.options, owner.runtime,
                    owner.policies[self.mode], messages, 'task_empty_reply', owner.seed+owner.sample_index,
                    owner.generation_budget(), owner.base_log)
            def accept(self): owner.accept_candidate()
            def discard(self): owner.discard_candidate()

        for name, config in options.modes.items():
            config.model = Model(name)
        if options.interrupts and any(not callable(getattr(policy, 'sample_async', None)) for policy in policies.values()):
            raise ValueError('Interrupt-enabled collection requires cancellable async policies')

    def accept_candidate(self):
        if self.candidate is not None:
            sample = self.candidate[3]
            if self.fragment['steps'] and self.fragment['steps'][-1]['sample'] is sample:
                self.fragment['steps'][-1]['accepted'] = True
                if self.mode == Mode.THINKING:
                    self.tasks.accept_thinking(self.fragment['steps'][-1]['decision_id'],time.time()*1000)
        self.candidate = None

    def _decision_evidence(self, source, contribution_id, fact):
        if self.thinking_steps and self.thinking_steps[-1].get('accepted'):
            self.decision_evidence.append(dict(evidence_id=uuid.uuid4().hex,
                contribution_id=contribution_id, decision_id=self.thinking_steps[-1]['decision_id'],
                task_id=None, source=source, fact=copy.deepcopy(fact)))

    def _retain_prefix(self, task):
        if task['end_kind'] not in ('returned', 'budget_exhausted', 'death', 'world_completed'):
            return
        self._capture_prefix(reason='retained_task_prefix', final_task_id=task['task_id'],
                             success=task['end_kind'] == 'world_completed')

    def retain_thinking_tail(self):
        """Freeze an unaffected pure-Thinking tail before close/finalize polls.

        A Task marked returned by collector truncation is still affected; its
        status alone must never turn the discarded assignment into a valid tail.
        """
        task = self.tasks.current
        if task and task.get('end_kind') not in ('returned', 'budget_exhausted', 'death', 'world_completed'):
            return
        self._capture_prefix(reason='retained_thinking_prefix',
            final_task_id=task['task_id'] if task else None,
            success=self.stop_reason == 'kill_dragon' or bool(task and task.get('end_kind') == 'world_completed'))

    def _capture_prefix(self, *, reason, final_task_id, success):
        steps = copy.deepcopy([step for step in self.thinking_steps if step.get('accepted')])
        if not steps: return
        # The selected evidence boundary needs no synthetic action or value.
        last = steps[-1]
        before = last.get('environment_reward_before', last.get('_reward_before', self.reward))
        last.pop('_reward_before', None)
        last['transition'] = dict(reward=self.reward-before, observation=copy.deepcopy(self.observation),
            components=dict(global_progress_delta=self.reward-before), terminated=True, truncated=False,
            reason=reason, success=success,
            game_seconds=max(0., self.clock.now()-last['game_seconds_before']))
        self.valid_prefix = dict(steps=steps, logical_tasks=copy.deepcopy(self.tasks.records),
            raw_progress_events=copy.deepcopy(self.tasks.raw_progress_events),
            decision_evidence=copy.deepcopy(self.decision_evidence),
            final_observation=copy.deepcopy(self.observation),
            final_boundary_progress=boundary_progress(self.progress), game_seconds=self.clock.now(),
            final_task_id=final_task_id, reason=reason)

    def discard_candidate(self, reason='event_before_dispatch'):
        if self.candidate is None: return
        previous, reward_before, transition, sample, task = self.candidate
        if self.fragment['steps'] and self.fragment['steps'][-1]['sample'] is sample:
            removed = self.fragment['steps'].pop()
            if self.mode == Mode.THINKING and self.thinking_steps and self.thinking_steps[-1] is removed:
                self.thinking_steps.pop()
            if previous is not None:
                previous.pop('transition', None)
                if transition is not None: previous['transition'] = transition
                if reward_before is not None: previous['_reward_before'] = reward_before
        if task is not None: task['decisions'] -= 1
        self.base_log('generation_discarded', dict(policy_version=sample['policy_version'],
            sampling_seed=sample.get('sampling_seed'), reason=reason, eligible_for_update=False))
        self.candidate = None

    def log(self, kind, data):
        if kind == 'harness_transition':
            self.tasks.transition(data)
            if (data['from'] == 'thinking' and self.mode == Mode.THINKING and self.fragment
                    and self.fragment['steps']):
                step = self.fragment['steps'][-1]
                if step.get('accepted') and step.get('harness_turn') == data.get('turn'):
                    step['handoff_target'] = data['to']
            if (data['to'] == 'task' and self.mode == Mode.THINKING
                    and self.fragment and self.fragment['steps']):
                step = self.fragment['steps'][-1]
                if data['from'] == 'thinking' and step.get('harness_turn') == data.get('turn') and step.get('accepted'):
                    step.update(issued_task_id=self.tasks.current['task_id'],
                                assignment_id=self.tasks.current['assignment_id'])
                    self.tasks.current['assigned_by_decision_id'] = step['decision_id']
                elif (not self.tasks.current.get('assigned_by_decision_id') and step.get('accepted')
                        and step.get('handoff_target') == 'interrupt' and not step['invalid_reasons']):
                    self.tasks.current.setdefault('origin_thinking_decision_id', step['decision_id'])
        if kind == 'harness_tool_result': self.tasks.record(data['result'])
        if self.mode == Mode.THINKING and data.get('mode') == 'thinking' and self.thinking_steps:
            step = self.thinking_steps[-1]
            if kind == 'harness_tool_result':
                result = data['result']
                step['environment_results'].append(copy.deepcopy(result))
                code = result.get('error', {}).get('code')
                if code in ('multiple_calls', 'duplicate_call_id', 'unknown_tool', 'invalid_arguments',
                            'same_mode', 'invalid_task_conditions'):
                    step['invalid_reasons'].append(code)
            elif kind == 'harness_model_output_error':
                step['invalid_reasons'].append(data['error']['code'])
        self.base_log(kind, data)

    async def read_progress(self):
        self.progress = await self.base_progress() if self.base_progress else dict(reward=0.)
        self.reward += self.progress['reward']
        self.tasks.latest_progress = self.progress
        self.tasks.progress_events(self.progress.get('events', []))
        return self.progress

    def _finish_previous(self, *, terminal=False, reason='next_decision', game_seconds=None):
        if not self.fragment['steps'] or 'transition' in self.fragment['steps'][-1]: return
        previous = self.fragment['steps'][-1]
        reward = self.reward - previous.pop('_reward_before')
        previous['transition'] = dict(reward=reward, observation=copy.deepcopy(self.observation),
            components=dict(global_progress_delta=reward), terminated=terminal, truncated=False,
            reason=reason, success=reason == 'kill_dragon',
            game_seconds=(self.clock.now() if game_seconds is None else game_seconds)-previous['game_seconds_before'])

    async def _boundary(self, messages, tools, *, terminal, reason):
        # Online updates need a frozen bootstrap/continuation request. Phased
        # collection only writes diagnostics here; its world and clock keep
        # running while the caller persists the fragment.
        if self.pause_between_fragments:
            if self.options.interrupts: await self.options.interrupts.suspend()
            if self.pause: await self.pause()
            self.clock.pause()
        observer = self.options.modes[Mode(self.runtime.pending_request['mode'])].observe
        if observer: self.observation = await observer()
        await self.read_progress()
        await self.tasks.observe(self.observation)
        messages = copy.deepcopy(messages)
        for message in reversed(messages):
            if message['role'] != 'user': continue
            try: value = json.loads(message['content'])
            except (TypeError, ValueError): continue
            if isinstance(value, dict) and value.get('kind') == 'observation':
                from harness.context import clean
                value['state'] = clean(self.observation)
                # The polling delta is an event, not a stable part of the state.
                value['global_progress'] = clean({k: v for k, v in self.progress.items() if k not in ('reward', 'events')})
                message['content'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                break
        messages = await self._task_context(messages)
        self.runtime.pending_request.update(messages=copy.deepcopy(messages), observation=copy.deepcopy(self.observation),
                                            bootstrap_ready=True)
        self.runtime.global_progress = copy.deepcopy({k: v for k, v in self.progress.items() if k not in ('reward', 'events')})
        self._finish_previous(terminal=terminal, reason=reason)
        # Score complete accepted samples while the world is frozen, before
        # changing the behavior policy version. Interrupt/frozen peers stay out.
        if not self.defer_behavior_scoring:
            for step in self.fragment['steps']:
                if step['sample'].get('scoring_pending'):
                    await model_operation(self.policies[self.mode].score_sample, step['sample'])
        if self.fragment['steps']:
            self.fragment['steps'][-1]['transition']['truncated'] = not terminal
        bootstrap = 0.
        if not terminal and self.defer_behavior_scoring:
            # This diagnostic fragment cannot enter PPO. The retained Thinking
            # prefix is terminal and receives its real critic scores after play.
            bootstrap = None
        elif not terminal:
            policy = self.policies[self.mode]
            model_messages = messages
            if self.options.coordinate_binding:
                _, model_messages = model_request(messages, log=self.base_log,
                    mode=self.runtime.mode.value, turn=self.runtime.turns, identifiers=self.runtime.identifiers)
            ids = policy.encode(model_messages, model_tools(tools))
            bootstrap = await model_operation(policy.value, ids)
            if not math.isfinite(bootstrap): raise ValueError('Nonfinite boundary value')
            self.fragment.update(bootstrap_messages=copy.deepcopy(model_messages), bootstrap_prompt_ids=ids)
        self.fragment.update(reward=sum(step['transition']['reward'] for step in self.fragment['steps']),
            terminated=terminal, truncated=not terminal, terminal_for_learning=terminal, bootstrap_value=bootstrap,
            reason=reason, success=reason == 'kill_dragon', final_observation=copy.deepcopy(self.observation),
            task_state=copy.deepcopy(self.tasks.current), global_progress=copy.deepcopy(self.progress),
            logical_tasks=copy.deepcopy(self.tasks.records), reward_mode='legacy_environment_progress',
            raw_progress_events=copy.deepcopy(self.tasks.raw_progress_events),
            external_reward_status='not_connected',
            harness_turns=self.runtime.turns, mode_switches=self.runtime.switches,
            world_done=self.world_done, game_seconds=self.clock.now())
        self.index += 1
        self.base_log('training_fragment_boundary', dict(index=self.index, mode=self.mode.value,
            task_id=self.fragment.get('logical_task_id'), reason=reason, terminal=terminal,
            decisions=len(self.fragment['steps']), policy_version=self.fragment['policy_version']))
        if not self.pause_between_fragments:
            # No paused state to replay: observe the live world on the next
            # request instead of reusing a snapshot from before the file write.
            self.runtime.pending_request = None
        raise FragmentBoundary()

    async def _task_context(self, messages):
        return await self.tasks.context(messages, self.runtime.mode, session=self.runtime.sessions.get(self.runtime.mode))

    async def admit_decision(self, mode, messages, tools):
        if self.mode == Mode.THINKING and self.behavior_versions != {m.value:p.version for m,p in self.policies.items()}:
            raise ValueError('Thinking collection behavior versions changed before segment scoring')
        self.observation = copy.deepcopy(self.runtime.pending_request['observation'])
        await self.tasks.observe(self.observation)
        task = self.tasks.current
        task_ended = self.mode == Mode.TASK and task and task['status'] == 'returned'
        stop = self.stop()
        success = self.progress and 'kill_dragon' in self.progress.get('completed', [])
        if stop or success:
            self.world_done, self.stop_reason = True, 'kill_dragon' if success else stop
            self.tasks.finish('world_completed' if success else 'world_truncated', self.stop_reason)
        reason = forced_task_return(self.tasks) if not self.world_done and mode == Mode.TASK else None
        if reason:
            payload = None
            if reason != 'task_death':
                payload = await generate_task_return_note(self.tasks, self.options, self.runtime,
                    self.policies[mode], messages, reason, self.seed+self.sample_index,
                    self.generation_budget(), self.base_log)
            stop = self.stop()
            if stop:
                self.world_done, self.stop_reason = True, stop
                self.tasks.finish('world_truncated', self.stop_reason)
                raise WorldBoundary(self.stop_reason)
            raise ControllerTransition(Mode.THINKING, payload, reason)
        if self.fragment['steps']:
            if success or task_ended:
                await self._boundary(messages, tools, terminal=True,
                    reason='kill_dragon' if success else 'task_returned')
            if mode == self.mode:
                if stop or len(self.fragment['steps']) >= self.limit:
                    await self._boundary(messages, tools, terminal=False, reason=stop or 'collection_cutoff')
            elif stop:
                # An in-flight high-level option has no next Thinking request.
                # Preserve it, rather than fabricating a terminal or bootstrap.
                raise WorldBoundary(self.stop_reason)
        elif self.world_done:
            raise WorldBoundary(self.stop_reason)

    async def complete(self, mode, messages, tools):
        await self.admit_decision(mode, messages, tools)
        task = self.tasks.current
        policy = self.policies[mode]
        if not self.runtime.pending_request.get('bootstrap_ready'):
            messages = await self._task_context(messages)
        self.runtime.pending_request['messages'] = copy.deepcopy(messages)
        decision, model_messages = None, messages
        if self.options.coordinate_binding:
            decision, model_messages = model_request(messages, log=self.base_log,
                mode=mode.value, turn=self.runtime.turns, identifiers=self.runtime.identifiers)
        ids = policy.encode(model_messages, model_tools(tools))
        before = self.clock.now()
        sample_seed = self.seed+self.sample_index
        self.sample_index += 1
        if self.options.interrupts:
            sample = await policy.sample_async(ids, model_tools(tools), sample_seed,
                reference=False, max_time=self.generation_budget(), defer_scoring=True)
        else:
            sample = policy.sample(ids, model_tools(tools), sample_seed,
                reference=False, max_time=self.generation_budget())
        # The phased world's play window admits new actions; it does not cancel
        # a generation already admitted before the cutoff. Hard run limits and
        # cancellation still revoke replies before dispatch.
        normalize_finish(sample)
        self.base_log('generation', dict(coordinate_version=COORDINATE_VERSION, coordinate_space='world', mode=mode.value, sample=sample, task_id=task['task_id'] if task else None))
        stop = self.stop()
        if stop and not (stop == 'world_time_budget' and self.finish_action_after_time_budget):
            self.base_log('generation_discarded', dict(policy_version=sample['policy_version'],
                sampling_seed=sample.get('sampling_seed'), reason=stop, eligible_for_update=False,
                normalized_finish_reason='world_deadline' if stop == 'world_time_budget' else 'revoked',
                engine_finish_reason=sample.get('engine_finish_reason')))
            self.world_done, self.stop_reason = True, stop
            self.tasks.finish('world_truncated', stop)
            raise WorldBoundary(stop)
        if mode == Mode.TASK and task:
            task['decisions'] += 1
        error = output_error(sample, allow_text=self.options.controller_assistance and mode == Mode.TASK)
        empty_limit = (error is not None and error.code in ('generation_time_limit','generation_token_limit')
                       and sample.get('completion_ids') == [])
        if mode == self.mode and not empty_limit:
            previous = self.fragment['steps'][-1] if self.fragment['steps'] else None
            reward_before = previous.get('_reward_before') if previous is not None else None
            transition = copy.deepcopy(previous.get('transition')) if previous is not None else None
            self._finish_previous(game_seconds=before)
            if not self.fragment['steps']:
                self.fragment['initial_observation'] = copy.deepcopy(self.observation)
                if mode == Mode.TASK:
                    if not task: raise ValueError('Task collection requires a logical task contract')
                    self.fragment.update(task_id=task['task_id'], logical_task_id=task['task_id'],
                                         task_contract=task['contract'])
            step = dict(messages=copy.deepcopy(model_messages), sample=sample,
                observation_before=copy.deepcopy(self.observation),
                boundary_progress=boundary_progress(self.progress),
                _reward_before=self.reward, environment_reward_before=self.reward, game_seconds_before=before,
                harness_turn=self.runtime.turns,
                decision_id=uuid.uuid4().hex, accepted=False, environment_results=[], invalid_reasons=[],
                logical_task_id=task['task_id'] if task else None)
            self.fragment['steps'].append(step)
            if mode == Mode.THINKING: self.thinking_steps.append(step)
            self.candidate = (previous, reward_before, transition, sample, task if mode == Mode.TASK else None)
        elif mode == Mode.TASK and task:
            # Frozen Task decisions still consume the same logical-task budget;
            # a reply revoked before dispatch must undo that count as well.
            self.candidate = (None, None, None, sample, task)
        if error:
            if error.code in ('generation_revoked', 'world_time_budget', 'generation_failure'):
                self.discard_candidate(error.code)
                raise WorldBoundary(error.code)
            raise error
        message = resolve_model_message(decision, sample['message']) if decision else sample['message']
        try: validate_message(message)
        except HarnessError as error:
            raise HarnessError('invalid_model_output', str(error)) from error
        return dict(message=message)

    async def collect(self):
        if self.world_done: raise WorldBoundary(self.stop_reason)
        policy = self.policies[self.mode]
        self.fragment = dict(role='survival-'+self.mode.value, episode_id=uuid.uuid4().hex,
            world_episode_id=self.world_episode_id, coordinates=coordinate_contract(),
            task_id=self.goal, fixture_id=self.world_id, fixture_sha256=self.world_id,
            split='train', policy_version=policy.version, interface_sha256=self.interface_sha256,
            fragment_index=self.index, steps=[], reward=0.,
            **{'frozen_'+name.value+'_policy_version': peer.version
               for name, peer in self.policies.items() if name != self.mode})
        try:
            result = await run_harness(self.options, self.goal, state=self.runtime)
        except FragmentBoundary:
            return self.fragment
        except Exception as error:
            reason = getattr(error, 'code', str(error))
            if not isinstance(error, WorldBoundary):
                if reason == 'run_budget': self.tasks.finish('world_truncated', reason)
                elif self.mode == Mode.TASK or isinstance(error, TransportError):
                    self.tasks.finish('infrastructure_failure', reason)
            raise
        finally:
            # Includes run_harness timeout and external cancellation before
            # dispatch. Accepted or already-started actions clear candidate.
            self.discard_candidate(reason='collection_ended_before_dispatch')
        self.world_done, self.stop_reason = True, result['reason']
        self.tasks.finish('world_truncated', self.stop_reason)
        raise WorldBoundary(self.stop_reason)

    def snapshot(self):
        if not self.clock.paused or not self.runtime.pending_request:
            raise ValueError('Save continuation only at a paused decision boundary')
        return copy.deepcopy(dict(schema_version=1, interface_sha256=self.interface_sha256,
            world_id=self.world_id, mode=self.mode.value, policy_versions={m.value:p.version for m,p in self.policies.items()},
            harness=self.runtime.snapshot(), task=self.tasks.current, game_seconds=self.clock.now(),
            reward=self.reward, progress=self.progress, index=self.index, sample_index=self.sample_index,
            task_records=self.tasks.records, raw_progress_events=self.tasks.raw_progress_events,
            inventory_high_water=self.tasks.inventory_high_water, thinking_acceptance=self.tasks.thinking_acceptance,
            runtime_hints=self.tasks.hints.snapshot(),
            world_episode_id=self.world_episode_id, thinking_steps=self.thinking_steps,
            decision_evidence=self.decision_evidence, valid_prefix=self.valid_prefix))

    def restore(self, value, *, live_observation):
        if value.get('schema_version') != 1 or value['interface_sha256'] != self.interface_sha256:
            raise ValueError('Continuation interface differs')
        if value['world_id'] != self.world_id or value['mode'] != self.mode.value:
            raise ValueError('Continuation world or training role differs')
        if value['policy_versions'] != {m.value:p.version for m,p in self.policies.items()}:
            raise ValueError('Continuation behavior versions differ')
        saved_observation = value['harness']['pending_request']['observation']
        for key in ('dimension', 'position', 'inventory', 'health', 'food', 'time_of_day'):
            if key not in live_observation or live_observation[key] != saved_observation[key]:
                raise ValueError('Continuation world state differs: '+key)
        for key in ('inventory_items','equipment','held_item','saturation','oxygen','effects','on_fire','xp_level','xp_progress'):
            if live_observation.get(key) != saved_observation.get(key):
                raise ValueError('Continuation world state differs: '+key)
        self.runtime = HarnessState.restore(value['harness'])
        self.clock.elapsed, self.clock.paused = value['game_seconds'], True
        self.tasks.current = copy.deepcopy(value['task'])
        self.tasks.latest_observation = copy.deepcopy(live_observation)
        self.tasks.records = copy.deepcopy(value.get('task_records', []))
        self.tasks.raw_progress_events = copy.deepcopy(value.get('raw_progress_events', []))
        self.tasks.inventory_high_water = copy.deepcopy(value.get('inventory_high_water'))
        if 'runtime_hints' in value: self.tasks.hints.restore(value['runtime_hints'])
        self.reward, self.progress = value['reward'], copy.deepcopy(value['progress'])
        self.tasks.latest_progress = self.progress
        self.index, self.sample_index = value['index'], value['sample_index']
        self.world_episode_id = value.get('world_episode_id', self.world_episode_id)
        self.thinking_steps = copy.deepcopy(value.get('thinking_steps', []))
        self.tasks.thinking_acceptance = copy.deepcopy(value['thinking_acceptance'])
        self.decision_evidence = copy.deepcopy(value.get('decision_evidence', []))
        self.valid_prefix = copy.deepcopy(value.get('valid_prefix'))
