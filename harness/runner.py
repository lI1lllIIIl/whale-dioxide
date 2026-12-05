"""Three-mode, single-owner orchestration with independent conversation sessions."""
import asyncio
import copy
from dataclasses import dataclass, field
from enum import Enum
import json
from .assistance import combat_reflex, nearby_threats
from .thinking_gate import ACTIVATE_THINK, activation_result, thinking_request
from .coordinates import COORDINATE_VERSION
from .presentation import compact_messages
from .identifiers import ModelIdentifiers
from .context import ContextMemory, clean, compact_turn, request_history
from typing import Any, Awaitable, Callable, Protocol


class Mode(str, Enum):
    TASK = 'task'
    THINKING = 'thinking'
    INTERRUPT = 'interrupt'


class HarnessError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class TransportError(HarnessError):
    """The game connection or transport cannot safely accept more actions."""


class ControllerTransition(Exception):
    """A controller handoff, without inventing a sampled model action."""
    def __init__(self, target, payload, reason):
        self.target, self.payload, self.reason = Mode(target), payload, reason


class Model(Protocol):
    async def complete(self, messages: list[dict], tools: list[dict]) -> dict: ...


@dataclass(frozen=True)
class Entry:
    source: Mode | None
    target: Mode
    payload: str | None

    def envelope(self):
        return {'from': self.source.value if self.source else None,
                'to': self.target.value, 'payload': self.payload}


def default_entry(entry):
    return [{'role': 'user', 'content': json.dumps({'kind': 'mode_entry', **entry.envelope()}, ensure_ascii=False)}]


@dataclass
class ModeOptions:
    model: Model | None
    prompt: str
    tools: list[dict] = field(default_factory=list)
    execute: Callable[[dict, dict], Awaitable[dict]] | None = None
    observe: Callable[[], Awaitable[Any]] | None = None
    validate_entry: Callable[[Entry], None] | None = None
    format_entry: Callable[[Entry], list[dict]] = default_entry
    switch_schema: dict | None = None
    history_turns: int | None = None


@dataclass
class HarnessOptions:
    modes: dict[Mode, ModeOptions]
    initial_mode: Mode = Mode.TASK
    max_turns: int = 24
    history_turns: int = 3
    max_context_chars: int | None = 100000
    run_timeout_seconds: float = 600
    log: Callable[[str, dict], None] = lambda *_: None
    progress: Callable[[], Awaitable[Any]] | None = None
    interrupts: Any = None
    native_interrupt: Callable[[], Awaitable[tuple[Mode, str]]] | None = None
    coordinate_binding: bool = False
    prepare_entry: Callable[[Entry, str], Entry] = lambda entry, reason: entry
    before_task_return: Callable[[], Awaitable[None]] | None = None
    runtime_hints: dict | None = None
    context_reserve_chars: int = 0
    controller_assistance: bool = False
    task_boundary: Callable[[int, Mode, Mode], Awaitable[None]] | None = None
    settled_action: Callable[['HarnessState'], Awaitable[None]] | None = None
    task_time_expired: Callable[[], bool] | None = None


SWITCH_PAYLOAD_MAX_CHARS = 8192


SWITCH_TOOL = {
    'name': 'switch_mode',
    'description': 'Switch mode using the target contract in your instructions. Managed Task returns receive a controller-generated report; mode histories are private.',
    'parameters': {'type': 'object', 'additionalProperties': False, 'required': ['mode', 'payload'], 'properties': {
        'mode': {'type': 'string', 'enum': [mode.value for mode in Mode]},
        'payload': {'type': ['string', 'null'], 'maxLength': SWITCH_PAYLOAD_MAX_CHARS},
    }},
}


def switch_tool(source):
    tool = copy.deepcopy(SWITCH_TOOL)
    tool['parameters']['properties']['mode']['enum'] = [mode.value for mode in Mode if mode != source]
    if source == Mode.THINKING:
        from .task_conditions import TASK_HANDOFF_SCHEMA
        tool['strict'] = False  # Optional nested fields use ordinary JSON Schema.
        tool['parameters']['properties']['payload'] = dict(type=['object', 'null'],
            description='For Task, pass the structured task object directly. Empty optional fields are allowed.')
        tool['parameters']['oneOf'] = [
            dict(properties=dict(mode=dict(enum=['task']), payload=copy.deepcopy(TASK_HANDOFF_SCHEMA))),
            dict(properties=dict(mode=dict(enum=['interrupt']), payload=dict(type=['object', 'null']))),
        ]
    if source == Mode.TASK:
        tool['strict'] = False
        tool['parameters']['properties']['payload'] = dict(type=['object', 'string', 'null'])
        tool['parameters']['oneOf'] = [
            dict(properties=dict(mode=dict(enum=['thinking']), payload=dict(
                type=['object', 'null'], additionalProperties=False, properties=dict(
                    note=dict(type=['string', 'null'], description='Brief factual information for the next plan.'))))),
            dict(properties=dict(mode=dict(enum=['interrupt']), payload=copy.deepcopy(
                SWITCH_TOOL['parameters']['properties']['payload']))),
        ]
    return tool


class StateMachine:
    """Every cross-mode edge is allowed; self-transitions are invalid actions."""
    def __init__(self, initial):
        self.mode = Mode(initial)

    def check(self, target):
        try:
            target = Mode(target)
        except (ValueError, TypeError):
            raise HarnessError('invalid_arguments', 'Unknown target mode') from None
        if target == self.mode:
            raise HarnessError('same_mode', 'Choose another mode')
        return target

    def switch(self, target):
        self.mode = self.check(target)


@dataclass
class Session:
    initial: list[dict]
    pending: list[dict] = field(default_factory=list)
    history: list[list[dict]] = field(default_factory=list)
    memory: ContextMemory = field(default_factory=ContextMemory)
    entry_payload: str | None = None
    loaded_skills: dict[str, str] = field(default_factory=dict)


@dataclass
class HarnessState:
    """A continuing run. Collection may yield before a real model decision."""
    mode: Mode | None = None
    sessions: dict = field(default_factory=dict)
    seen: set = field(default_factory=set)
    turns: int = 0
    switches: int = 0
    global_progress: dict | None = None
    pending_request: dict | None = None
    interrupt_state: dict | None = None
    think_on_turn: int | None = None
    identifiers: ModelIdentifiers = field(default_factory=ModelIdentifiers)

    def snapshot(self):
        return copy.deepcopy(dict(schema_version=1, mode=self.mode.value if self.mode else None,
            think_on_turn=self.think_on_turn, sessions={mode.value: dict(initial=session.initial, pending=session.pending,
                history=session.history, memory=session.memory.snapshot(), entry_payload=session.entry_payload,
                loaded_skills=session.loaded_skills)
                for mode, session in self.sessions.items()},
            seen=sorted(self.seen), turns=self.turns, switches=self.switches,
            global_progress=self.global_progress, pending_request=self.pending_request,
            interrupt_state=self.interrupt_state, identifiers=self.identifiers.snapshot()))

    @classmethod
    def restore(cls, value):
        if value.get('schema_version') != 1:
            raise ValueError('Incompatible harness snapshot')
        state = cls(mode=Mode(value['mode']) if value['mode'] else None,
                    think_on_turn=value.get('think_on_turn'), seen=set(value['seen']), turns=value['turns'], switches=value['switches'],
                    global_progress=copy.deepcopy(value['global_progress']),
                    pending_request=copy.deepcopy(value['pending_request']),
                    interrupt_state=copy.deepcopy(value.get('interrupt_state')),
                    identifiers=ModelIdentifiers(value.get('identifiers')))
        state.sessions = {Mode(mode): Session(copy.deepcopy(session['initial']),
            copy.deepcopy(session['pending']), copy.deepcopy(session['history']), ContextMemory.restore(session['memory']),
            session.get('entry_payload'), copy.deepcopy(session.get('loaded_skills', {})))
            for mode, session in value['sessions'].items()}
        if state.mode is not None and state.mode not in state.sessions:
            raise ValueError('Missing active mode session')
        if state.pending_request and state.pending_request['mode'] != state.mode.value:
            raise ValueError('Pending request mode differs from harness snapshot')
        return state


def entry_messages(options, entry):
    if options.validate_entry:
        options.validate_entry(entry)
    messages = options.format_entry(entry)
    if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or set(m) != {'role', 'content'} or
            m['role'] != 'user' or not isinstance(m['content'], str) for m in messages):
        raise HarnessError('invalid_entry', 'Entry formatter must return nonempty user messages')
    return copy.deepcopy(messages)


def validate_message(message):
    if not isinstance(message, dict) or message.get('role') != 'assistant' or not (
            message.get('content') is None or isinstance(message.get('content'), str)):
        raise HarnessError('invalid_model_response', 'Expected an assistant message')
    if 'reasoning_content' in message and message['reasoning_content'] is not None and not isinstance(message['reasoning_content'], str):
        raise HarnessError('invalid_model_response', 'Invalid assistant reasoning_content')
    calls = message.get('tool_calls')
    if calls is None:
        calls = []
    if not isinstance(calls, list) or len(calls) > 8:
        raise HarnessError('invalid_model_response', 'Invalid function call list')
    ids = []
    for call in calls:
        if (not isinstance(call, dict) or call.get('type') != 'function' or
                not isinstance(call.get('id'), str) or not call['id'] or
                not isinstance(call.get('function'), dict) or
                not isinstance(call['function'].get('name'), str) or
                not isinstance(call['function'].get('arguments'), str)):
            raise HarnessError('invalid_model_response', 'Malformed function call')
        ids.append(call['id'])
    if len(set(ids)) != len(ids):
        raise HarnessError('invalid_model_response', 'Duplicate call IDs in model response')
    return calls


async def checkpoint():
    await asyncio.sleep(0)
    if asyncio.current_task().cancelling():
        raise asyncio.CancelledError


async def run_harness(options: HarnessOptions, payload: str | None = None, *, state: HarnessState | None = None):
    """Start a private run, or continue one at a saved decision boundary."""
    if payload is not None and not isinstance(payload, str):
        raise ValueError('Initial payload must be a string or None')
    for name in ('max_turns', 'history_turns', 'max_context_chars'):
        value = getattr(options, name)
        if name == 'max_context_chars' and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError('Invalid budget: ' + name)
    if not 0 < options.run_timeout_seconds < float('inf'):
        raise ValueError('Invalid run timeout')
    if set(options.modes) != set(Mode):
        raise ValueError('Configure all three modes')
    for mode in Mode:
        config = options.modes[mode]
        if config.history_turns is not None and (type(config.history_turns) is not int or config.history_turns < 1):
            raise ValueError('Invalid mode history_turns')
        names = [tool['name'] for tool in config.tools]
        native = mode == Mode.INTERRUPT and options.native_interrupt is not None
        if native and options.interrupts is None:
            raise ValueError('Native tick control requires an enabled interrupt manager')
        if not config.prompt.strip() or (not native and not callable(getattr(config.model, 'complete', None))):
            raise ValueError('Every mode requires its own prompt and model')
        if len(set(names)) != len(names) or set(names) & {'switch_mode', 'activate_think'} or (names and not config.execute):
            raise ValueError('Invalid mode tool registry or missing executor')
    runtime = state or HarnessState()
    manager = options.interrupts
    handoffs = manager
    if options.controller_assistance and handoffs is None:
        # Manual switches also own a suspended context, without an event listener.
        from .interrupts import InterruptManager
        handoffs = InterruptManager(quiet_seconds=0, log=options.log)
        if runtime.interrupt_state: handoffs.restore(runtime.interrupt_state)
    try:
        if manager and runtime.interrupt_state and bool(runtime.interrupt_state.get('frame')) != (
                (runtime.mode or options.initial_mode) == Mode.INTERRUPT):
            raise ValueError('Interrupt snapshot differs from the active harness mode')
        if manager and (runtime.mode or options.initial_mode) == Mode.INTERRUPT and not (
                runtime.interrupt_state and runtime.interrupt_state.get('frame')):
            raise ValueError('Managed interrupt entry requires a saved suspended context')
        if manager:
            for profile in options.modes.values():
                prepare = getattr(profile.model, 'prepare_cancellation', None)
                if prepare: await prepare()
        if manager: await manager.start(runtime.interrupt_state)
        return await asyncio.wait_for(_run(options, payload, runtime, handoffs), timeout=options.run_timeout_seconds)
    except asyncio.TimeoutError as error:
        raise HarnessError('run_budget', 'Harness wall-clock budget exhausted') from error
    finally:
        if manager:
            await manager.close()
        if handoffs:
            runtime.interrupt_state = handoffs.snapshot(diagnostic=True)


def reenter_session(session, delivered, payload):
    """Replace the active entry; retain the former entry as historical evidence."""
    historical = []
    for message in session.initial:
        try:
            value = json.loads(message['content'])
        except (TypeError, ValueError):
            value = None
        if not isinstance(value, dict):
            value = dict(content=message['content'])
        historical.append(dict(role='user', content=json.dumps(
            {**value, 'kind': 'historical_mode_entry'}, ensure_ascii=False)))
    if session.history:
        combined = [*historical, *session.history[-1]]
        kept = []
        entries = 0
        for message in combined:
            if message['role'] == 'user' and '"historical_mode_entry"' in message['content']:
                try:
                    value = json.loads(message['content'])
                except ValueError:
                    value = None
                if isinstance(value, dict) and value.get('kind') == 'historical_mode_entry':
                    entries += 1
                    if entries > 3:
                        continue
            kept.append(message)
        session.history[-1] = kept
    elif historical:
        session.history.append(historical[-3:])
    session.memory.invalidate('mode_reentry')
    session.initial = copy.deepcopy(delivered)
    session.entry_payload = payload


def assigned_skills(entry, sessions):
    """A new Thinking assignment replaces Task's guides. Interrupt resumes the same assignment."""
    if (entry.source, entry.target) != (Mode.THINKING, Mode.TASK):
        return None
    try:
        contract = json.loads(entry.payload)
    except (TypeError, ValueError):
        return {}  # Free-text task assignments have no guide references.
    refs = contract.get('skill_refs') if isinstance(contract, dict) else None
    if not refs:
        return {}
    from .game_skills import canonical_guide, guides, read_guide
    refs = dict.fromkeys(canonical_guide(name) for name in refs)
    known = sessions[Mode.THINKING].loaded_skills
    catalog = guides()
    return {name: known[name] if name in known else read_guide(name, catalog) for name in refs}


def enter_session(sessions, entry, messages, skills):
    if entry.target in sessions and entry.target != Mode.INTERRUPT:
        reenter_session(sessions[entry.target], messages, entry.payload)
    else:
        sessions[entry.target] = Session(messages, entry_payload=entry.payload)
    if skills is not None:
        sessions[entry.target].loaded_skills = skills


async def controller_switch(options, runtime, source, target, payload, reason, turn):
    """Commit a controller transition without an invented assistant sample."""
    if target == Mode.TASK:
        from .task_conditions import normalize_task_payload
        payload=await asyncio.to_thread(normalize_task_payload,payload)
    entry = Entry(source, target, payload)
    skills = assigned_skills(entry, runtime.sessions)
    entry = options.prepare_entry(entry, reason)
    delivered = entry_messages(options.modes[target], entry)
    enter_session(runtime.sessions, entry, delivered, skills)
    runtime.mode, runtime.switches, runtime.turns = target, runtime.switches+1, turn+1
    runtime.pending_request = None
    if options.task_boundary: await options.task_boundary(turn, source, target)
    options.log('harness_transition', {'turn': turn, **entry.envelope(), 'origin': 'controller', 'reason': reason, 'eligible_for_update': False})


def source_context(runtime, source):
    payload = runtime.sessions[source].entry_payload
    if payload is None: return None
    try: value = json.loads(payload)
    except (ValueError, TypeError): value = None
    if isinstance(value, dict) and value.get('kind') == 'interrupt_return': return value.get('task')
    return dict(contract=payload)


async def enter_interrupt(options, runtime, source, interruption, turn):
    manager = options.interrupts
    observe = options.modes[Mode.INTERRUPT].observe
    state = await observe() if observe else {}
    payload = manager.enter(source, state, phase=interruption.phase, result=interruption.result,
                            fallback_context=source_context(runtime, source))
    try: await controller_switch(options, runtime, source, Mode.INTERRUPT, payload, 'event_interrupt', turn)
    except BaseException:
        manager.abort_entry()
        raise


async def _run(options, payload, runtime, handoffs):
    from .interrupts import InterruptRequested
    manager = options.interrupts
    machine = StateMachine(runtime.mode or options.initial_mode)
    if runtime.mode is None:
        if machine.mode == Mode.TASK:
            from .task_conditions import normalize_task_payload
            payload=await asyncio.to_thread(normalize_task_payload,payload)
        runtime.mode = machine.mode
        runtime.sessions[machine.mode] = Session(entry_messages(options.modes[machine.mode], Entry(None, machine.mode, payload)),
                                               entry_payload=payload)
    sessions, seen = runtime.sessions, runtime.seen
    switches, global_progress = runtime.switches, runtime.global_progress
    consecutive_failures = []
    _META_TOOLS = {'switch_mode', 'read_skill', 'observe', 'activate_think'}
    task_actions_this_visit = False
    task_bounce_retried_this_visit = False
    task_zero_action_streak = 0
    last_known_deaths = 0

    def _build_live_ground_truth(obs_state):
        if not isinstance(obs_state, dict):
            return {}
        inv = obs_state.get('inventory') if isinstance(obs_state.get('inventory'), dict) else {}
        eq = obs_state.get('equipment') if isinstance(obs_state.get('equipment'), dict) else {}
        held = obs_state.get('held') or obs_state.get('held_item')
        held_name = held.get('name') if isinstance(held, dict) else (held if isinstance(held, str) else None)
        def _own(item_name):
            cnt = int(inv.get(item_name, 0) or 0)
            for slot_val in eq.values():
                if isinstance(slot_val, dict) and slot_val.get('name') == item_name:
                    cnt += max(1, int(slot_val.get('count', 1) or 1))
                elif slot_val == item_name:
                    cnt += 1
            if cnt == 0 and held_name == item_name:
                cnt = 1
            return cnt
        pos = obs_state.get('position') if isinstance(obs_state.get('position'), dict) else {}
        y_val = pos.get('y')
        is_under = isinstance(y_val, (int, float)) and float(y_val) < 44.0
        return {
            'y': round(float(y_val), 1) if isinstance(y_val, (int, float)) else None,
            'is_underground': is_under,
            'wooden_pickaxe': _own('wooden_pickaxe'),
            'stone_pickaxe': _own('stone_pickaxe'),
            'iron_pickaxe': _own('iron_pickaxe'),
            'diamond_pickaxe': _own('diamond_pickaxe'),
            'diamond_boots': _own('diamond_boots'),
            'diamond': int(inv.get('diamond', 0) or 0),
            'raw_iron': int(inv.get('raw_iron', 0) or 0),
            'iron_ingot': int(inv.get('iron_ingot', 0) or 0),
            'bucket': int(inv.get('bucket', 0) or 0),
            'water_bucket': int(inv.get('water_bucket', 0) or 0),
            'obsidian': int(inv.get('obsidian', 0) or 0),
            'flint_and_steel': int(inv.get('flint_and_steel', 0) or 0),
            'crafting_table': int(inv.get('crafting_table', 0) or 0),
        }

    def _build_stuck_hint():
        if len(consecutive_failures) < 3:
            return None
        return {
            'consecutive_failures': len(consecutive_failures),
            'recent_failures': consecutive_failures[-4:],
            'hint': (
                'Repeated tool failures detected. Do NOT repeat the same failing action or skill here; '
                'diagnose why it failed and try a different approach, direction, or position to get unstuck.'
            ),
        }
    for turn in range(runtime.turns, options.max_turns):
        await checkpoint()
        mode = machine.mode
        config, session = options.modes[mode], sessions[mode]
        if mode == Mode.INTERRUPT and options.native_interrupt is not None:
            target, report = await options.native_interrupt()
            await controller_switch(options, runtime, mode, target, report, 'native_interrupt_return', turn)
            machine.switch(target)
            switches = runtime.switches
            manager.finish(target)
            continue
        tools = [*config.tools, config.switch_schema or switch_tool(mode)]
        activated = mode == Mode.THINKING and runtime.think_on_turn == turn
        if mode == Mode.THINKING and not activated:
            tools.append(ACTIVATE_THINK)
        saved = runtime.pending_request
        state = saved['observation'] if saved else await config.observe() if config.observe else None
        if options.progress and not saved:
            global_progress = await options.progress()
            if global_progress.get('reward') or global_progress.get('events'):
                options.log('global_reward', copy.deepcopy(global_progress))
        session.memory.observe(state)
        await checkpoint()
        history_turns = config.history_turns if config.history_turns is not None else options.history_turns
        retained = [compact_turn(batch, fresh_observation=bool(config.observe)) for batch in session.history[-history_turns:]]
        if mode == Mode.TASK and retained:
            def _switch_only_kind(batch):
                tcs = [
                    tc for m in batch if m.get('role') == 'assistant'
                    for tc in (m.get('tool_calls') or [])
                ]
                names = [(tc.get('function') or {}).get('name') for tc in tcs]
                if not (bool(names) and all(name == 'switch_mode' for name in names)):
                    return None
                if task_bounce_retried_this_visit and any(
                    'empty_task_bounce_blocked' in str(m.get('content', ''))
                    for m in batch if m.get('role') == 'tool'
                ):
                    return None
                # Empty payload=null bounce to thinking is pure 1-shot copycat poison (w02/w04/w05/w06/w07)!
                all_empty_thinking = True
                for tc in tcs:
                    raw_arg = (tc.get('function') or {}).get('arguments')
                    try:
                        parsed = json.loads(raw_arg) if isinstance(raw_arg, str) else (raw_arg or {})
                    except Exception:
                        parsed = {}
                    if not (isinstance(parsed, dict) and parsed.get('mode') == 'thinking' and parsed.get('payload') in (None, '')):
                        all_empty_thinking = False
                        break
                return 'empty_bounce' if all_empty_thinking else 'explicit_switch'

            def _strip_switch_poison(batch):
                # Preserve historical_mode_entry user notes while stripping assistant/tool switch_mode 1-shot copycat poison!
                kept = []
                for m in batch:
                    if m.get('role') in ('assistant', 'tool'):
                        continue
                    if m.get('role') == 'user':
                        try:
                            if json.loads(m.get('content') or '').get('superseded_by_current_state'):
                                continue
                        except Exception:
                            pass
                    kept.append(m)
                return kept

            collapsed = []
            last_was_sw = False
            for batch in retained:
                sw_kind = _switch_only_kind(batch)
                if sw_kind == 'empty_bounce':
                    cleaned = _strip_switch_poison(batch)
                    if cleaned:
                        if last_was_sw and collapsed:
                            collapsed[-1] = cleaned
                        else:
                            collapsed.append(cleaned)
                        last_was_sw = True
                elif sw_kind == 'explicit_switch':
                    if last_was_sw and collapsed:
                        collapsed[-1] = batch
                    else:
                        collapsed.append(batch)
                    last_was_sw = True
                else:
                    collapsed.append(batch)
                    last_was_sw = False
            retained = collapsed
            if task_zero_action_streak >= 1 and len(retained) > 2:
                retained = retained[-2:]
        context_reserve = options.context_reserve_chars if mode != Mode.INTERRUPT else 0
        skill_messages = []
        if session.loaded_skills:
            skill_messages.append(dict(role='user', content=json.dumps(
                dict(kind='loaded_skills', guides=session.loaded_skills), ensure_ascii=False, separators=(',', ':'))))
        fitted = False
        for facts in session.memory.views():
            observation = {'kind': 'observation', 'state': clean(state)} if config.observe else {}
            if handoffs and handoffs.frame: observation['interrupt'] = clean(handoffs.active_context())
            if global_progress is not None:
                observation['global_progress'] = clean(global_progress)
                cur_deaths_gp = int(global_progress.get('deaths') or 0) if isinstance(global_progress, dict) else 0
                if cur_deaths_gp > last_known_deaths:
                    last_known_deaths = cur_deaths_gp
                    # Wipe stale pre-death Mode.TASK history so Task NEVER copycats pre-death portal/diamond calls after respawning naked!
                    if Mode.TASK in sessions and hasattr(sessions[Mode.TASK], 'history'):
                        sessions[Mode.TASK].history.clear()
            if facts: observation['memory'] = facts
            stuck_hint = _build_stuck_hint()
            if stuck_hint and mode != Mode.INTERRUPT:
                observation['stuck_hint'] = stuck_hint
            if mode == Mode.THINKING:
                lf_pre = _build_live_ground_truth(state)
                # Wave-40: Factual post-death gear-loss notice so Thinking never confuses lifetime global_progress.completed
                # milestones (e.g. diamond_armor from before death) with current live inventory!
                if isinstance(global_progress, dict) and int(global_progress.get('deaths') or 0) > 0:
                    hist_done = set(global_progress.get('completed') or [])
                    had_adv_gear = bool(hist_done & {'iron_pickaxe', 'diamond_armor', 'minecraft:story/mine_diamond', 'minecraft:story/iron_tools'})
                    if had_adv_gear and int(lf_pre.get('iron_pickaxe') or 0) <= 0 and int(lf_pre.get('diamond_pickaxe') or 0) <= 0:
                        if int(lf_pre.get('wooden_pickaxe') or 0) <= 0 and int(lf_pre.get('stone_pickaxe') or 0) <= 0:
                            next_rebuild = 'skill_gather_wood_and_tools(target_logs=11)'
                        elif int(lf_pre.get('stone_pickaxe') or 0) <= 0:
                            next_rebuild = 'skill_stone_age(target_cobblestone=16)'
                        else:
                            next_rebuild = 'skill_smelt_iron_gear(target_ingots=12)'
                        observation['post_death_recovery_alert'] = {
                            'deaths': int(global_progress.get('deaths') or 0),
                            'live_facts': lf_pre,
                            'hint': (
                                'FACT: You died and lost previous gear. global_progress.completed only records historical lifetime milestones, '
                                'NOT your current inventory (which currently has 0 iron_pickaxe and 0 diamond_pickaxe). '
                                f'Rebuild strictly from live_facts: call {next_rebuild} next; do NOT call skill_mine_diamond_boots or skill_build_nether_portal yet!'
                            ),
                        }
                if consecutive_failures and consecutive_failures[-1].get('code') in ('pickaxe_exhausted', 'need_iron_pickaxe', 'need_diamond_pickaxe'):
                    if int(lf_pre.get('diamond_pickaxe') or 0) <= 0:
                        if int(lf_pre.get('iron_pickaxe') or 0) <= 0:
                            if int(lf_pre.get('wooden_pickaxe') or 0) <= 0 and int(lf_pre.get('stone_pickaxe') or 0) <= 0:
                                req_hint = 'CRITICAL: live inventory has 0 pickaxes. MUST call skill_gather_wood_and_tools next!'
                            elif int(lf_pre.get('stone_pickaxe') or 0) <= 0:
                                req_hint = 'CRITICAL: live inventory has 0 stone/iron/diamond pickaxes. MUST call skill_stone_age next!'
                            else:
                                req_hint = 'CRITICAL: live inventory has 0 iron_pickaxe and 0 diamond_pickaxe. MUST call skill_smelt_iron_gear(target_ingots=12) next -- do NOT call skill_mine_diamond_boots or skill_build_nether_portal!'
                        else:
                            req_hint = 'CRITICAL: live inventory has 0 diamond_pickaxe (but has iron_pickaxe). MUST call skill_mine_diamond_boots(craft_diamond_pickaxe=true) next -- do NOT call skill_build_nether_portal yet!'
                        observation['prerequisite_alert'] = {
                            'reason': consecutive_failures[-1].get('code'),
                            'live_facts': lf_pre,
                            'hint': req_hint,
                        }
                # Wave-41 (W41-4): Prevent underground nighttime safe_camp confusion & repeated stagnant_descent loops!
                stagnant_cnt = sum(1 for f in consecutive_failures[-4:] if f.get('code') in ('stagnant_descent', 'stagnant_mining'))
                if lf_pre.get('is_underground') and stagnant_cnt >= 2:
                    observation['underground_unstuck_alert'] = {
                        'stagnant_failures': stagnant_cnt,
                        'y': lf_pre.get('y'),
                        'hint': (
                            'FACT: You are underground (Y < 44) -- surface nighttime does NOT affect underground mining; do NOT call skill_safe_camp! '
                            'Current ledge is blocked (repeated stagnant_descent). Do NOT bounce empty to thinking or repeat the identical blocked spot; '
                            'move/dig into adjacent solid stone or climb 6-8 blocks to a fresh tunnel before retrying.'
                        ),
                    }
            if task_zero_action_streak >= 1 and config.observe and mode == Mode.THINKING:
                observation['task_bounce_alert'] = {
                    'consecutive_empty_bounces': task_zero_action_streak,
                    'live_facts': _build_live_ground_truth(state),
                    'hint': (
                        'Task returned to thinking without executing any game tool. Verify live_facts strictly; '
                        'do NOT assume items absent from live_facts. When is_underground is True (y < 44), '
                        'do NOT issue nighttime surface shelter/wait subgoals. Only instruct skill_build_nether_portal '
                        'when diamond_pickaxe >= 1.'
                    ),
                }
            elif task_zero_action_streak >= 1 and config.observe and mode == Mode.TASK:
                observation['action_required_hint'] = (
                    'Previous task visit switched back to thinking with 0 tools executed. '
                    'Execute the requested skill or primitive tool directly now; do NOT emit '
                    'switch_mode(thinking, payload=null) on Turn 1 unless a prerequisite is missing '
                    '(in which case explain the missing item in payload).'
                )
            fresh = [] if not observation else [{'role': 'user', 'content': json.dumps(observation, ensure_ascii=False, separators=(',', ':'))}]
            while True:
                messages = [{'role': 'system', 'content': config.prompt},
                            *[m for batch in retained for m in batch],
                            *session.initial, *skill_messages, *session.pending, *fresh]
                if (options.max_context_chars is None or
                        len(json.dumps({'messages': messages, 'tools': tools}, ensure_ascii=False))
                        <= options.max_context_chars - context_reserve):
                    fitted = True
                    break
                if not retained: break
                retained = retained[1:]
            if fitted: break
        if not fitted and options.max_context_chars is not None:
            # Graceful fallback: trim oversized pending tool outputs, slim non-essential observation bulk,
            # and slim redundant embedded observations inside session.initial (e.g. interrupt_return payloads).
            budget = options.max_context_chars - context_reserve

            def _slim_obs_dict(obs_obj):
                if not isinstance(obs_obj, dict):
                    return obs_obj
                slim = dict(obs_obj)
                slim.pop('local_map', None)
                slim.pop('nearby_blocks', None)
                if isinstance(slim.get('nearby_entities'), list):
                    slim['nearby_entities'] = slim['nearby_entities'][:6]
                return slim

            def _slim_initial(msgs, drop_stale_obs=False):
                out = []
                for msg in msgs:
                    m = copy.deepcopy(msg)
                    content = m.get('content')
                    if isinstance(content, str) and len(content) > 1200:
                        try:
                            parsed = json.loads(content)
                        except (ValueError, TypeError):
                            parsed = None
                        if isinstance(parsed, dict):
                            if isinstance(parsed.get('observation'), dict):
                                if drop_stale_obs and parsed.get('kind') == 'interrupt_return':
                                    parsed.pop('observation', None)
                                else:
                                    parsed['observation'] = _slim_obs_dict(parsed['observation'])
                            if isinstance(parsed.get('payload'), str):
                                try:
                                    inner = json.loads(parsed['payload'])
                                except (ValueError, TypeError):
                                    inner = None
                                if isinstance(inner, dict) and isinstance(inner.get('observation'), dict):
                                    if drop_stale_obs and inner.get('kind') == 'interrupt_return':
                                        inner.pop('observation', None)
                                    else:
                                        inner['observation'] = _slim_obs_dict(inner['observation'])
                                    parsed['payload'] = json.dumps(inner, ensure_ascii=False, separators=(',', ':'))
                            m['content'] = json.dumps(parsed, ensure_ascii=False, separators=(',', ':'))
                    out.append(m)
                return out

            trimmed_pending = []
            for msg in session.pending:
                m = copy.deepcopy(msg)
                content = m.get('content')
                if isinstance(content, str) and len(content) > 1800:
                    m['content'] = content[:1600] + '...[truncated]'
                trimmed_pending.append(m)
            obs_slim = {'kind': 'observation', 'state': clean(state)} if config.observe else {}
            if isinstance(obs_slim.get('state'), dict):
                obs_slim['state'] = _slim_obs_dict(obs_slim['state'])
            if handoffs and handoffs.frame:
                obs_slim['interrupt'] = clean(handoffs.active_context())
            if global_progress is not None:
                obs_slim['global_progress'] = clean(global_progress)
            stuck_hint = _build_stuck_hint()
            if stuck_hint and mode != Mode.INTERRUPT:
                obs_slim['stuck_hint'] = stuck_hint
            fresh_slim = [] if not obs_slim else [{'role': 'user', 'content': json.dumps(obs_slim, ensure_ascii=False, separators=(',', ':'))}]

            candidates_msgs = [
                [{'role': 'system', 'content': config.prompt}, *session.initial, *skill_messages, *trimmed_pending, *fresh_slim],
                [{'role': 'system', 'content': config.prompt}, *_slim_initial(session.initial, drop_stale_obs=False), *skill_messages, *trimmed_pending, *fresh_slim],
                [{'role': 'system', 'content': config.prompt}, *_slim_initial(session.initial, drop_stale_obs=True), *trimmed_pending[-2:], *fresh_slim],
            ]
            for cand in candidates_msgs:
                if len(json.dumps({'messages': cand, 'tools': tools}, ensure_ascii=False)) <= budget:
                    messages = cand
                    fitted = True
                    break
        if not fitted:
            raise HarnessError('context_budget', 'Mode entry and observation exceed context budget')
        # Formatting and model wrappers preserve message order. Keep the
        # whole-turn boundaries for fitting the final, rendered request.
        history = (1, tuple(map(len, retained)))
        if saved:
            messages, tools = copy.deepcopy(saved['messages']), copy.deepcopy(saved['tools'])
            history = saved.get('history', (0, ()))
        messages = compact_messages(messages)
        runtime.global_progress = copy.deepcopy(global_progress)
        runtime.pending_request = copy.deepcopy(dict(mode=mode.value, messages=messages, tools=tools,
                                                    observation=state, history=history))
        reflex = None
        if options.controller_assistance and handoffs and mode == Mode.INTERRUPT and handoffs.frame:
            first = handoffs.frame.setdefault('first_harness_turn', turn)
            reflex = combat_reflex(handoffs, state, tools, decisions=turn-first)
        origin = {'origin': 'controller', 'reason': reflex[0], 'eligible_for_update': False} if reflex else {}
        async def generate():
            if reflex:
                admit = getattr(config.model, 'admit_controller_action', None)
                if admit: await admit(messages, tools)
                _, name, args = reflex
                handoffs.frame['reflex_turns'] = handoffs.frame.get('reflex_turns', 0) + 1
                call = dict(id=f'controller_{handoffs.frame["id"]}_{turn}', type='function',
                            function=dict(name=name, arguments=json.dumps(args)))
                if options.coordinate_binding:
                    from .model_coordinates import world_binding
                    call['_coordinate_frame'] = world_binding(state)
                return dict(message=dict(role='assistant', content=None, tool_calls=[call]))
            options.log('harness_model_request', {'mode': mode.value, 'turn': turn,
                        'messages': copy.deepcopy(messages), 'tools': copy.deepcopy(tools),
                        **({'coordinate_space': 'world', 'coordinate_version': COORDINATE_VERSION} if options.coordinate_binding else {})})
            history_token = request_history.set(history)
            try:
                with thinking_request(activated if mode == Mode.THINKING else None):
                    return await config.model.complete(copy.deepcopy(messages), copy.deepcopy(tools))
            finally:
                request_history.reset(history_token)
        try:
            reply = await manager.guard(generate, mode=mode, phase='generation') if manager else await generate()
        except InterruptRequested as interruption:
            discard = getattr(config.model, 'discard', None)
            if discard: discard()
            await enter_interrupt(options, runtime, mode, interruption, turn)
            machine.mode = runtime.mode
            switches = runtime.switches
            continue
        except ControllerTransition as handoff:
            target = machine.check(handoff.target)
            await controller_switch(options, runtime, mode, target, handoff.payload, handoff.reason, turn)
            if manager and mode == Mode.INTERRUPT and manager.frame:
                manager.finish(target)
                if handoff.reason == 'interrupt_death_limit' and target == Mode.THINKING:
                    manager.grant_replan_grace(45.)
            machine.switch(target)
            switches = runtime.switches
            continue
        except HarnessError as error:
            hints = {
                'invalid_model_output': 'Use one complete native function call matching the provided tool schema.',
                'generation_token_limit': 'Keep the reasoning short enough to finish one native function call within the existing output limit.',
                'generation_time_limit': 'Finish one native function call within the existing generation time limit.',
            }
            if error.code not in hints:
                raise
            accept = getattr(config.model, 'accept', None)
            if accept: accept()
            kind = 'model_output_error' if error.code == 'invalid_model_output' else 'generation_limit'
            feedback = {'kind': kind, 'code': error.code, 'message': str(error),
                        'hint': hints[error.code], **getattr(error, 'details', {})}
            if getattr(error, 'model_message', None) is not None:
                rejected = validate_message(error.model_message)
                session.pending.append(copy.deepcopy(error.model_message))
                for call in rejected:
                    session.pending.append({'role': 'tool', 'tool_call_id': call['id'],
                        'content': json.dumps({'status': 'failed', 'error': {'code': error.code,
                            'message': 'Generation was rejected; no action was executed'}})})
            session.pending.append({'role': 'user', 'content': json.dumps(feedback, ensure_ascii=False)})
            options.log('harness_'+kind, {'mode': mode.value, 'turn': turn, 'error': feedback})
            runtime.turns, runtime.pending_request = turn + 1, None
            continue
        # Cancellation must be observed before a late provider can start an action.
        await checkpoint()
        if manager and manager.check(mode):
            discard = getattr(config.model, 'discard', None)
            if discard: discard()
            await manager._stop()
            await enter_interrupt(options, runtime, mode, InterruptRequested('dispatch'), turn)
            machine.mode, switches = runtime.mode, runtime.switches
            continue
        runtime.turns, runtime.pending_request = turn + 1, None
        options.log('harness_controller_action' if reflex else 'harness_model_response', {'mode': mode.value, 'turn': turn, **origin, 'reply': copy.deepcopy(reply),
                    **({'coordinate_space': 'world', 'coordinate_version': COORDINATE_VERSION} if options.coordinate_binding else {})})
        calls = validate_message(reply.get('message'))
        if not calls:
            if mode != Mode.TASK:
                if mode == Mode.THINKING:
                    accept = getattr(config.model, 'accept', None)
                    if accept: accept()
                feedback = {'kind': 'mode_output_error', 'code': 'mode_action_required',
                            'message': f'{mode.value} mode cannot finish the harness with plain text.',
                            'hint': 'Call switch_mode with one complete native function call and a self-contained payload.'}
                content = reply['message'].get('content')
                if (isinstance(content, str) and content) or 'reasoning_content' in reply['message']:
                    session.pending.append(copy.deepcopy(reply['message']))
                session.pending.append({'role': 'user', 'content': json.dumps(feedback, ensure_ascii=False)})
                options.log('harness_model_output_error', {'mode': mode.value, 'turn': turn, 'error': feedback})
                continue
            if options.controller_assistance:
                # Only the model's actual empty reply is a policy sample.
                accept = getattr(config.model, 'accept', None)
                if accept: accept()
                reason = 'task_empty_reply'
                options.log('harness_model_output_error', {'mode': mode.value, 'turn': turn,
                    'error': {'code': 'invalid_model_output', 'message': 'Task finished without a tool call'}})
                async def return_payload():
                    if options.before_task_return: await options.before_task_return()
                    note = getattr(config.model, 'empty_return_note', None)
                    if note:
                        return await note([*messages, reply['message']])
                    task = source_context(runtime, Mode.TASK)
                    return json.dumps(dict(kind='task_return', end_reason=reason,
                                           contract=task.get('contract') if task else None), ensure_ascii=False)
                try:
                    payload = await manager.guard(return_payload, mode=mode, phase='generation') if manager else await return_payload()
                    if manager and manager.check(mode):
                        await manager._stop()
                        raise InterruptRequested('dispatch')
                except InterruptRequested as interrupted:
                    await enter_interrupt(options, runtime, mode, interrupted, turn)
                else:
                    await controller_switch(options, runtime, mode, Mode.THINKING, payload, reason, turn)
                machine.mode, switches = runtime.mode, runtime.switches
                continue
            return {'reason': 'model_finished', 'mode': mode.value, 'turns': turn + 1,
                    'switches': switches, 'text': reply['message'].get('content'),
                    **({'global_progress': global_progress} if options.progress else {})}
        assistant = copy.deepcopy(reply['message'])
        if 'reasoning_content' not in assistant:
            assistant['content'] = None
        # Memory is re-rendered separately; never copy it back into history.
        history_observation = {'kind': 'observation', 'state': clean(state)}
        if global_progress is not None: history_observation['global_progress'] = clean(global_progress)
        history_fresh = [] if not config.observe else [{'role':'user','content':json.dumps(history_observation,ensure_ascii=False)}]
        batch = [*session.pending, *history_fresh, assistant]
        entry = target_messages = skills = None
        interruption = None
        action_started = False
        expired_before_dispatch = False
        for call in calls:
            args = None
            try:
                if len(calls) != 1:
                    raise HarnessError('multiple_calls', 'Use one call per turn; no action was executed')
                if call['id'] in seen:
                    raise HarnessError('duplicate_call_id', 'Use a new call ID; no action was executed')
                seen.add(call['id'])
                names = {tool['name'] for tool in tools}
                name = call['function']['name']
                if name not in names and name.strip() in names:
                    call['function']['name'] = name.strip()
                if call['function']['name'] not in names:
                    available = ', '.join(tool['name'] for tool in tools)
                    raise HarnessError('unknown_tool', f"{call['function']['name']!r} is unavailable in {mode.value}. Available tools: {available}")
                try:
                    args = json.loads(call['function']['arguments'])
                    json.dumps(args, allow_nan=False)
                except (ValueError, TypeError) as error:
                    raise HarnessError('invalid_arguments', 'Arguments must be valid finite JSON') from error
                if not isinstance(args, dict):
                    raise HarnessError('invalid_arguments', 'Function arguments must be an object')
                if call['function']['name'] == 'activate_think':
                    if args:
                        raise HarnessError('invalid_arguments', 'activate_think takes no arguments')
                    runtime.think_on_turn = turn + 1
                    result = activation_result(call['id'])
                elif call['function']['name'] == 'switch_mode':
                    payload_chars = call.get('_coordinate_frame', {}).get('payload_chars')
                    payload = args.get('payload')
                    if isinstance(payload, dict):
                        payload = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
                    if set(args) != {'mode', 'payload'} or not isinstance(args['mode'], str) or not (
                            payload is None or isinstance(payload, str)
                            and (len(payload) if payload_chars is None else payload_chars) <= SWITCH_PAYLOAD_MAX_CHARS):
                        raise HarnessError('invalid_arguments', 'Expected mode and an object, string or null payload (at most 8192 characters)')
                    target = machine.check(args['mode'])
                    # Managed Interrupt returns use the controller's saved
                    # contract. Validate new Task entries before the final
                    # interrupt check so no await splits check from commit.
                    if target == Mode.TASK and not (handoffs and handoffs.frame and mode == Mode.INTERRUPT):
                        from .task_conditions import normalize_task_payload
                        try:
                            payload=await asyncio.to_thread(normalize_task_payload,payload,
                                structured=mode == Mode.THINKING and (options.coordinate_binding or '_coordinate_frame' in call or isinstance(args['payload'],dict)),
                                dimension=state.get('dimension') if isinstance(state,dict) else None,observation=state)
                        except ValueError as error: raise HarnessError('invalid_task_conditions',str(error)) from error
                        if manager and manager.check(mode):
                            await manager._stop()
                            raise InterruptRequested('dispatch')
                    if handoffs and target == Mode.INTERRUPT:
                        if manager: await manager._stop()
                        fresh = await options.modes[Mode.INTERRUPT].observe() if options.modes[Mode.INTERRUPT].observe else {}
                        payload = handoffs.enter(mode, fresh, phase='manual', payload=payload,
                                                fallback_context=source_context(runtime, mode))
                    elif handoffs and handoffs.frame and mode == Mode.INTERRUPT:
                        if manager: await manager.poll()
                        fresh = await config.observe() if config.observe else {}
                        if reflex and any(d <= 14 for d, _ in nearby_threats(fresh)):
                            raise HarnessError('interrupt_not_quiet', 'A hostile appeared before the controller return')
                        target, payload = handoffs.exit(target, payload, fresh)
                    has_hybrid_skills = any((t.get('name') or '').startswith('skill_') for t in config.tools if isinstance(t, dict))
                    if (
                        mode == Mode.TASK
                        and target == Mode.THINKING
                        and not task_actions_this_visit
                        and payload is None
                        and task_zero_action_streak >= 1
                        and not task_bounce_retried_this_visit
                        and has_hybrid_skills
                    ):
                        task_bounce_retried_this_visit = True
                        raise HarnessError(
                            'empty_task_bounce_blocked',
                            'Do not switch back to thinking on Turn 1 with payload=null before executing any tool. '
                            'Call the requested skill/tool now, or pass a brief non-null reason string in payload if a prerequisite is genuinely missing.',
                        )
                    if mode == Mode.TASK and target == Mode.THINKING and options.before_task_return:
                        await options.before_task_return()
                        if manager and manager.check(mode):
                            await manager._stop()
                            raise InterruptRequested('dispatch')
                    candidate = Entry(mode, target, payload)
                    skills = assigned_skills(candidate, sessions)
                    candidate = options.prepare_entry(candidate, reflex[0] if reflex else 'model_handoff')
                    try: rendered = entry_messages(options.modes[target], candidate)
                    except Exception:
                        if handoffs and target == Mode.INTERRUPT: handoffs.abort_entry()
                        raise
                    entry, target_messages = candidate, rendered
                    result = {'call_id': call['id'], 'tool': 'switch_mode', 'status': 'succeeded',
                              'data': {'from': mode.value, 'to': target.value, 'delivered': True}}
                else:
                    if mode == Mode.TASK and options.task_time_expired and options.task_time_expired():
                        expired_before_dispatch = True
                        break
                    if mode == Mode.TASK and call['function']['name'] == 'skill_build_nether_portal':
                        lf_chk = _build_live_ground_truth(state)
                        inv_chk = state.get('inventory') if isinstance(state, dict) and isinstance(state.get('inventory'), dict) else {}
                        total_b_chk = int(inv_chk.get('bucket', 0)) + int(inv_chk.get('water_bucket', 0)) + int(inv_chk.get('lava_bucket', 0))
                        has_bucket_kit = (
                            (total_b_chk >= 2 or (total_b_chk >= 1 and int(inv_chk.get('iron_ingot', 0)) >= 3))
                            and (
                                int(inv_chk.get('flint_and_steel', 0)) > 0
                                or int(inv_chk.get('flint', 0)) > 0
                                or int(inv_chk.get('lava_bucket', 0)) > 0
                            )
                        )
                        if (
                            int(lf_chk.get('diamond_pickaxe') or 0) <= 0
                            and int(lf_chk.get('netherite_pickaxe') or 0) <= 0
                            and int(lf_chk.get('obsidian') or 0) < 10
                            and not has_bucket_kit
                        ):
                            raise HarnessError(
                                'need_diamond_pickaxe',
                                'Blocked invalid skill_build_nether_portal: live inventory has 0 diamond_pickaxe, <10 obsidian, and no 2-bucket+ignition kit. Follow the current thinking handoff skill (e.g. skill_gather_wood_and_tools / skill_stone_age / skill_smelt_iron_gear / skill_mine_diamond_boots) or return to thinking!',
                            )
                    execute = lambda: config.execute(copy.deepcopy(call), args)
                    accept = None if reflex else getattr(config.model, 'accept', None)
                    if manager:
                        result = await manager.guard(execute, mode=mode, phase='tool', on_start=accept)
                    else:
                        if accept: accept()
                        result = await execute()
                    action_started = True
            except InterruptRequested as interrupted:
                interruption = interrupted
                if not interrupted.started:
                    discard = getattr(config.model, 'discard', None)
                    if discard: discard()
                result = interrupted.result or dict(call_id=call['id'], tool=call['function']['name'],
                    status='cancelled', error=dict(code='interrupted', message='Interrupted before dispatch'))
            except TransportError:
                raise
            except HarnessError as error:
                result = {'call_id': call['id'], 'tool': call['function']['name'], 'status': 'failed',
                          'error': {'code': error.code, 'message': str(error)}}
            # A managed switch is committed without yielding after its final
            # event/quiet-window check; a new event cannot slip into this gap.
            if not (manager and entry): await checkpoint()
            if reflex:
                result.update(origin)
            binding = call.get('_coordinate_frame')
            if binding:
                result['_coordinate_dimension'] = binding['dimension']
            session.memory.record(result, args if 'args' in locals() else None)
            tname = result.get('tool')
            if tname and tname not in _META_TOOLS:
                if mode == Mode.TASK:
                    task_actions_this_visit = True
                    task_zero_action_streak = 0
                inner_res = (result.get('data') or {}).get('result') if isinstance(result.get('data'), dict) else None
                failed = result.get('status') == 'failed' or (isinstance(inner_res, dict) and inner_res.get('ok') is False)
                if failed:
                    err_obj = result.get('error') if isinstance(result.get('error'), dict) else {}
                    err_code = err_obj.get('code') or (inner_res.get('code') if isinstance(inner_res, dict) else None) or result.get('status')
                    consecutive_failures.append({'tool': tname, 'code': err_code})
                elif result.get('status') == 'succeeded':
                    consecutive_failures.clear()
            history_result = result
            if mode == Mode.THINKING and result['tool'] == 'read_skill' and result['status'] == 'succeeded':
                guide = result['data']['result']
                if 'text' in guide:
                    from .game_skills import canonical_guide
                    session.loaded_skills[canonical_guide(guide['guide'])] = guide['text']
                    history_result = {**result, 'data': {'result': {'guide': guide['guide']}}}
            batch.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(history_result, ensure_ascii=False)})
            if reflex and result['status'] != 'succeeded':
                handoffs.frame['reflex_failures'] = handoffs.frame.get('reflex_failures', 0) + 1
            options.log('harness_tool_result', {'mode': mode.value, 'turn': turn, **origin, 'result': copy.deepcopy(result)})
        if expired_before_dispatch:
            discard = getattr(config.model, 'discard', None)
            if discard: discard()
            options.log('task_dispatch_expired', dict(turn=turn, call_id=call['id'],
                response_id=reply.get('response_id'), eligible_for_update=False))
            await controller_switch(options, runtime, mode, Mode.THINKING, None, 'task_budget_expired', turn)
            machine.switch(Mode.THINKING)
            switches = runtime.switches
            continue
        session.pending = []
        session.history = [*session.history, batch][-history_turns:]
        accept = None if reflex else getattr(config.model, 'accept', None)
        if accept: accept()
        if interruption:
            await enter_interrupt(options, runtime, mode, interruption, turn)
            machine.mode, switches = runtime.mode, runtime.switches
            if options.settled_action and interruption.started:
                await options.settled_action(runtime)
            continue
        if entry:
            if mode == Mode.TASK and entry.target == Mode.THINKING:
                if not task_actions_this_visit:
                    task_zero_action_streak += 1
                else:
                    task_zero_action_streak = 0
            if entry.target == Mode.TASK:
                task_actions_this_visit = False
                task_bounce_retried_this_visit = False
            enter_session(sessions, entry, target_messages, skills)
            machine.switch(entry.target)
            switches += 1
            runtime.mode, runtime.switches = machine.mode, switches
            if options.task_boundary: await options.task_boundary(turn, mode, entry.target)
            options.log('harness_transition', {'turn': turn, **entry.envelope(), **origin})
            if handoffs and handoffs.frame and mode == Mode.INTERRUPT:
                entry_death = (handoffs.frame.get('entry_observation') or {}).get('last_death')
                cur_death = state.get('last_death') if isinstance(state, dict) else None
                died_in_interrupt = bool(cur_death and cur_death != entry_death)
                handoffs.finish(entry.target)
                if manager and entry.target == Mode.THINKING and died_in_interrupt:
                    manager.grant_replan_grace(12., breakable=True)
            if manager and mode == Mode.THINKING and entry.target == Mode.TASK:
                manager.finish_replan()
        if options.settled_action and action_started:
            if handoffs and not manager: runtime.interrupt_state = handoffs.snapshot()
            await options.settled_action(runtime)
    return {'reason': 'turn_budget', 'mode': machine.mode.value, 'turns': options.max_turns,
            'switches': switches, 'text': None,
            **({'global_progress': global_progress} if options.progress else {})}
