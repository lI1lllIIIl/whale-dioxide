"""Three-mode, single-owner orchestration with independent conversation sessions."""
import asyncio
import copy
from dataclasses import dataclass, field
from enum import Enum
import json
from .context import ContextMemory, clean, compact_turn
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
    """The game connection or RPC channel cannot safely accept more actions."""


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
    model: Model
    prompt: str
    tools: list[dict] = field(default_factory=list)
    execute: Callable[[dict, dict], Awaitable[dict]] | None = None
    observe: Callable[[], Awaitable[Any]] | None = None
    validate_entry: Callable[[Entry], None] | None = None
    format_entry: Callable[[Entry], list[dict]] = default_entry


@dataclass
class HarnessOptions:
    modes: dict[Mode, ModeOptions]
    initial_mode: Mode = Mode.TASK
    max_turns: int = 24
    history_turns: int = 3
    max_context_chars: int = 100000
    run_timeout_seconds: float = 600
    log: Callable[[str, dict], None] = lambda *_: None


SWITCH_TOOL = {
    'name': 'switch_mode',
    'description': 'Switch modes. Only the explicit payload is delivered; histories remain private. This does not claim task completion.',
    'parameters': {'type': 'object', 'additionalProperties': False, 'required': ['mode', 'payload'], 'properties': {
        'mode': {'type': 'string', 'enum': [mode.value for mode in Mode]},
        'payload': {'type': ['string', 'null'], 'maxLength': 8192,
                    'description': 'Reserved opaque transfer field; domain format is not defined yet.'},
    }},
}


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


async def run_harness(options: HarnessOptions, payload: str | None = None):
    """A new machine and three private sessions are created for each invocation."""
    if payload is not None and not isinstance(payload, str):
        raise ValueError('Initial payload must be a string or None')
    for name in ('max_turns', 'history_turns', 'max_context_chars'):
        value = getattr(options, name)
        if type(value) is not int or value < 1:
            raise ValueError('Invalid budget: ' + name)
    if not 0 < options.run_timeout_seconds < float('inf'):
        raise ValueError('Invalid run timeout')
    if set(options.modes) != set(Mode):
        raise ValueError('Configure all three modes')
    for mode in Mode:
        config = options.modes[mode]
        names = [tool['name'] for tool in config.tools]
        if not config.prompt.strip() or not callable(getattr(config.model, 'complete', None)):
            raise ValueError('Every mode requires its own prompt and model')
        if len(set(names)) != len(names) or 'switch_mode' in names or (names and not config.execute):
            raise ValueError('Invalid mode tool registry or missing executor')
    try:
        return await asyncio.wait_for(_run(options, payload), timeout=options.run_timeout_seconds)
    except asyncio.TimeoutError as error:
        raise HarnessError('run_budget', 'Harness wall-clock budget exhausted') from error


async def _run(options, payload):
    machine = StateMachine(options.initial_mode)
    sessions = {machine.mode: Session(entry_messages(options.modes[machine.mode], Entry(None, machine.mode, payload)))}
    seen = set()
    switches = 0
    for turn in range(options.max_turns):
        await checkpoint()
        mode = machine.mode
        config, session = options.modes[mode], sessions[mode]
        tools = [*config.tools, SWITCH_TOOL]
        state = await config.observe() if config.observe else None
        session.memory.observe(state)
        await checkpoint()
        retained = [compact_turn(batch, fresh_observation=bool(config.observe)) for batch in session.history[-options.history_turns:]]
        fitted = False
        for facts in session.memory.views():
            observation = {'kind': 'observation', 'state': clean(state)} if config.observe else {}
            if facts: observation['memory'] = facts
            fresh = [] if not observation else [{'role': 'user', 'content': json.dumps(observation, ensure_ascii=False, separators=(',', ':'))}]
            while True:
                messages = [{'role': 'system', 'content': config.prompt}, *session.initial,
                            *[m for batch in retained for m in batch], *session.pending, *fresh]
                if len(json.dumps({'messages': messages, 'tools': tools}, ensure_ascii=False)) <= options.max_context_chars:
                    fitted = True
                    break
                if not retained: break
                retained = retained[1:]
            if fitted: break
        if not fitted:
            raise HarnessError('context_budget', 'Mode entry and observation exceed context budget')
        options.log('harness_model_request', {'mode': mode.value, 'turn': turn, 'messages': copy.deepcopy(messages), 'tools': copy.deepcopy(tools)})
        reply = await config.model.complete(copy.deepcopy(messages), copy.deepcopy(tools))
        # Cancellation must be observed before a late provider can start an action.
        await checkpoint()
        options.log('harness_model_response', {'mode': mode.value, 'turn': turn, 'reply': copy.deepcopy(reply)})
        calls = validate_message(reply.get('message'))
        if not calls:
            return {'reason': 'model_finished', 'mode': mode.value, 'turns': turn + 1,
                    'switches': switches, 'text': reply['message'].get('content')}
        assistant = copy.deepcopy(reply['message']); assistant['content'] = None
        # Memory is re-rendered separately; never copy it back into history.
        history_fresh = [] if not config.observe else [{'role':'user','content':json.dumps({'kind':'observation','state':clean(state)},ensure_ascii=False)}]
        batch = [*session.pending, *history_fresh, assistant]
        entry = target_messages = None
        for call in calls:
            args = None
            try:
                if len(calls) != 1:
                    raise HarnessError('multiple_calls', 'Use one call per turn; no action was executed')
                if call['id'] in seen:
                    raise HarnessError('duplicate_call_id', 'Use a new call ID; no action was executed')
                seen.add(call['id'])
                if call['function']['name'] not in {tool['name'] for tool in tools}:
                    raise HarnessError('unknown_tool', 'Tool is not available in the current mode')
                try:
                    args = json.loads(call['function']['arguments'])
                    json.dumps(args, allow_nan=False)
                except (ValueError, TypeError) as error:
                    raise HarnessError('invalid_arguments', 'Arguments must be valid finite JSON') from error
                if not isinstance(args, dict):
                    raise HarnessError('invalid_arguments', 'Function arguments must be an object')
                if call['function']['name'] == 'switch_mode':
                    if set(args) != {'mode', 'payload'} or not isinstance(args['mode'], str) or not (
                            args['payload'] is None or isinstance(args['payload'], str) and len(args['payload']) <= 8192):
                        raise HarnessError('invalid_arguments', 'Expected mode and a string/null payload')
                    target = machine.check(args['mode'])
                    candidate = Entry(mode, target, args['payload'])
                    rendered = entry_messages(options.modes[target], candidate)
                    entry, target_messages = candidate, rendered
                    result = {'call_id': call['id'], 'tool': 'switch_mode', 'status': 'succeeded',
                              'data': {'from': mode.value, 'to': target.value, 'delivered': True}}
                else:
                    result = await config.execute(copy.deepcopy(call), args)
            except TransportError:
                raise
            except Exception as error:
                result = {'call_id': call['id'], 'tool': call['function']['name'], 'status': 'failed',
                          'error': {'code': getattr(error, 'code', 'invalid_arguments' if isinstance(error, json.JSONDecodeError) else 'execution_error'),
                                    'message': str(error)}}
            await checkpoint()
            session.memory.record(result, args if 'args' in locals() else None)
            batch.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result, ensure_ascii=False)})
            options.log('harness_tool_result', {'mode': mode.value, 'turn': turn, 'result': copy.deepcopy(result)})
        session.pending = []
        session.history = [*session.history, batch][-options.history_turns:]
        if entry:
            if entry.target in sessions:
                sessions[entry.target].memory.invalidate('mode_reentry')
                sessions[entry.target].pending.extend(target_messages)
            else:
                sessions[entry.target] = Session(target_messages)
            machine.switch(entry.target)
            switches += 1
            options.log('harness_transition', {'turn': turn, **entry.envelope()})
    return {'reason': 'turn_budget', 'mode': machine.mode.value, 'turns': options.max_turns, 'switches': switches, 'text': None}
