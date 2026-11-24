"""World-coordinate model boundary shared by HTTP, training and frozen evaluation.

Positions never depend on the player's position or the character map. The only
binding captured at generation is the dimension/life state used by dispatch.
"""
import copy
import hashlib
import json
from pathlib import Path

from .coordinates import AXES, COORDINATE_VERSION, _coordinates, coordinate_contract
from .identifiers import ModelIdentifiers

POSITION_FIELDS = {'position', 'pos', 'origin', 'reference_position', 'furnace_position',
                   'target_position', 'death_position', 'landed_at', 'dropped_items_at', 'start_position'}
JSON_FIELDS = {'payload', 'contract', 'request', 'report', 'return_payload'}
TOOL_POSITIONS = {
    'navigate': ('position', True), 'dig_block': ('position', True),
    'inspect_block': ('position', True),
    'place_block': ('reference_position', True), 'interact': ('position', True),
    'inspect_container': ('position', True), 'transfer_container_item': ('position', True),
    'smelt': ('furnace_position', True), 'use_item': ('position', False),
    'ranged_attack_at': ('position', False),
}


def coordinate_prompt(prompt, mode='task'):
    fragment = (Path(__file__).resolve().parents[1] /
                'configs/harness/prompts/world-coordinates.txt').read_text().strip()
    return prompt.rstrip() + '\n\n' + fragment


def world_model_interface():
    """Shared model protocol, independent of backend, PPO budgets and peer weights."""
    from .thinking_gate import ACTIVATE_THINK
    from .game_tools import TOOLS
    from .runner import Mode, switch_tool
    from .entity_observation import ENTITY_OBSERVATION_VERSION
    from .runtime_hints import contract as hint_contract
    root = Path(__file__).resolve().parents[1]
    sources = {}
    for name in ('harness/model_coordinates.py', 'harness/game_tools.py', 'harness/game.py', 'harness/navigation_feedback.py',
                 'harness/presentation.py', 'harness/context.py', 'harness/entity_observation.py',
                 'harness/identifiers.py', 'harness/task_conditions.py'):
        with (root/name).open('rb') as stream:
            sources[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(coordinates=coordinate_contract(), tools=TOOLS, thinking_activation=ACTIVATE_THINK,
        prompts={m.value:coordinate_prompt((root/f'configs/harness/prompts/{m.value}.txt').read_text().strip(), m.value)
                 for m in Mode}, switch_tools={m.value:switch_tool(m) for m in Mode},
        observation_encoding=ENTITY_OBSERVATION_VERSION, runtime_hints=hint_contract(), sources_sha256=sources)


def world_model_interface_sha256():
    return hashlib.sha256(json.dumps(world_model_interface(), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _public(value):
    """Expose dimension provenance, removing private dispatch metadata only."""
    if isinstance(value, list):
        return [_public(item) for item in value]
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    result = {}
    for key, item in value.items():
        if key in ('_coordinate_frame', '_coordinate_dimension'):
            continue
        if key in JSON_FIELDS and isinstance(item, str):
            try:
                item = json.dumps(_public(json.loads(item)), ensure_ascii=False, separators=(',', ':'))
            except ValueError:
                pass
        result[key] = _public(item)
    if '_coordinate_dimension' in value:
        result.setdefault('dimension', value['_coordinate_dimension'])
    return result


def _handoff(value):
    """Validate declared world locations; never translate vectors or positions."""
    if isinstance(value, list):
        return [_handoff(item) for item in value]
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    result = {}
    for key, item in value.items():
        if key.startswith('_coordinate_'):
            raise ValueError('Coordinate metadata is owned by the harness')
        if key.endswith('_ref') and key[:-4] in POSITION_FIELDS:
            raise ValueError('Location references belong to the old local coordinate contract; use world positions and dimension')
        if key in POSITION_FIELDS and item is not None:
            if key == 'target_position' and item == {}:
                result[key]=None
                continue
            point = dict(zip(AXES, item)) if isinstance(item, (list, tuple)) and len(item) == 3 else item
            _coordinates(point, block=False, horizontal=True)
        elif key in JSON_FIELDS and isinstance(item, str):
            try:
                decoded = json.loads(item)
            except ValueError:
                pass
            else:
                item = json.dumps(_handoff(decoded), ensure_ascii=False, separators=(',', ':'))
        result[key] = _handoff(item)
    return result


def world_binding(observation):
    return dict(version=COORDINATE_VERSION, dimension=observation['dimension'],
                last_death=copy.deepcopy(observation.get('last_death')))


class DecisionCoordinates:
    """One world-coordinate decision and its immutable dimension/life binding."""
    def __init__(self, messages, mode='task', *, identifiers=None):
        self.raw_messages, self.mode = messages, mode
        self.identifiers = identifiers if identifiers is not None else ModelIdentifiers()
        observation = None
        for message in reversed(messages):
            if message.get('role') != 'user':
                continue
            try:
                value = json.loads(message.get('content') or '')
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and value.get('kind') == 'observation' and 'state' in value:
                observation = value['state']
                break
        if not isinstance(observation, dict):
            raise ValueError('World-coordinate decisions require a current observation')
        _coordinates(observation.get('position'), block=False)
        dimension = observation.get('dimension')
        if not isinstance(dimension, str) or not dimension.strip():
            raise ValueError('World-coordinate decisions require the observation dimension')
        self.binding = world_binding(observation)

    def messages(self):
        messages = []
        for original in self.raw_messages:
            message = _public(original)
            for index, call in enumerate(message.get('tool_calls') or []):
                # Rejected provider history is verbatim, even if its JSON is complete.
                if original['tool_calls'][index].get('_coordinate_frame', {}).get('unresolved'):
                    continue
                try:
                    args = json.loads(call['function']['arguments'])
                except (ValueError, TypeError):
                    continue
                if (self.mode == 'thinking' and call['function']['name'] == 'switch_mode'
                        and isinstance(args, dict) and isinstance(args.get('payload'), str)):
                    try:
                        args['payload'] = json.loads(args['payload'])
                    except ValueError:
                        pass
                call['function']['arguments'] = json.dumps(_public(args), ensure_ascii=False, separators=(',', ':'))
            if message.get('role') in ('user', 'tool'):
                try:
                    content = json.loads(message.get('content') or '')
                except (ValueError, TypeError):
                    pass
                else:
                    message['content'] = json.dumps(_public(content), ensure_ascii=False, separators=(',', ':'))
            messages.append(message)
        from .presentation import compact_messages
        return self.identifiers.messages(compact_messages(messages))

    def resolve_message(self, message):
        """Validate a dispatch copy and attach stale-action protection."""
        resolved = self.identifiers.resolve_message(message)
        for original, call in zip(message.get('tool_calls') or [], resolved.get('tool_calls') or []):
            args = json.loads(call['function']['arguments'])
            if not isinstance(args, dict):
                raise ValueError('Tool arguments must be an object')
            if any(key.startswith('_coordinate_') for key in call):
                raise ValueError('Coordinate metadata is owned by the harness')
            name = call['function']['name'].strip()
            native_args = json.loads(original['function']['arguments'])
            payload_chars = None
            if name == 'switch_mode':
                native_payload = native_args.get('payload')
                if isinstance(native_payload, str):
                    payload_chars = len(native_payload)
                elif isinstance(native_payload, dict):
                    payload_chars = len(json.dumps(native_payload, ensure_ascii=False, separators=(',', ':')))
                if self.mode == 'thinking' and args.get('mode') == 'task' and args.get('payload') is None:
                    raise ValueError('Thinking to Task requires a task object with overall_goal and subgoal')
                if self.mode != 'thinking' and args.get('mode') == 'thinking' and args.get('payload') in ('', 'None', 'null'):
                    args['payload'] = None
                if args.get('payload') is not None:
                    try:
                        payload = args['payload'] if isinstance(args['payload'], dict) else json.loads(args['payload'])
                    except (TypeError, ValueError) as error:
                        raise ValueError('Handoff payload must be a JSON object with world locations') from error
                    if not isinstance(payload, dict):
                        raise ValueError('Handoff payload must be a JSON object')
                    payload = _handoff(payload)
                    payload.setdefault('dimension', self.binding['dimension'])
                    args['payload'] = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
            elif name in TOOL_POSITIONS:
                key, block = TOOL_POSITIONS[name]
                if key in args:
                    _coordinates(args[key], block=block, horizontal=name == 'navigate')
            call['function']['arguments'] = json.dumps(args, ensure_ascii=False, separators=(',', ':'))
            call['_coordinate_frame'] = copy.deepcopy(self.binding)
            if payload_chars is not None:
                call['_coordinate_frame']['payload_chars'] = payload_chars
        return resolved


async def model_request(messages, *, log, mode, turn, identifiers=None, fit=None):
    decision = DecisionCoordinates(messages, mode=mode, identifiers=identifiers)
    public = decision.messages()
    if fit is not None:
        public, trim = await fit(public)
        if trim:
            log('harness_context_trim', dict(mode=mode, **trim))
    log('harness_model_request_world', dict(mode=mode, turn=turn, messages=copy.deepcopy(public),
        coordinate_version=COORDINATE_VERSION, coordinate_space='world'))
    return decision, public


def resolve_model_message(decision, message):
    from .runner import HarnessError
    try:
        return decision.resolve_message(message)
    except (TypeError, ValueError) as error:
        raise HarnessError('invalid_model_output', str(error) + '; no action was executed') from error


def unresolved_model_message(message):
    result = copy.deepcopy(message)
    for call in result.get('tool_calls') or []:
        call['_coordinate_frame'] = {'unresolved': True}
    return result


class WorldCoordinateModel:
    """Native ChatModel boundary; no model-to-game spatial conversion."""
    def __init__(self, model, *, mode, log, identifiers=None):
        self.model, self.mode, self.log = model, mode, log
        self.identifiers = identifiers if identifiers is not None else ModelIdentifiers()

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def complete(self, messages, tools):
        from .context import request_history
        from .runner import HarnessError
        fit_context = getattr(self.model, 'fit_context', None)
        decision, public = await model_request(
            messages, log=self.log, mode=self.mode, turn=None, identifiers=self.identifiers,
            fit=None if fit_context is None else lambda prompt: fit_context(prompt, tools, request_history.get()),
        )
        try:
            reply = await self.model.complete(public, tools)
        except HarnessError as error:
            if hasattr(error, 'model_reply'):
                error.model_message = unresolved_model_message(
                    self.identifiers.resolve_message(error.model_reply['message']))
                self.log('harness_model_response_world', dict(mode=self.mode, reply=copy.deepcopy(error.model_reply),
                    coordinate_version=COORDINATE_VERSION, coordinate_space='world'))
            raise
        self.log('harness_model_response_world', dict(mode=self.mode, reply=copy.deepcopy(reply),
            coordinate_version=COORDINATE_VERSION, coordinate_space='world'))
        try:
            message = resolve_model_message(decision, reply['message'])
        except HarnessError as error:
            if getattr(self.model, 'provider', None) == 'deepseek':
                error.model_message = unresolved_model_message(self.identifiers.resolve_message(reply['message']))
            raise
        return {**reply, 'message': message}
