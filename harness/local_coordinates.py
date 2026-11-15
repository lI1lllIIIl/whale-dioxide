"""Role-specific model I/O over canonical world-coordinate harness messages."""
import copy
import hashlib
import json
from pathlib import Path

from .coordinates import AXES, COORDINATE_VERSION, CoordinateFrame, _coordinates


# These are spatial fields in the harness/Agent API, not arbitrary xyz objects.
POSITION_FIELDS = {'position', 'pos', 'origin', 'reference_position', 'furnace_position',
                   'target_position', 'death_position', 'landed_at', 'dropped_items_at'}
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
    filename = 'world-coordinates.txt' if mode == 'thinking' else 'local-coordinates.txt'
    fragment = (Path(__file__).resolve().parents[1] / 'configs/harness/prompts' / filename).read_text().strip()
    return prompt.rstrip() + '\n\n' + fragment


def _point(value):
    if isinstance(value, (list, tuple)) and len(value) == 3:
        value = dict(zip(AXES, value))
    _coordinates(value, block=False, horizontal=True)
    return value


def _dimension_key(field):
    return 'death_dimension' if field == 'death_position' else 'dimension'


class DecisionCoordinates:
    """One decision's frame and references, reconstructed from its raw messages.

    Canonical history and pending requests remain in world coordinates.
    Thinking sees world positions; Task and Interrupt see local positions.
    Foreign locations remain private world positions and have opaque references
    in model input; references can be copied into structured handoffs.
    """
    def __init__(self, messages, mode='task'):
        self.raw_messages = messages
        self.mode = mode
        self.local = mode != 'thinking'
        self.observation = None
        for message in reversed(messages):
            if message.get('role') != 'user':
                continue
            try:
                value = json.loads(message.get('content') or '')
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and value.get('kind') == 'observation' and 'state' in value:
                self.observation = value['state']
                break
        if self.observation is None:
            raise ValueError('Local coordinates require a current observation in every mode')
        self.frame = CoordinateFrame.from_observation(self.observation)
        self.references = {}

    def _reference(self, dimension, point):
        canonical = dict(dimension=dimension, position=dict(point))
        key = 'location_' + hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()[:24]
        self.references[key] = canonical
        return key

    def project(self, value, dimension=None):
        """Project registered position fields, including JSON handoff strings."""
        dimension = dimension or self.frame.dimension
        if isinstance(value, list):
            return [self.project(item, dimension) for item in value]
        if not isinstance(value, dict):
            return copy.deepcopy(value)
        binding = value.get('_coordinate_frame') or {}
        dimension = value.get('_coordinate_dimension', value.get('dimension', binding.get('dimension', dimension)))
        changed = value.get('dimension_changed')
        if isinstance(changed, dict):
            dimension = changed.get('to', dimension)
        result = {}
        for key, item in value.items():
            if key in ('_coordinate_frame', '_coordinate_dimension'):
                continue
            if key == 'pos' and 'position' in value:
                # /status and some adapters provide both aliases of one point.
                if _point(item) == _point(value['position']):
                    continue
            if key in POSITION_FIELDS and item is not None:
                point = _point(item)
                location_dimension = value.get(_dimension_key(key), dimension)
                if not self.local:
                    result[key] = copy.deepcopy(item)
                elif location_dimension != self.frame.dimension:
                    result[key + '_ref'] = self._reference(location_dimension, point)
                    result[_dimension_key(key)] = location_dimension
                else:
                    local = self.frame.to_local(point, horizontal=True)
                    result[key] = list(local.values()) if isinstance(item, (list, tuple)) else local
            elif key in JSON_FIELDS and isinstance(item, str):
                try:
                    decoded = json.loads(item)
                except ValueError:
                    result[key] = item
                else:
                    result[key] = json.dumps(self.project(decoded, dimension), ensure_ascii=False, separators=(',', ':'))
            else:
                result[key] = self.project(item, dimension)
        return result

    def messages(self):
        messages = []
        for original in self.raw_messages:
            message = copy.deepcopy(original)
            dimension = message.pop('_coordinate_dimension', self.frame.dimension)
            for call in message.get('tool_calls') or []:
                binding = call.pop('_coordinate_frame', {})
                if binding.get('unresolved'):
                    # Rejected native API output is historical provider text,
                    # including incomplete JSON, and was never a world action.
                    continue
                args = json.loads(call['function']['arguments'])
                call['function']['arguments'] = json.dumps(self.project(args, binding.get('dimension', dimension)),
                                                         ensure_ascii=False, separators=(',', ':'))
            if message.get('role') in ('user', 'tool'):
                try:
                    content = json.loads(message.get('content') or '')
                except (ValueError, TypeError):
                    pass
                else:
                    projected = self.project(content, dimension)
                    if (self.mode == 'task' and isinstance(content, dict)
                            and content.get('kind') == 'observation'
                            and isinstance(content.get('state'), dict)
                            and 'position' in content['state']):
                        # Preserve this observation's own world position, including in history.
                        projected['state']['global_position'] = copy.deepcopy(content['state']['position'])
                    message['content'] = json.dumps(projected, ensure_ascii=False, separators=(',', ':'))
            messages.append(message)
        return messages

    def _handoff(self, value, dimension=None):
        """Restore structured local positions/references to canonical locations."""
        dimension = dimension or self.frame.dimension
        if isinstance(value, list):
            return [self._handoff(item, dimension) for item in value]
        if not isinstance(value, dict):
            return copy.deepcopy(value)
        result = {}
        dimension = value.get('dimension', dimension)
        for key, item in value.items():
            if key in ('_coordinate_frame', '_coordinate_dimension'):
                raise ValueError('Coordinate metadata is owned by the harness')
            if key.endswith('_ref') and key[:-4] in POSITION_FIELDS:
                location = self.references.get(item) if isinstance(item, str) else None
                if location is None:
                    raise ValueError('Use a location reference from the current observation')
                field = key[:-4]
                if field in value:
                    raise ValueError('Choose a position or its reference, not both')
                if _dimension_key(field) in value and value[_dimension_key(field)] != location['dimension']:
                    raise ValueError('Location reference and declared dimension differ')
                result[field] = copy.deepcopy(location['position'])
                result[_dimension_key(field)] = location['dimension']
            elif key in POSITION_FIELDS and item is not None:
                if self.local and value.get(_dimension_key(key), dimension) != self.frame.dimension:
                    raise ValueError('Use a location reference for a different dimension')
                point = self.frame.to_world(_point(item), horizontal=True) if self.local else _point(item)
                result[key] = list(point.values()) if isinstance(item, (list, tuple)) else point
            elif key in JSON_FIELDS and isinstance(item, str):
                try:
                    decoded = json.loads(item)
                except ValueError:
                    result[key] = item
                else:
                    result[key] = json.dumps(self._handoff(decoded, dimension), ensure_ascii=False, separators=(',', ':'))
            else:
                result[key] = self._handoff(item, dimension)
        return result

    def resolve_message(self, message):
        """Keep the sampled message unchanged; resolve a dispatch-only copy."""
        resolved = copy.deepcopy(message)
        for call in resolved.get('tool_calls') or []:
            args = json.loads(call['function']['arguments'])
            if not isinstance(args, dict):
                raise ValueError('Tool arguments must be an object')
            name = call['function']['name']
            payload_chars = len(args['payload']) if name == 'switch_mode' and isinstance(args.get('payload'), str) else None
            if name == 'switch_mode' and not self.local and args.get('mode') == 'task' and args.get('payload') is None:
                raise ValueError('Thinking to Task requires a structured contract with target_position or explicit null')
            if name == 'switch_mode' and args.get('payload') is not None:
                try:
                    payload = json.loads(args['payload'])
                except (TypeError, ValueError) as error:
                    raise ValueError('Handoff payload must be a JSON object with structured locations') from error
                if not isinstance(payload, dict):
                    raise ValueError('Handoff payload must be a JSON object')
                if not self.local and args.get('mode') == 'task':
                    from .task_conditions import validate_task_handoff
                    validate_task_handoff(payload)
                payload = self._handoff(payload)
                payload['_coordinate_dimension'] = payload.get('dimension', self.frame.dimension)
                args['payload'] = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
            elif name in TOOL_POSITIONS:
                key, block = TOOL_POSITIONS[name]
                if key in args:
                    point = args[key]
                    args[key] = self.frame.to_world(point, block=block)
            call['function']['arguments'] = json.dumps(args, ensure_ascii=False, separators=(',', ':'))
            call['_coordinate_frame'] = dict(version=COORDINATE_VERSION, dimension=self.frame.dimension,
                origin=list(self.frame.origin), last_death=copy.deepcopy(self.observation.get('last_death')))
            if name == 'navigate':
                local_map = self.observation.get('local_map')
                call['_coordinate_frame']['navigation_map'] = (dict(radius=local_map['radius'],
                    y_offsets=[layer['dy'] for layer in local_map['layers']]) if local_map is not None else None)
            if payload_chars is not None:
                call['_coordinate_frame']['payload_chars'] = payload_chars
        return resolved


def model_request(messages, *, log, mode, turn):
    decision = DecisionCoordinates(messages, mode=mode)
    local = decision.messages()
    log('harness_model_request_local', dict(mode=mode, turn=turn, messages=copy.deepcopy(local),
        coordinate_version=COORDINATE_VERSION, coordinate_space='local' if decision.local else 'world'))
    return decision, local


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


class LocalCoordinateModel:
    """Coordinate boundary for the ordinary ChatModel three-mode entrypoint."""
    def __init__(self, model, *, mode, log):
        self.model, self.mode, self.log = model, mode, log

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def complete(self, messages, tools):
        from .runner import HarnessError
        decision, local = model_request(messages, log=self.log, mode=self.mode, turn=None)
        try:
            reply = await self.model.complete(local, tools)
        except HarnessError as error:
            if hasattr(error, 'model_reply'):
                error.model_message = unresolved_model_message(error.model_reply['message'])
                self.log('harness_model_response_local', dict(mode=self.mode, reply=copy.deepcopy(error.model_reply),
                    coordinate_version=COORDINATE_VERSION, coordinate_space='local' if decision.local else 'world'))
            raise
        self.log('harness_model_response_local', dict(mode=self.mode, reply=copy.deepcopy(reply),
            coordinate_version=COORDINATE_VERSION, coordinate_space='local' if decision.local else 'world'))
        try:
            message = resolve_model_message(decision, reply['message'])
        except HarnessError as error:
            if getattr(self.model, 'provider', None) == 'deepseek':
                error.model_message = unresolved_model_message(reply['message'])
            raise
        return {**reply, 'message': message}
