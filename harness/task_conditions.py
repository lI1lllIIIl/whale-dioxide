"""Small, data-only Task contracts and current-state, three-valued checks."""
import copy
import json
import math
import re

from .coordinates import _coordinates
from . import item_predicates


CONDITION_VERSION = 'task-conditions-v6'
SATISFIED, UNSATISFIED, UNKNOWN = 'satisfied', 'unsatisfied', 'unknown'
_ID = re.compile(r'(?:[a-z0-9_.-]+:)?[a-z0-9_./-]+\Z')


POSITION_SCHEMA = dict(type='object', additionalProperties=False, required=['x', 'z'],
    properties={axis: dict(type='number') for axis in ('x', 'y', 'z')})
ITEM_CONDITION_SCHEMA = dict(type='object', additionalProperties=False,
    required=['kind', 'count'], anyOf=[dict(required=['item']), dict(required=['predicate'])], properties=dict(
        kind=dict(type='string', enum=['item']), item=dict(type='string', minLength=1),
        predicate=dict(type='object', additionalProperties=False, properties=dict(
            items=dict(oneOf=[dict(type='string'),dict(type='array',items=dict(type='string')),dict(type='null')]),
            count=dict(oneOf=[dict(type='integer'),dict(type='object'),dict(type='null')]),
            components=dict(type=['object','null']), predicates=dict(type=['object','null']))),
        count=dict(type='integer', minimum=1),
        enchantments=dict(type=['array', 'null'], items=dict(type='object', additionalProperties=False,
            required=['id', 'min_level'], properties=dict(id=dict(type='string', minLength=1),
                min_level=dict(type='integer', minimum=1)))),
        durability=dict(type=['object', 'null'], additionalProperties=False, properties=dict(
            min_remaining=dict(type=['integer', 'null'], minimum=0),
            min_fraction=dict(type=['number', 'null'], minimum=0, maximum=1)))))
POSITION_CONDITION_SCHEMA = dict(type='object', additionalProperties=False,
    required=['kind', 'position', 'dimension', 'radius'], properties=dict(
        kind=dict(type='string', enum=['position']), position=POSITION_SCHEMA,
        dimension=dict(type='string', minLength=1), radius=dict(type='number', minimum=0)))
TASK_HANDOFF_SCHEMA = dict(type='object', additionalProperties=False,
    required=['overall_goal', 'subgoal'], properties=dict(
        overall_goal=dict(type='string', minLength=1), subgoal=dict(type='string', minLength=1),
        target_position=dict(type=['object', 'null'], additionalProperties=False,
            properties=POSITION_SCHEMA['properties'],
            anyOf=[dict(maxProperties=0), dict(required=['x', 'z'])],
            description='World x/z or x/y/z. Omit, null or {} means no fixed target.'),
        dimension=dict(type=['string', 'null'], description='Empty or omitted uses the observed dimension.'),
        success_conditions=dict(type=['array', 'null'], maxItems=32,
            items=dict(oneOf=[ITEM_CONDITION_SCHEMA, POSITION_CONDITION_SCHEMA]),
            description='All conditions must hold. Empty or null means unknown, never automatic success.'),
        return_conditions=dict(type=['array', 'null'], items=dict(type='string')),
        confirmed_facts=dict(type=['array', 'null'], items=dict(type='string')),
        next_action=dict(type=['string', 'null']), fallback=dict(type=['string', 'null']),
        budget=dict(type=['object', 'null'], additionalProperties=False, properties={
            key: dict(type=['integer', 'null'], minimum=1) for key in ('max_decisions', 'max_seconds')},
            description='Omitted or empty limits use controller defaults; supplied limits are clamped.'),
        skill_refs=dict(type=['array', 'null'], items=dict(type='string'),
            description='Game guide names assigned by Thinking for this subgoal. Omit or pass [] for none.'),
        hint_ids=dict(type=['array', 'null'], maxItems=3, uniqueItems=True, items=dict(type='string'))))


def _identifier(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError('Expected a registry ID')
    return value if ':' in value else 'minecraft:' + value


def _number(value, name, *, low=0, high=float('inf'), integer=False):
    if (type(value) not in ((int,) if integer else (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError('Invalid ' + name)
    return value


def validate_conditions(value, *, observation=None):
    """None means no machine-verifiable criterion, including open exploration."""
    if value is None or value == []:
        return None
    if not isinstance(value, list) or not value or len(value) > 32:
        raise ValueError('success_conditions must be null or a list of at most 32 conditions')
    value = copy.deepcopy(value)
    for condition in value:
        if not isinstance(condition, dict):
            raise ValueError('A success condition must be an object')
        kind = condition.get('kind')
        if kind == 'position':
            if set(condition) != {'kind', 'position', 'dimension', 'radius'}:
                raise ValueError('Position condition requires kind, position, dimension and radius (e.g. {"kind":"position","position":{"x":0,"y":64,"z":0},"dimension":"overworld","radius":4})')
            _coordinates(condition['position'], block=False, horizontal=True)
            if not isinstance(condition['dimension'], str) or not condition['dimension'].strip():
                raise ValueError('Position condition requires a dimension')
            _number(condition['radius'], 'position radius')
        elif kind == 'item':
            if not {'kind', 'count'} <= set(condition) or not ({'item','predicate'} & set(condition)) or not set(condition) <= {
                    'kind', 'item', 'predicate', 'count', 'enchantments', 'durability'}:
                raise ValueError('Item condition requires kind, a top-level integer count, and item or predicate. Optional fields are enchantments and durability. Example: {"kind":"item","item":"minecraft:oak_log","count":4}')
            if 'item' in condition:
                if not isinstance(condition['item'],str): raise ValueError('item must be an exact ID or explicit tag')
                condition['item'] = item_predicates.validate(dict(items=condition['item']))['items']
            if 'predicate' in condition: condition['predicate'] = item_predicates.validate(condition['predicate'])
            _number(condition['count'], 'item count', low=1, integer=True)
            if condition.get('enchantments') is None or condition.get('enchantments') == []:
                condition.pop('enchantments', None)
            if condition.get('durability') is None or condition.get('durability') == {}:
                condition.pop('durability', None)
            if 'enchantments' in condition:
                enchants = condition['enchantments']
                if not isinstance(enchants, list) or not enchants:
                    raise ValueError('enchantments must be a nonempty list')
                identifiers = []
                for enchant in enchants:
                    if not isinstance(enchant, dict) or set(enchant) != {'id', 'min_level'}:
                        raise ValueError('Enchantment requires id and min_level')
                    identifiers.append(_identifier(enchant['id']))
                    _number(enchant['min_level'], 'enchantment level', low=1, integer=True)
                if len(set(identifiers)) != len(identifiers):
                    raise ValueError('Duplicate enchantment predicate')
                item_predicates.validate(dict(predicates={'minecraft:enchantments':[
                    dict(enchantments=identifier,levels=dict(min=enchant['min_level']))
                    for identifier,enchant in zip(identifiers,enchants)]}))
            if 'durability' in condition:
                durability = condition['durability']
                if not isinstance(durability, dict) or not durability or not set(durability) <= {
                        'min_remaining', 'min_fraction'}:
                    raise ValueError('durability requires min_remaining and/or min_fraction')
                for name in list(durability):
                    if durability[name] is None:
                        del durability[name]
                if 'min_remaining' in durability:
                    _number(durability['min_remaining'], 'remaining durability', integer=True)
                if 'min_fraction' in durability:
                    _number(durability['min_fraction'], 'durability fraction', high=1)
                if not durability:
                    del condition['durability']
        else:
            raise ValueError('Only position and item success conditions are supported')
    validate_condition_registry(value, observation)
    return value


def validate_condition_registry(conditions, observation):
    """Only registry readiness/membership changes after a contract is accepted."""
    if conditions is None or not isinstance(observation,dict):return
    for condition in conditions:
        if condition['kind']=='item':
            item_predicates.validate_registry(condition.get('predicate',{}),observation)
            if 'item' in condition:item_predicates.validate_registry(dict(items=condition['item']),observation)


def normalize_skill_refs(contract):
    if 'skill_refs' in contract:
        refs = contract['skill_refs']
        if refs is None:
            refs = []
        if not isinstance(refs, list) or any(not isinstance(name, str) for name in refs):
            raise ValueError('skill_refs must be a list of game guide names or null')
        contract['skill_refs'] = list(dict.fromkeys(refs))


def validate_task_handoff(contract, *, dimension=None):
    """Normalize empty optional fields without inventing goals or success evidence."""
    fields = set(TASK_HANDOFF_SCHEMA['properties'])
    required = set(TASK_HANDOFF_SCHEMA['required'])
    if not isinstance(contract, dict) or not required <= set(contract) or set(contract) - fields:
        raise ValueError('Task handoff requires overall_goal and subgoal; only declared schema fields are supported')
    contract = copy.deepcopy(contract)
    defaults = dict(target_position=None, dimension=dimension, success_conditions=None,
        return_conditions=None, confirmed_facts=[], next_action=None, fallback=None, budget={})
    for name, default in defaults.items():
        contract.setdefault(name, default)
        if contract[name] is None:
            contract[name] = copy.deepcopy(default)
    if contract['dimension'] == '':
        contract['dimension'] = dimension
    if contract['target_position'] == {}:
        contract['target_position'] = None
    normalize_skill_refs(contract)
    if 'hint_ids' in contract:
        from .runtime_hints import validate_ids
        if contract['hint_ids'] is None:
            contract['hint_ids'] = []
        validate_ids(contract['hint_ids'])
    for name in ('overall_goal', 'subgoal', 'dimension'):
        if not isinstance(contract[name], str) or not contract[name].strip():
            raise ValueError('Task handoff requires nonempty ' + name)
    if contract['target_position'] is not None:
        _coordinates(contract['target_position'], block=False, horizontal=True)
    contract['success_conditions'] = validate_conditions(contract['success_conditions'])
    for name in ('confirmed_facts', 'return_conditions'):
        value = contract[name]
        if name == 'return_conditions' and value is None:
            continue
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(name + ' must be a list of text facts/conditions' + (' or null' if name == 'return_conditions' else ''))
        contract[name] = [item for item in value if item.strip()]
    for name in ('next_action', 'fallback'):
        value = contract[name]
        if value is not None and not isinstance(value, str):
            raise ValueError(name + ' must be text guidance or null')
        if isinstance(value, str) and not value.strip():
            contract[name] = None
    budget = contract['budget']
    if not isinstance(budget, dict) or set(budget) - {'max_decisions', 'max_seconds'}:
        raise ValueError('Task handoff budget supports max_decisions and max_seconds')
    for name, value in list(budget.items()):
        if value is None:
            del budget[name]
            continue
        _number(value, name, low=1, integer=True)
    return contract


def task_return_note(payload):
    try:
        value = json.loads(payload)
    except (ValueError, TypeError):
        return None
    if isinstance(value, dict) and isinstance(value.get('note'), str):
        return value['note'].strip() or None
    return None


def payload_conditions(payload):
    """Read conditions from a payload already normalized at the entry boundary."""
    try:
        contract = json.loads(payload)
    except (ValueError, TypeError):
        return None  # Existing free-text contracts carry no structured criterion.
    return contract.get('success_conditions') if isinstance(contract, dict) else None


def normalize_task_payload(payload, *, structured=False, dimension=None, observation=None):
    """Validate/normalize once before accepting a model or initial Task entry."""
    try:contract=json.loads(payload) if isinstance(payload,str) else payload
    except ValueError:
        if structured:raise
        return payload # Generic harness entries also allow free-text goals.
    if structured:
        contract=validate_task_handoff(contract,dimension=dimension)
    elif isinstance(contract,dict):
        contract=copy.deepcopy(contract)
        normalize_skill_refs(contract)
        if 'hint_ids' in contract:
            from .runtime_hints import validate_ids
            validate_ids(contract['hint_ids'])
        if 'success_conditions' in contract:
            contract['success_conditions']=validate_conditions(contract['success_conditions'])
    if isinstance(contract,dict):
        validate_condition_registry(contract.get('success_conditions'),observation)
        return json.dumps(contract,ensure_ascii=False,separators=(',',':'))
    return payload


def _all(states):
    return UNSATISFIED if UNSATISFIED in states else UNKNOWN if UNKNOWN in states else SATISFIED


def _stack_state(item, condition):
    states = []
    if 'enchantments' in condition:
        observed = item.get('enchantments')
        if not isinstance(observed, list):
            states.append(UNKNOWN)
        else:
            levels = {}
            valid = True
            for enchant in observed:
                try:
                    name = _identifier(enchant['name'])
                    level = _number(enchant['level'], 'observed enchantment', integer=True)
                except (KeyError, TypeError, ValueError):
                    valid = False
                    break
                levels[name] = max(levels.get(name, 0), level)
            states.append((SATISFIED if all(levels.get(_identifier(e['id']), 0) >= e['min_level']
                                           for e in condition['enchantments']) else UNSATISFIED) if valid else UNKNOWN)
    if 'durability' in condition:
        observed = item.get('durability')
        if 'durability' in item and observed is None:
            states.append(UNSATISFIED)
        elif not isinstance(observed, (list, tuple)) or len(observed) != 2:
            states.append(UNKNOWN)
        else:
            try:
                remaining = _number(observed[0], 'observed remaining durability', integer=True)
                maximum = _number(observed[1], 'observed maximum durability', low=1, integer=True)
                if remaining > maximum:
                    raise ValueError('Invalid durability')
            except ValueError:
                states.append(UNKNOWN)
            else:
                predicate = condition['durability']
                states.append(SATISFIED if remaining >= predicate.get('min_remaining', 0)
                              and remaining / maximum >= predicate.get('min_fraction', 0) else UNSATISFIED)
    return _all(states)


def _items(observation):
    """Read physical slots once; held is usually an alias of a hotbar slot."""
    inventory = observation.get('inventory_items')
    if not isinstance(inventory, list):
        return [], False
    candidates = list(inventory)
    equipment = observation.get('equipment')
    if isinstance(equipment, dict):
        candidates.extend(item for item in equipment.values() if item is not None)
    for field in ('held_item', 'offhand_item'):
        if isinstance(observation.get(field), dict):
            candidates.append(observation[field])
    slots, complete = {}, isinstance(equipment, dict) and 'offhand_item' in observation
    for item in candidates:
        if not isinstance(item, dict) or type(item.get('slot')) is not int:
            complete = False
            continue
        slot = item['slot']
        if slot in slots and slots[slot] is None:
            complete = False
        elif slot in slots and slots[slot] != item:
            # Conflicting aliases are insufficient evidence, never extra items.
            slots[slot] = None
            complete = False
        else:
            slots[slot] = item
    return [item for item in slots.values() if item is not None], complete


def evaluate_conditions(conditions, observation):
    """One-shot public evaluation of a raw condition list."""
    return assess_conditions(validate_conditions(conditions),observation)


def assess_conditions(conditions, observation):
    """Evaluate accepted conditions without revalidating their static structure."""
    if conditions is None:
        return dict(state=UNKNOWN, reason='no_verifiable_conditions', conditions=[])
    validate_condition_registry(conditions,observation)
    observation = observation if isinstance(observation, dict) else {}
    results = []
    for condition in conditions:
        state, detail = UNKNOWN, {}
        if condition['kind'] == 'position':
            dimension = observation.get('dimension')
            if dimension is not None and dimension != condition['dimension']:
                state = UNSATISFIED
            elif dimension is not None:
                try:
                    position = _coordinates(observation.get('position'), block=False)
                except ValueError:
                    pass
                else:
                    axes = [axis for axis in ('x', 'y', 'z') if axis in condition['position']]
                    distance = math.dist([observation['position'][axis] for axis in axes],
                                         _coordinates(condition['position'], block=False, horizontal=True))
                    state = SATISFIED if distance <= condition['radius'] else UNSATISFIED
                    detail['distance'] = distance
        else:
            items, complete = _items(observation)
            matched, possible = 0, 0
            for item in items:
                try:
                    identifier = _identifier(item.get('name'))
                    count = _number(item.get('count'), 'observed count', integer=True)
                except ValueError:
                    complete = False
                    continue
                native = copy.deepcopy(condition.get('predicate', {}))
                selection = item_predicates.matches(native,item,observation)
                if 'item' in condition:
                    legacy = item_predicates.matches(dict(items=condition['item']),item,observation)
                    selection = False if False in (selection,legacy) else None if None in (selection,legacy) else True
                if selection is False: continue
                predicates = _all([_stack_state(item, condition), UNKNOWN if selection is None else SATISFIED])
                if predicates == SATISFIED:
                    matched += count
                elif predicates == UNKNOWN:
                    possible += count
            state = (SATISFIED if matched >= condition['count'] else
                     UNKNOWN if not complete or matched + possible >= condition['count'] else UNSATISFIED)
            detail.update(verified_count=matched, possible_count=possible)
        results.append(dict(condition=copy.deepcopy(condition), state=state, **detail))
    return dict(state=_all([result['state'] for result in results]), conditions=results)
