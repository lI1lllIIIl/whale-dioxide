"""Small, data-only Task contracts and current-state, three-valued checks."""
import copy
import json
import math
import re

from .coordinates import _coordinates


CONDITION_VERSION = 'task-conditions-v3'
SATISFIED, UNSATISFIED, UNKNOWN = 'satisfied', 'unsatisfied', 'unknown'
_ID = re.compile(r'(?:[a-z0-9_.-]+:)?[a-z0-9_./-]+\Z')


def _identifier(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError('Expected a registry ID')
    return value if ':' in value else 'minecraft:' + value


def _number(value, name, *, low=0, high=float('inf'), integer=False):
    if (type(value) not in ((int,) if integer else (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError('Invalid ' + name)
    return value


def validate_conditions(value):
    """None means no machine-verifiable criterion, including open exploration."""
    if value is None:
        return None
    if not isinstance(value, list) or not value or len(value) > 32:
        raise ValueError('success_conditions must be null or a nonempty list of at most 32 conditions')
    for condition in value:
        if not isinstance(condition, dict):
            raise ValueError('A success condition must be an object')
        kind = condition.get('kind')
        if kind == 'position':
            if set(condition) != {'kind', 'position', 'dimension', 'radius'}:
                raise ValueError('Position condition requires kind, position, dimension and radius')
            _coordinates(condition['position'], block=False, horizontal=True)
            if not isinstance(condition['dimension'], str) or not condition['dimension'].strip():
                raise ValueError('Position condition requires a dimension')
            _number(condition['radius'], 'position radius')
        elif kind == 'item':
            if not {'kind', 'item', 'count'} <= set(condition) <= {
                    'kind', 'item', 'count', 'enchantments', 'durability'}:
                raise ValueError('Item condition requires kind, item, count and only supported predicates')
            _identifier(condition['item'])
            _number(condition['count'], 'item count', low=1, integer=True)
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
            if 'durability' in condition:
                durability = condition['durability']
                if not isinstance(durability, dict) or not durability or not set(durability) <= {
                        'min_remaining', 'min_fraction'}:
                    raise ValueError('durability requires min_remaining and/or min_fraction')
                if 'min_remaining' in durability:
                    _number(durability['min_remaining'], 'remaining durability', integer=True)
                if 'min_fraction' in durability:
                    _number(durability['min_fraction'], 'durability fraction', high=1)
        else:
            raise ValueError('Only position and item success conditions are supported')
    return copy.deepcopy(value)


def validate_task_handoff(contract):
    """One declared target, with only the optional bounded hint selection extension."""
    fields = {'overall_goal', 'subgoal', 'target_position', 'dimension', 'success_conditions',
              'return_conditions', 'confirmed_facts', 'next_action', 'fallback', 'budget'}
    if not isinstance(contract, dict) or not fields <= set(contract) <= fields | {'hint_ids'}:
        raise ValueError('Task handoff requires: ' + ', '.join(sorted(fields)) + '; optional hint_ids')
    if 'hint_ids' in contract:
        from .runtime_hints import validate_ids
        validate_ids(contract['hint_ids'])
    for name in ('overall_goal', 'subgoal', 'dimension'):
        if not isinstance(contract[name], str) or not contract[name].strip():
            raise ValueError('Task handoff requires nonempty ' + name)
    if contract['target_position'] is not None:
        _coordinates(contract['target_position'], block=False, horizontal=True)
    validate_conditions(contract['success_conditions'])
    for name in ('confirmed_facts', 'return_conditions'):
        value = contract[name]
        if name == 'return_conditions' and value is None:
            continue
        if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError(name + ' must be a list of text facts/conditions' + (' or null' if name == 'return_conditions' else ''))
    for name in ('next_action', 'fallback'):
        value = contract[name]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(name + ' must be nonempty text guidance or null')
    budget = contract['budget']
    if not isinstance(budget, dict) or set(budget) != {'max_decisions', 'max_seconds'}:
        raise ValueError('Task handoff budget requires max_decisions and max_seconds')
    for name, value in budget.items():
        _number(value, name, low=1, integer=True)
    return copy.deepcopy(contract)


def payload_conditions(payload):
    try:
        contract = json.loads(payload)
    except (ValueError, TypeError):
        return None  # Existing free-text contracts carry no structured criterion.
    if isinstance(contract, dict) and 'hint_ids' in contract:
        from .runtime_hints import validate_ids
        validate_ids(contract['hint_ids'])
    return validate_conditions(contract.get('success_conditions')) if isinstance(contract, dict) else None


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
        if slot in slots and slots[slot] != item:
            # Conflicting aliases are insufficient evidence, never extra items.
            slots[slot] = None
            complete = False
        else:
            slots[slot] = item
    return [item for item in slots.values() if item is not None], complete


def evaluate_conditions(conditions, observation):
    conditions = validate_conditions(conditions)
    if conditions is None:
        return dict(state=UNKNOWN, reason='no_verifiable_conditions', conditions=[])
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
                if identifier != _identifier(condition['item']):
                    continue
                predicates = _stack_state(item, condition)
                if predicates == SATISFIED:
                    matched += count
                elif predicates == UNKNOWN:
                    possible += count
            state = (SATISFIED if matched >= condition['count'] else
                     UNKNOWN if not complete or matched + possible >= condition['count'] else UNSATISFIED)
            detail.update(verified_count=matched, possible_count=possible)
        results.append(dict(condition=copy.deepcopy(condition), state=state, **detail))
    return dict(state=_all([result['state'] for result in results]), conditions=results)
