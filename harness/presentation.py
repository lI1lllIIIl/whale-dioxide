"""Compact structured model inputs without changing controller state or actions."""
import copy
import json
import math


JSON_FIELDS = {'contract', 'payload', 'arguments', 'request', 'report', 'return_payload'}


MACHINE_FIELDS = {'_predicate', 'known_components', 'unknown_components', 'components_complete',
                  'component_presence', 'item_tags', 'enchantment_tags'}


def model_data(value):
    """Project runtime predicate data out of every model-facing structured view."""
    if isinstance(value, list): return [model_data(item) for item in value]
    if not isinstance(value, dict): return copy.deepcopy(value)
    stack = isinstance(value.get('name'), str) and 'slot' in value and 'count' in value
    result = {}
    for key,item in value.items():
        if key in MACHINE_FIELDS or stack and key == 'components': continue
        if key in ('predicate','custom_data','minecraft:custom_data'):
            result[key]=copy.deepcopy(item) # User-declared native JSON/NBT is not runtime metadata.
            continue
        if key in JSON_FIELDS and isinstance(item,str):
            try: decoded=json.loads(item)
            except (ValueError,TypeError): pass
            else:
                if isinstance(decoded,(dict,list)):
                    result[key]=json.dumps(model_data(decoded),ensure_ascii=False,separators=(',',':'))
                    continue
        result[key]=model_data(item)
    return result


def number(value):
    if not math.isfinite(value):
        return value  # Existing JSON/protocol validation owns invalid numbers.
    value = round(value, 2)
    return int(value) if value.is_integer() else value


def _point(value):
    if isinstance(value, dict) and set(value) == {'x', 'y', 'z'}:
        return [value[axis] for axis in ('x', 'y', 'z')]
    return value


def redundant_fields(value):
    """Remove aliases only when the retained field carries the same value."""
    if 'position' in value and 'pos' in value and _point(value['position']) == _point(value['pos']):
        value.pop('pos')
    for alias, retained in [('held', 'held_item'), ('offhand', 'offhand_item'), ('category', 'type')]:
        if alias in value and retained in value and value[alias] == value[retained]:
            value.pop(alias)
    return value


def compact_data(value):
    """Round numeric data, including nested JSON contracts, on a copy."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in JSON_FIELDS and isinstance(item, str):
                try: decoded = json.loads(item)
                except (ValueError, TypeError): pass
                else:
                    if isinstance(decoded, (dict, list)):
                        result[key] = json.dumps(compact_data(decoded), ensure_ascii=False, separators=(',', ':'))
                        continue
            result[key] = compact_data(item)
        return redundant_fields(result)
    if isinstance(value, list):
        return [compact_data(item) for item in value]
    if isinstance(value, float):
        return number(value)
    return copy.deepcopy(value)


def _has_float(value):
    if isinstance(value, float): return True
    if isinstance(value, dict): return any(_has_float(item) for item in value.values())
    if isinstance(value, list): return any(_has_float(item) for item in value)
    return False


def compact_messages(messages):
    """Format environment messages; preserve native assistant/provider history."""
    result = copy.deepcopy(messages)
    decoded = []
    contracts = []
    for message in result:
        if message.get('role') not in ('user', 'tool'):
            continue
        try: value = json.loads(message.get('content') or '')
        except (ValueError, TypeError): continue
        if not isinstance(value, (dict, list)): continue
        original = value
        value = compact_data(model_data(value))
        decoded.append((message, value, original))
        if isinstance(value, dict) and value.get('kind') == 'mode_entry' and value.get('to') == 'task':
            contracts.append(value.get('payload'))
    for message, value, original in decoded:
        if isinstance(value, dict) and value.get('kind') == 'observation':
            task, state = value.get('logical_task'), value.get('state')
            if isinstance(task, dict):
                if task.get('contract') is not None and task['contract'] in contracts:
                    task.pop('contract')
                progress = task.get('progress')
                if isinstance(progress, dict) and isinstance(state, dict) and all(
                        key in state and state[key] == item for key, item in progress.items()):
                    task.pop('progress')
        if value != original or _has_float(original):
            message['content'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return result
