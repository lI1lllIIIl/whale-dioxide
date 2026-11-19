"""Controller decisions for ordinary survival rollouts, using the raw world observation."""
import math


def assisted(c):
    enabled = c.get('controller_assistance', True)
    if type(enabled) is not bool:
        raise ValueError('controller_assistance must be a boolean')
    return enabled


FOOD = ('cooked_beef', 'cooked_porkchop', 'cooked_mutton', 'cooked_chicken', 'cooked_salmon',
        'cooked_cod', 'golden_carrot', 'bread', 'baked_potato', 'apple', 'carrot', 'melon_slice',
        'sweet_berries', 'beetroot', 'cookie', 'pumpkin_pie')


def nearby_threats(state):
    pos = state['position']
    axes = ('x', 'y', 'z')
    return sorted(((math.dist([pos[a] for a in axes], [e['position'][a] for a in axes]), e)
                   for e in state['nearby_entities'] if e.get('type') == 'hostile'), key=lambda v: v[0])


def combat_reflex(manager, state, tools, *, decisions=0):
    frame = manager.frame
    if (not frame or not state or not state.get('position') or not isinstance(state.get('nearby_entities'), list)
            or state.get('alive') is False or state.get('health', 0) <= 0):
        return None
    pos = state['position']
    threats = nearby_threats(state)
    distance = threats[0][0] if threats else math.inf
    clear = distance > 14 and manager.clock() - manager.last_event >= manager.quiet_seconds
    if clear and (decisions >= 12 or manager.clock()-manager.entered_at >= 90):
        return 'interrupt_budget_expired', 'switch_mode', {'mode': 'thinking', 'payload': None}
    if frame.get('reflex_turns', 0) >= 6 or frame.get('reflex_failures', 0) >= 2:
        return None
    close = [e for d, e in threats if d <= 10]
    inventory, held = state.get('inventory', {}), state.get('held_item') or ''
    weapon = held if held.endswith(('_sword', '_axe')) else next((
        name for name, count in inventory.items() if count > 0 and name.endswith(('_sword', '_axe'))), None)
    food = next((name for name in FOOD if inventory.get(name, 0) > 0), None)
    health = state['health']
    allowed = {tool['name'] for tool in tools}
    if food and health < 14 and state.get('food', 20) < 20 and distance > 5 and 'use_item' in allowed:
        return 'eat', 'use_item', {'item': food}
    if close:
        creeper = any(e['name'] == 'creeper' and d <= 6 for d, e in threats)
        if creeper or not weapon or health <= 7 or len(close) > 1:
            dx = sum((pos['x'] - e['position']['x']) / max(d*d, .01) for d, e in threats if d <= 10)
            dz = sum((pos['z'] - e['position']['z']) / max(d*d, .01) for d, e in threats if d <= 10)
            length = math.hypot(dx, dz)
            if length and 'navigate' in allowed:
                return 'retreat', 'navigate', {'position': {'x': round(pos['x'] + 12*dx/length),
                                                             'z': round(pos['z'] + 12*dz/length)}}
        elif 'attack_entity' in allowed:
            if held == weapon:
                return 'melee', 'attack_entity', {'entity_id': close[0]['id'], 'stop_on': ['hurt', 'death']}
            if 'equip' in allowed:
                return 'arm', 'equip', {'item': weapon, 'slot': 'hand'}
    if clear:
        return 'combat_clear', 'switch_mode', {'mode': frame['source'], 'payload': None}
    return None
