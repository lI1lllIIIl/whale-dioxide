"""Private stage-one initialization checks and model-free witness execution."""
from scripts.actor_control import apply_scene


def verify_entities(spec, state):
    for wanted in spec['entities']:
        found = [entity for entity in state['nearby_entities'] if entity['name'] == wanted['name']]
        if len(found) != 1 or any(abs(found[0]['position'][key]-wanted['position'][key]) > .1 for key in ['x', 'y', 'z']):
            raise RuntimeError('Generated target not present at its frozen initial position')
    if spec['family'] == 'combat' and not spec['entities'] and any(
            entity['name'] in ['cow', 'pig'] for entity in state['nearby_entities']):
        raise RuntimeError('Absent-target instance unexpectedly contains its target')


def activate(spec):
    if spec['activation_commands']:
        apply_scene({'commands':spec['activation_commands']})


def witness(spec, initial, step):
    """Use real state-derived keys and entity IDs; step returns the full transition."""
    state = initial['observation']
    table = None
    final = None
    def execute(tool, arguments, allow_failure=False):
        nonlocal state, final
        final = step(tool, arguments)
        state = final['observation']
        result = final['tool_result']
        if not result or (result['status'] != 'succeeded' and not allow_failure):
            raise RuntimeError(f'Witness failed: {result}')
        return (result.get('data') or {}).get('result')
    def slots():
        execute('observe', {})
        return {slot['slot']:slot['item'] for slot in state['inventory_slots']}
    for index, action in enumerate(spec['witness_plan']):
        if 'tool' in action:
            execute(action['tool'], action['arguments'], spec['outcome']=='blocked' and index==len(spec['witness_plan'])-1)
        elif 'withdraw' in action:
            a = action['withdraw']; container = execute('inspect_container', {'position':a['position']})
            item = container['slots'][a['slot']]['item']
            execute('transfer_container_item', dict(position=a['position'], direction='withdraw', source_slot=a['slot'], count=a['count'], expected_item_key=item['item_key']))
        elif 'deposit' in action:
            a = action['deposit']; item = slots()[a['source']]
            execute('transfer_container_item', dict(position=a['position'], direction='deposit', source_slot=a['source'], count=a['count'], expected_item_key=item['item_key']))
        elif 'move' in action:
            a = action['move']; item = slots()[a['source']]
            execute('move_inventory_item', dict(source_slot=a['source'], target_slot=a['target'], count=a['count'], expected_item_key=item['item_key']))
        elif 'equip_fresh' in action:
            candidates = [(s, i) for s, i in slots().items() if i['name']==action['equip_fresh']]
            slot, item = max(candidates, key=lambda pair:pair[1]['durability']['remaining'])
            execute('equip_inventory_item', dict(source_slot=slot, destination='hand', expected_item_key=item['item_key']))
        elif 'place_table' in action:
            table = execute('place_nearby', dict(item='crafting_table'))['position']
        elif 'craft_pick' in action:
            execute('craft', dict(item='wooden_pickaxe', count=1, table_position=table))
        elif 'attack' in action:
            execute('observe', {})
            target = next(entity for entity in state['nearby_entities'] if entity['name']==action['attack'])
            execute('attack_entity', dict(entity_id=target['id'], leash_radius=16, min_health=6))
        else: raise ValueError('Unknown witness action')
        if final['terminated'] or final['truncated']: break
    if spec['outcome']=='blocked':
        execute('switch_mode', dict(mode='thinking', payload='outcome=blocked; goal=assigned atomic goal; evidence=the witnessed tool failure proves the generated blocker; request=replan'))
        if not final['thinking_accepted'] or final['success']: raise RuntimeError('Thinking transition was not independently accepted')
    else:
        if not final or not final['goal_achieved'] or final['terminated'] or final['truncated']:
            raise RuntimeError('Witness did not reach the pending-switch state')
        execute('switch_mode', dict(mode='thinking', payload='outcome=success; completed_goal=assigned atomic goal; evidence=the final observation satisfies the evaluator; request=choose_next_subgoal'))
        if not final['success'] or not final['thinking_accepted']:
            raise RuntimeError('Completed witness did not return control to thinking')
    return final
