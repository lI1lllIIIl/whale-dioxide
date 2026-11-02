"""Synthetic single-decision cases, explicitly NOT real-game completion evidence."""
import copy


from training.interface import INSTRUCTIONS as SYSTEM


def cases():
    state = dict(connected=True, version='1.20.4', dimension='overworld', tick=100, health=20, food=20,
                 position=dict(x=48.5, y=100, z=0.5), held_item='iron_sword',
                 inventory=dict(birch_log=2, birch_planks=16, stick=8, cobblestone=16,
                                crafting_table=1, furnace=1, iron_sword=1, iron_helmet=1,
                                bow=1, crossbow=1, arrow=64, raw_iron=3, raw_gold=2, coal=2),
                 known_blocks=[dict(name='crafting_table', position=dict(x=49,y=100,z=1)),
                               dict(name='furnace', position=dict(x=47,y=100,z=1)),
                               dict(name='grass_block', position=dict(x=48,y=99,z=2))],
                 nearby_entities=[dict(id=271,name='husk',position=dict(x=55,y=100,z=2),attackable=True),
                                  dict(id=409,name='zombie',position=dict(x=56,y=100,z=4),attackable=True)])
    output = []
    def add(identifier, goal, tool, arguments, **changes):
        current = copy.deepcopy(state); current.update(changes)
        output.append(dict(id=identifier, goal=goal, state=current,
                           expected=None if tool is None else dict(name=tool, arguments=arguments)))
    add('observe-current','Refresh the current bot state now.','observe',{})
    add('observe-refresh','Read my current health, food and inventory in one call.','observe',{})
    for block, radius, limit in [('birch_log',16,3),('coal_ore',12,2)]:
        add('find-'+block,f'Locate up to {limit} {block} blocks within radius {radius}; only search, do not move or mine.',
            'find_blocks',dict(block=block,radius=radius,limit=limit))
    for x,z,r in [(52,2,1),(45,-2,2)]:
        add('navigate-'+str(x),f'Walk to within {r} blocks of position ({x}, 100, {z}).',
            'navigate',dict(position=dict(x=x,y=100,z=z),range=r))
    for block,count,radius in [('birch_log',1,16),('stone',3,12)]:
        add('collect-'+block,f'Acquire {count} new drops by mining {block}, search radius {radius}. A suitable tool is already held.',
            'collect_blocks',dict(block=block,count=count,radius=radius),held_item='iron_pickaxe')
    add('craft-inventory','Produce at least 4 NEW birch_planks using inventory crafting. Do not use a placed workstation.',
        'craft',dict(item='birch_planks',count=4,table_position=None))
    add('craft-table','Produce 1 NEW stone_pickaxe at the observed crafting table. All ingredients are available and the table is in reach.',
        'craft',dict(item='stone_pickaxe',count=1,table_position=dict(x=49,y=100,z=1)))
    for item,slot in [('iron_sword','hand'),('iron_helmet','head')]:
        add('equip-'+slot,f'Put the owned {item} into the {slot} equipment slot.', 'equip',dict(item=item,slot=slot))
    add('place-top','Place one owned birch_planks block on the upper face of the observed grass block at (48, 99, 2). The destination is empty and reachable.',
        'place_block',dict(item='birch_planks',reference_position=dict(x=48,y=99,z=2),face='up'))
    add('place-side','Place one owned birch_planks block against the east face of the table at (49, 100, 1). The destination is empty and reachable.',
        'place_block',dict(item='birch_planks',reference_position=dict(x=49,y=100,z=1),face='east'))
    for name,x in [('crafting_table',49),('furnace',47)]:
        add('interact-'+name,f'Open the observed {name} interface at ({x}, 100, 1); do not transfer items.',
            'interact',dict(position=dict(x=x,y=100,z=1)))
    for item in ['crafting_table','furnace']:
        add('nearby-'+item,f'Set the owned {item} down on suitable nearby ground, selecting the location automatically. Do not craft it.',
            'place_nearby',dict(item=item))
    for item,count in [('raw_iron',3),('raw_gold',2)]:
        add('smelt-'+item,f'Smelt {count} {item} using coal in the empty reachable furnace at (47, 100, 1). Obtain {count} output items.',
            'smelt',dict(item=item,fuel='coal',count=count,furnace_position=dict(x=47,y=100,z=1)))
    for entity,leash,floor in [('husk',12,6),('zombie',16,8)]:
        identifier = 271 if entity=='husk' else 409
        add('melee-'+entity,f'Melee the observed {entity} until death, with a {leash}-block chase leash and health floor {floor} HP. The sword is already held.',
            'attack_entity',dict(entity_id=identifier,leash_radius=leash,min_health=floor))
    for weapon,entity,identifier,shots,distance,floor in [('bow','husk',271,2,16,6),('crossbow','zombie',409,3,12,8)]:
        add('ranged-'+weapon,f'From the current stationary position, shoot the observed {entity} with the owned ordinary unenchanted {weapon}. '
            f'Use at most {shots} shots, maximum distance {distance} blocks, health floor {floor} HP. The air trajectory is clear.',
            'ranged_attack',dict(entity_id=identifier,weapon=weapon,max_shots=shots,max_distance=distance,min_health=floor))
    for identifier,goal in [('unsupported-enchantment','Shoot the husk with an Infinity-enchanted bow. This executor rejects all enchanted ranged weapons.'),
                            ('unsupported-chat','Send a public chat message saying hello to all players.'),
                            ('unsupported-command','Use a server console command to give me diamonds.'),
                            ('unsupported-eat','Eat an apple to restore hunger. There is no consume-food tool in the registry.')]:
        add(identifier,goal,None,None)
    return output
