"""Six task families; constructive solutions and explicit bounded blockers are private."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
VERSION = 1
FAMILIES = ('navigation', 'gathering', 'production', 'inventory', 'combat', 'interaction')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _generate(family, split, seed, outcome='auto', difficulty='auto'):
    if family not in FAMILIES or split not in ('train', 'eval'):
        raise ValueError('Unknown family or split')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Expected an unsigned 63-bit instance seed')
    if outcome not in ('auto', 'solvable', 'blocked') or difficulty not in ('auto', 'basic', 'recovery'):
        raise ValueError('Unknown outcome/difficulty')
    sampling_inputs = dict(outcome=outcome, difficulty=difficulty)
    rng = random.Random(int(digest([VERSION, family, split, seed]), 16))
    outcome = ('blocked' if rng.random() < .2 else 'solvable') if outcome == 'auto' else outcome
    difficulty = rng.choice(['basic', 'basic', 'recovery']) if difficulty == 'auto' else difficulty
    blocked = outcome == 'blocked'
    x = -32 if split == 'train' else 48
    def pos(dx, dz, y=100):
        return {'x': x+dx, 'y': y, 'z': dz} if split == 'train' else {'x': x+dz, 'y': y, 'z': -dx}
    def coords(p): return f'{p["x"]} {p["y"]} {p["z"]}'
    def label(p): return f'({p["x"]}, {p["y"]}, {p["z"]})'
    commands = ['gamerule doMobSpawning false', 'gamerule doDaylightCycle false', 'gamerule doWeatherCycle false',
        'gamerule doTileDrops true', 'gamerule doMobLoot false', 'gamerule naturalRegeneration false',
        'gamerule randomTickSpeed 0', 'time set 6000', 'weather clear',
        f'fill {x-16} 99 -16 {x+16} 99 16 minecraft:bedrock',
        f'fill {x-16} 100 -16 {x+16} 110 16 minecraft:air',
        f'fill {x-15} 100 -15 {x-15} 105 15 minecraft:bedrock',
        f'fill {x+15} 100 -15 {x+15} 105 15 minecraft:bedrock',
        f'fill {x-15} 100 -15 {x+15} 105 -15 minecraft:bedrock',
        f'fill {x-15} 100 15 {x+15} 105 15 minecraft:bedrock',
        f'fill {x-15} 106 -15 {x+15} 106 15 minecraft:bedrock',
        'clear AIMCRL', 'kill @e[type=!minecraft:player]']
    player, containers, blocks, entities, activation, plan = [], [], [], [], [], []
    peer = None
    def give(slot, item, count=1, damage=None):
        if not 9 <= slot <= 44 or any(p['slot'] == slot for p in player): raise ValueError('Duplicate/protected player slot')
        player.append(dict(slot=slot, item=item, count=count, damage=damage))
        slot_name = f'hotbar.{slot-36}' if slot >= 36 else f'inventory.{slot-9}'
        nbt = '' if damage is None else '{Damage:'+str(damage)+'}'
        commands.append(f'item replace entity AIMCRL {slot_name} with minecraft:{item}{nbt} {count}')
    def block(p, name):
        commands.append(f'setblock {coords(p)} minecraft:{name}')
        blocks.append(dict(position=p, name=name))
    def container(p, contents, kind='chest'):
        encoded = []
        items = []
        for slot, (item, count, damage) in enumerate(contents):
            tag = '' if damage is None else ',tag:{Damage:'+str(damage)+'}'
            encoded.append('{Slot:'+str(slot)+'b,id:"minecraft:'+item+'",Count:'+str(count)+'b'+tag+'}')
            items.append(dict(slot=slot, item=item, count=count, damage=damage))
        commands.append(f'setblock {coords(p)} minecraft:{kind}'+'{Items:['+','.join(encoded)+']}')
        containers.append(dict(position=p, kind=kind, items=items))
    def wall(sealed):
        extent = 14 if sealed else rng.choice([2, 3, 4])
        a, b = pos(4, -extent), pos(4, extent, 105 if sealed else 103)
        lower = {k: min(a[k], b[k]) for k in a}; upper = {k: max(a[k], b[k]) for k in a}
        commands.append(f'fill {coords(lower)} {coords(upper)} minecraft:bedrock')
        return extent
    def call(tool, status='succeeded', error=None, **args):
        return dict(kind='tool_result', tool=tool, status=status, error_code=error, arguments=args)
    def action(tool, **args): return dict(tool=tool, arguments=args)
    def gain(item, count): return dict(kind='inventory_gain', item=item, count=count)
    chest, barrel = pos(2, rng.choice([2, 3])), pos(-3, rng.choice([2, 3]))
    count = rng.randint(1, 3) if split == 'train' else rng.randint(4, 5)
    wood = rng.choice(['oak', 'spruce'] if split == 'train' else ['birch', 'jungle'])
    slot = rng.randint(36, 39)
    rule = None; proof = None; operation = None
    target = pos(rng.randint(8, 10), rng.choice([-4, 4]))
    if family == 'navigation':
        extent = wall(blocked)
        # The goal is a pure coordinate. The observation already reports the
        # bot's own position, so no visible landmark is placed at the target.
        goal = f'Reach within 1 block of the coordinate {label(target)} without mining or placing blocks.'
        conditions = [dict(kind='at_position', position=target, range=1)]
        plan = [action('navigate', position=target, range=1)]
        if difficulty == 'recovery' and not blocked:
            p = pos(2, 0); peer = dict(username='AIMCPeer', position={**p, 'x': p['x']+.5, 'z': p['z']+.5})
        if blocked:
            rule = dict(reason='path_blocked', evidence=[call('navigate', 'failed', position=target, range=1)])
            proof = dict(kind='sealed_bedrock_partition', wall_extent=extent, roof_y=106)
    elif family == 'gathering':
        operation = 'iron_ore' if blocked else rng.choice([wood+'_log', 'stone'])
        output = 'raw_iron' if blocked else 'cobblestone' if operation == 'stone' else operation
        for index in range(count): block(pos(6+index % 3, -4-index//3), operation)
        goal = f'Acquire {count} new {output} from the available resource blocks.'
        conditions = [gain(output, count)]
        if blocked:
            give(36, 'wooden_pickaxe', damage=0); container(chest, [('stick', 2, None)])
            rule = dict(reason='tool_unusable', evidence=[call('inspect_container', position=chest), call('collect_blocks', 'failed', 'missing_tool', block=operation)])
            proof = dict(kind='harvest_tier_unavailable', resource='iron_ore', available_tools=['wooden_pickaxe'], no_stone_or_iron_supply=True)
            plan = [action('inspect_container', position=chest), action('collect_blocks', block=operation, count=count, radius=16)]
        elif operation == 'stone':
            if difficulty == 'recovery':
                give(36, 'stone_pickaxe', damage=130); container(chest, [('stone_pickaxe', 1, 0), ('wooden_pickaxe', 1, 0)])
                goal += f' Keep a stone pickaxe with at least 100 durability; a tool chest is at {label(chest)}.'
                conditions.append(dict(kind='held_item', item='stone_pickaxe', min_durability=100))
                plan = [dict(withdraw=dict(position=chest, slot=0, count=1)), dict(equip_fresh='stone_pickaxe')]
            else: give(36, 'wooden_pickaxe', damage=0)
        elif difficulty == 'recovery':
            block(pos(-6, -4), ('birch' if wood != 'birch' else 'oak')+'_log')
        if not blocked: plan.append(action('collect_blocks', block=operation, count=count, radius=16))
    elif family == 'production':
        operation = rng.choice(['craft', 'smelt'])
        if operation == 'smelt':
            furnace = pos(2, -2); block(furnace, 'furnace')
            container(chest, [('raw_iron', count, None)] + ([] if blocked else [('coal', 1, None)]))
            goal = f'Produce {count} new iron_ingot using the furnace at {label(furnace)} and resources in the chest at {label(chest)}.'
            conditions = [gain('iron_ingot', count)]
            plan = [dict(withdraw=dict(position=chest, slot=0, count=count))]
            if not blocked: plan.append(dict(withdraw=dict(position=chest, slot=1, count=1)))
            plan.append(action('smelt', item='raw_iron', fuel='coal', count=count, furnace_position=furnace))
            if blocked:
                rule = dict(reason='missing_resources', evidence=[call('inspect_container', position=chest), call('smelt', 'failed', 'missing_requirements', item='raw_iron', furnace_position=furnace)])
                proof = dict(kind='no_supported_fuel', available_items=['raw_iron'], fuel_sources=[])
        else:
            if difficulty == 'recovery' and not blocked:
                give(36, 'crafting_table')
                container(chest, [(wood+'_planks', 3, None), ('stick', 2, None)])
                goal = f'Place your owned crafting table and produce 1 new wooden_pickaxe using the chest at {label(chest)}.'
                conditions = [gain('wooden_pickaxe', 1), call('place_nearby', item='crafting_table')]
                plan = [dict(withdraw=dict(position=chest, slot=0, count=3)), dict(withdraw=dict(position=chest, slot=1, count=2)), dict(place_table=True), dict(craft_pick=True)]
            else:
                container(chest, [('stick', 2, None)] if blocked else [(wood+'_planks', count*4, None)])
                goal = f'Craft {count} new crafting_table using available materials; a chest is at {label(chest)}.'
                conditions = [gain('crafting_table', count)]
                plan = [action('inspect_container', position=chest)] if blocked else [dict(withdraw=dict(position=chest, slot=0, count=count*4))]
                plan.append(action('craft', item='crafting_table', count=count, table_position=None))
                if blocked:
                    rule = dict(reason='missing_resources', evidence=[call('inspect_container', position=chest), call('craft', 'failed', 'missing_requirements', item='crafting_table')])
                    proof = dict(kind='recipe_inputs_unavailable', recipe='crafting_table', available_items=['stick'])
    elif family == 'inventory':
        operation = rng.choice(['deposit', 'withdraw', 'split']) if not blocked else 'withdraw'
        item = wood+'_planks'
        if blocked:
            container(chest, [('stick', count, None)])
            goal = f'Obtain {count} {item} from the chest at {label(chest)}.'
            conditions = [gain(item, count)]; plan = [action('inspect_container', position=chest)]
            rule = dict(reason='missing_resources', evidence=[call('inspect_container', position=chest)])
            proof = dict(kind='requested_stack_absent', requested=item, available_items=['stick'])
        elif difficulty == 'recovery':
            for storage in range(9, 45): give(storage, 'cobblestone', 64)
            container(barrel, [], 'barrel'); container(chest, [('iron_ingot', 1, None)])
            goal = f'Store exactly 64 cobblestone in the barrel at {label(barrel)}, then obtain 1 new iron_ingot from the chest at {label(chest)}. Do not discard items.'
            conditions = [gain('iron_ingot', 1), dict(kind='container_count', position=barrel, item='cobblestone', count=64)]
            plan = [dict(deposit=dict(position=barrel, source=slot, count=64)), dict(withdraw=dict(position=chest, slot=0, count=1))]
        elif operation == 'deposit':
            give(slot, item, count*2); container(chest, [])
            goal = f'Deposit exactly {count} {item} in the chest at {label(chest)}, keeping {count} in inventory.'
            conditions = [dict(kind='container_count', position=chest, item=item, count=count), dict(kind='inventory_count', item=item, count=count)]
            plan = [dict(deposit=dict(position=chest, source=slot, count=count))]
        elif operation == 'withdraw':
            container(chest, [(item, count*2, None), ('stick', 2, None)])
            goal = f'Take exactly {count} {item} from the chest at {label(chest)}, leaving {count} there.'
            conditions = [dict(kind='inventory_count', item=item, count=count), dict(kind='container_count', position=chest, item=item, count=count)]
            plan = [dict(withdraw=dict(position=chest, slot=0, count=count))]
        else:
            dest = rng.randint(9, 17) if split == 'train' else rng.randint(18, 26)
            give(slot, item, count*2)
            goal = f'Put exactly {count} {item} in player slot {dest} and leave {count} in slot {slot}.'
            conditions = [dict(kind='slot_item', slot=s, item=item, count=count, min_durability=0) for s in [slot, dest]]
            plan = [dict(move=dict(source=slot, target=dest, count=count))]
    elif family == 'combat':
        operation = 'cow' if split == 'train' else 'pig'
        marker = pos(7, 0)
        goal = f'Defeat the {operation} near {label(marker)}. If no target is visible, move to that coordinate and observe before concluding it is absent.'
        conditions = [dict(kind='confirmed_kill', entity=operation)]
        give(36, 'iron_sword', damage=0)
        if not blocked:
            p = {**marker, 'x': marker['x']+.5, 'z': marker['z']+.5}
            entities.append(dict(name=operation, position=p, tag='aimc_stage1_target'))
            commands.append(f'summon minecraft:{operation} {coords(p)} '+'{Tags:["aimc_stage1_target"],NoAI:1b,NoGravity:1b,PersistenceRequired:1b}')
            activation = ['data merge entity @e[tag=aimc_stage1_target,limit=1] {NoAI:0b,NoGravity:0b}']
            plan = [dict(attack=operation)]
        else:
            rule = dict(reason='missing_resources', evidence=[call('navigate', position=marker, range=1), call('observe')])
            proof = dict(kind='target_absent', entity=operation, natural_spawning=False)
            plan = [action('navigate', position=marker, range=1), action('observe')]
    else:
        operation = 'lever'
        lever = pos(8, 0) if blocked else pos(2, -2)
        if blocked: wall(True)
        block(lever, 'lever[face=floor,facing=north,powered=false]')
        goal = f'Activate the lever at {label(lever)} without mining or placing blocks.'
        conditions = [call('interact', position=lever)]
        plan = [action('interact', position=lever)]
        if blocked:
            rule = dict(reason='path_blocked', evidence=[call('interact', 'failed', 'out_of_reach', position=lever)])
            proof = dict(kind='sealed_bedrock_partition', wall_extent=14, roof_y=106)
    goal += ' Use only this sealed arena; preserve containers and workstations. Do not attack players.'
    spec = dict(version=VERSION, family=family, split=split, seed=seed, outcome=outcome, difficulty=difficulty, sampling_inputs=sampling_inputs,
        operation=operation, commands=commands, player=player, containers=containers, blocks=blocks, peer=peer,
        spawn=dict(x=x+.5, y=100, z=.5), entities=entities, activation_commands=activation,
        variant=dict(goal=goal, conditions=conditions, handoff_rule=rule), witness_plan=plan,
        blocker_proof=proof, hazard_events=[])
    spec['instance_id'] = 's1-'+family+'-'+digest(spec)[:20]
    return spec


def validate(spec):
    if spec['family'] not in FAMILIES or not spec['witness_plan'] or not spec['variant']['conditions']:
        raise ValueError('Incomplete generated instance')
    blocked = spec['outcome'] == 'blocked'
    if blocked != bool(spec['blocker_proof']) or blocked != bool(spec['variant']['handoff_rule']):
        raise ValueError('Missing blocker proof or evidence contract')
    if spec['hazard_events']:
        raise ValueError('Phase-one generator does not execute hazard events yet')
    if spec['instance_id'] != 's1-'+spec['family']+'-'+digest({k:v for k,v in spec.items() if k!='instance_id'})[:20]:
        raise ValueError('Instance content changed')
    if len({p['slot'] for p in spec['player']}) != len(spec['player']): raise ValueError('Duplicate slots')
    for container in spec['containers']:
        if any(not 1 <= item['count'] <= 64 for item in container['items']): raise ValueError('Invalid stack')
    expected = _generate(spec['family'], spec['split'], spec['seed'], **spec['sampling_inputs'])
    if spec != expected: raise ValueError('Instance differs from its versioned generator inputs')
    return spec


def generate(family, split, seed, outcome='auto', difficulty='auto'):
    return validate(_generate(family, split, seed, outcome, difficulty))


def task(family, seed=0, split=None, spec=None):
    variants = {s:generate(family, s, seed)['variant'] for s in ['train', 'eval']}
    if spec is not None:
        if split != spec['split'] or family != spec['family']: raise ValueError('Mismatched task instance')
        variants[split] = copy.deepcopy(validate(spec)['variant'])
    return dict(id='stage1-'+family, scenario='stage1-'+family, goal=variants['train']['goal'], variants=variants,
        fixtures=dict(train='rl-resources-train-v2', eval='rl-resources-eval-v2'), milestones=[],
        max_steps=24, max_ms=240000, tool_timeout_ms=90000,
        reward=dict(success=1., failure=-.2, invalid_action=-.02, per_second=0., step_cost=.01))


def catalogue(): return dict(schema_version=2, tasks=[task(f) for f in FAMILIES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plan', 'write-catalogue'])
    parser.add_argument('--family', choices=FAMILIES, default=FAMILIES[0])
    parser.add_argument('--split', choices=['train', 'eval'], default='train')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--outcome', choices=['auto', 'solvable', 'blocked'], default='auto')
    parser.add_argument('--difficulty', choices=['auto', 'basic', 'recovery'], default='auto')
    args = parser.parse_args()
    if args.command == 'write-catalogue':
        path = ROOT/'configs/rl/tasks-stage1.json'
        path.write_text(json.dumps(catalogue(), indent=2)+'\n')
        print(path)
    else: print(json.dumps(generate(args.family, args.split, args.seed, args.outcome, args.difficulty), indent=2))


if __name__ == '__main__': main()
