"""Named location lookup and round trips through surface and underground routes."""
import asyncio
import json
from math import dist
from pathlib import Path
import time

from curriculum import Course
from curriculum.reward import score_objective

SURFACE_Y = 16
MINE_Y = 8
DIMENSION = 'overworld'
ARRIVAL_RADIUS = 1.5
FLAT = {
    'level-type': 'minecraft:flat',
    'generator-settings': json.dumps(dict(biome='minecraft:plains', structure_overrides=[],
        layers=[dict(block='minecraft:bedrock', height=1), dict(block='minecraft:stone', height=78),
                dict(block='minecraft:grass_block', height=1)]), separators=(',', ':')),
    'generate-structures': 'false',
}
GOAL = 'Use named points of interest to navigate to the requested location and verify arrival at its recorded height.'


def rotate(x, z, quarter_turns):
    return ((x, z), (-z, x), (-x, -z), (z, -x))[quarter_turns]


def point(x, y, z, rotation):
    x, z = rotate(x, z, rotation)
    return dict(dimension=DIMENSION, position=dict(x=x, y=y, z=z))


def fill(x1, y1, z1, x2, y2, z2, rotation):
    x1, z1 = rotate(x1, z1, rotation)
    x2, z2 = rotate(x2, z2, rotation)
    return f'fill {x1} {y1} {z1} {x2} {y2} {z2} minecraft:air'


def tunnel(rotation, bend):
    commands = [fill(x, x + 1, -1, x, x + 3, 1, rotation) for x in range(7, 15)]
    commands.append(fill(-1, MINE_Y, -1, 6, MINE_Y + 2, 1, rotation))
    if bend:
        commands.append(fill(-1, MINE_Y, 1, 1, MINE_Y + 2, bend + 1, rotation))
    x, z = rotate(15, 0, rotation)
    commands.append(f'setblock {x} {SURFACE_Y - 1} {z} minecraft:gold_block')
    return commands


def plan(stage_name):
    number, role = stage_name.split('-')
    stage = int(number)
    late = stage >= 24
    worlds = []
    for slot, kind in enumerate(('surface_round_trip', 'surface_named', 'underground_named', 'underground_round_trip')):
        rotation = (stage + slot) % 4
        underground = slot >= 2
        record = slot in (0, 3)
        bend = 5 if underground and late else 0
        target_name = 'mine' if underground else 'home'
        secondary = 'camp' if late and slot == 0 else None
        target = point(0, MINE_Y if underground else SURFACE_Y, bend, rotation)
        entrance = point(15, SURFACE_Y, 0, rotation)
        destination = point(16 if late else 10, SURFACE_Y, 0, rotation)
        if record:
            start = target
            route = f'use the POI "entrance" to reach the surface' if underground else 'walk to the POI "outpost"'
            save_second = f' and record that location as "{secondary}"' if secondary else ''
            instruction = (f'Record your starting location as "{target_name}", {route}{save_second}, '
                           f'then return to "{target_name}".')
        else:
            start = point(0, SURFACE_Y, bend, rotation)
            if not underground:
                target = destination
            instruction = f'Use the saved POIs to navigate to "{target_name}".'
        decoy_name, decoy = ('overlook', point(0, SURFACE_Y, bend, rotation)) if underground else ('outpost', destination if record else point(-10, SURFACE_Y, 0, rotation))
        pois = {decoy_name: decoy}
        if underground:
            pois['entrance'] = entrance
        if not record:
            pois[target_name] = target
        username = f'Nav_{stage}_{slot}'
        x, y, z = start['position'].values()
        commands = tunnel(rotation, bend) if underground else []
        commands.append(f'tp {username} {x + .5} {y} {z + .5}')
        worlds.append(dict(tag=f'{role}-n{slot+1:02d}', batch=0, slot=slot, port=25920+slot,
            difficulty='peaceful', seed=20265000+stage*10+slot, username=username, start='fresh',
            ckpt_kind=kind, run_timeout_ms=480_000, server_properties=FLAT, setup_commands=commands,
            pois=pois, goal=instruction, start_point=start, target_name=target_name, target=target,
            round_trip=record, underground=underground, secondary_poi=secondary))
    return worlds


def distance_from(here, target):
    position = here['position']
    # Saved block coordinates refer to the center of the standing cell.
    center = target['position']
    return dist((position['x'], position['y'], position['z']),
                (center['x'] + .5, center['y'], center['z'] + .5))


def near(here, target):
    return (here['dimension'] == target['dimension'] and here['alive']
            and abs(here['position']['y'] - target['position']['y']) <= 1
            and distance_from(here, target) <= ARRIVAL_RADIUS)


def at(here, target):
    return here['on_ground'] and near(here, target)


def objective_for(world, pois):
    left = False
    target = world['target']
    intermediate = world['pois'].get('entrance' if world['underground'] else 'outpost')

    async def observe(game, turn):
        nonlocal left
        here = await game.rpc('location')
        if turn is None:
            deadline = time.monotonic() + 5
            while not at(here, world['start_point']):
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'Expected navigation start {world["start_point"]}, observed {here}')
                await asyncio.sleep(.1)
                here = await game.rpc('location')

        saved = pois.points.get(world['target_name'])
        recorded = saved == target
        if recorded and not here['on_ground']:
            destination = intermediate if world['round_trip'] and not left else target
            # The pathfinder can settle while the final stair jump is still in flight.
            deadline = time.monotonic() + 1
            while not here['on_ground'] and near(here, destination) and time.monotonic() < deadline:
                await asyncio.sleep(.05)
                here = await game.rpc('location')
        if recorded and world['round_trip'] and not left and at(here, intermediate):
            name = world['secondary_poi']
            secondary = pois.points.get(name) if name else None
            left = name is None or (secondary is not None and at(here, secondary))
        complete = recorded and (left or not world['round_trip']) and at(here, target)
        return dict(recorded=recorded, left=left, complete=complete,
                    target=world['target_name'], position=here['position'], dimension=here['dimension'])

    return observe


def apply(world, episodes, role, cutoff=None):
    milestones = {'recorded': .25, 'left': .25, 'complete': 1.}
    seen = set()

    def gain(data):
        new = [key for key in milestones if data[key] and key not in seen]
        seen.update(new)
        return sum(milestones[key] for key in new), dict(milestones=new)

    score_objective(world, episodes, role, cutoff, 'navigation', gain)


def create_course(_checkpoint_manifest):
    return Course(goal=GOAL, plan=plan, reward=apply, objective=objective_for,
                  prompt=Path(__file__).with_name('prompt.txt'), metric='poi_arrival',
                  excluded_task_tools=('dig_staircase', 'dig_tunnel', 'dig_block', 'collect_blocks',
                                       'skill_stone_age', 'skill_gather_wood_and_tools', 'skill_smelt_iron_gear'),
                  extra_tools=(('thinking', ('list_pois',)), ('task', ('record_poi', 'list_pois', 'navigate_to_poi'))))
