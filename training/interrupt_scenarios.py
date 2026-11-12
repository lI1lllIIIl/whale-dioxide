"""Versioned interrupt scenarios. Private setup data never enters model prompts."""
import copy
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import random
from functools import lru_cache

VERSION = 'interrupt-scenes-v2'
MOBS = ('zombie', 'husk', 'skeleton', 'stray', 'spider', 'cave_spider',
        'creeper', 'pillager', 'vindicator', 'witch')
ENVIRONMENTS = ('open', 'pillars', 'woodland', 'corridor', 'ruins', 'water_edge')
LOADOUTS = ('empty', 'wooden_sword', 'stone_sword', 'iron_sword', 'diamond_sword', 'bow')
ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_settings(value):
    value = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else copy.deepcopy(value)
    expected = {'schema_version', 'mobs', 'environments', 'mob_count', 'mixed_species', 'spawn_distance',
                'loadouts', 'arrow_counts', 'health', 'food', 'saturation', 'required_probability'}
    if set(value) != expected or value['schema_version'] != 2:
        raise ValueError('Expected exact interrupt scenario schema v2')
    for field, allowed in [('mobs', MOBS), ('environments', ENVIRONMENTS), ('loadouts', LOADOUTS)]:
        entries = value[field]
        if not isinstance(entries, list) or not entries or len(set(entries)) != len(entries) or any(x not in allowed for x in entries):
            raise ValueError('Unsupported or duplicate ' + field)
    if type(value['mixed_species']) is not bool:
        raise ValueError('mixed_species must be boolean')
    count = value['mob_count']
    if count.get('mode') == 'fixed':
        if set(count) != {'mode', 'value'} or type(count['value']) is not int or not 1 <= count['value'] <= 16:
            raise ValueError('Fixed mob count must be in 1..16')
    elif count.get('mode') == 'uniform':
        if set(count) != {'mode', 'min', 'max'} or any(type(count[x]) is not int for x in ('min', 'max')) or not 1 <= count['min'] <= count['max'] <= 16:
            raise ValueError('Uniform mob count must be bounded within 1..16')
    elif count.get('mode') == 'weighted':
        weights = count.get('weights')
        if set(count) != {'mode', 'weights'} or not isinstance(weights, dict) or not weights:
            raise ValueError('Expected count weights')
        if any(not str(k).isdigit() or str(int(k)) != k or not 1 <= int(k) <= 16
               or type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for k, w in weights.items()):
            raise ValueError('Count weights must be finite, positive, and keyed by counts 1..16')
    else:
        raise ValueError('Unknown mob count mode')
    distance = value['spawn_distance']
    if set(distance) != {'min', 'max'} or any(type(distance[k]) is not int for k in distance) or not 4 <= distance['min'] <= distance['max'] <= 28:
        raise ValueError('Spawn distance must be within 4..28')
    for field, low, high in [('arrow_counts', 0, 64), ('health', 1, 20), ('food', 0, 20)]:
        entries = value[field]
        if not isinstance(entries, list) or not entries or any(type(x) is not int or not low <= x <= high for x in entries):
            raise ValueError('Invalid ' + field)
    if type(value['saturation']) not in (int, float) or not 0 <= value['saturation'] <= 20:
        raise ValueError('Invalid saturation')
    if type(value['required_probability']) not in (int, float) or not 0 <= value['required_probability'] <= 1:
        raise ValueError('Invalid required_probability')
    return value


@lru_cache(maxsize=6)
def terrain(environment):
    """Return commands plus feet-level occupancy, with a connected spawn/retreat region."""
    if environment not in ENVIRONMENTS:
        raise ValueError('Unknown environment')
    commands = ['fill -32 96 -32 32 98 32 minecraft:stone',
                'fill -32 99 -32 32 99 32 minecraft:grass_block']
    for y in (100, 103, 106):
        commands.append(f'fill -32 {y} -32 32 {y+2} 32 minecraft:air')
    for x in (-33, 33):
        commands.append(f'fill {x} 99 -33 {x} 108 33 minecraft:barrier')
    for z in (-33, 33):
        commands.append(f'fill -33 99 {z} 33 108 {z} minecraft:barrier')
    blocked = set()
    def wall(x1, z1, x2, z2, material='cobblestone', height=3):
        commands.append(f'fill {x1} 100 {z1} {x2} {99+height} {z2} minecraft:{material}')
        blocked.update((x, z) for x in range(x1, x2+1) for z in range(z1, z2+1))
    if environment == 'pillars':
        for x in (-18, -9, 9, 18):
            for z in (-18, -9, 0, 9, 18):
                wall(x, z, x+1, z+1, height=4)
    elif environment == 'woodland':
        for x in (-21, -12, 12, 21):
            for z in (-21, -10, 0, 10, 21):
                wall(x, z, x, z, 'oak_log', 5)
                commands.append(f'fill {x-2} 104 {z-2} {x+2} 106 {z+2} minecraft:oak_leaves[persistent=true]')
    elif environment == 'corridor':
        wall(-5, -24, -5, 24, 'stone_bricks', 4)
        wall(5, -24, 5, 24, 'stone_bricks', 4)
    elif environment == 'ruins':
        for x in (-16, 16):
            wall(x, -16, x, 16, 'stone_bricks')
        for z in (-16, 16):
            wall(-16, z, -3, z, 'stone_bricks'); wall(3, z, 16, z, 'stone_bricks')
        wall(-11, -5, -3, -5, 'mossy_cobblestone'); wall(3, 5, 11, 5, 'mossy_cobblestone')
    elif environment == 'water_edge':
        commands.append('fill -32 99 9 32 99 32 minecraft:water')
        blocked.update((x, z) for x in range(-32, 33) for z in range(9, 33))
    reachable = {(0, 0)}
    queue = deque(reachable)
    while queue:
        x, z = queue.popleft()
        for point in ((x-1,z), (x+1,z), (x,z-1), (x,z+1)):
            if point not in blocked and point not in reachable and all(-31 <= n <= 31 for n in point):
                reachable.add(point); queue.append(point)
    if not any(max(abs(x), abs(z)) >= 28 for x, z in reachable):
        raise ValueError('Environment has no traversable retreat region')
    return tuple(commands), frozenset(blocked), frozenset(reachable)


@lru_cache(maxsize=128)
def spawn_cells(environment, low, high):
    _, blocked, reachable = terrain(environment)
    return tuple(sorted((x, z) for x, z in reachable if x % 2 == 0 and z % 2 == 0
        and low <= math.hypot(x, z) <= high
        and (environment != 'corridor' or abs(x) <= 3 and abs(z) <= 22)
        and all((x+dx, z+dz) not in blocked for dx in (-1, 0, 1) for dz in (-1, 0, 1))))


def generate(settings, seed, index, split='train'):
    settings = read_settings(settings)
    if type(seed) is not int or not 0 <= seed < 2**63 or type(index) is not int or index < 0 or split not in ('train', 'eval'):
        raise ValueError('Invalid seed/index/split')
    identity = dict(version=VERSION, settings_sha256=digest(settings), seed=seed, index=index, split=split)
    rng = random.Random(int(digest(identity), 16))
    environment = rng.choice(settings['environments'])
    count_spec = settings['mob_count']
    if count_spec['mode'] == 'fixed':
        count = count_spec['value']
    elif count_spec['mode'] == 'uniform':
        count = rng.randint(count_spec['min'], count_spec['max'])
    else:
        keys = sorted(count_spec['weights'], key=int)
        count = int(rng.choices(keys, [count_spec['weights'][k] for k in keys])[0])
    low, high = settings['spawn_distance']['min'], settings['spawn_distance']['max']
    candidates = spawn_cells(environment, low, high)
    if len(candidates) < count:
        raise ValueError('Not enough valid spawn cells for requested exact count')
    cells = rng.sample(candidates, count)
    species = rng.choices(settings['mobs'], k=count) if settings['mixed_species'] else [rng.choice(settings['mobs'])] * count
    entities = [dict(type=mob, position=dict(x=x+.5, y=100, z=z+.5)) for mob, (x,z) in zip(species, cells)]
    counts = Counter(species)
    required = {}
    if rng.random() < settings['required_probability']:
        types = rng.sample(sorted(counts), rng.randint(1, min(2, len(counts))))
        required = {mob:rng.randint(1, counts[mob]) for mob in types}
    weapon = rng.choice(settings['loadouts'])
    inventory = {} if weapon == 'empty' else {weapon:1}
    if weapon == 'bow':
        arrows = rng.choice(settings['arrow_counts'])
        if arrows:
            inventory['arrow'] = arrows
    spec = {**identity, 'environment':environment, 'entities':entities, 'spawn_counts':dict(counts),
            'initial':dict(health=rng.choice(settings['health']), food=rng.choice(settings['food']),
                           saturation=settings['saturation'], inventory=inventory, position=dict(x=.5,y=100,z=.5),
                           yaw=0, pitch=0, xp_level=0, selected_slot=0),
            'mission':dict(required_kills=required), 'loadout':weapon}
    spec['id'] = VERSION + '-' + split + '-' + digest(spec)[:24]
    return spec


def validate(spec, settings):
    expected = generate(settings, spec['seed'], spec['index'], spec['split'])
    if expected != spec:
        raise ValueError('Scene differs from its versioned generation inputs')
    return spec


def model_entry(spec):
    """An allowlist: quotas are a task contract; actual population is private."""
    required = copy.deepcopy(spec['mission']['required_kills'])
    return dict(overall_goal='Resolve the immediate survival threat and leave interrupt alive and safe.',
                required_kills=required,
                requirement='Meet the specified kill quotas before leaving.' if required else
                            'No kill quota. Choose whether to evade or fight from your observations.')
