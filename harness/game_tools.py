"""Model tool registry and compositions over the standard Agent API."""
from datetime import datetime, timezone
from math import isfinite
import asyncio
import time
from .runner import HarnessError, TransportError


def obj(**properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


def integer(low, high):
    return dict(type='integer', minimum=low, maximum=high)


def choices(*values):
    return dict(type='string', enum=list(values))


ITEM = dict(type='string', minLength=1, maxLength=80)
POSITION = obj(x=integer(-30_000_000, 30_000_000), y=integer(-2048, 2048), z=integer(-30_000_000, 30_000_000))
NAV_POSITION = {**POSITION, 'required': ['x', 'z']}
ENTITY = integer(0, 2_147_483_647)
AIM_POSITION = obj(**{axis: {**schema, 'type': 'number'} for axis, schema in POSITION['properties'].items()})
ACTION_OPTIONS = {
    'stop_on': dict(type='array', items=choices('hurt', 'death'),
                    description='Stop events; omit for API defaults.'),
    'timeout': {**integer(1, 300_000), 'description': 'Action time limit (ms).'},
}
FACES = dict(up=(0, 1, 0), down=(0, -1, 0), north=(0, 0, -1), south=(0, 0, 1), east=(1, 0, 0), west=(-1, 0, 0))


def tool(name, description, *, required=None, **parameters):
    schema = obj(**parameters)
    if required is not None:
        schema['required'] = list(required)
    for field in ('position', 'reference_position', 'furnace_position'):
        if field in schema['properties']:
            schema['properties'][field] = {**schema['properties'][field],
                'description': ('Player feet destination in absolute world xz or xyz in the current observation dimension; omit y to leave height unconstrained.'
                                if name == 'navigate' else
                                'Absolute world xyz in the current observation dimension; copy observed positions directly.')}
    return dict(name=name, description=description, parameters=schema)


TOOLS = [
    tool('observe', 'Read status, inventory and nearby entities.'),
    tool('inspect_inventory', 'Read inventory stacks, equipment, durability and available space.'),
    tool('recover_drops', 'After respawn, try to retrieve items near the last recorded death in the current dimension. Uses bounded pathfinding and observed item entities, confirms inventory gains, and reports missing items. No teleport or item restoration. Stops on damage/death; abandon an unsafe route and rebuild.', required=[], timeout=integer(1000, 60000)),
    tool('inspect_block', 'Read the actual registry name and properties of one block at an integer world xyz position.', position=POSITION),
    tool('find_blocks', 'Find exposed blocks using an exact registry name, e.g. oak_log. Returns absolute world block positions for inspection, digging or interaction; these are not player feet destinations. Map symbols and display names are not block names.', block=ITEM, radius=integer(1, 64), limit=integer(1, 40)),
    tool('navigate', 'Move the player feet within distance 1 of an integer world destination via the pathfinder. Provide xyz for a 3D feet goal, or omit y for a horizontal xz goal at any height. A block position from find_blocks is not a standing position. Use dig_block, collect_blocks or interact to approach block targets. Horizontal arrival does not confirm dig/interact reach or item pickup.',
         required=['position'], position=NAV_POSITION, **ACTION_OPTIONS),
    tool('collect_blocks', 'Collect count matching drops from an exact registry block name. Prefers reachable exposed targets and can clear up to two safe terrain blocks per target from the current stand. Reports observed hazards and their world positions in warnings, including on success. Skips unsafe or unreachable candidates. Cancellation, death and tool-budget timeouts stop the call.', block=ITEM, count=integer(1, 16), radius=integer(1, 64)),
    tool('dig_block', 'Approach and dig one block at its world xyz; collect drops by default. Returns actual gains and tool warnings.',
         required=['position'], position=POSITION, collect=dict(type='boolean'), **ACTION_OPTIONS),
    tool('query_recipe', 'Read crafting recipes without crafting or moving. count means new output items. Returns rounded output, required/available/missing ingredients and table requirements, with material-ready recipes first. Crafting only, not smelting; materials_sufficient does not confirm table access or inventory space. Defaults to 8 alternatives; use next_offset to read more.',
         required=['item', 'count'], item=ITEM, count=integer(1, 64), limit=integer(1, 32), offset=integer(0, 2_147_483_647)),
    tool('craft', 'Craft at least count new items; locates a crafting table if needed.', item=ITEM, count=integer(1, 64)),
    tool('place_block', 'Place in the cell at reference_position + face; selects valid support.', item=ITEM, reference_position=POSITION, face=choices(*FACES)),
    tool('place_nearby', 'Automatically place an owned crafting table or furnace nearby.', item=choices('crafting_table', 'furnace')),
    tool('equip', 'Equip an item by name in the given equipment position.', item=ITEM, slot=choices('hand', 'off-hand', 'head', 'torso', 'legs', 'feet')),
    tool('use_item', 'Equip and use: eat, drink, shield, throw, fish or place a vehicle. Aim with entity_id OR position; required for spyglass, splash/lingering potions, ender eye and fishing. For block targets use interact. Throwing does not confirm a hit or teleport.',
         required=['item'], item=ITEM, entity_id=ENTITY, position=AIM_POSITION,
         source=choices('hand', 'off-hand'),
         ms={**integer(1, 10_000), 'description': 'Hold time (ms): shield, spyglass, goat horn.'},
         **ACTION_OPTIONS),
    tool('interact', 'Approach and interact with a block at its world xyz. Use container tools for storage windows.', position=POSITION),
    tool('inspect_container', 'Approach and open a chest, barrel or furnace; read contents and furnace progress.', position=POSITION),
    tool('transfer_container_item', 'Deposit/withdraw named items. Section defaults to storage; furnaces use input/fuel/output. Inspect first; output allows withdrawal only.',
         required=['position', 'direction', 'item', 'count'], position=POSITION, direction=choices('deposit', 'withdraw'),
         item=ITEM, count=integer(1, 64), section=choices('storage', 'input', 'fuel', 'output')),
    tool('smelt', 'Load an empty furnace, wait and take its output. Supply enough fuel; fuel_count defaults to 1. For a nonempty furnace use inspect_container and transfer_container_item.',
         required=['item', 'fuel', 'count', 'furnace_position'], item=ITEM, fuel=ITEM, count=integer(1, 8),
         furnace_position=POSITION, fuel_count=integer(1, 64)),
    tool('attack_entity', 'Follow, melee and collect drops. Default timeout: 20000 ms; stop_on: ["death"]. Add "hurt" to regain control on damage.',
         required=['entity_id'], entity_id=ENTITY, **ACTION_OPTIONS),
    tool('ranged_attack', 'Fire once at an entity; firing does not confirm a hit. Default stop_on: ["death"].',
         required=['entity_id', 'weapon'], entity_id=ENTITY, weapon=choices('bow', 'crossbow', 'trident'), **ACTION_OPTIONS),
    tool('ranged_attack_at', 'Fire once at a position; firing does not confirm a hit. Default stop_on: ["death"].',
         required=['position', 'weapon'], position=AIM_POSITION, weapon=choices('bow', 'crossbow', 'trident'), **ACTION_OPTIONS),
]
BY_NAME = {spec['name']: spec for spec in TOOLS}


def _model_schema(schema):
    """Omit storage/coordinate bounds from model input, retaining action limits."""
    if schema == ITEM:
        return dict(type='string')
    if schema == ENTITY:
        return dict(type='integer', minimum=0)
    if {k:v for k,v in schema.items() if k != 'description'} in (POSITION, AIM_POSITION, NAV_POSITION):
        return {**schema, 'properties': {axis: {'type': value['type']}
                                       for axis, value in schema['properties'].items()}}
    if schema['type'] == 'object':
        return {**schema, 'properties': {key: _model_schema(value)
                                       for key, value in schema['properties'].items()}}
    if schema['type'] == 'array':
        return {**schema, 'items': _model_schema(schema['items'])}
    return dict(schema)


# All model entrypoints use TOOLS; execute() keeps the full validation schemas.
TOOLS = [{**spec, 'parameters': _model_schema(spec['parameters'])} for spec in TOOLS]


def _schema_detail(schema, value, path):
    kind = schema['type']
    parts = [f'{path}: expected {kind}']
    if 'minimum' in schema or 'maximum' in schema:
        parts.append(f"range=[{schema.get('minimum', '-inf')}, {schema.get('maximum', 'inf')}]")
    if 'minLength' in schema or 'maxLength' in schema:
        parts.append(f"len=[{schema.get('minLength', 0)}, {schema.get('maxLength', 'inf')}]")
    if 'enum' in schema:
        parts.append(f"enum={schema['enum']}")
    if kind == 'object' and isinstance(value, dict):
        missing = sorted(set(schema.get('required', [])) - set(value))
        extra = sorted(set(value) - set(schema['properties']))
        if missing:
            parts.append(f'missing={missing}')
        if extra:
            parts.append(f'extra={extra}')
    parts.append(f'got={repr(value)[:80]}')
    return '; '.join(parts)


def validate(schema, value, path='arguments'):
    kind = schema['type']
    valid = {
        'object': lambda: isinstance(value, dict) and set(schema.get('required', [])) <= set(value) <= set(schema['properties']),
        'array': lambda: isinstance(value, list),
        'boolean': lambda: type(value) is bool,
        'string': lambda: isinstance(value, str) and schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', float('inf')),
        'integer': lambda: type(value) is int and schema.get('minimum', -float('inf')) <= value <= schema.get('maximum', float('inf')),
        'number': lambda: type(value) in (int, float) and schema.get('minimum', -float('inf')) <= value <= schema.get('maximum', float('inf')) and isfinite(value),
    }[kind]()
    if not valid or ('enum' in schema and value not in schema['enum']):
        raise HarnessError('invalid_arguments', 'Arguments must match the tool schema: ' + _schema_detail(schema, value, path))
    if kind == 'object':
        for key, item in value.items():
            validate(schema['properties'][key], item, f'{path}.{key}')
    elif kind == 'array':
        for idx, item in enumerate(value):
            validate(schema['items'], item, f'{path}[{idx}]')


def point(value):
    return dict(zip(('x', 'y', 'z'), value, strict=True))


def coords(value):
    return [value[axis] for axis in ('x', 'y', 'z')]


def inventory_counts(inventory):
    counts = {}
    for stack in inventory['items']:
        name = stack['name']
        counts[name] = counts.get(name, 0) + stack['count']
    return counts


def stamped():
    return datetime.now(timezone.utc).isoformat()


async def execute(game, name, args):
    if name not in BY_NAME:
        raise HarnessError('unknown_tool', f'Unknown game tool {name}')
    if isinstance(args, dict):
        args = {k: v.removeprefix('minecraft:') if k in ('item', 'weapon', 'fuel') and isinstance(v, str) else v
                for k, v in args.items()}
    validate(BY_NAME[name]['parameters'], args)
    post = game._post
    if name == 'observe':
        return await game._observe()
    if name == 'inspect_inventory':
        return await game._request('GET', '/inventory')
    if name == 'recover_drops':
        from .recovery import recover_drops
        return await recover_drops(game, args.get('timeout', 60000))
    if name == 'inspect_block':
        result = await post('/get_block', pos=coords(args['position']))
        return {**result, 'position': point(result['pos'])}
    if name == 'find_blocks':
        found = await post('/find_blocks', types=[args['block']], radius=args['radius'], limit=args['limit'])
        return [{**block, 'position': point(block['pos'])} for block in found['blocks']]
    if name == 'navigate':
        options = {key: value for key, value in args.items() if key != 'position'}
        result = await post('/move_to', **args['position'], range=1, **options)
        return {**result, 'position': point(result['pos'])}
    if name == 'collect_blocks':
        return await collect(post, args)
    if name == 'dig_block':
        options = {key: value for key, value in args.items() if key != 'position'}
        return await post('/dig', pos=coords(args['position']), **options)
    if name == 'query_recipe':
        return await post('/query_recipe', **args)
    if name == 'craft':
        result = await post('/craft', **args)
        return {**result, 'item': result.get('crafted', args['item']), 'produced': result['gained']}
    if name in ('place_block', 'place_nearby'):
        body = {'item': args['item']}
        if name == 'place_block':
            body['pos'] = [coordinate + offset for coordinate, offset in zip(coords(args['reference_position']), FACES[args['face']])]
        result = await post('/place', **body)
        return {**result, 'position': point(result['pos'])}
    if name == 'equip':
        return await post('/equip', **args)
    if name == 'use_item':
        if 'entity_id' in args and 'position' in args:
            raise HarnessError('invalid_arguments', 'Choose either entity_id or position')
        body = {key: value for key, value in args.items() if key not in ('entity_id', 'position')}
        if 'entity_id' in args:
            body['target'] = {'entity_id': args['entity_id']}
        elif 'position' in args:
            body['target'] = {'pos': coords(args['position'])}
        return await post('/use_item', **body)
    if name == 'interact':
        return await post('/interact', pos=coords(args['position']))
    if name == 'attack_entity':
        return await post('/attack', **args)
    if name == 'ranged_attack':
        return await post('/shoot', **args)
    if name == 'ranged_attack_at':
        options = {key: value for key, value in args.items() if key != 'position'}
        return await post('/shoot', pos=coords(args['position']), **options)
    if name == 'smelt':
        return await smelt(game, args)
    target = {'pos': coords(args['position'])}
    if name == 'inspect_container':
        result = await post('/window/view', target=target)
    else:
        section = args.get('section', 'storage')
        operation = {'op': 'put', 'to': section} if args['direction'] == 'deposit' else {'op': 'take', 'from': section}
        result = await post('/window/act', target=target, ops=[{**operation, 'item': args['item'], 'count': args['count']}])
    return {**result, 'position': args['position']}


# Common ores and stone drop items with a different name. Other blocks use their own name.
DROP_ITEMS = {
    'stone': ('cobblestone', 'stone'), 'deepslate': ('cobbled_deepslate', 'deepslate'),
    'grass_block': ('dirt', 'grass_block'), 'gravel': ('gravel', 'flint'),
    **{prefix + ore + '_ore': (drop, prefix + ore + '_ore')
       for prefix in ('', 'deepslate_') for ore, drop in {
           'iron': 'raw_iron', 'copper': 'raw_copper', 'gold': 'raw_gold', 'coal': 'coal',
           'diamond': 'diamond', 'emerald': 'emerald', 'lapis': 'lapis_lazuli', 'redstone': 'redstone',
       }.items()},
}


MINING_AIR = {
    'air', 'cave_air', 'void_air', 'short_grass', 'tall_grass', 'fern', 'large_fern',
    'snow', 'moss_carpet', 'leaf_litter', 'dead_bush', 'torch', 'wall_torch', 'dandelion', 'poppy',
}
MINING_FLUIDS = {'water', 'lava', 'flowing_water', 'flowing_lava', 'bubble_column',
                 'kelp', 'kelp_plant', 'seagrass', 'tall_seagrass', 'powder_snow'}
MINING_FALLING = {'sand', 'red_sand', 'gravel'}
MINING_FACES = ((0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, -1, 0))
DRY_COLLECT_STONE_BLOCKS = {'stone', 'cobblestone', 'deepslate', 'cobbled_deepslate'}


def unsafe_mining_block(block):
    return (not block or not block.get('name') or block['name'] in MINING_FLUIDS
            or (block.get('properties') or {}).get('waterlogged') in (True, 'true'))


async def dry_mining_face(inspect, position, *, require_air=True, check_above_two=True, forbid_falling_above=False):
    x, y, z = position
    exposed = False
    for dx, dy, dz in MINING_FACES:
        block = await inspect((x + dx, y + dy, z + dz))
        if unsafe_mining_block(block):
            return False
        if forbid_falling_above and dy > 0 and block['name'] in MINING_FALLING:
            return False
        exposed |= block['name'] in MINING_AIR
    if check_above_two:
        above2 = await inspect((x, y + 2, z))
        if above2 is not None and unsafe_mining_block(above2):
            return False
    return exposed or not require_air


async def collect(post, args):
    block = args['block'].removeprefix('minecraft:')
    drops = DROP_ITEMS.get(block, (block,))
    gained, dug, failures, failed_columns = {}, 0, [], set()
    warnings = []

    def remember_warnings(result):
        for warning in result.get('warnings', []):
            if warning not in warnings:
                warnings.append(warning)

    def progress():
        return {'gained': dict(gained), 'blocks_dug': dug,
                **({'warnings': list(warnings)} if warnings else {}),
                **({'candidate_failures': list(failures)} if failures else {})}

    try:
        found = await post('/find_blocks', types=[block], radius=args['radius'], limit=32, for_collection=True)
    except HarnessError as error:
        error.details = {**getattr(error, 'details', {}), **progress()}
        raise
    remember_warnings(found)
    if not found['blocks']:
        error = HarnessError('no_candidates', 'No exposed candidates found for this registry block name in the search radius')
        error.details = progress()
        raise error
    def candidates():
        # Defer other heights in a blocked column until the other approaches have been tried.
        deferred = []
        for candidate in found['blocks']:
            x, _, z = candidate['pos']
            if (x, z) in failed_columns:
                deferred.append(candidate)
            else:
                yield candidate
        yield from deferred

    async def inspect(position):
        try:
            return await post('/get_block', pos=list(position))
        except HarnessError as error:
            if error.code == 'not_loaded':
                return None
            raise

    for candidate in candidates():
        cpos = candidate['pos']
        if block in DRY_COLLECT_STONE_BLOCKS:
            if (candidate.get('properties') or {}).get('waterlogged') in (True, 'true'):
                continue
            if not await dry_mining_face(inspect, cpos, require_air=True, check_above_two=True):
                continue
        try:
            result = await post('/dig', pos=cpos, collect=True, collection_target=block)
        except HarnessError as error:
            partial = getattr(error, 'details', {})
            remember_warnings(partial)
            partial = {key: value for key, value in partial.items() if key != 'warnings'}
            if partial.get('dug') == block:
                dug += 1
                for item, amount in partial.get('gained', {}).items():
                    gained[item] = gained.get(item, 0) + amount
            # The HTTP scheduler confirms a failed search has settled and its
            # partial route was cleared. Budget expiry/cancellation must still stop.
            search_timeout = (error.code == 'timeout' and partial.get('timeout_kind') == 'path_search'
                              and partial.get('action_status') == 'failed')
            recoverable = error.code in {
                'path_not_found', 'out_of_reach', 'target_too_far', 'goal_not_reached',
                'nothing_to_dig', 'undiggable', 'not_loaded', 'unsafe_dig',
                'dig_unconfirmed', 'protected_region',
            } or search_timeout or (error.code == 'effect_unconfirmed' and partial.get('incomplete_stage') == 'pickup')
            if isinstance(error, TransportError) or partial.get('interrupted_by') or not recoverable:
                error.details = {**partial, **progress()}
                raise
            failures.append({'position': point(candidate['pos']), 'code': error.code,
                             'message': str(error), 'details': partial})
            if not partial.get('dug') and (error.code in ('path_not_found', 'out_of_reach', 'target_too_far', 'goal_not_reached') or search_timeout):
                failed_columns.add((cpos[0], cpos[2]))
        else:
            dug += 1
            remember_warnings(result)
            for item, count in result['gained'].items():
                gained[item] = gained.get(item, 0) + count
        if sum(gained.get(item, 0) for item in drops) >= args['count']:
            return {'block': block, **progress()}
    error = HarnessError('insufficient_drops', 'Candidate budget exhausted before collecting the requested drops')
    error.details = progress()
    raise error


async def smelt(game, args):
    target = {'pos': coords(args['furnace_position'])}
    count = args['count']
    fuel_count = args.get('fuel_count', 1)
    post = game._post
    window = await post('/window/view', target=target)
    if window['window'] != 'furnace' or any(window['sections'].get(section) for section in ('input', 'fuel', 'output')):
        raise HarnessError('furnace_unavailable', 'Smelting requires an empty furnace')
    await post('/window/act', target=target, ops=[
        {'op': 'put', 'item': args['item'], 'count': count, 'to': 'input'},
        {'op': 'put', 'item': args['fuel'], 'count': fuel_count, 'to': 'fuel'},
    ])
    deadline = time.monotonic() + 10 * count + 15
    try:
        while time.monotonic() < deadline:
            window = await post('/window/view', target=target)
            output = window['sections']['output']
            if output and output[0]['count'] >= count:
                item = output[0]['name']
                await post('/window/act', target=target, ops=[{'op': 'take', 'from': 'output', 'item': item, 'count': count}])
                return {'item': item, 'produced': count, 'furnace_position': args['furnace_position']}
            await game.wait_action(2)
        raise HarnessError('timeout', 'Furnace did not produce the requested output before the deadline')
    except HarnessError as error:
        error.details = {**getattr(error, 'details', {}), 'furnace_position': args['furnace_position'],
                         'confirmed_input_placed': {args['item']: count}, 'confirmed_fuel_placed': {args['fuel']: fuel_count}}
        raise
