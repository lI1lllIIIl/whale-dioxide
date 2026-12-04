"""On-demand game guides and bounded excavation over the standard Agent API."""
import asyncio
FALLING_BLOCKS = frozenset(('sand', 'red_sand', 'gravel'))
import math
from pathlib import Path

from .game_tools import FACES, POSITION, choices, coords, integer, point, tool, validate
from .local_map import SOIL, STONE
from .runner import HarnessError, TransportError

GUIDES = Path(__file__).resolve().parents[1] / 'configs/harness/skills'
MINING_GUIDE_ALIASES = {'iron_mining', 'mining_survey', 'cave_passage'}
AIR = {'air', 'cave_air', 'void_air'}
FLOOR = STONE | (SOIL - {'mud', 'farmland', 'dirt_path'}) | {
    'bedrock', 'sandstone', 'red_sandstone', 'dripstone_block', 'gravel', 'sand', 'red_sand',
    'snow_block', 'calcite', 'terracotta', 'podzol', 'rooted_dirt', 'moss_block', 'clay', 'packed_ice'}
ORES = ('iron_ore', 'deepslate_iron_ore')
DIRECTIONS = choices('north', 'east', 'south', 'west')
CUTS = {
    'dig_staircase': tool('dig_staircase', 'Excavate a walkable descending stair in the chosen direction. Advance one block forward and one down per step. Stops at an opening, hazard or iron ore.',
                          direction=DIRECTIONS, steps=integer(1, 8)),
    'dig_tunnel': tool('dig_tunnel', 'Excavate and advance through one level section up to four blocks long, one block wide and two blocks high. Stops at an opening, hazard or iron ore.',
                       direction=DIRECTIONS, steps=integer(1, 4)),
}


def guides():
    return {path.stem: path for path in sorted(GUIDES.glob('*.md'))}


def canonical_guide(name):
    return 'mining' if name in MINING_GUIDE_ALIASES else name


def read_guide(name, files):
    name = canonical_guide(name)
    if name not in files:
        raise HarnessError('unknown_guide', f'Available guides: {", ".join(files)}')
    return files[name].read_text().strip()


READ_SKILL = tool('read_skill', 'Read a game guide by its catalog name. Omit guide to list the available guides.',
                  required=[], guide={'type': 'string'})


DESCEND = tool('descend_to_y', 'Descend a walkable, protected staircase to the requested feet-block Y and stop there. Optional initial heading.',
               required=['target_y'], target_y=POSITION['properties']['y'], direction=DIRECTIONS)
MINE_IRON = tool('mine_iron', 'Search both iron ores, descend to the working Y, then excavate a level gallery and collect raw iron. Defaults: Y=16, 16 new raw iron, 128 steps. Returns confirmed pickups and stopping reason.',
                 required=[], target_y=POSITION['properties']['y'], count=integer(1, 64),
                 max_steps=integer(1, 512), direction=DIRECTIONS)

GAME_SKILL_TOOLS = [READ_SKILL, *CUTS.values(), DESCEND, MINE_IRON]


async def check_cut_liquids(game, pos):
    x, y, z = pos
    for dx, dy, dz in FACES.values():
        at = [x+dx, y+dy, z+dz]
        adjacent = await game._post('/get_block', pos=at)
        if adjacent['name'] in ('water', 'lava') or adjacent.get('properties', {}).get('waterlogged') is True:
            error = HarnessError('liquid_at_cut', f"liquid_at_cut at {at}: {adjacent['name']}")
            error.details = dict(position=point(at), block=adjacent['name'])
            raise error


async def execute_game_skill(game, name, args):
    if name == 'drop_item':
        if not isinstance(args, dict) or not isinstance(args.get('item'), str):
            raise HarnessError('invalid_arguments', 'drop_item requires string item')
        body = {'item': args['item'].removeprefix('minecraft:')}
        if 'count' in args:
            body['count'] = int(args['count'])
        if 'all' in args:
            body['all'] = bool(args['all'])
        return await game._post('/drop', **body)
    if name == 'interact_with_item':
        if not isinstance(args, dict) or not isinstance(args.get('position'), dict) or not isinstance(args.get('item'), str):
            raise HarnessError('invalid_arguments', 'interact_with_item requires position and string item')
        return await game._post(
            '/interact',
            pos=coords(args['position']),
            item=args['item'].removeprefix('minecraft:'),
        )
    if name == 'navigate_1321':
        if not isinstance(args, dict):
            raise HarnessError('invalid_arguments', 'navigate_1321 requires dict args')
        body = {}
        if 'entity_id' in args:
            body['entity_id'] = int(args['entity_id'])
            body['range'] = float(args.get('range', 0.5))
        elif isinstance(args.get('position'), dict):
            pos = args['position']
            body.update({k: pos[k] for k in ('x', 'y', 'z') if k in pos})
            body['range'] = float(args.get('range', 1))
        else:
            raise HarnessError('invalid_arguments', 'navigate_1321 requires entity_id or position')
        for k in ('allow_partial', 'timeout', 'stop_on', 'allow_water'):
            if k in args:
                body[k] = args[k]
        result = await game._post('/move_to', **body)
        return {**result, 'position': point(result['pos'])} if isinstance(result, dict) and 'pos' in result else result
    if name == 'attack_1321':
        if not isinstance(args, dict) or 'entity_id' not in args:
            raise HarnessError('invalid_arguments', 'attack_1321 requires entity_id')
        body = {'entity_id': int(args['entity_id'])}
        for k in ('weapon', 'max_hits', 'chase', 'feedback', 'timeout', 'stop_on'):
            if k in args:
                body[k] = args[k].removeprefix('minecraft:') if k == 'weapon' and isinstance(args[k], str) else args[k]
        return await game._post('/attack', **body)
    if name == 'mine_diamonds_step':
        from .mine_diamonds import mine_diamonds_step
        return await mine_diamonds_step(game, args or {})
    if name == 'read_skill':
        validate(READ_SKILL['parameters'], args)
        files = guides()
        guide = args.get('guide')
        if guide is None:
            return {'guides': list(files)}
        return {'guide': guide, 'text': read_guide(guide, files)}

    if name == DESCEND['name']:
        from .descend_to_y import descend_to_y
        validate(DESCEND['parameters'], args)
        return await descend_to_y(game, args)
    if name == MINE_IRON['name']:
        from .mine_iron import mine_iron
        avoid = args.get('_avoid_cells') if isinstance(args, dict) else None
        clean_args = {k: v for k, v in (args or {}).items() if k != '_avoid_cells'}
        validate(MINE_IRON['parameters'], clean_args)
        if avoid is not None:
            clean_args['_avoid_cells'] = avoid
        return await mine_iron(game, clean_args)
    if name not in CUTS:
        raise HarnessError('unknown_tool', f'Unknown game tool {name}')
    dig_tool = None
    use_protect = False
    if isinstance(args, dict) and ('tool' in args or 'protected' in args):
        args = dict(args)
        raw_tool = args.pop('tool', None)
        if isinstance(raw_tool, str) and raw_tool.strip():
            dig_tool = raw_tool.removeprefix('minecraft:')
        use_protect = bool(args.pop('protected', False))
    validate(CUTS[name]['parameters'], args)
    protect_fn = None
    if use_protect:
        from .mining import cover_opening
        protect_fn = cover_opening
    return await excavate(game, name, args, protect=protect_fn, dig_tool=dig_tool)


async def confirm_landing(game, y):
    # The movement receipt can arrive one physics tick before the player settles.
    for _ in range(12):
        status = await game._request('GET', '/status')
        pos = tuple(map(math.floor, status['pos']))
        if status['on_ground'] and pos[1] == y:
            return pos
        if pos[1] < y:
            break
        await asyncio.sleep(0.05)
    raise HarnessError('unsupported_landing', f'Could not confirm a grounded landing at Y={y}.')


SOFT_HAND_BLOCKS = frozenset((
    'dirt', 'grass_block', 'podzol', 'coarse_dirt', 'rooted_dirt', 'mud', 'mycelium',
    'sand', 'red_sand', 'gravel', 'snow', 'snow_block', 'clay', 'soul_sand', 'soul_soil',
))
_FALLBACK_TUNNEL_PICKS = ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe')


async def cut_block(game, pos, block, *, clear_falling, landing_y, dig_tool=None, active_tool_ref=None):
    async def dig(at, name):
        await check_cut_liquids(game, at)
        chosen = active_tool_ref[0] if active_tool_ref is not None else dig_tool
        eff_tool = None
        if chosen is not None:
            eff_tool = 'hand' if name in SOFT_HAND_BLOCKS else chosen
        dig_opts = {'tool': eff_tool} if eff_tool else {}
        try:
            await game._post('/dig', pos=at, collection_target=name, collect=False, **dig_opts)
        except HarnessError as err:
            if err.code != 'missing_item' or not eff_tool or eff_tool == 'hand':
                raise
            # Selected tunnel pickaxe broke mid-segment: seamlessly step to next carried pickaxe or signal need_pickaxe.
            from .game_tools import inventory_counts
            stock = inventory_counts(await game._request('GET', '/inventory'))
            replacement = next((p for p in _FALLBACK_TUNNEL_PICKS if p != eff_tool and stock.get(p, 0) > 0), None)
            if not replacement:
                raise HarnessError('need_pickaxe', f'Tool {eff_tool} exhausted mid-cut and no backup pickaxe remains.')
            if active_tool_ref is not None:
                active_tool_ref[0] = replacement
            await game._post('/dig', pos=at, collection_target=name, collect=False, tool=replacement)

    try:
        await dig(pos, block)
        return 1
    except TransportError:
        raise
    except HarnessError as error:
        if error.code == 'nothing_to_dig':
            return 0
        warnings = getattr(error, 'details', {}).get('warnings', ())
        x, y, z = pos
        if not (clear_falling and error.code == 'unsafe_dig' and any(
            w.get('position') == point((x, y + 1, z)) and 'fall if its support is mined' in w['message']
            for w in warnings
        )):
            raise
        # Only remove a stack whose top we can reach from the stair, top first.
        falling = []
        for h in range(y + 1, landing_y + 6):
            at = [x, h, z]
            name = (await game._post('/get_block', pos=at))['name']
            if name not in ('sand', 'red_sand', 'gravel'):
                break
            if h > landing_y + 4:
                raise
            falling.append((at, name))
        if not falling:
            raise
    for at, name in reversed(falling):
        await dig(at, name)
    await dig(pos, block)
    return len(falling) + 1


async def excavate(game, name, args, *, protect=None, ores=ORES, dig_tool=None):
    status = await game._request('GET', '/status')
    x, y, z = map(math.floor, status['pos'])
    dx, _, dz = FACES[args['direction']]
    descent = int(name == 'dig_staircase')
    completed = 0
    dug = 0
    active_tool_ref = [dig_tool]

    def stop(reason, where, block):
        error = HarnessError(reason, f'{reason} at {where}: {block}')
        error.details = dict(position=point(where), block=block)
        raise error

    # Check support and both ends of the clearance before opening this column.
    # Descending needs one extra block of clearance at the previous head height.
    try:
        for _ in range(args['steps']):
            nx, ny, nz = x + dx, y - descent, z + dz
            column = {}
            for h in range(ny - 1, y + 2):
                column[h] = (await game._post('/get_block', pos=[nx, h, nz]))['name']
            floor = column[ny - 1]
            needs_floor = floor in AIR and protect is not None
            if not needs_floor and floor not in FLOOR and not floor.endswith('_ore'):
                stop('unsupported_floor', [nx, ny - 1, nz], floor)
            if not protect and all(column[h] in AIR for h in (ny, ny + 1)):
                stop('open_passage', [nx, ny, nz], column[ny])

            async def seal():
                await protect(game, nx, ny, nz, args['direction'], bool(descent), column)
                if needs_floor:
                    actual = (await game._post('/get_block', pos=[nx, ny - 1, nz]))['name']
                    if actual not in FLOOR and not actual.endswith('_ore'):
                        stop('unsupported_floor', [nx, ny - 1, nz], actual)

            # Clear upper blocks first, then lower blocks. Support a solid toe over a void before digging it.
            seal_before_toe = needs_floor and column[ny] not in AIR
            cleared_falling = False
            for h in range(y + 1, ny - 1, -1):
                pos = [nx, h, nz]
                block = column[h]
                if block in ores:
                    # The pickup can move the bot to the ore before we resume this cut.
                    if protect:
                        await seal()
                    stop_tag = 'iron_exposed' if ores == ORES else 'ore_exposed'
                    result = dict(stopped=stop_tag, ore=block, ore_position=point(pos),
                                  steps_completed=completed, blocks_dug=dug, last_completed_position=point([x, y, z]))
                    if protect:
                        result['protected_landing'] = point((nx, ny, nz))
                    return result
                if block in AIR:
                    continue
                if block in ('water', 'lava', 'bedrock'):
                    stop('blocked_cut', pos, block)
                if block in FALLING_BLOCKS:
                    cleared_falling = True
                if seal_before_toe and h == ny:
                    await seal()
                cut_count = await cut_block(
                    game, pos, block, clear_falling=protect is not None, landing_y=y,
                    dig_tool=active_tool_ref[0], active_tool_ref=active_tool_ref,
                )
                dug += cut_count
                if cut_count > 1:
                    cleared_falling = True
            # Check for falling blocks (gravel/sand) collapsing from above; loop-dig top-to-bottom until settled.
            ceiling = (await game._post('/get_block', pos=[nx, y + 2, nz]))['name']
            if ceiling in FALLING_BLOCKS:
                cleared_falling = True
            if cleared_falling:
                settled_clean = False
                for _ in range(12):
                    dug_falling = False
                    for h in range(y + 1, ny - 1, -1):
                        cur_name = (await game._post('/get_block', pos=[nx, h, nz]))['name']
                        if cur_name in ('water', 'lava', 'bedrock'):
                            stop('blocked_cut', [nx, h, nz], cur_name)
                        if cur_name in FALLING_BLOCKS:
                            await check_cut_liquids(game, [nx, h, nz])
                            f_opts = {'tool': 'hand'} if active_tool_ref[0] is not None else {}
                            await game._post('/dig', pos=[nx, h, nz], collection_target=cur_name, collect=False, **f_opts)
                            dug += 1
                            dug_falling = True
                            settled_clean = False
                    if dug_falling:
                        await asyncio.sleep(0.35)
                        continue
                    ceiling = (await game._post('/get_block', pos=[nx, y + 2, nz]))['name']
                    if ceiling in ('water', 'lava'):
                        break
                    if ceiling in FALLING_BLOCKS:
                        if settled_clean:
                            await check_cut_liquids(game, [nx, y + 2, nz])
                            f_opts = {'tool': 'hand'} if active_tool_ref[0] is not None else {}
                            await game._post('/dig', pos=[nx, y + 2, nz], collection_target=ceiling, collect=False, **f_opts)
                            dug += 1
                            settled_clean = False
                        else:
                            settled_clean = True
                        await asyncio.sleep(0.35)
                        continue
                    if settled_clean:
                        break
                    settled_clean = True
                    await asyncio.sleep(0.35)
                else:
                    stop('blocked_cut', [nx, ny, nz], 'gravel')
                column['_cleared_falling'] = True
            if protect and (not seal_before_toe or cleared_falling):
                await seal()
            dest = [nx, ny, nz]
            move = await game._post('/move_to', pos=dest, range=0)
            if 'distance_to_target' in move:
                reached = move['distance_to_target'] == 0
            else:
                mpos = move.get('pos')
                in_dest = (
                    isinstance(mpos, list) and len(mpos) == 3
                    and math.floor(mpos[0]) == nx and math.floor(mpos[2]) == nz and abs(mpos[1] - ny) <= 0.6
                )
                dist = move.get('dist')
                reached = in_dest or (isinstance(dist, (int, float)) and dist <= 0.75)
            if not reached:
                stop('step_incomplete', dest, 'destination not reached')
            if protect and await confirm_landing(game, ny) != (nx, ny, nz):
                stop('step_incomplete', dest, 'grounded feet outside the destination')
            completed += 1
            x, y, z = nx, ny, nz
    except TransportError:
        raise
    except HarnessError as error:
        error.details = {**(getattr(error, 'details', {}) or {}),
                         'steps_completed': completed, 'blocks_dug': dug,
                         'last_completed_position': point([x, y, z])}
        raise
    return dict(steps_completed=completed, blocks_dug=dug, position=point([x, y, z]))
