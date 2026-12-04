"""Scripted descent, iron mining, and deep diamond mining using checked cuts."""

import math

from .game_skills import AIR, ORES, check_cut_liquids, confirm_landing, excavate
from .game_tools import FACES, inventory_counts, point
from .hybrid_skills import PICKAXES
from .runner import HarnessError, TransportError

DIAMOND_PICKAXES = ('netherite_pickaxe', 'diamond_pickaxe', 'iron_pickaxe')

COVER_MATERIALS = (
    'dirt',
    'cobblestone',
    'stone',
    'cobbled_deepslate',
    'deepslate',
    'andesite',
    'granite',
    'diorite',
    'tuff',
)
HEADINGS = ('north', 'east', 'south', 'west')
BRANCHABLE = {
    'unsupported_floor',
    'open_passage',
    'blocked_cut',
    'liquid_at_cut',
    'no_building_blocks',
    'no_support',
    'no_reference_block',
    'path_not_found',
    'blocked_by_self',
    'cover_unconfirmed',
    'unsafe_dig',
    'nothing_to_dig',
    'dig_unconfirmed',
    'unsafe_route',
}


async def feet(game):
    return tuple(map(math.floor, (await game._request('GET', '/status'))['pos']))


async def return_to_landing(game, landing):
    if await feet(game) != landing:
        await game._post('/move_to', pos=list(landing), range=0)
    if await confirm_landing(game, landing[1]) != landing:
        raise HarnessError('step_incomplete', f'Could not return to the supported landing at {landing}.')


async def equip_tunnel_pick(game, *, prefer_iron=False):
    """Wave-40 (P1-2): In deepslate (Y<=0), use iron_pickaxe when holding >=2 iron_pickaxe or diamond_pickaxe (+53% faster),
    always keeping the final iron_pickaxe strictly reserved for diamond ore when stone_pickaxe is available!"""
    stock = inventory_counts(await game._request('GET', '/inventory'))
    if prefer_iron and (stock.get('iron_pickaxe', 0) >= 2 or (stock.get('iron_pickaxe', 0) >= 1 and stock.get('diamond_pickaxe', 0) >= 1)):
        order = ('iron_pickaxe', 'stone_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe')
    else:
        order = ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe')
    for pick in order:
        if stock.get(pick, 0):
            await game._post('/equip', item=pick, slot='hand')
            return pick
    raise HarnessError('need_pickaxe', 'A stone or better pickaxe is needed to tunnel.')


async def equip_pick(game, iron, *, diamond=False, prefer_cheapest=False):
    stock = inventory_counts(await game._request('GET', '/inventory'))
    if diamond:
        picks = DIAMOND_PICKAXES
        msg = 'Diamond ore requires an iron or better pickaxe.'
    elif prefer_cheapest:
        picks = ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe') if iron else (
            'wooden_pickaxe', 'stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe'
        )
        msg = 'Iron requires a stone or better pickaxe.' if iron else 'A pickaxe is needed to descend.'
    else:
        picks = [p for p in PICKAXES if not iron or p != 'wooden_pickaxe']
        msg = 'Iron requires a stone or better pickaxe.' if iron else 'A pickaxe is needed to descend.'
    pick = next((p for p in picks if stock.get(p, 0)), None)
    if not pick:
        raise HarnessError('need_pickaxe', msg)
    await game._post('/equip', item=pick, slot='hand')
    return pick


async def cover_opening(game, x, y, z, direction, descending, column):
    """Close exposed faces from the supported approach before entering the next cell."""
    dx, _, dz = FACES[direction]
    landing = (x - dx, y + int(descending), z - dz)
    sides = [(x + dz, z - dx), (x - dz, z + dx)]

    async def block(at):
        return (await game._post('/get_block', pos=list(at)))['name']

    force_roof = bool(column.get('_cleared_falling'))
    # On open dry hillside/surface (solid floor below, open sky above), don't waste blocks walling open sky.
    top2 = column[y + 2] if y + 2 in column else await block((x, y + 2, z))
    if not force_roof:
        if column[y - 1] not in AIR and top2 in AIR and await block((x, y + 3, z)) in AIR:
            return
        exposed = column[y - 1] in AIR or all(column[h] in AIR for h in (y, y + 1))
        side_feet = [await block((sx, y, sz)) for sx, sz in sides]
        if not exposed and not any(b in AIR for b in side_feet):
            if top2 in AIR:  # open sky at the start of the staircase
                return
            side_heads = [await block((sx, y + 1, sz)) for sx, sz in sides]
            if not any(b in AIR for b in side_heads):
                return
    stock = inventory_counts(await game._request('GET', '/inventory'))
    # Wave-42 (W42-2): NEVER bridge out over a deep cavern drop (>=2 air blocks below floor)! Raising unsupported_floor
    # (in BRANCHABLE) while still on solid rock forces cut_section to turn 90/180 deg back into solid stone walls
    # (which mine +2..3 cobble/step) instead of stranding the bot on an open-air skybridge tip (w01/w03)!
    if column[y - 1] in AIR:
        if await block((x, y - 2, z)) in AIR:
            raise HarnessError(
                'unsupported_floor',
                f'Refusing to bridge across deep cavern drop below {(x, y - 1, z)}; turn into solid rock.',
            )
        if sum(stock.get(m, 0) for m in COVER_MATERIALS) < 12:
            raise HarnessError(
                'no_building_blocks',
                'Low building blocks (<12) before open-air crossing; replenish on solid rock first.',
            )

    async def fill(at):
        material = await block(at)
        if material in ('water', 'lava'):
            raise HarnessError('liquid_at_cut', f'Liquid at {at}')
        if material not in AIR:
            return
        item = next((name for name in COVER_MATERIALS if stock.get(name, 0)), None)
        if item is None:
            raise HarnessError('no_building_blocks', 'No dirt or stone remains to protect this crossing.')
        for attempt in range(2):
            try:
                await game._post('/place', item=item, pos=list(at))
            except TransportError:
                raise
            except HarnessError as error:
                if error.code == 'blocked_by_self' and attempt == 0 and await feet(game) != landing:
                    await return_to_landing(game, landing)
                    continue
                # Mineflayer also reports an explicit refusal when the server sends air back.
                refused = error.code == 'execution_error' and str(error).startswith('Server refused to place ')
                if error.code != 'effect_unconfirmed' and not refused:
                    raise
            if await block(at) != item:
                raise HarnessError('cover_unconfirmed', f'Cover not confirmed at {at}')
            break
        stock[item] -= 1

    scaffold = None
    if column[y - 1] in AIR:
        if descending and await block((x, y, z)) in AIR:
            # Hang a temporary toe from the visible end of the previous stair. Its side
            # stays reachable while we place the floor one block below it.
            await fill((x, y, z))
            scaffold = await block((x, y, z))
        await fill((x, y - 1, z))
    roof = y + 2 + int(descending)
    for sx, sz in sides:
        try:
            await fill((sx, y, sz))
        except HarnessError as error:
            if error.code not in ('no_support', 'path_not_found'):
                raise
            await fill((sx, y - 1, sz))
            await fill((sx, y, sz))
        for h in range(y + 1, roof):
            await fill((sx, h, sz))
    if await block((x, roof, z)) in AIR:
        sx, sz = sides[0]
        await fill((sx, roof, sz))
        await fill((x, roof, z))
    await return_to_landing(game, landing)
    if scaffold:
        await check_cut_liquids(game, (x, y, z))
        if scaffold in ('dirt', 'sand', 'red_sand', 'gravel'):
            scaf_tool = 'hand'
        else:
            scaf_tool = next((p for p in ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe') if stock.get(p, 0)), None)
        scaf_opts = {'tool': scaf_tool} if scaf_tool else {}
        await game._post('/dig', pos=[x, y, z], collection_target=scaffold, collect=False, **scaf_opts)


OPPOSITE_HEADING = {'north': 'south', 'south': 'north', 'east': 'west', 'west': 'east'}


async def cut_section(game, direction, descending, steps, *, ores=ORES, avoid_cells=None, allow_revisit=True, dig_tool=None):
    start = HEADINGS.index(direction)
    attempts = []
    origin = await feet(game)
    ordered = list(HEADINGS[start:] + HEADINGS[:start])
    # Always prefer forward & perpendicular headings over immediate 180-degree backtrack.
    opp = OPPOSITE_HEADING.get(direction)
    if opp in ordered:
        ordered = [h for h in ordered if h != opp] + [opp]
    if avoid_cells:
        fresh, revisit = [], []
        for h in ordered:
            dx, _, dz = FACES[h]
            nxt = (origin[0] + dx, origin[1] - int(descending), origin[2] + dz)
            (revisit if nxt in avoid_cells else fresh).append(h)
        ordered = fresh if not allow_revisit else (fresh + revisit)
    for heading in ordered:
        try:
            receipt = await excavate(
                game,
                'dig_staircase' if descending else 'dig_tunnel',
                {'direction': heading, 'steps': steps},
                protect=cover_opening,
                ores=ores,
                dig_tool=dig_tool,
            )
            if avoid_cells is not None:
                done = int(receipt.get('steps_completed', 0))
                dx, _, dz = FACES[heading]
                avoid_cells.add(origin)
                for k in range(1, done + 1):
                    avoid_cells.add((origin[0] + dx * k, origin[1] - int(descending) * k, origin[2] + dz * k))
            return heading, receipt
        except TransportError:
            raise
        except HarnessError as e:
            details = getattr(e, 'details', {}) or {}
            if e.code not in BRANCHABLE:
                e.details = {**details, 'direction': heading}
                raise
            attempts.append({'direction': heading, 'reason': e.code,
                             **{k: details[k] for k in ('block', 'position') if k in details}})
            last = details.get('last_completed_position', point(origin))
            await return_to_landing(game, tuple(last[k] for k in ('x', 'y', 'z')))
            done = details.get('steps_completed', 0)
            if done:
                if avoid_cells is not None:
                    dx, _, dz = FACES[heading]
                    avoid_cells.add(origin)
                    for k in range(1, int(done) + 1):
                        avoid_cells.add((origin[0] + dx * k, origin[1] - int(descending) * k, origin[2] + dz * k))
                return heading, {'steps_completed': done, 'stopped': e.code}
    e = HarnessError('route_blocked', 'All four headings are blocked at this landing.')
    e.details = {'attempts': attempts}
    raise e


async def mine_ore_at(game, pos, ore, drop_item, stand, pickups, *, require_diamond_pick=False, protected_landing=None):
    await check_cut_liquids(game, pos)
    pick = await equip_pick(game, iron=True, diamond=require_diamond_pick, prefer_cheapest=not require_diamond_pick)
    dig_opts = {'tool': pick} if isinstance(pick, str) and pick else {}
    try:
        mined = await game._post('/dig', pos=list(pos), collection_target=ore, collect=True, **dig_opts)
    except HarnessError as error:
        receipt = getattr(error, 'details', {}) or {}
        if receipt.get('dug') == ore and (gained := receipt.get('gained', {}).get(drop_item, 0)):
            pickups.append({'ore': ore, 'position': point(pos), drop_item: gained})
        raise
    if mined['dug'] != ore:
        raise HarnessError('ore_changed', f'Expected {ore} at {pos}, dug {mined["dug"]}')
    gained = mined['gained'].get(drop_item, 0)
    if not gained:
        # 1.3.21 sweep: if ore drop rolled 1-4 blocks away, step onto the item entity before failing.
        try:
            entities = await game._request('GET', '/get_entities')
            items = entities if isinstance(entities, list) else (entities.get('entities') if isinstance(entities, dict) else [])
            for ent in items or ():
                if not isinstance(ent, dict) or ent.get('type') not in ('item', 'object', 'drop', 'other'):
                    continue
                iname = str(ent.get('item') or ent.get('item_name') or ent.get('name') or '').removeprefix('minecraft:').lower()
                dname = str(ent.get('displayName') or '').lower()
                if (iname == drop_item or drop_item in dname or (iname == 'item' and ent.get('dist', 99) <= 4.5)) and ent.get('id') is not None:
                    before_cnt = inventory_counts(await game._request('GET', '/inventory')).get(drop_item, 0)
                    await game._post('/move_to', entity_id=int(ent['id']), range=0.5, timeout=2500)
                    after_cnt = inventory_counts(await game._request('GET', '/inventory')).get(drop_item, 0)
                    gained = max(0, after_cnt - before_cnt)
                    if gained:
                        break
            if not gained:
                # Wave-43 (W43-4B): Most unconfirmed diamond/iron drops sit right inside the dug ore pocket `pos`!
                # If floor directly below `pos` is solid (not air/lava/water), step briefly onto `pos` to sweep it!
                below_ore = (await game._post('/get_block', pos=[pos[0], pos[1] - 1, pos[2]])).get('name', '')
                if below_ore and below_ore not in AIR and below_ore not in ('lava', 'flowing_lava', 'water', 'flowing_water'):
                    before_cnt = inventory_counts(await game._request('GET', '/inventory')).get(drop_item, 0)
                    await game._post('/move_to', pos=list(pos), range=0.8, timeout=2000)
                    after_cnt = inventory_counts(await game._request('GET', '/inventory')).get(drop_item, 0)
                    gained = max(0, after_cnt - before_cnt)
        except Exception:
            pass
    if not gained:
        # Non-fatal: do not abort an entire mining trip if one ore drop rolled away; continue vein/tunnel.
        pickups.append({'ore': ore, 'position': point(pos), drop_item: 0, 'unconfirmed': True})
    else:
        pickups.append({'ore': ore, 'position': point(pos), drop_item: gained})
    # Pickup can finish the step itself. Accept only the exact protected cell on the ground.
    current = await feet(game)
    if protected_landing is not None and current == protected_landing:
        if await confirm_landing(game, protected_landing[1]) == protected_landing:
            return True
    if current != stand:
        await game._post('/move_to', pos=list(stand), range=0)
        if await feet(game) != stand:
            raise HarnessError('step_incomplete', 'Could not return to the mining face after pickup.')
    return False


async def mine_at(game, pos, ore, stand, pickups, *, protected_landing=None):
    return await mine_ore_at(
        game, pos, ore, 'raw_iron', stand, pickups,
        require_diamond_pick=False, protected_landing=protected_landing,
    )
