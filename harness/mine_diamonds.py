"""Bounded deep-descent and Y=-54 fishbone diamond mining using liquid-checked cuts."""

from .game_tools import coords, inventory_counts, point
from .mining import HEADINGS, cut_section, equip_pick, equip_tunnel_pick, feet, mine_ore_at
from .runner import HarnessError, TransportError

DIAMOND_ORES = ('diamond_ore', 'deepslate_diamond_ore')
SIDE_HEADINGS = {
    'north': ('east', 'west'),
    'south': ('west', 'east'),
    'east': ('south', 'north'),
    'west': ('north', 'south'),
}
_LAST_DIAMOND_LEAD = {}


def _steer_heading(stand, target_pos, fallback):
    dx = target_pos[0] - stand[0]
    dz = target_pos[2] - stand[2]
    if dx == 0 and dz == 0:
        return fallback
    if abs(dx) >= abs(dz):
        return 'east' if dx > 0 else 'west'
    return 'south' if dz > 0 else 'north'


async def scan_diamond_face(game, stand, skip_positions=None):
    hits = []
    leads = []
    for ore in DIAMOND_ORES:
        result = await game._post('/find_blocks', types=[ore], radius=14, limit=12)
        for b in result.get('blocks') or ():
            pt = tuple(b['pos'])
            if skip_positions and pt in skip_positions:
                continue
            x, y, z = pt
            dx, dy, dz = x - stand[0], y - stand[1], z - stand[2]
            # Never quarry the floor directly under the player's feet.
            if (dx, dz) == (0, 0) and dy < 0:
                continue
            distance_squared = dx * dx + (dy - 1) ** 2 + dz * dz
            if distance_squared <= 9 and dy >= -1:
                hits.append((distance_squared, tuple(b['pos']), ore))
            elif -58 <= y <= stand[1] + 4:
                leads.append((distance_squared, tuple(b['pos'])))
    _LAST_DIAMOND_LEAD[id(game)] = min(leads)[1] if leads else None
    return sorted(hits)


async def _diamond_count(game):
    return inventory_counts(await game._request('GET', '/inventory')).get('diamond', 0)


async def mine_diamonds_step(game, args):
    """Execute one bounded segment of liquid-checked descent to Y=-54 or fishbone diamond mining."""
    target_y = max(-58, min(-32, int(args.get('target_y', -54))))
    target_diamonds = max(1, int(args.get('target_diamonds', 4)))
    budget = max(1, min(32, int(args.get('max_steps', 12))))
    direction = args.get('direction', 'north')
    if direction not in HEADINGS:
        direction = 'north'
    segment = int(args.get('segment', 0))
    raw_avoid = args.get('_avoid_cells')
    avoid_cells = {tuple(int(c) for c in pt) for pt in raw_avoid} if raw_avoid else set()

    steps = 0
    pickups = []
    unreachable_ores = set()
    blocked_exposed_dirs = {}
    pos = await feet(game)
    avoid_cells.add(pos)
    bypass_streak = 0
    revisit_turnarounds = 0
    start_pos = pos
    await equip_pick(game, iron=True, diamond=True)

    def progress(stopped='segment_done', cur_dir=direction):
        return {
            'diamonds_mined': sum(p.get('diamond', 0) for p in pickups),
            'pickups': pickups,
            'steps_completed': steps,
            'position': point(pos),
            'direction': cur_dir,
            'reached_target_y': pos[1] <= target_y,
            'stopped': stopped,
            'visited_cells': [list(c) for c in sorted(avoid_cells, key=lambda c: abs(c[0] - pos[0]) + abs(c[1] - pos[1]) + abs(c[2] - pos[2]))[:400]],
        }

    if await _diamond_count(game) >= target_diamonds:
        out = progress('target_reached')
        out['diamonds_in_inv'] = await _diamond_count(game)
        return out

    # Fishbone pattern at Y=-54: every 3rd segment pokes a perpendicular side branch (alternating left/right).
    active_dir = direction
    if pos[1] <= target_y and segment > 0 and segment % 3 == 2:
        sides = SIDE_HEADINGS[direction]
        active_dir = sides[(segment // 3) % 2]

    try:
        while steps < budget:
            if await _diamond_count(game) >= target_diamonds:
                out = progress('target_reached', active_dir)
                out['diamonds_in_inv'] = await _diamond_count(game)
                return out

            _LAST_DIAMOND_LEAD.pop(id(game), None)
            hits = await scan_diamond_face(game, pos, skip_positions=unreachable_ores)
            lead = _LAST_DIAMOND_LEAD.pop(id(game), None)
            mined = False
            for _, at, ore in hits:
                try:
                    await mine_ore_at(game, at, ore, 'diamond', pos, pickups, require_diamond_pick=True)
                except TransportError:
                    raise
                except HarnessError as error:
                    if (
                        error.code not in ('liquid_at_cut', 'out_of_reach', 'path_not_found', 'nothing_to_dig', 'unsafe_route')
                        or getattr(error, 'details', {}).get('dug')
                        or await feet(game) != pos
                    ):
                        raise
                    unreachable_ores.add(tuple(at))
                else:
                    mined = True
                    break
            if mined:
                continue

            # Always verify we still hold an iron+ pickaxe for diamonds, then pick fast deepslate tunnel pick when >=2 iron_pickaxe!
            await equip_pick(game, iron=True, diamond=True)
            picked = await equip_tunnel_pick(game, prefer_iron=(pos[1] <= 0))
            tunnel_pick = picked if isinstance(picked, str) and picked else None
            descending = pos[1] > target_y
            if lead is not None:
                active_dir = _steer_heading(pos, lead, active_dir)
                if lead[1] < pos[1] and lead[1] >= -58:
                    descending = True
                    n = min(4, budget - steps, pos[1] - lead[1])
                else:
                    n = min(4, budget - steps, pos[1] - target_y if descending else 4)
            else:
                n = min(4, budget - steps, pos[1] - target_y if descending else 4)
            if n <= 0:
                break
            blocked_here = blocked_exposed_dirs.get(pos)
            if blocked_here and active_dir in blocked_here:
                alt_dir = next((h for h in ('north', 'east', 'south', 'west') if h not in blocked_here), None)
                if alt_dir is None:
                    raise HarnessError('route_blocked', f'All four headings at {pos} have liquid-backed or unreachable diamond ore.')
                active_dir = alt_dir
            pos_before = pos
            used_descent = descending
            try:
                active_dir, receipt = await cut_section(
                    game, active_dir, descending, n,
                    ores=DIAMOND_ORES, avoid_cells=avoid_cells, allow_revisit=False, dig_tool=tunnel_pick,
                )
            except HarnessError as error:
                if lead is not None:
                    unreachable_ores.add(tuple(lead))
                if error.code == 'route_blocked' and not descending and avoid_cells and revisit_turnarounds < 1:
                    # Wave-24C: Allow at most ONE dead-end turnaround per segment (never ping-pong back and forth!)
                    revisit_turnarounds += 1
                    try:
                        active_dir, receipt = await cut_section(
                            game, active_dir, False, n,
                            ores=DIAMOND_ORES, avoid_cells=set(), allow_revisit=True, dig_tool=tunnel_pick,
                        )
                    except HarnessError:
                        raise error
                elif error.code == 'route_blocked' and descending:
                    # Hazard/aquifer below all 4 descending headings: bypass horizontally into UNVISITED rock only (never ping-pong!).
                    bypass_streak += 1
                    if bypass_streak > 3:
                        raise HarnessError('stagnant_descent', f'Unable to resume descent past aquifer/cave near {pos}.')
                    used_descent = False
                    bypass_n = min(6, budget - steps)
                    try:
                        active_dir, receipt = await cut_section(
                            game, active_dir, False, bypass_n,
                            ores=DIAMOND_ORES, avoid_cells=avoid_cells, allow_revisit=False, dig_tool=tunnel_pick,
                        )
                    except HarnessError as bypass_err:
                        if bypass_err.code == 'route_blocked':
                            raise HarnessError('stagnant_descent', f'All fresh horizontal bypass headings blocked near {pos}.')
                        raise
                else:
                    partial = getattr(error, 'details', {}) or {}
                    if 'last_completed_position' in partial:
                        steps += partial['steps_completed']
                        pos = tuple(coords(partial['last_completed_position']))
                        avoid_cells.add(pos)
                        active_dir = partial.get('direction', active_dir)
                    raise
            else:
                if used_descent and receipt.get('steps_completed', 0) > 0:
                    bypass_streak = 0

            done_now = int(receipt.get('steps_completed', 0))
            steps += done_now
            landed = await feet(game)
            avoid_cells.add(landed)
            if descending and landed[1] < -58:
                pos = landed
                break
            pos = landed
            if done_now > 0 and landed == pos_before:
                raise HarnessError('stagnant_descent', f'Zero net displacement after cut at {landed}.')
            if receipt.get('stopped') == 'ore_exposed':
                next_step = tuple(coords(receipt['protected_landing']))
                ore_pt = tuple(coords(receipt['ore_position']))
                try:
                    stepped_in = await mine_ore_at(
                        game, ore_pt, receipt['ore'], 'diamond',
                        pos, pickups, require_diamond_pick=True, protected_landing=next_step,
                    )
                except TransportError:
                    raise
                except HarnessError as error:
                    if (
                        error.code
                        not in ('liquid_at_cut', 'out_of_reach', 'path_not_found', 'nothing_to_dig', 'unsafe_route')
                        or getattr(error, 'details', {}).get('dug')
                        or await feet(game) != pos
                    ):
                        raise
                    unreachable_ores.add(ore_pt)
                    avoid_cells.add(next_step)
                    bset = blocked_exposed_dirs.setdefault(pos, set())
                    bset.add(active_dir)
                    active_dir = next((h for h in ('north', 'east', 'south', 'west') if h not in bset), active_dir)
                    continue
                if stepped_in:
                    steps += 1
                    pos = next_step
            elif receipt.get('steps_completed', 0) == 0:
                break
    except HarnessError as error:
        error.details = {**(getattr(error, 'details', {}) or {}), 'mining': progress(error.code, active_dir)}
        raise

    if pos[1] <= target_y + 2 and steps >= 4 and pos == start_pos and not pickups:
        raise HarnessError('stagnant_descent', f'Horizontal diamond cut made zero net displacement at {pos}.')
    out = progress('target_reached' if await _diamond_count(game) >= target_diamonds else 'segment_done', active_dir)
    out['diamonds_in_inv'] = await _diamond_count(game)
    return out
