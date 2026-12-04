import time
"""Collect raw iron along a player-excavated staircase and anti-backtrack fishbone gallery."""

from .game_skills import ORES
from .game_tools import coords, point
from .mining import cut_section, equip_pick, feet, mine_at
from .runner import HarnessError, TransportError

_LAST_LEAD = {}
SIDE_HEADINGS = {
    'north': ('east', 'west'),
    'south': ('west', 'east'),
    'east': ('south', 'north'),
    'west': ('north', 'south'),
}


def _steer_heading(stand, target_pos, fallback):
    dx = target_pos[0] - stand[0]
    dz = target_pos[2] - stand[2]
    if dx == 0 and dz == 0:
        return fallback
    if abs(dx) >= abs(dz):
        return 'east' if dx > 0 else 'west'
    return 'south' if dz > 0 else 'north'


async def scan_face(game, stand, skip_positions=None):
    hits = []
    leads = []
    ores = ORES
    if stand[1] >= 24:
        ores = tuple(o for o in ORES if o != 'deepslate_iron_ore')
    elif stand[1] <= -20:
        ores = tuple(o for o in ORES if o != 'iron_ore')
    for ore in ores:
        result = await game._post('/find_blocks', types=[ore], radius=16, limit=12)
        for b in result.get('blocks') or ():
            pt = tuple(b['pos'])
            if skip_positions and pt in skip_positions:
                continue
            x, y, z = pt
            # Mine from the supported working face. Never quarry the floor under the bot.
            dx, dy, dz = x - stand[0], y - stand[1], z - stand[2]
            if (dx, dz) == (0, 0) and dy < 0:
                continue
            distance_squared = dx * dx + (dy - 1) ** 2 + dz * dz
            if distance_squared <= 9 and dy >= -1:
                hits.append((distance_squared, tuple(b['pos']), ore))
            elif -16 <= y <= stand[1] + 6:
                leads.append((distance_squared, tuple(b['pos'])))
    _LAST_LEAD[id(game)] = min(leads)[1] if leads else None
    return sorted(hits)


async def mine_iron(game, args):
    target = args.get('target_y', 16)
    count = args.get('count', 16)
    budget = args.get('max_steps', 128)
    direction = args.get('direction', 'north')
    raw_avoid = args.get('_avoid_cells')
    avoid_cells = {tuple(int(c) for c in pt) for pt in raw_avoid} if raw_avoid else set()
    use_avoid = raw_avoid is not None
    steps = scans = level_segments = 0
    bypass_streak = 0
    pickups = []
    unreachable_ores = set()
    blocked_exposed_dirs = {}

    def progress():
        out = {
            'raw_iron_mined': sum(p['raw_iron'] for p in pickups),
            'pickups': pickups,
            'target_count': count,
            'steps_completed': steps,
            'scan_pairs': scans,
            'position': point(pos),
            'direction': direction,
        }
        if use_avoid:
            out['visited_cells'] = [list(c) for c in sorted(avoid_cells, key=lambda c: abs(c[0] - pos[0]) + abs(c[1] - pos[1]) + abs(c[2] - pos[2]))[:400]]
        return out

    pos = await feet(game)
    avoid_cells.add(pos)
    if pos[1] < target:
        raise HarnessError(
            'below_target', f'At Y={pos[1]}; choose this level or return to the requested mining level.'
        )
    picked = await equip_pick(game, iron=True, prefer_cheapest=True)
    tunnel_pick = picked if isinstance(picked, str) and picked else None
    try:
        max_wall_seconds = float(args.get('max_wall_seconds', 150.0))
        mine_started = time.monotonic()
        while sum(p['raw_iron'] for p in pickups) < count:
            if (time.monotonic() - mine_started) >= max_wall_seconds:
                if sum(p['raw_iron'] for p in pickups) > 0:
                    break
                raise HarnessError(
                    'step_budget', 'Excavation wall-clock budget reached before the requested iron count.'
                )
            _LAST_LEAD.pop(id(game), None)
            hits = await scan_face(game, pos, skip_positions=unreachable_ores)
            lead = _LAST_LEAD.pop(id(game), None)
            scans += 1
            mined = False
            for _, at, ore in hits:
                try:
                    await mine_at(game, at, ore, pos, pickups)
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
                    unreachable_ores.add(tuple(at))
                else:
                    mined = True
                    break
            if mined:
                continue
            if steps == budget:
                raise HarnessError(
                    'step_budget', 'Excavation step budget reached before the requested iron count.'
                )
            if steps:
                picked = await equip_pick(game, iron=True, prefer_cheapest=True)
                tunnel_pick = picked if isinstance(picked, str) and picked else None
            descent = pos[1] > target
            cut_dir = direction
            if lead is not None and (pos[1] <= target + 12 or lead[1] >= pos[1] - 4):
                cut_dir = _steer_heading(pos, lead, direction)
                if lead[1] < pos[1] and lead[1] >= -8 and pos[1] <= target + 12:
                    descent = True
                    n = min(4, budget - steps, pos[1] - lead[1])
                else:
                    n = min(4, budget - steps, pos[1] - target if descent else 4)
            else:
                if not descent:
                    level_segments += 1
                    if level_segments % 4 == 0:
                        sides = SIDE_HEADINGS[direction]
                        cut_dir = sides[(level_segments // 4) % 2]
                n = min(4, budget - steps, pos[1] - target if descent else 4)
            blocked_here = blocked_exposed_dirs.get(pos)
            if blocked_here and cut_dir in blocked_here:
                alt_dir = next((h for h in ('north', 'east', 'south', 'west') if h not in blocked_here), None)
                if alt_dir is None:
                    raise HarnessError('route_blocked', f'All four headings at {pos} have liquid-backed or unreachable iron.')
                cut_dir = alt_dir
            used_descent = descent
            try:
                if use_avoid:
                    direction, r = await cut_section(game, cut_dir, descent, n, avoid_cells=avoid_cells, dig_tool=tunnel_pick)
                else:
                    direction, r = await cut_section(game, cut_dir, descent, n, dig_tool=tunnel_pick)
            except HarnessError as error:
                _atts = (getattr(error, 'details', {}) or {}).get('attempts') or ()
                _only_no_blocks = bool(_atts) and all(
                    isinstance(a, dict) and a.get('reason') == 'no_building_blocks' for a in _atts
                )
                if error.code == 'route_blocked' and not descent and use_avoid and avoid_cells and not _only_no_blocks:
                    # Level iron gallery dead-end turnaround (prevents world-04 route_blocked loop when caves block 3 headings)
                    try:
                        direction, r = await cut_section(
                            game, cut_dir, False, n, avoid_cells=set(), allow_revisit=True, dig_tool=tunnel_pick,
                        )
                    except HarnessError:
                        raise error
                elif error.code == 'route_blocked' and descent and bypass_streak < 3 and not _only_no_blocks:
                    # Cliff edge / cave / aquifer blocked all 4 downward cuts: bypass horizontally into fresh rock!
                    bypass_streak += 1
                    used_descent = False
                    bypass_n = min(6, budget - steps)
                    if use_avoid:
                        direction, r = await cut_section(
                            game, cut_dir, False, bypass_n, avoid_cells=avoid_cells, allow_revisit=False, dig_tool=tunnel_pick,
                        )
                    else:
                        direction, r = await cut_section(game, cut_dir, False, bypass_n, dig_tool=tunnel_pick)
                else:
                    partial = getattr(error, 'details', {}) or {}
                    if 'last_completed_position' in partial:
                        steps += partial['steps_completed']
                        pos = tuple(coords(partial['last_completed_position']))
                        avoid_cells.add(pos)
                        direction = partial.get('direction', direction)
                    raise
            else:
                if used_descent and r.get('steps_completed', 0) > 0:
                    bypass_streak = 0
            steps += r['steps_completed']
            landed = await feet(game)
            avoid_cells.add(landed)
            if landed[1] != pos[1] - int(used_descent) * r['steps_completed']:
                raise HarnessError(
                    'unexpected_height', f'Cut receipt and observed feet Y disagree at {landed}.'
                )
            pos = landed
            if r.get('stopped') == 'iron_exposed':
                next_step = tuple(coords(r['protected_landing']))
                ore_pt = tuple(coords(r['ore_position']))
                try:
                    stepped_in = await mine_at(game, ore_pt, r['ore'], pos, pickups, protected_landing=next_step)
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
                    # Wave-42 (W42-1A): Water/lava-backed exposed iron (e.g. w04 [70, 4, 8]) must NOT abort mine_iron!
                    # Blacklist this ore + heading at pos and rotate to a dry solid heading instead.
                    unreachable_ores.add(ore_pt)
                    avoid_cells.add(next_step)
                    bset = blocked_exposed_dirs.setdefault(pos, set())
                    bset.add(direction)
                    direction = next((h for h in ('north', 'east', 'south', 'west') if h not in bset), SIDE_HEADINGS[direction][0])
                    continue
                if stepped_in:
                    steps += 1
                    pos = next_step
                    avoid_cells.add(pos)
    except HarnessError as error:
        error.details = {**(getattr(error, 'details', {}) or {}), 'mining': progress()}
        raise
    result = progress()
    result['stopped'] = 'iron_collected'
    return result
