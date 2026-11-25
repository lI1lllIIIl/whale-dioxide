"""Collect raw iron along a player-excavated staircase and horizontal gallery."""

from .game_skills import ORES
from .game_tools import coords, point
from .mining import cut_section, equip_pick, feet, mine_at
from .runner import HarnessError, TransportError

_LAST_LEAD = {}


def _steer_heading(stand, target_pos, fallback):
    dx = target_pos[0] - stand[0]
    dz = target_pos[2] - stand[2]
    if dx == 0 and dz == 0:
        return fallback
    if abs(dx) >= abs(dz):
        return 'east' if dx > 0 else 'west'
    return 'south' if dz > 0 else 'north'


async def scan_face(game, stand):
    hits = []
    leads = []
    for ore in ORES:
        result = await game._post('/find_blocks', types=[ore], radius=16, limit=12)
        for b in result.get('blocks') or ():
            x, y, z = b['pos']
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
    steps = scans = 0
    pickups = []

    def progress():
        return {
            'raw_iron_mined': sum(p['raw_iron'] for p in pickups),
            'pickups': pickups,
            'target_count': count,
            'steps_completed': steps,
            'scan_pairs': scans,
            'position': point(pos),
            'direction': direction,
        }

    pos = await feet(game)
    if pos[1] < target:
        raise HarnessError(
            'below_target', f'At Y={pos[1]}; choose this level or return to the requested mining level.'
        )
    await equip_pick(game, iron=True)
    try:
        while sum(p['raw_iron'] for p in pickups) < count:
            _LAST_LEAD.pop(id(game), None)
            hits = await scan_face(game, pos)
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
                        not in ('liquid_at_cut', 'out_of_reach', 'path_not_found', 'nothing_to_dig')
                        or getattr(error, 'details', {}).get('dug')
                        or await feet(game) != pos
                    ):
                        raise
                else:
                    mined = True
                    break
            if mined:
                continue
            if steps == budget:
                raise HarnessError(
                    'step_budget', 'Excavation step budget reached before the requested iron count.'
                )
            # After each completed section the starting pick may have broken.
            # A gallery cannot yield raw iron until a harvestable pick is available.
            if steps:
                await equip_pick(game, iron=True)
            descent = pos[1] > target
            if lead is not None and (pos[1] <= target + 12 or lead[1] >= pos[1] - 4):
                direction = _steer_heading(pos, lead, direction)
                if lead[1] < pos[1] and lead[1] >= -8 and pos[1] <= target + 12:
                    descent = True
                    n = min(4, budget - steps, pos[1] - lead[1])
                else:
                    n = min(4, budget - steps, pos[1] - target if descent else 4)
            else:
                n = min(4, budget - steps, pos[1] - target if descent else 4)
            try:
                direction, r = await cut_section(game, direction, descent, n)
            except HarnessError as error:
                partial = getattr(error, 'details', {}) or {}
                if 'last_completed_position' in partial:
                    steps += partial['steps_completed']
                    pos = tuple(coords(partial['last_completed_position']))
                    direction = partial.get('direction', direction)
                raise
            steps += r['steps_completed']
            landed = await feet(game)
            if landed[1] != pos[1] - int(descent) * r['steps_completed']:
                raise HarnessError(
                    'unexpected_height', f'Cut receipt and observed feet Y disagree at {landed}.'
                )
            pos = landed
            if r.get('stopped') == 'iron_exposed':
                next_step = tuple(coords(r['protected_landing']))
                if await mine_at(game, coords(r['ore_position']), r['ore'], pos, pickups, protected_landing=next_step):
                    steps += 1
                    pos = next_step
    except HarnessError as error:
        error.details = {**(getattr(error, 'details', {}) or {}), 'mining': progress()}
        raise
    result = progress()
    result['stopped'] = 'iron_collected'
    return result
