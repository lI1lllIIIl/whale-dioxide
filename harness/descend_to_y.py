"""Descend to an exact feet-block height and stop."""

from .game_tools import coords, point
from .mining import confirm_landing, cut_section, equip_pick, feet, mine_at
from .runner import HarnessError


async def descend_to_y(game, args):
    target = args['target_y']
    direction = args.get('direction', 'north')
    pos = await feet(game)
    if pos[1] < target:
        raise HarnessError('below_target', f'Already below target Y={target} at {pos[1]}.')
    if pos[1] > target:
        await equip_pick(game, iron=False)
    steps = 0
    pickups = []
    while pos[1] > target:
        direction, r = await cut_section(game, direction, True, min(8, pos[1] - target))
        steps += r['steps_completed']
        landed = await feet(game)
        if landed[1] != pos[1] - r['steps_completed']:
            raise HarnessError(
                'unexpected_height', f'Stair receipt and observed feet Y disagree at {landed}.'
            )
        if r.get('stopped') == 'iron_exposed':
            next_step = tuple(coords(r['protected_landing']))
            if await mine_at(game, coords(r['ore_position']), r['ore'], landed, pickups, protected_landing=next_step):
                steps += 1
                landed = next_step
        pos = landed
    pos = await confirm_landing(game, target)
    return {
        'stopped': 'target_y',
        'position': point(pos),
        'steps_completed': steps,
        'direction': direction,
        'pickups': pickups,
    }
