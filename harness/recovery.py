"""Bounded death-drop retrieval using only observed Agent API state."""
import asyncio
import math
import time

from .game_tools import inventory_counts, point
from .runner import HarnessError, TransportError


async def recover_drops(game, timeout=60000):
    try:
        async with asyncio.timeout(timeout/1000):
            return await _recover_drops(game, timeout)
    except TimeoutError:
        await game._post('/stop')
        raise HarnessError('timeout', 'Death-drop recovery time budget exhausted') from None


async def _recover_drops(game, timeout):
    deadline = time.monotonic() + timeout / 1000
    status = await game._ready()
    death = status.get('last_death')
    if not death:
        raise HarnessError('no_death_location', 'No recorded death location; observe before choosing a recovery route')
    if not death.get('dimension'):
        raise HarnessError('unknown_death_dimension', 'The game did not record the death dimension')
    if death['dimension'] != status['dimension']:
        raise HarnessError('wrong_dimension', 'Death drops are in another dimension; no cross-dimension route is known')
    before = inventory_counts(await game._request('GET', '/inventory'))
    expected = death.get('items')
    attempts, recovered = [], {}

    def remaining_ms():
        return max(0, int((deadline-time.monotonic())*1000))

    async def refresh():
        current = inventory_counts(await game._request('GET', '/inventory'))
        recovered.update({name: count-before.get(name, 0) for name, count in current.items()
                          if count > before.get(name, 0)})

    def result(reason):
        missing = ({name: max(0, count-before.get(name, 0)-recovered.get(name, 0))
                    for name, count in expected.items()} if expected is not None else None)
        return dict(death_position=point(death['pos']), dimension=death['dimension'],
                    recovered=dict(recovered), missing=missing, attempts=attempts,
                    complete=None if missing is None else not any(missing.values()), reason=reason)

    async def move(**target):
        if not remaining_ms():
            return
        try:
            await game._post('/move_to', **target, timeout=min(15000, remaining_ms()))
        except TransportError:
            raise
        except HarnessError as error:
            await refresh()
            attempts.append(dict(target=target, error=dict(code=error.code, message=str(error))))
            if error.code in ('interrupted', 'death') or getattr(error, 'details', {}).get('interrupted_by'):
                error.details = {**getattr(error, 'details', {}), **result('interrupted')}
                raise
        else:
            attempts.append(dict(target=target, reached=True))
            await refresh()

    if result('already_held')['complete']:
        return result('already_held')
    # A death position is not necessarily a standable cell. Travel in xz and
    # then follow currently observed item entities, never a guessed block y.
    if math.dist(status['pos'][::2], death['pos'][::2]) > 4 and remaining_ms():
        await move(x=math.floor(death['pos'][0]), z=math.floor(death['pos'][2]), range=2)
        if result('inventory_confirmed')['complete']:
            return result('inventory_confirmed')
    attempted = set()
    while remaining_ms():
        current = await game._request('GET', '/status')
        if current.get('last_death') != death or not current.get('alive'):
            issue = HarnessError('interrupted', 'Another death ended drop recovery')
            issue.details = {**result('interrupted'), 'interrupted_by': 'death'}
            raise issue
        scan = await game._post('/get_entities', radius=64, types=['item'])
        candidates = [item for item in scan['entities'] if item['id'] not in attempted
                      and math.dist(item['pos'], death['pos']) <= 16]
        if not candidates:
            return result('no_observed_drops')
        target = min(candidates, key=lambda item: math.dist(item['pos'], current['pos']))
        attempted.add(target['id'])
        previous_gains = sum(recovered.values())
        await move(entity_id=target['id'], range=0)
        # Entering the goal is not proof of pickup; require an inventory delta.
        until = min(deadline, time.monotonic()+2)
        while time.monotonic() < until:
            await refresh()
            if result('inventory_confirmed')['complete']:
                return result('inventory_confirmed')
            if expected is None and sum(recovered.values()) > previous_gains:
                break  # Rescan the remaining observed drops; lost totals are unknown.
            await game.wait_action(min(.1, max(0, until-time.monotonic())))
        if len(attempted) >= 16:
            return result('candidate_budget')
    return result('time_budget')
