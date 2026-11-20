"""Run the distilled native Interrupt policy on the current Minecraft bot."""
import asyncio
import json
import time
import zlib

from .runner import HarnessError, Mode


async def run_native_interrupt(game, manager, world, log):
    identity = manager.active_context()
    source = Mode(identity['source'])
    seed = zlib.crc32((world + str(identity['id'])).encode())
    await game._post('/ticks/start', seed=seed)
    started = time.monotonic()
    try:
        while True:
            await asyncio.sleep(0.25)
            await manager.poll()
            tick = await game._post('/ticks/status')
            if tick['error']:
                raise RuntimeError(tick['error'])
            if tick['dead'] or time.monotonic() - started >= 90:
                reason = 'interrupt_death' if tick['dead'] else 'interrupt_budget_expired'
                if tick['dead']:
                    manager.grant_replan_grace(45.)
                return Mode.THINKING, json.dumps(dict(kind='interrupt_return', source=source.value,
                                                      reason=reason, report=tick))
            if tick['ticks'] and manager.clock() - manager.last_event >= manager.quiet_seconds:
                observation = await game.observe()
                try:
                    return manager.exit(source, json.dumps(tick), observation)
                except HarnessError as error:
                    if error.code != 'interrupt_not_quiet':
                        raise
    finally:
        evidence = await game._post('/ticks/stop')
        log('native_interrupt_ticks', dict(**evidence, interrupt_id=identity['id'], seed=seed))
