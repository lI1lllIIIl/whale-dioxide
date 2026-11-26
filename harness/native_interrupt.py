"""Run the distilled native Interrupt policy on the current Minecraft bot."""
import asyncio
import json
import zlib

from .runner import HarnessError, Mode


async def run_native_interrupt(game, manager, world, log):
    identity = manager.active_context()
    source = Mode(identity['source'])
    seed = zlib.crc32((world + str(identity['id'])).encode())
    caps = await game._post('/ticks/start', seed=seed, kill_entity_ids=identity['kill_entity_ids'])
    if caps.get('targets_not_visible'):
        return manager.exit(source, json.dumps(caps), await game.observe(), native_reason='target_not_visible_at_entry')
    if caps.get('targets_unsupported') and not caps.get('defending'):
        return manager.exit(source, json.dumps(caps), await game.observe(),
                            native_reason='targets_unsupported_by_checkpoint')
    try:
        while True:
            await asyncio.sleep(0.25)
            await manager.poll()
            tick = await game._post('/ticks/status')
            if tick['error']:
                raise RuntimeError(tick['error'])
            if tick['dead']:
                manager.grant_replan_grace(45.)
                return Mode.THINKING, json.dumps(dict(kind='interrupt_return', source=source.value,
                                                      reason='interrupt_death', report=tick))
            if tick.get('handoff_at_ms') is not None:
                reason = (tick.get('failed_hunt') or {}).get('reason', 'policy_handoff')
                return manager.exit(source, json.dumps(tick), await game.observe(), native_reason=reason)
            if not caps.get('can_handoff') and tick['ticks'] and manager.clock() - manager.last_event >= manager.quiet_seconds:
                observation = await game.observe()
                try:
                    reason = 'targets_unsupported_by_checkpoint' if caps.get('targets_unsupported') else None
                    result = manager.exit(source, json.dumps(tick), observation, native_reason=reason)
                except HarnessError as error:
                    if error.code != 'interrupt_not_quiet':
                        raise
                    continue
                stopped = await game._post('/ticks/stop', if_safe=True)
                if stopped['handoff_at_ms'] is not None and not stopped['dead']:
                    return result
    finally:
        evidence = await game._post('/ticks/stop')
        log('native_interrupt_ticks', dict(**evidence, interrupt_id=identity['id'], seed=seed))
