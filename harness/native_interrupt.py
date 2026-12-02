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
    entered = manager.clock()
    try:
        while True:
            await asyncio.sleep(0.25)
            await manager.poll()
            tick = await game._post('/ticks/status')
            if tick['error']:
                raise RuntimeError(tick['error'])
            if tick['dead']:
                manager.consecutive_interrupt_deaths = getattr(manager, 'consecutive_interrupt_deaths', 0) + 1
                # Breakable 12s grace: gives Thinking room to replan without spam, while interrupts.py breaks grace
                # after 3.5s on hurt with hp <= 10 so bots are never beaten to death during a 40s Thinking generation!
                manager.grant_replan_grace(12., breakable=True)
                return Mode.THINKING, json.dumps(dict(kind='interrupt_return', source=source.value,
                                                      reason='interrupt_death', report=tick))
            if tick.get('handoff_at_ms') is not None:
                manager.consecutive_interrupt_deaths = 0
                reason = (tick.get('failed_hunt') or {}).get('reason', 'policy_handoff')
                return manager.exit(source, json.dumps(tick), await game.observe(), native_reason=reason)
            quiet_s = manager.clock() - manager.last_event
            elapsed_s = manager.clock() - entered
            can_handoff = bool(caps.get('can_handoff'))
            quiet_fallback = (
                (not can_handoff and quiet_s >= manager.quiet_seconds)
                or (can_handoff and (quiet_s >= max(manager.quiet_seconds * 2.5, 20.0) or (elapsed_s >= 45.0 and quiet_s >= 8.0)))
            )
            if tick['ticks'] and quiet_fallback:
                observation = await game.observe()
                try:
                    reason = (
                        'targets_unsupported_by_checkpoint' if caps.get('targets_unsupported')
                        else ('quiet_timeout_fallback' if can_handoff else None)
                    )
                    result = manager.exit(source, json.dumps(tick), observation, native_reason=reason)
                except HarnessError as error:
                    if error.code != 'interrupt_not_quiet':
                        raise
                    continue
                if can_handoff and quiet_s >= 30.0:
                    return result
                stopped = await game._post('/ticks/stop', if_safe=True)
                if stopped.get('handoff_at_ms') is not None and not stopped.get('dead'):
                    return result
    finally:
        evidence = await game._post('/ticks/stop')
        log('native_interrupt_ticks', dict(**evidence, interrupt_id=identity['id'], seed=seed))
