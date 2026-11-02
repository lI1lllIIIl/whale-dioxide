import { setTimeout as delay } from 'node:timers/promises'
import type { Position } from '../contracts.ts'
import { ActionError } from '../runtime/errors.ts'

export type CombatTarget = { id: number; name: string; position: Position; attackable: boolean }
export type CombatPort = {
  target(): CombatTarget | null
  player(): { position: Position; health: number }
  inReachAndVisible(): boolean
  look(): Promise<void>
  hit(): void
  follow(): void
  stop(): void
  listen(dead: () => void, hurt: () => void): () => void
}
const distance = (a: Position, b: Position) => Math.hypot(a.x-b.x, a.y-b.y, a.z-b.z)
export const attackableCategory = (category: string | undefined) => ['Hostile mobs', 'Passive mobs'].includes(category ?? '')

// One bounded melee operation; the outer Scheduler owns its timeout/cancellation.
// A gone/unloaded entity is never evidence of a kill. Hurt events are observations,
// not damage attribution, since another entity could have caused them.
export async function meleeAttack(port: CombatPort, leash: number, minHealth: number, signal: AbortSignal,
  clock = () => performance.now(), pause = (signal: AbortSignal) => delay(50, undefined, { signal })) {
  signal.throwIfAborted()
  const origin = { ...port.player().position }
  const initial = port.target()
  if (!initial?.attackable) throw new ActionError('invalid_target', 'Choose a nearby non-player living mob from observe')
  let dead = false, hurt = 0, attacks = 0, chasing = false, lastAttack = -Infinity
  const release = port.listen(() => { dead = true }, () => { hurt++ })
  const check = () => {
    signal.throwIfAborted()
    if (port.player().health <= minHealth) throw new ActionError('combat_low_health', 'Combat stopped at the health floor; retreat or recover', { health: port.player().health, min_health: minHealth })
    if (dead) return null
    const target = port.target()
    if (!target || target.id !== initial.id || !target.attackable) throw new ActionError('target_lost', 'Target disappeared or became invalid; death was not confirmed')
    if (distance(target.position, origin) > leash || distance(port.player().position, origin) > leash) throw new ActionError('combat_leash', 'Combat left the bounded chase area')
    return target
  }
  try {
    while (check()) {
      if (port.inReachAndVisible()) {
        if (chasing) { port.stop(); chasing = false }
        if (clock() - lastAttack >= 1250) {
          await port.look()
          if (!check()) break
          if (port.inReachAndVisible()) { port.hit(); attacks++; lastAttack = clock() }
        }
      } else if (!chasing) { port.follow(); chasing = true }
      await pause(signal)
    }
    return { target_id: initial.id, target_name: initial.name, death_confirmed: true, attacks_sent: attacks, hurt_events_observed: hurt }
  } catch (error) {
    if (error instanceof ActionError) error.details = { ...(typeof error.details === 'object' ? error.details : {}),
      target_id: initial.id, attacks_sent: attacks, hurt_events_observed: hurt, death_confirmed: dead }
    throw error
  } finally { release(); port.stop() }
}
