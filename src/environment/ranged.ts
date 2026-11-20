import { setTimeout as delay } from 'node:timers/promises'
import type { Bot } from 'mineflayer'
import { Vec3 } from 'vec3'
import type { Position } from '../contracts.ts'
import { ActionError } from '../runtime/errors.ts'
import type { CombatTarget } from './combat.ts'

export type RangedWeapon = 'bow' | 'crossbow'
const norm = (v: Position) => Math.hypot(v.x, v.y, v.z)
const distance = (a: Position, b: Position) => norm({ x: a.x-b.x, y: a.y-b.y, z: a.z-b.z })
// Air-only discrete arrow model: move, drag .99, gravity .05 per tick.
// Reference constants: github.com/Bactrosaurus/projectile-trajectories. This
// predictor does not model random spread, water or abrupt target acceleration.
function factors(t: number, gravity: number, drag: number) {
  const n = Math.floor(t), fraction = t - n
  if (drag === 1) return { sum: t, drop: gravity * (n * (n - 1) / 2 + fraction * n) }
  const q = drag ** n
  const sum = (1 - q) / (1 - drag) + fraction * q
  return { sum, drop: gravity * (t - sum) / (1 - drag) }
}
export function trajectoryPoint(origin: Position, launch: Position, t: number, gravity = .05, drag = .99): Position {
  const { sum, drop } = factors(t, gravity, drag)
  return { x: origin.x+launch.x*sum, y: origin.y+launch.y*sum-drop, z: origin.z+launch.z*sum }
}
export function arrowSolution(origin: Position, target: Position, velocity: Position, speed: number, gravity = .05, drag = .99) {
  const required = (t: number): Position => {
    const { sum, drop } = factors(t, gravity, drag)
    return { x: (target.x+velocity.x*t-origin.x)/sum,
      y: (target.y+velocity.y*t-origin.y+drop)/sum, z: (target.z+velocity.z*t-origin.z)/sum }
  }
  let low = .01
  for (let high = .1; high <= 40; high += .1) {
    if (norm(required(high)) <= speed) {
      for (let i=0; i<35; i++) {
        const mid = (low+high)/2
        if (norm(required(mid)) > speed) low = mid; else high = mid
      }
      const flightTicks = (low+high)/2, launch = required(flightTicks)
      const path = [origin]
      for (let t=.25; t<flightTicks; t+=.25) path.push(trajectoryPoint(origin, launch, t, gravity, drag))
      path.push(trajectoryPoint(origin, launch, flightTicks, gravity, drag))
      return { launch, flightTicks, path }
    }
    low = high
  }
  throw new ActionError('no_ballistic_solution', 'No short air trajectory reaches this moving target')
}
const vector = (p: Position) => new Vec3(p.x, p.y, p.z)
export function aimProjectile(bot: Bot, target: Bot['entity'], speed: number) {
  const eye = bot.entity.position.offset(0, (bot.entity as typeof bot.entity & { eyeHeight?: number }).eyeHeight ?? 1.62, 0)
  const origin = eye.offset(0, -.1, 0)
  const point = target.position.offset(0, Math.min(target.height*.55, 1), 0)
  const solution = arrowSolution(origin, point, target.velocity, speed)
  for (let i=1; i<solution.path.length; i++) {
    const from = vector(solution.path[i-1]), to = vector(solution.path[i]), delta = to.minus(from), length = delta.norm()
    const block = bot.blockAt(to)
    if (!block) throw new ActionError('unknown_trajectory', 'Projectile arc enters unloaded terrain')
    if (['water', 'lava', 'bubble_column'].includes(block.name)) throw new ActionError('unsupported_medium', 'Air-only trajectory crosses liquid')
    if (length && bot.world.raycast(from, delta.scaled(1/length), length)) throw new ActionError('trajectory_blocked', 'Predicted projectile arc is blocked')
  }
  return { origin, point, solution, lookAt: eye.plus(vector(solution.launch).scaled(4)) }
}

export function crossbowState(nbt: unknown): { charged: boolean; projectiles: string[] } {
  const root = nbt as any
  if (root?.type !== 'compound') return { charged: false, projectiles: [] }
  const list = root.value?.ChargedProjectiles
  return { charged: root.value?.Charged?.value === 1,
    projectiles: list?.type === 'list' && list.value?.type === 'compound' && Array.isArray(list.value.value) ?
      list.value.value.map((entry: any) => entry?.id?.value).filter((id: unknown): id is string => typeof id === 'string') : [] }
}
export type RangedPort = {
  target(): CombatTarget | null
  player(): { position: Position; health: number }
  ticks(): number
  prepare(): void
  loaded(): boolean
  beginUse(): void
  endUse(): void
  cancelUse(): void
  aim(): Promise<number> // Checks the whole predicted arc, returns flight ticks.
  fire(): void
  confirmed(): boolean // Server inventory update, not a local optimistic flag.
  stop(): void
  listen(dead: () => void, hurt: () => void): () => void
}
export async function rangedVolley(port: RangedPort, weapon: RangedWeapon, maxShots: number, maxDistance: number,
  minHealth: number, signal: AbortSignal, clock = () => performance.now(),
  pause = (signal: AbortSignal) => delay(50, undefined, { signal })) {
  signal.throwIfAborted()
  const initial = port.target(), origin = { ...port.player().position }
  if (!initial?.attackable) throw new ActionError('invalid_target', 'Choose a nearby non-player living mob')
  let dead = false, hurt = 0, shots = 0
  const release = port.listen(() => { dead = true }, () => { hurt++ })
  const check = () => {
    signal.throwIfAborted()
    const player = port.player()
    if (player.health <= minHealth) throw new ActionError('combat_low_health', 'Ranged combat reached its health floor')
    if (dead) return false
    const target = port.target()
    if (!target || target.id !== initial.id || !target.attackable) throw new ActionError('target_lost', 'Disappearance is not confirmed death')
    if (distance(player.position, origin) > 1) throw new ActionError('ranged_moving', 'Shooter moved; stop and re-aim')
    const range = distance(player.position, target.position)
    if (range > maxDistance) throw new ActionError('ranged_out_of_range', 'Target left the configured range')
    if (range < 3) throw new ActionError('ranged_too_close', 'Target is too close; retreat or use melee')
    return true
  }
  const wait = async (predicate: () => boolean, timeout: number) => {
    const start = clock()
    while (!predicate()) {
      if (!check()) return false
      if (clock()-start >= timeout) throw new ActionError('effect_unconfirmed', 'Weapon state did not update before its deadline')
      await pause(signal)
    }
    return check()
  }
  try {
    port.stop()
    while (shots < maxShots && check()) {
      port.prepare()
      if (weapon === 'bow') {
        port.beginUse()
        const startTick = port.ticks()
        if (!await wait(() => port.ticks()-startTick >= 22, 5000)) break
      } else if (!port.loaded()) {
        port.beginUse()
        const startTick = port.ticks()
        if (!await wait(() => port.ticks()-startTick >= 28, 5000)) break
        port.endUse() // Crossbow loads on release after its pull duration.
        if (!await wait(port.loaded, 2000)) break
      }
      const flight = await port.aim()
      if (!check()) break
      port.fire(); shots++
      if (!await wait(port.confirmed, 2000)) break
      const startTick = port.ticks()
      if (!await wait(() => port.ticks()-startTick >= Math.ceil(flight)+12, 5000)) break
    }
    return { target_id: initial.id, target_name: initial.name, weapon, shots_sent: shots,
      hurt_events_observed: hurt, death_confirmed: dead, reason: dead ? 'target_dead' : 'shot_budget' }
  } catch (error) {
    if (error instanceof ActionError) error.details = { target_id: initial.id, shots_sent: shots,
      hurt_events_observed: hurt, death_confirmed: dead }
    throw error
  } finally { try { port.cancelUse() } finally { release(); port.stop() } }
}
