import { test } from 'node:test'
import assert from 'node:assert/strict'
import { meleeAttack, attackableCategory, type CombatPort } from '../src/environment/combat.ts'

function arena() {
  let time = 0, hits = 0, follows = 0, stops = 0, released = false, visible = true, health = 20
  let target: ReturnType<CombatPort['target']> = { id: 12, name: 'husk', position: { x: 1, y: 100, z: 0 }, attackable: true }
  let dead = () => {}, hurt = () => {}, advance = () => {}
  const controller = new AbortController()
  const port: CombatPort = {
    target: () => target, player: () => ({ position: { x: 0, y: 100, z: 0 }, health }),
    inReachAndVisible: () => visible, look: async () => {},
    hit: () => { hits++; hurt(); if (hits === 3) { dead(); target = null } },
    follow: () => { follows++ }, stop: () => { stops++ },
    listen: (onDead, onHurt) => { dead = onDead; hurt = onHurt; return () => { released = true } },
  }
  return { port, controller, run: () => meleeAttack(port, 8, 6, controller.signal, () => time, async () => { time += 250; advance() }),
    state: () => ({ time, hits, follows, stops, released }),
    lost: () => { target = null }, obstruct: () => { visible = false }, low: () => { health = 6 },
    escape: () => { target!.position.x = 9 }, tick: (fn: () => void) => { advance = fn } }
}

test('combat waits for confirmed death and respects attack cooldown', async () => {
  const a = arena(), result = await a.run()
  assert.equal(result.death_confirmed, true); assert.equal(result.attacks_sent, 3)
  assert.equal(result.hurt_events_observed, 3); assert.ok(a.state().time >= 2500)
  assert.equal(a.state().released, true); assert.equal(a.state().stops, 1)
})
test('disappearance is not a kill and always releases movement/listeners', async () => {
  const a = arena(); a.tick(a.lost)
  await assert.rejects(a.run(), { code: 'target_lost' })
  assert.equal(a.state().hits, 1); assert.equal(a.state().released, true); assert.equal(a.state().stops, 1)
})
test('blocked targets are chased without attacking through walls; cancellation stops pursuit', async () => {
  const a = arena(); a.obstruct(); a.tick(() => a.controller.abort(new Error('cancelled')))
  await assert.rejects(a.run(), /cancelled/)
  assert.equal(a.state().hits, 0); assert.equal(a.state().follows, 1); assert.equal(a.state().released, true)
})
test('health floor and chase leash stop combat', async () => {
  const a = arena(); a.tick(a.low)
  await assert.rejects(a.run(), { code: 'combat_low_health' }); assert.equal(a.state().hits, 1)
  const b = arena(); b.tick(b.escape)
  await assert.rejects(b.run(), { code: 'combat_leash' }); assert.equal(b.state().released, true)
})
test('invalid targets and cancellation during aiming never send an attack', async () => {
  const a = arena(); a.port.target = () => ({ id: 9, name: 'player', position: { x: 0, y: 100, z: 0 }, attackable: false })
  await assert.rejects(a.run(), { code: 'invalid_target' }); assert.equal(a.state().hits, 0)
  const b = arena(); b.port.look = async () => { b.controller.abort(new Error('cancelled while aiming')) }
  await assert.rejects(b.run(), /cancelled while aiming/); assert.equal(b.state().hits, 0); assert.equal(b.state().released, true)
  assert.equal(attackableCategory('Hostile mobs'), true); assert.equal(attackableCategory('Passive mobs'), true)
  assert.equal(attackableCategory('Immobile'), false); assert.equal(attackableCategory(undefined), false)
})

test('combat tool dispatch validates bounds and deduplicates mutations', async () => {
  const { callTool } = await import('../src/tools.ts')
  const { Scheduler } = await import('../src/runtime/scheduler.ts')
  let calls = 0
  const signal = new AbortController().signal
  const game = { signal, observe: () => ({}), attackEntity: async (id: number, leash: number, health: number) => {
    calls++; assert.deepEqual([id, leash, health], [12, 8, 6]); return { death_confirmed: true }
  } } as unknown as import('../src/contracts.ts').GamePort
  const scheduler = new Scheduler(() => {}, () => {}, () => {})
  const args = { entity_id: 12, leash_radius: 8, min_health: 6 }
  const first = await callTool(game, scheduler, 'fight', 'attack_entity', args, 100, signal)
  assert.equal(first.status, 'succeeded')
  assert.deepEqual(await callTool(game, scheduler, 'fight', 'attack_entity', args, 100, signal), first)
  assert.equal(calls, 1)
  const invalid = await callTool(game, scheduler, 'bad', 'attack_entity', { ...args, min_health: 0 }, 100, signal)
  assert.equal(invalid.error?.code, 'invalid_arguments'); assert.equal(calls, 1)
})
