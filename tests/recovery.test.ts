import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Vec3 } from 'vec3'
import { findDryShore } from '../src/environment/recovery.ts'
import { MineflayerGame } from '../src/environment/mineflayer.ts'

const air = { name: 'air', boundingBox: 'empty' }
const stone = { name: 'stone', boundingBox: 'block' }
const water = { name: 'water', boundingBox: 'empty' }
const blocks = (point: { x: number; y: number; z: number }) => {
  if (point.y < 64) return stone
  return point.y === 64 && !(point.x >= 3 && point.z === 0) ? water : air
}

test('dry shore scan selects loaded standing space and rejects water-only terrain', () => {
  assert.deepEqual(findDryShore({ x: 0, y: 64, z: 0 }, blocks), { x: 3, y: 64, z: 0 })
  assert.equal(findDryShore({ x: 0, y: 64, z: 0 }, point => point.y < 64 ? stone : water), null)
  assert.equal(findDryShore({ x: 0, y: 64, z: 0 }, () => null), null)
})

test('shore recovery navigates once and confirms the bot left water', async () => {
  const logs: unknown[] = []
  const bot = { entity: { position: new Vec3(0, 64, 0), isInWater: true },
                blockAt: (point: Vec3) => blocks(point) }
  let navigationCount = 0
  const fake = {
    bot, signal: new AbortController().signal,
    check: (signal: AbortSignal) => signal.throwIfAborted(),
    log: (...args: unknown[]) => logs.push(args),
    async navigate(target: { x: number; y: number; z: number }) {
      navigationCount++
      bot.entity.position = new Vec3(target.x, target.y, target.z)
      bot.entity.isInWater = false
    },
  } as unknown as MineflayerGame
  const result = await MineflayerGame.prototype.recoverNavigation.call(fake, 'shore', null, new AbortController().signal)
  assert.equal(result.recovered, true)
  assert.deepEqual(result.target, { x: 3, y: 64, z: 0 })
  assert.equal(navigationCount, 1)
  assert.equal(logs.length, 2)
})

test('recovery rejects invalid backtrack and an already cancelled action before moving', async () => {
  let navigated = false
  const fake = {
    bot: { entity: { position: new Vec3(0, 64, 0), isInWater: false } },
    signal: new AbortController().signal,
    check: (signal: AbortSignal) => signal.throwIfAborted(),
    log: () => {},
    async navigate() { navigated = true },
  } as unknown as MineflayerGame
  await assert.rejects(MineflayerGame.prototype.recoverNavigation.call(fake, 'backtrack',
    { x: 100, y: 64, z: 0 }, new AbortController().signal), /Backtrack target/)
  const cancelled = new AbortController()
  cancelled.abort(new Error('cancelled'))
  await assert.rejects(MineflayerGame.prototype.recoverNavigation.call(fake, 'backtrack',
    { x: 4, y: 64, z: 0 }, cancelled.signal), /cancelled/)
  assert.equal(navigated, false)
})
