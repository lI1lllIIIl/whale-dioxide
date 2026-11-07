import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Vec3 } from 'vec3'
import { MineflayerGame } from '../src/environment/mineflayer.ts'

test('harness terrain probe distinguishes water, wall, drop and unknown without moving', () => {
  let reads = 0
  const fake = {
    signal: new AbortController().signal,
    ready: true,
    bot: {
      entity: { position: new Vec3(0, 64, 0), isInWater: false, isCollidedHorizontally: false, onGround: true },
      blockAt(point: Vec3) {
        reads++
        if (point.x < -2 && point.z > 2) return null
        if (point.x >= 3 && point.z === 0 && point.y >= 64) return { name: 'stone', boundingBox: 'block' }
        if (point.z <= -3 && point.x === 0 && point.y === 64) return { name: 'water', boundingBox: 'empty' }
        if (point.z >= 3 && point.x === 0 && point.y < 64) return { name: 'air', boundingBox: 'empty' }
        return point.y < 64 ? { name: 'stone', boundingBox: 'block' } : { name: 'air', boundingBox: 'empty' }
      },
    },
  } as unknown as MineflayerGame
  const probe = MineflayerGame.prototype.navigationProbe.call(fake)
  assert.equal(probe.directions.N.status, 'water')
  assert.equal(probe.directions.E.status, 'blocked')
  assert.equal(probe.directions.S.status, 'drop')
  assert.equal(probe.directions.SW.status, 'unknown')
  assert.equal(probe.directions.NE.status, 'dry')
  assert.ok(reads > 0)
})
