import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readTasks, parseTasks } from '../src/rl/tasks.ts'
import { RewardTracker } from '../src/rl/reward.ts'
import { Episode } from '../src/rl/episode.ts'
import { readConfig } from '../src/config.ts'
import type { GamePort, WorldState } from '../src/contracts.ts'
import { fileURLToPath } from 'node:url'

const tasks = await readTasks(fileURLToPath(new URL('../configs/rl/tasks.json', import.meta.url)))
const config = await readConfig(fileURLToPath(new URL('../configs/rl/environment.json', import.meta.url)))
const state = (): WorldState => ({ connected: true, observed_at: '', tick: 0, version: '1.20.4', dimension: 'overworld',
  position: { x: 0, y: 100, z: 0 }, health: 20, food: 20, inventory: {}, held_item: null,
  time_of_day: 6000, known_blocks: [], nearby_entities: [] })

test('milestones are credited once, not again after dropping and picking up', () => {
  const s = state(), tracker = new RewardTracker(tasks.tasks[0], s, 0)
  s.inventory.oak_log = 1
  assert.deepEqual(tracker.update(s, 1000, false, false).newly_completed, ['wood'])
  delete s.inventory.oak_log; tracker.update(s, 2000, false, false)
  s.inventory.oak_log = 1
  assert.deepEqual(tracker.update(s, 3000, false, false).newly_completed, [])
})

test('initial items and disconnected observations cannot score success', () => {
  const s = state(); s.inventory.wooden_pickaxe = 1
  const tracker = new RewardTracker(tasks.tasks[0], s, 0)
  assert.equal(tracker.update(s, 0, false, false).success, false)
  s.inventory.wooden_pickaxe = 2; s.connected = false
  assert.equal(tracker.update(s, 100, true, false).success, false)
})

test('wall-time penalties include policy latency and telescope across polls', () => {
  const a = new RewardTracker(tasks.tasks[0], state(), 0), b = new RewardTracker(tasks.tasks[0], state(), 0)
  const s = state()
  a.update(s, 1000, false, false); a.update(s, 7000, false, false)
  b.update(s, 7000, false, false)
  assert.equal(a.total, b.total)
})

function port(s: WorldState, collect: () => Promise<void>): GamePort {
  const live = new AbortController()
  const unexpected = async () => { throw new Error('Unexpected test action') }
  return { signal: live.signal, observe: () => structuredClone(s), findBlocks: () => [], collect,
    navigate: unexpected, craft: unexpected, place: unexpected, equip: unexpected, interact: unexpected,
    stop: () => {}, disconnect: () => live.abort() }
}

test('duplicate RL step IDs cannot execute twice or charge time twice', async () => {
  const s = state(); let effects = 0, now = 0
  const p = port(s, async () => { effects++; s.inventory.oak_log = 1 })
  const episode = new Episode(p, tasks.tasks[0], config, () => {}, () => now)
  try {
    now = 1000
    const first = await episode.step('one', 'collect_blocks', { block: 'oak_log', count: 1, radius: 8 })
    now = 2000
    assert.deepEqual(await episode.step('one', 'collect_blocks', { block: 'oak_log', count: 1, radius: 8 }), first)
    assert.equal(effects, 1); assert.equal(episode.steps, 1)
    await assert.rejects(episode.step('one', 'observe', {}), /reused/)
  } finally { episode.close() }
})

test('expired episodes truncate without sending a late model action', async () => {
  const s = state(); let effects = 0, now = 0
  const task = { ...tasks.tasks[0], max_ms: 1000 }
  const episode = new Episode(port(s, async () => { effects++ }), task, config, () => {}, () => now)
  try {
    now = 1001
    const result = await episode.step('late', 'collect_blocks', { block: 'oak_log', count: 1, radius: 8 })
    assert.equal(result.truncated, true); assert.equal(result.reason, 'wall_budget'); assert.equal(effects, 0)
  } finally { episode.close() }
})

test('task catalogues reject shared train/eval fixtures and bad rewards', () => {
  const copy = structuredClone(tasks); copy.tasks[0].fixtures.eval = copy.tasks[0].fixtures.train
  assert.throws(() => parseTasks(copy), /distinct/)
  const bad = structuredClone(tasks); bad.tasks[0].reward.per_second = -1
  assert.throws(() => parseTasks(bad), /out of range/)
})


test('late policy finish is a truncation, not a voluntary termination', async () => {
  let now = 0
  const episode = new Episode(port(state(), async () => {}), { ...tasks.tasks[0], max_ms: 1000 }, config, () => {}, () => now)
  try {
    now = 1001
    const result = await episode.step('late-finish', '__finish__', {})
    assert.equal(result.truncated, true); assert.equal(result.terminated, false)
    assert.equal(result.reason, 'wall_budget'); assert.equal(result.step, 0)
    assert.equal(result.components.failure, tasks.tasks[0].reward.failure)
  } finally { episode.close() }
})
