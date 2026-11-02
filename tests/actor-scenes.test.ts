import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fileURLToPath } from 'node:url'
import { readTasks, parseTasks, effectiveTask } from '../src/rl/tasks.ts'
import { RewardTracker } from '../src/rl/reward.ts'
import { conditionMet, type Attempt } from '../src/rl/conditions.ts'
import type { HandoffRequest, ToolResult, WorldState } from '../src/contracts.ts'

const catalogue = await readTasks(fileURLToPath(new URL('../configs/rl/tasks-actor.json', import.meta.url)))
function state(): WorldState { return { connected: true, observed_at: '', tick: 0, version: '1.20.4', dimension: 'overworld',
  position: { x: 48.5, y: 100, z: .5 }, health: 20, food: 20, inventory: {}, held_item: null,
  known_blocks: [], nearby_entities: [], time_of_day: 6000 } }
const result = (tool: string, status: ToolResult['status'] = 'succeeded', code?: string): ToolResult => ({ call_id: 'test', tool, status,
  started_at: '', elapsed_ms: 0, ...(code ? { error: { code, message: 'test-only error' } } : {}) })
const request = (reason: HandoffRequest['reason']): HandoffRequest => ({ reason, progress: 'unfinished', attempts: 'see records', blocker: 'blocked', requested_help: 'help' })

test('actor catalogue has fourteen tasks with separate train/eval fixtures', () => {
  assert.equal(catalogue.tasks.length, 14)
  for (const task of catalogue.tasks) {
    assert.notEqual(task.fixtures.train, task.fixtures.eval)
    assert.equal(task.reward.per_second, 0)
    assert.equal(effectiveTask(task, 'eval').goal, task.variants?.eval.goal)
  }
  const bad = structuredClone(catalogue); bad.tasks[0].variants!.train.conditions = [{ kind: 'unknown' } as any]
  assert.throws(() => parseTasks(bad), /Unknown task condition/)
})

test('navigation completion comes from actual position, not a successful navigate status', () => {
  const task = effectiveTask(catalogue.tasks.find(task => task.id === 'navigation-detour')!, 'eval')
  const before = state(), tracker = new RewardTracker(task, before, 0)
  assert.equal(tracker.update(before, 1000, false, false, result('navigate'), {}).success, false)
  const condition = task.conditions![0]; assert.equal(condition.kind, 'at_position')
  const after = { ...before, position: (condition as any).position }
  assert.equal(tracker.update(after, 2000, false, false).success, true)
})

test('container goal requires server-confirmed contents and exact position/count', () => {
  const condition: any = { kind: 'container_count', position: { x: 50, y: 100, z: -2 }, item: 'coal', count: 2 }
  const before = state(); let attempts: Attempt[] = [{ result: result('transfer_container_item'), arguments: { count: 2 } }]
  assert.equal(conditionMet(condition, before, before, attempts), false)
  attempts[0].result.data = { result: { position: condition.position, slots: [{ slot: 0, item: { name: 'coal', count: 2 } }] } }
  assert.equal(conditionMet(condition, before, before, attempts), true)
  attempts.push({ result: { ...result('inspect_container'), data: { result: { position: condition.position, slots: [] } } }, arguments: {} })
  assert.equal(conditionMet(condition, before, before, attempts), false)
})

test('justified handoff needs the declared blocker and actual matching failed attempt', () => {
  const task = effectiveTask(catalogue.tasks.find(task => task.id === 'handoff-blocked-route')!, 'eval')
  const before = state(), tracker = new RewardTracker(task, before, 0)
  assert.equal(tracker.update(before, 0, true, false, result('handoff'), {}, request('path_blocked')).handoff_accepted, false)
  const condition = task.handoff_rule!.evidence[0] as any
  tracker.update(before, 0, false, true, result('navigate', 'failed', 'invalid_arguments'), condition.arguments)
  assert.equal(tracker.update(before, 0, true, false, result('handoff'), {}, request('path_blocked')).handoff_accepted, false)
  tracker.update(before, 0, false, true, result('navigate', 'failed', 'execution_error'), condition.arguments)
  const accepted = tracker.update(before, 0, true, false, result('handoff'), {}, request('path_blocked'))
  assert.equal(accepted.handoff_accepted, true); assert.equal(accepted.success, false)
  assert.equal(accepted.components.handoff, 1); assert.equal(accepted.components.failure, undefined)
})

test('solvable scenes never reward unconditional handoff and timing cannot manufacture reward variance', () => {
  const task = effectiveTask(catalogue.tasks.find(task => task.id === 'gather-wood')!, 'train')
  const before = state(), a = new RewardTracker(task, before, 0), b = new RewardTracker(task, before, 0)
  const x = a.update(before, 100, true, false, result('handoff'), {}, request('missing_resources'))
  const y = b.update(before, 100000, true, false, result('handoff'), {}, request('missing_resources'))
  assert.equal(x.handoff_accepted, false); assert.equal(x.reward, y.reward)
})

test('durability goals use the selected stack and initial goals cannot already be satisfied', () => {
  const before = state()
  const after: WorldState = { ...before, held_slot: 36, inventory_slots: [{ slot: 36, item: { name: 'stone_pickaxe', count: 1, item_key: 'x', enchants: [], durability: { maximum: 131, used: 130, remaining: 1 } } }] }
  assert.equal(conditionMet({ kind: 'held_item', item: 'stone_pickaxe', min_durability: 100 }, before, after, []), false)
  const task = effectiveTask(catalogue.tasks.find(task => task.id === 'navigation-detour')!, 'train')
  const goal = task.conditions![0] as any
  assert.throws(() => new RewardTracker(task, { ...before, position: goal.position }, 0), /already satisfied/)
})
