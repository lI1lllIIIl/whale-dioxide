import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { readConfig } from '../src/config.ts'
import { parseTasks, effectiveTask } from '../src/rl/tasks.ts'
import { Episode } from '../src/rl/episode.ts'
import { RewardTracker } from '../src/rl/reward.ts'
import { conditionMet } from '../src/rl/conditions.ts'
import { stage1Tools } from '../src/rl/stage1.ts'
import { toolSpecs } from '../src/tools.ts'
import type { GamePort, WorldState, ToolResult } from '../src/contracts.ts'

const root = fileURLToPath(new URL('../', import.meta.url))
const generated = spawnSync('python3', ['-c', `import json
from stage1.generator import FAMILIES,generate,task
print(json.dumps([dict(spec=s,task=task(f,split=split,spec=s)) for f in FAMILIES for split in ['train','eval'] for seed in range(4) for outcome in ['solvable','blocked'] for s in [generate(f,split,seed,outcome)]]))`], { cwd: root, encoding: 'utf8', maxBuffer: 10000000 })
assert.equal(generated.status, 0, generated.stderr)
const cases = JSON.parse(generated.stdout)
const config = await readConfig(fileURLToPath(new URL('../configs/rl/environment-stage1.json', import.meta.url)))
function state(): WorldState { return { connected: true, observed_at: '', tick: 0, version: '1.20.4', dimension: 'overworld',
  position: { x: 48.5, y: 100, z: .5 }, health: 20, food: 20, inventory: {}, held_item: null,
  known_blocks: [], nearby_entities: [], time_of_day: 6000 } }
const r = (tool: string, status: ToolResult['status'], args: any, code?: string) => ({
  arguments: args, result: { call_id: 'test', tool, status, started_at: '', elapsed_ms: 0,
    ...(code ? { error: { code, message: 'Test-only failure' } } : {}) } as ToolResult,
})
function port(): GamePort {
  const unused = async () => { throw new Error('Unexpected game mutation') }
  return { signal: new AbortController().signal, observe: state, findBlocks: () => [], navigate: unused,
    collect: unused, craft: unused, place: unused, equip: unused, interact: unused, stop: () => {}, disconnect: () => {} }
}

test('generated cases across all families/splits pass the actual task schema', () => {
  for (const sample of cases) {
    parseTasks({ schema_version: 2, tasks: [sample.task] })
    assert.equal(sample.spec.family, sample.task.id.replace('stage1-', ''))
  }
  assert.equal(stage1Tools(toolSpecs).filter(t => t.name === 'switch_mode').length, 1)
  assert.equal(stage1Tools(toolSpecs).some(t => t.name === 'handoff'), false)
})

test('only genuine blocker evidence accepts thinking; solvable instances reject early exits', () => {
  for (const sample of cases) {
    const task = effectiveTask(sample.task, sample.spec.split), initial = state()
    const tracker = new RewardTracker(task, initial, 0)
    const early = tracker.update(initial, 1, true, false, undefined, {}, null, true)
    assert.equal(early.thinking_accepted, false)
    if (sample.spec.outcome !== 'blocked') continue
    for (const evidence of task.handoff_rule!.evidence) {
      assert.equal(evidence.kind, 'tool_result')
      const e = evidence as any
      const attempt = r(e.tool, e.status, e.arguments, e.error_code ?? undefined)
      tracker.update(initial, 2, false, attempt.result.status !== 'succeeded', attempt.result, attempt.arguments)
    }
    const accepted = tracker.update(initial, 3, true, false, undefined, { payload: 'outcome=blocked; evidence=test; request=replan' }, null, true)
    assert.equal(accepted.thinking_accepted, true)
    assert.equal(accepted.success, false)
    assert.equal(accepted.components.thinking, 1)
    const wrongOutcome = new RewardTracker(task, initial, 0)
    for (const evidence of task.handoff_rule!.evidence) {
      const e = evidence as any, attempt = r(e.tool, e.status, e.arguments, e.error_code ?? undefined)
      wrongOutcome.update(initial, 1, false, attempt.result.status !== 'succeeded', attempt.result, attempt.arguments)
    }
    assert.equal(wrongOutcome.update(initial, 2, true, false, undefined,
      { payload: 'outcome=success; evidence=wrong claim' }, null, true).thinking_accepted, false)
  }
})

test('thinking switch is terminal and deduplicated without executing a thinking model', async () => {
  const sample = cases.find((c: any) => c.spec.family === 'navigation' && c.spec.split === 'eval' && c.spec.outcome === 'blocked')
  const task = effectiveTask(sample.task, 'eval')
  const episode = new Episode(port(), task, config, () => {}, () => 0)
  try {
    const invalid = await episode.step('interrupt', 'switch_mode', { mode: 'interrupt', payload: 'outcome=blocked; evidence=test; request=replan' })
    assert.equal(invalid.terminated, false); assert.equal(invalid.tool_result.error.code, 'unsupported_mode')
    const old = await episode.step('old', 'handoff', {})
    assert.equal(old.tool_result.error.code, 'unknown_tool')
    const end = await episode.step('switch', 'switch_mode', { mode: 'thinking', payload: 'outcome=blocked; evidence=unproven; request=replan' })
    assert.equal(end.reason, 'thinking_requested'); assert.equal(end.terminated, true)
    assert.equal(end.success, false); assert.equal(end.thinking_accepted, false)
    assert.deepEqual(end.mode_switch, { kind: 'mode_switch', from: 'task', to: 'thinking', payload: 'outcome=blocked; evidence=unproven; request=replan' })
    assert.deepEqual(await episode.step('switch', 'switch_mode', { mode: 'thinking', payload: 'outcome=blocked; evidence=unproven; request=replan' }), end)
    await assert.rejects(episode.step('late', 'observe', {}), /closed/)
  } finally { episode.close() }
})

test('combat success requires the assigned species and server death confirmation', () => {
  const before = state(), after = state()
  const attempt = r('attack_entity', 'succeeded', { entity_id: 1 })
  attempt.result.data = { result: { target_name: 'cow', death_confirmed: false } }
  const condition = { kind: 'confirmed_kill', entity: 'cow' } as const
  assert.equal(conditionMet(condition, before, after, [attempt]), false)
  ;(attempt.result.data as any).result.death_confirmed = true
  assert.equal(conditionMet(condition, before, after, [attempt]), true)
  assert.equal(conditionMet({ ...condition, entity: 'pig' }, before, after, [attempt]), false)
  attempt.result.status = 'failed'
  assert.equal(conditionMet(condition, before, after, [attempt]), false)
})

test('stage-one decision cost charges successful and invalid turns once, including terminal decisions', async () => {
  const sample = cases.find((c: any) => c.spec.family === 'navigation' && c.spec.outcome === 'solvable')
  const task = effectiveTask(sample.task, sample.spec.split)
  assert.equal(task.reward.step_cost, .01)
  const episode = new Episode(port(), task, config, () => {}, () => 0)
  try {
    const first = await episode.step('observe-once', 'observe', {})
    assert.equal(first.reward, -.01)
    assert.deepEqual(await episode.step('observe-once', 'observe', {}), first)
    assert.equal(episode.tracker.total, -.01)
    const invalid = await episode.step('bad', 'nonexistent', {})
    assert.equal(invalid.components.step, -.01)
    assert.equal(invalid.components.invalid_action, -.02)
    assert.equal(invalid.reward, -.03)
    const finish = await episode.step('finish', '__finish__', {})
    assert.ok(Math.abs(finish.reward - (-.21)) < 1e-10)
    assert.equal(finish.components.failure, -.2)
  } finally { episode.close() }
})

test('step exhaustion adds failure once and an already expired decision incurs no action cost', async () => {
  const sample = cases.find((c: any) => c.spec.family === 'navigation' && c.spec.outcome === 'solvable')
  const task = effectiveTask(sample.task, sample.spec.split)
  const episode = new Episode(port(), task, config, () => {}, () => 0)
  try {
    let last: any
    for (let i = 0; i < 24; i++) last = await episode.step('o-'+i, 'observe', {})
    assert.equal(last.reason, 'step_budget')
    assert.ok(Math.abs(last.total_reward - (-.44)) < 1e-10)
    assert.equal(last.components.failure, -.2)
  } finally { episode.close() }
  let now = 0
  const expired = new Episode(port(), task, config, () => {}, () => now)
  try {
    now = task.max_ms + 1
    const late = await expired.step('late', 'observe', {})
    assert.equal(late.step, 0)
    assert.equal(late.components.step, undefined)
    assert.equal(late.reward, -.2)
  } finally { expired.close() }
})

test('successful task completion requires a second decision returning to thinking', async () => {
  const sample = cases.find((c: any) => c.spec.family === 'interaction' && c.spec.outcome === 'solvable')
  const task = effectiveTask(sample.task, sample.spec.split)
  const game = port(); game.interact = async () => ({})
  const episode = new Episode(game, task, config, () => {}, () => 0)
  try {
    const args = task.conditions![0] as any
    const pending = await episode.step('activate', 'interact', args.arguments)
    assert.equal(pending.goal_achieved, true)
    assert.equal(pending.success, false)
    assert.equal(pending.terminated, false)
    assert.equal(pending.reason, 'goal_achieved_pending_switch')
    assert.equal(pending.reward, -.01)
    const result = await episode.step('switch', 'switch_mode', { mode: 'thinking', payload: 'outcome=success; completed_goal=test; evidence=activated; request=choose_next_subgoal' })
    assert.equal(result.success, true)
    assert.equal(result.thinking_accepted, true)
    assert.equal(result.reward, .99)
  } finally { episode.close() }
  const bad = structuredClone(sample.task); bad.reward.step_cost = -.01
  assert.throws(() => parseTasks({ schema_version: 2, tasks: [bad] }), /out of range/)
})
