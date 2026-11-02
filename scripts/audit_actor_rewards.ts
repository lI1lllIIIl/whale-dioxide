// Replay real traces through the current state-based evaluator; no game connection.
import { readFile, readdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import assert from 'node:assert/strict'
import { effectiveTask, readTasks } from '../src/rl/tasks.ts'
import { RewardTracker } from '../src/rl/reward.ts'
import { handoffRequest } from '../src/runtime/handoff.ts'

const [directory] = process.argv.slice(2)
if (!directory) throw new Error('Pass an actor scenario run directory')
const tasks = await readTasks(resolve('configs/rl/tasks-actor.json'))
const rows: { id: string; split: string; steps: number; completion: boolean; accepted_handoff: boolean }[] = []
for (const entry of await readdir(directory, { withFileTypes: true })) {
  if (!entry.isDirectory()) continue
  const record = JSON.parse(await readFile(resolve(directory, entry.name, 'result.json'), 'utf8'))
  assert.equal(record.status, 'succeeded')
  const source = tasks.tasks.find(task => task.id === record.id)!
  const task = effectiveTask(source, record.split)
  assert.equal(record.initial.task.goal, task.goal)
  const tracker = new RewardTracker(task, record.initial.observation, 0)
  for (const step of record.steps) {
    const t = step.transition, r = t.tool_result
    const failed = ['policy_finished', 'environment_terminated', 'wall_budget', 'step_budget', 'handoff_requested'].includes(t.reason)
    const score = tracker.update(t.observation, t.elapsed_ms, failed, r.status !== 'succeeded', r, step.arguments, handoffRequest(r))
    assert.equal(score.success, t.success)
    assert.equal(score.handoff_accepted, t.handoff_accepted)
    assert.ok(Math.abs(score.reward - t.reward) < 1e-9)
  }
  const last = record.steps.at(-1).transition
  assert.equal(last.terminated, true)
  rows.push({ id: record.id, split: record.split, steps: record.steps.length, completion: last.success, accepted_handoff: last.handoff_accepted })
}
assert.equal(rows.length, tasks.tasks.length * 2)
assert.equal(new Set(rows.map(row => row.id + ':' + row.split)).size, rows.length)
console.log(JSON.stringify({ cases: rows.length, completions: rows.filter(row => row.completion).length,
  accepted_handoffs: rows.filter(row => row.accepted_handoff).length, reward_replay_agrees: true, rows }))
