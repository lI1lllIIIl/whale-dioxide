// Replay saved real-game transitions through the independent evaluator. No connection.
import { readFile, readdir, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import assert from 'node:assert/strict'
import { RewardTracker } from '../src/rl/reward.ts'

const directory = resolve(process.argv[2] ?? '')
if (!process.argv[2]) throw new Error('Pass a stage1 witness directory')
const rows = []
for (const entry of await readdir(directory, { withFileTypes: true })) {
  if (!entry.isDirectory()) continue
  const record = JSON.parse(await readFile(resolve(directory, entry.name, 'result.json'), 'utf8'))
  assert.equal(record.status, 'succeeded')
  const tracker = new RewardTracker(record.initial.task, record.initial.observation, 0)
  for (const step of record.steps) {
    const t = step.transition, r = t.tool_result
    const failed = ['policy_finished', 'thinking_requested', 'environment_terminated', 'wall_budget', 'step_budget'].includes(t.reason)
    const score = tracker.update(t.observation, t.elapsed_ms, failed, Boolean(r && r.status !== 'succeeded'), r, step.arguments, null, Boolean(t.mode_switch))
    assert.equal(score.success, t.success)
    assert.equal(score.thinking_accepted, t.thinking_accepted)
    assert.ok(Math.abs(score.reward-t.reward) < 1e-9)
  }
  const last = record.steps.at(-1).transition
  assert.equal(last.terminated, true)
  assert.equal(last.truncated, false)
  rows.push({ family: record.family, split: record.split, seed: record.seed, steps: record.steps.length,
    instance_id: record.initial.instance_id, success: last.success, thinking_accepted: last.thinking_accepted })
}
assert.ok(rows.length > 0)
const summary = { cases: rows.length, successes: rows.filter(row => row.success).length,
  accepted_thinking: rows.filter(row => row.thinking_accepted).length, reward_replay_agrees: true, rows }
await writeFile(resolve(directory, 'reward-audit.json'), JSON.stringify(summary, null, 2)+'\n')
console.log(JSON.stringify(summary))
