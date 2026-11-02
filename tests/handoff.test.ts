import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fileURLToPath } from 'node:url'
import type { GamePort, HandoffRequest, ModelPort, WorldState } from '../src/contracts.ts'
import { readConfig } from '../src/config.ts'
import { readTasks } from '../src/rl/tasks.ts'
import { Episode } from '../src/rl/episode.ts'
import { runAgent } from '../src/agent/loop.ts'
import { Scheduler } from '../src/runtime/scheduler.ts'
import { ActionError } from '../src/runtime/errors.ts'

const config = await readConfig(fileURLToPath(new URL('../configs/rl/environment.json', import.meta.url)))
const task = (await readTasks(fileURLToPath(new URL('../configs/rl/tasks.json', import.meta.url)))).tasks[0]
const report: HandoffRequest = { reason: 'missing_resources', progress: 'No new items.', attempts: 'Tried crafting.',
  blocker: 'No ingredients available.', requested_help: 'Supply wood or change subtask.' }
const state: WorldState = { connected: true, observed_at: '', tick: 1, version: '1.20.4', dimension: 'overworld',
  position: { x: 0, y: 100, z: 0 }, health: 20, food: 20, inventory: {}, held_item: null,
  known_blocks: [], nearby_entities: [], time_of_day: 6000 }
function port(): GamePort {
  const unused = async () => { throw new ActionError('missing_requirements', 'No ingredients') }
  return { signal: new AbortController().signal, observe: () => structuredClone(state),
    findBlocks: () => [], navigate: unused, collect: unused, craft: unused, place: unused,
    equip: unused, interact: unused, stop: () => {}, disconnect: () => {} }
}

test('RL handoff is terminal, deduplicated, carries real failures and does not claim success', async () => {
  const episode = new Episode(port(), task, config, () => {}, () => 0)
  try {
    await episode.step('failed-craft', 'craft', { item: 'stick', count: 4, table_position: null })
    const result = await episode.step('handoff-id', 'handoff', report)
    assert.equal(result.reason, 'handoff_requested'); assert.equal(result.success, false)
    assert.equal(result.terminated, true); assert.equal(result.truncated, false)
    assert.equal(result.components.failure, task.reward.failure)
    assert.equal(result.handoff.recent_tool_results[0].error.code, 'missing_requirements')
    assert.deepEqual(result.handoff.actor_report, report)
    assert.equal(result.handoff.observation.connected, true)
    assert.deepEqual(await episode.step('handoff-id', 'handoff', report), result)
    await assert.rejects(episode.step('late', 'observe', {}), /closed/)
  } finally { episode.close() }
})

test('invalid handoff does not end an episode or execute unregistered fields', async () => {
  const episode = new Episode(port(), task, config, () => {}, () => 0)
  try {
    const invalid = await episode.step('bad', 'handoff', { ...report, fabricated_success: true })
    assert.equal(invalid.terminated, false); assert.equal(invalid.handoff, null)
    assert.equal((await episode.step('next', 'observe', {})).reason, 'continue')
  } finally { episode.close() }
})

test('normal agent returns a structured handoff and never asks the model for another action', async () => {
  let completions = 0
  const model: ModelPort = { complete: async () => {
    completions++
    return { usage: null, message: { role: 'assistant', content: null, tool_calls: [{ id: 'handoff-call', type: 'function',
      function: { name: 'handoff', arguments: JSON.stringify(report) } }] } }
  } }
  const ending = await runAgent(port(), new Scheduler(() => {}, () => {}, () => {}), model, config, new AbortController().signal, () => {})
  assert.equal(ending.reason, 'handoff_requested'); assert.equal(completions, 1)
  assert.deepEqual(ending.handoff?.actor_report, report)
})

test('agent history keeps container results without duplicating observations or assistant prose', async () => {
  let turn = 0
  const game = port(); game.inspectContainer = async () => ({ slots: [{ slot: 0, item: { item_key: '1234567890123456' } }] })
  const model: ModelPort = { complete: async messages => {
    turn++
    if (turn === 2) {
      const feedback = messages.find(message => message.role === 'tool')!
      const data = JSON.parse(feedback.content!).data
      assert.equal(data.before, undefined); assert.equal(data.after, undefined)
      assert.equal(data.result.slots[0].item.item_key, '1234567890123456')
      assert.equal(messages.find(message => message.role === 'assistant')!.content, null)
      const oldUser = messages.filter(message => message.role === 'user')[0]
      assert.equal(JSON.parse(oldUser.content!).state, undefined)
    }
    const name = turn === 1 ? 'inspect_container' : 'handoff'
    const args = turn === 1 ? { position: { x: 0, y: 100, z: 2 } } : report
    return { usage: null, message: { role: 'assistant', content: 'Long explanation '.repeat(100), tool_calls: [
      { id: String(turn), type: 'function', function: { name, arguments: JSON.stringify(args) } }] } }
  } }
  const ending = await runAgent(game, new Scheduler(() => {}, () => {}, () => {}), model, config, new AbortController().signal, () => {})
  assert.equal(ending.reason, 'handoff_requested'); assert.equal(turn, 2)
})
