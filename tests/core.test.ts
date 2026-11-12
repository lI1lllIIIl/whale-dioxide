import { test } from 'node:test'
import assert from 'node:assert/strict'
import { setTimeout as delay } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'
import { readConfig } from '../src/config.ts'
import { Scheduler } from '../src/runtime/scheduler.ts'
import { ActionError } from '../src/runtime/errors.ts'
import { callTool, toolSpecs, validate } from '../src/tools.ts'
import { evaluate } from '../src/evaluation.ts'
import { runAgent } from '../src/agent/loop.ts'
import { ChatModel } from '../src/agent/model.ts'
import type { GamePort, ModelPort, WorldState } from '../src/contracts.ts'

const config = await readConfig(fileURLToPath(new URL('../configs/text-smoke.json', import.meta.url)))
const state = (): WorldState => ({ connected: true, observed_at: new Date().toISOString(), tick: 0,
  version: '1.20.4', dimension: 'overworld', position: { x: 0, y: 64, z: 0 }, health: 20, food: 20,
  inventory: {}, held_item: null, time_of_day: 0, known_blocks: [], nearby_entities: [] })
const live = () => new AbortController().signal
const noop = () => {}

// Test-only port. These tests establish core contracts, not real Mineflayer/game behavior.
function testPort(overrides: Partial<GamePort> = {}): GamePort {
  const unexpected = async () => { throw new Error('Unexpected test-port mutation') }
  return { signal: live(), observe: state, findBlocks: () => [], navigate: unexpected,
    collect: unexpected, craft: unexpected, place: unexpected, equip: unexpected, interact: unexpected,
    stop: noop, disconnect: noop, ...overrides }
}

test('invalid and unknown tool calls cannot reach the game port', async () => {
  let touched = false
  const game = testPort({ observe: () => { touched = true; return state() } })
  const scheduler = new Scheduler(noop, noop, noop)
  for (const [name, args] of [['shell', {}], ['observe', { command: '/give' }],
    ['collect_blocks', { block: 'oak_log', count: true, radius: 10 }],
    ['navigate', { position: { x: 0, y: 64, z: Infinity }, range: 1 }]] as const) {
    assert.equal((await callTool(game, scheduler, String(name), name, args, 100, live())).status, 'failed')
  }
  assert.equal(touched, false)
  const craft = toolSpecs.find(tool => tool.name === 'craft')!
  assert.doesNotThrow(() => validate(craft.parameters, { item: 'oak_planks', count: 4, table_position: null }))
})

test('timeout disconnects an uncooperative action and prevents later commands', async () => {
  let stopped = 0
  let disconnected = 0
  const scheduler = new Scheduler(() => stopped++, () => disconnected++, noop, 10)
  const result = await scheduler.run('slow', 'craft', {}, 10, live(), () => new Promise(() => {}))
  assert.equal(result.status, 'timed_out')
  assert.equal(stopped, 1)
  assert.equal(disconnected, 1)
  assert.equal(scheduler.poisoned, true)
  assert.throws(() => scheduler.run('next', 'craft', {}, 100, live(), async () => {}), /new episode/)
})

test('cancellation retains action ownership until asynchronous cleanup settles', async () => {
  const scheduler = new Scheduler(noop, noop, noop, 200)
  let began!: () => void
  const started = new Promise<void>(resolve => { began = resolve })
  const operation = scheduler.run('a', 'navigate', {}, 1000, live(), async signal => {
    began()
    await new Promise<void>(resolve => signal.addEventListener('abort', async () => {
      await delay(20)
      resolve()
    }, { once: true }))
    signal.throwIfAborted()
  })
  await started
  scheduler.cancel()
  assert.throws(() => scheduler.run('b', 'equip', {}, 100, live(), async () => {}), /owns this bot/)
  assert.equal((await operation).status, 'cancelled')
  assert.equal(scheduler.poisoned, false)
  assert.equal((await scheduler.run('b', 'equip', {}, 100, live(), async () => 'ok')).status, 'succeeded')
})

test('reusing a call ID cannot repeat a mutation', async () => {
  const scheduler = new Scheduler(noop, noop, noop)
  let effects = 0
  const action = async () => ++effects
  const first = scheduler.run('once', 'craft', { count: 1 }, 100, live(), action)
  assert.equal(scheduler.run('once', 'craft', { count: 1 }, 100, live(), action), first)
  await first
  await scheduler.run('once', 'craft', { count: 1 }, 100, live(), action)
  assert.equal(effects, 1)
  assert.throws(() => scheduler.run('once', 'craft', { count: 2 }, 100, live(), action), /different arguments/)
})

test('a cancelled action that settles returns its failure without disconnecting', async () => {
  let disconnects = 0
  const scheduler = new Scheduler(noop, () => disconnects++, noop, 100)
  const result = scheduler.run('inventory', 'craft', {}, 1000, live(), async signal => {
    scheduler.cancel()
    signal.throwIfAborted()
  })
  assert.equal((await result).status, 'cancelled')
  assert.equal(disconnects, 0)
  assert.equal(scheduler.poisoned, false)
  assert.equal((await scheduler.run('next', 'observe', {}, 100, live(), async () => 'ok')).status, 'succeeded')
})

test('settled mutation failures are returned to the model and the session remains usable', async () => {
  let disconnects = 0
  const scheduler = new Scheduler(noop, () => disconnects++, noop)
  const missing = await scheduler.run('missing', 'craft', {}, 100, live(), async () => {
    throw new ActionError('missing_requirements', 'No ingredients')
  })
  assert.equal(missing.status, 'failed')
  assert.equal(missing.error?.code, 'missing_requirements')
  const unconfirmed = await scheduler.run('unconfirmed', 'craft', {}, 100, live(), async () => {
    throw new ActionError('effect_unconfirmed', 'Inventory protocol interrupted after a click')
  })
  assert.equal(unconfirmed.status, 'failed')
  assert.equal(unconfirmed.error?.code, 'effect_unconfirmed')
  assert.match(unconfirmed.error?.message ?? '', /interrupted after a click/)
  const generic = await scheduler.run('generic', 'craft', {}, 100, live(), async () => {
    throw new Error('Pathfinder could not reach the target')
  })
  assert.equal(generic.status, 'failed')
  assert.match(generic.error?.message ?? '', /could not reach/)
  assert.equal(disconnects, 0)
  assert.equal(scheduler.poisoned, false)
  assert.equal((await scheduler.run('next', 'observe', {}, 100, live(), async () => 'ok')).status, 'succeeded')
})

test('independent scoring requires new inventory and a live final state', () => {
  const initial = state()
  initial.inventory.crafting_table = 1
  const final = structuredClone(initial)
  const criterion = { kind: 'inventory_gain' as const, item: 'crafting_table', count: 1 }
  assert.equal(evaluate(initial, final, criterion).success, false)
  final.inventory.crafting_table++
  assert.equal(evaluate(initial, final, criterion).success, true)
  final.connected = false
  assert.equal(evaluate(initial, final, criterion).success, null)
})

test('a late model response cannot execute after cancellation', async () => {
  const controller = new AbortController()
  const model: ModelPort = { complete: async () => {
    controller.abort(new ActionError('cancelled', 'test cancellation'))
    return { message: { role: 'assistant', content: null, tool_calls: [
      { id: 'late', type: 'function', function: { name: 'observe', arguments: '{}' } },
    ] }, usage: {} }
  } }
  let requests = 0
  await assert.rejects(runAgent(testPort(), new Scheduler(noop, noop, noop), model,
    config, controller.signal, type => { if (type === 'tool_request') requests++ }), /test cancellation/)
  assert.equal(requests, 0)
})

test('multiple model tool calls are rejected as a batch before any action', async () => {
  const errors: string[] = []
  const model: ModelPort = { complete: async () => ({ message: { role: 'assistant', content: null,
    tool_calls: ['a', 'b'].map(id => ({ id, type: 'function' as const, function: { name: 'observe', arguments: '{}' } })) }, usage: {} }) }
  const result = await runAgent(testPort(), new Scheduler(noop, noop, noop), model,
    { ...config, agent: { ...config.agent, max_turns: 1 } }, live(), (type, value: any) => {
      if (type === 'tool_result') errors.push(value.error.code)
    })
  assert.equal(result.reason, 'turn_budget')
  assert.deepEqual(errors, ['multiple_calls', 'multiple_calls'])
})

test('model transport serializes registered functions and does not put credentials in the request body', async () => {
  let body: any
  const transport: typeof fetch = async (_url, init) => {
    body = JSON.parse(String(init?.body))
    assert.equal(new Headers(init?.headers).get('Authorization'), 'Bearer test-only-token')
    return new Response(JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'Done' } }],
      usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } }), { status: 200 })
  }
  const model = new ChatModel(config.model, { AIMC_MODEL_ENDPOINT: 'http://localhost:8000/v1/chat/completions',
    AIMC_MODEL: 'test-protocol-only', AIMC_MODEL_API_KEY: 'test-only-token' }, transport)
  const reply = await model.complete([{ role: 'user', content: 'test' }], toolSpecs, live())
  assert.equal(body.parallel_tool_calls, false)
  assert.equal(body.tools[0].function.strict, true)
  assert.equal(JSON.stringify(body).includes('test-only-token'), false)
  assert.deepEqual(reply.usage, { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 })
})
