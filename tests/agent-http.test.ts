import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { Readable } from 'node:stream'
import { createRequire } from 'node:module'
import { test } from 'node:test'
import { Vec3 } from 'vec3'
import type { Bot } from 'mineflayer'
import { readConfig } from '../src/config.ts'
import { AgentAdvancements } from '../src/environment/http-advancements.ts'
import { AgentActions } from '../src/environment/http-actions.ts'
import { AgentEvents, getEntities, itemPayload } from '../src/environment/http-observe.ts'
import { createAgentHttpServer } from '../src/environment/http.ts'
import { MineflayerGame } from '../src/environment/mineflayer.ts'
import { collectionPlan, CollectionWarnings, digForCollection, prioritizeCollection } from '../src/environment/collection-dig.ts'
import { modelObservation } from '../src/agent/context.ts'
import { ActionError } from '../src/runtime/errors.ts'
import { Scheduler } from '../src/runtime/scheduler.ts'

test('item payload distinguishes known absence from unknown durability and includes empty enchantments', () => {
  const item = { name: 'stone', type: 1, count: 1, metadata: 0, slot: 9 } as any
  assert.deepEqual(itemPayload(item)?.enchantments, [])
  assert.equal(itemPayload(item)?.durability, null)
  const unknown = itemPayload({ ...item, name: 'diamond_pickaxe', maxDurability: 1561 })
  assert.equal(Object.hasOwn(unknown!, 'durability'), false)
  assert.deepEqual(itemPayload({ ...item, maxDurability: 1561, durabilityUsed: 61 })?.durability, [1500, 1561])
})

test('HTTP and legacy observations include every tracked entity within 32 blocks without rounding coordinates', () => {
  const origin = new Vec3(.125, 64, -.375)
  const self = { id: 1, position: origin }
  const cows = Array.from({ length: 60 }, (_, i) => ({ id: i + 2, name: 'cow', type: 'animal',
    position: origin.offset(1 + i / 100, 0, 0) }))
  const skeletons = [30.123456, 31, 32].map((distance, i) => ({ id: i + 100, name: 'skeleton',
    type: 'hostile', position: origin.offset(0, 0, -distance) }))
  const outside = { id: 200, name: 'skeleton', type: 'hostile', position: origin.offset(32.01, 0, 0) }
  const invalid = { id: 201, name: 'skeleton', type: 'hostile', position: origin.offset(1, 0, 0), isValid: false }
  const bot = { entity: self, entities: Object.fromEntries([self, ...cows, ...skeletons, outside, invalid].map(e => [e.id, e])),
    game: {}, time: {} } as unknown as Bot
  const game = { bot, ready: true, radius: 8, signal: new AbortController().signal, ticks: 0,
    known: new Map(), inventory: () => ({}), inspectInventory: () => ({}), progress: { observe: () => {} } } as unknown as MineflayerGame
  const queried = getEntities(game, {})
  assert.equal(queried.radius, 32)
  assert.deepEqual(queried.origin, origin.toArray())
  assert.equal(queried.entities.length, 63)
  assert.deepEqual(queried.entities.slice(-3).map(e => e.id), [100, 101, 102])
  assert.deepEqual(queried.entities[60].pos, skeletons[0].position.toArray())
  assert.deepEqual(getEntities(game, { types: ['hostile'] }).entities.map(e => e.id), [100, 101, 102])
  const observed = MineflayerGame.prototype.observe.call(game)
  assert.equal(observed.nearby_entities.length, 63)
  assert.deepEqual(observed.nearby_entities.slice(-3).map(e => e.id), [100, 101, 102])
  const model = modelObservation(observed).nearby_entities
  assert.equal(model.count, 63)
  assert.equal(model.sectors.E.cow.count, 60)
  assert.deepEqual(model.sectors.E.cow.nearest.map(e => e.id), [2, 3])
  assert.equal(model.sectors.N.skeleton.count, 3)
  assert.deepEqual(model.sectors.N.skeleton.nearest.map(e => e.id), [100, 101])
  assert.equal(model.sectors.N.skeleton.nearest[0].position.z, skeletons[0].position.z)
  assert.equal(observed.nearby_entities.length, 63)
})

test('hurt attribution uses projectile owner packets and never a nearby-hostile guess', () => {
  const attacker = { id: 2, name: 'skeleton', type: 'hostile', position: new Vec3(3, 64, 0) }
  const bot = Object.assign(new EventEmitter(), {
    entity: { id: 1, position: new Vec3(0, 64, 0) }, health: 20,
    game: { dimension: 'overworld' },
    entities: { 2: attacker }, _client: new EventEmitter(),
  })
  const events = new AgentEvents()
  events.attach(bot as unknown as Bot, () => {})
  bot._client.emit('damage_event', { entityId: 1, sourceCauseId: 3, sourceDirectId: 99, sourceTypeId: 0 })
  bot.health = 18; bot.emit('health')
  bot.health = 16; bot.emit('health')
  const hurts = events.read({ since: 0, limit: 20 }).events.filter(event => event.type === 'hurt')
  assert.equal(hurts[0].monster_damage, true)
  assert.equal((hurts[0].damage_sources as { responsible_entity_id: number }[])[0].responsible_entity_id, 2)
  assert.equal(hurts[1].monster_damage, null)
  assert.equal((hurts[1].likely_attacker as { id: number }).id, 2)
  bot.game.dimension = 'the_nether'
  bot.emit('death')
  bot.game.dimension = 'overworld'
  assert.equal(events.lastDeath?.dimension, 'the_nether')
  assert.equal(events.read({ since: 0, limit: 20 }).events.find(event => event.type === 'death')?.dimension, 'the_nether')
})

test('repeated deaths preserve connection and the observable death event stream', async () => {
  const bot = Object.assign(new EventEmitter(), {
    entity: { id: 1, position: new Vec3(0, 64, 0), onGround: true },
    inventory: { slots: Array(46).fill(null) }, health: 20, food: 20,
    game: { dimension: 'overworld' }, time: {}, experience: {}, entities: {},
    _client: new EventEmitter(), blockAt: () => null,
  })
  const controller = new AbortController()
  let stopped = 0, disconnected = 0
  const session = { bot, alive: true, ready: true, signal: controller.signal,
    stop: () => { stopped++ }, disconnect: () => { disconnected++; controller.abort() },
  } as unknown as MineflayerGame
  const config = await readConfig('configs/text-smoke.json')
  const { server } = createAgentHttpServer(config, () => {}, async () => session)
  function request(method: string, path: string, body?: unknown): Promise<any> {
    const incoming = Object.assign(Readable.from(body === undefined ? [] : [Buffer.from(JSON.stringify(body))]), {
      method, url: `/api/v1/${path}`, headers: { host: '127.0.0.1:8080' },
    })
    return new Promise(resolve => server.emit('request', incoming, {
      writeHead: () => {}, end: (text: string) => resolve(JSON.parse(text)),
    }))
  }
  assert.equal((await request('POST', 'connect')).ok, true)
  for (let i = 0; i < 3; i++) bot.emit('death')
  assert.equal(disconnected, 0)
  assert.equal(stopped, 1)
  assert.equal(controller.signal.aborted, false)
  assert.equal((await request('GET', 'status')).ok, true)
  const stream = (await request('POST', 'events', { since: 0, limit: 20 })).result.events
  assert.equal(stream.filter((event: any) => event.type === 'death').length, 3)
  assert.equal(stream.some((event: any) => event.type === 'death_loop'), true)
})

test('Agent API routes visible block coordinates into dig and handles concurrent stop', async () => {
  const target = new Vec3(2, 64, 1)
  const buried = new Vec3(3, 64, 1)
  const anvil = new Vec3(1, 64, 0)
  type Window = NonNullable<Bot['currentWindow']>
  const anvilWindow = { type: 'minecraft:anvil', slots: Array(39).fill(null), inventoryStart: 3, inventoryEnd: 39 } as Window
  const names: string[] = []
  const log = { name: 'oak_log', type: 1, transparent: false, diggable: true, hardness: 2,
    getProperties: () => ({ axis: 'y' }), canHarvest: () => true }
  let sneaking = false
  const chats: string[] = []
  let navigations = 0
  let clearedSearches = 0
  let nextPosition: Vec3 | undefined
  let navigationFailure: Error | undefined
  const bot = Object.assign(new EventEmitter(), {
    entity: { position: new Vec3(0, 64, 0), onGround: true },
    inventory: { slots: Array(46).fill(null), count: () => 1 },
    recipesAll: () => [{ result: { id: 4, count: 4 }, requiresTable: false,
      ingredients: [{ id: 3, metadata: null, count: -1 }] }],
    health: 20, game: {}, time: {}, experience: {}, entities: {}, currentWindow: null as Window | null,
    pathfinder: { goto: async () => { navigations++; if (nextPosition) bot.entity.position = nextPosition; if (navigationFailure) throw navigationFailure },
      setGoal: (goal: unknown) => { assert.equal(goal, null); clearedSearches++ } },
    world: { raycast: () => ({ position: anvil }) },
    _client: Object.assign(new EventEmitter(), { write: (_packet: string, value: { name: string }) => { names.push(value.name) } }),
    supportFeature: () => false,
    getControlState: () => sneaking,
    setControlState: (_key: string, value: boolean) => { sneaking = value },
    chat: (message: string) => chats.push(message),
    registry: { blocksByName: { oak_log: { id: 1 }, stone: { id: 2 } }, blocks: {},
      itemsByName: { oak_planks: { id: 4 } }, items: { 3: { name: 'oak_log' }, 4: { name: 'oak_planks' } } },
    blockAt: (point: Vec3) => {
      if (point.floored().equals(anvil)) return { ...log, name: 'anvil', position: anvil }
      if (point.equals(target) || point.equals(buried)) return { ...log, position: point }
      if (point.equals(target.offset(0, 0, 1))) return { name: 'lava', transparent: true }
      return point.equals(target.offset(0, 1, 0)) ? { name: 'air', transparent: true } : null
    },
    openBlock: async () => { bot.currentWindow = anvilWindow; return anvilWindow },
    closeWindow: async () => { bot.currentWindow = null },
    findBlocks: (options: { matching: (block: unknown) => boolean; useExtraInfo: (block: unknown) => boolean }) =>
      [target, buried].filter(point => options.matching(bot.blockAt(point)) && options.useExtraInfo(bot.blockAt(point))),
  })
  const controller = new AbortController()
  let pending = false
  let pendingPartial: Record<string, unknown> | undefined
  let digFailure: ActionError | undefined
  let digTarget: string | undefined
  let stopCalls = 0
  let onStart = () => {}
  const advancements = new AgentAdvancements()
  const session = {
    bot, advancements, blockInReach: (point: Vec3) => bot.blockAt(point), alive: true, ready: true, signal: controller.signal,
    actionSignal: () => controller.signal,
    check: (signal: AbortSignal) => signal.throwIfAborted(),
    stop: () => { stopCalls++; sneaking = false },
    disconnect: () => controller.abort(),
    digAt: async (position: { x: number; y: number; z: number }, collect: boolean, signal: AbortSignal,
      _approach: unknown, collectionTarget?: string) => {
      digTarget = collectionTarget
      assert.deepEqual(position, { x: 2, y: 64, z: 1 })
      assert.equal(collect, true)
      if (digFailure) throw digFailure
      if (pending) {
        await new Promise<void>((_, reject) => {
          signal.addEventListener('abort', () => reject(pendingPartial
            ? new ActionError('timeout', 'Search failed while the action expired', pendingPartial) : signal.reason), { once: true })
          onStart()
        })
      }
      bot.inventory.slots[9] = { name: 'oak_log', count: 1 }
      return { dug: 'oak_log', gained: { oak_log: 1 } }
    },
  } as unknown as MineflayerGame
  const config = await readConfig('configs/text-smoke.json')
  config.runtime.tool_timeout_ms = 1000
  const { server } = createAgentHttpServer(config, () => {}, async () => session)
  function request(method: string, path: string, body?: unknown, host = '127.0.0.1:8080'): Promise<{ status: number; payload: any }> {
    const incoming = Object.assign(Readable.from(body === undefined ? [] : [Buffer.from(JSON.stringify(body))]), {
      method, url: `/api/v1/${path}`, headers: { host },
    })
    return new Promise(resolve => {
      let status = 0
      server.emit('request', incoming, {
        writeHead: (value: number) => { status = value },
        end: (json: string) => resolve({ status, payload: JSON.parse(json) }),
      })
    })
  }
  assert.equal((await request('POST', 'connect', {}, 'external.example')).status, 403)
  assert.equal((await request('GET', 'aimc/tools')).status, 404)
  assert.equal((await request('GET', 'status')).payload.error.code, 'not_connected')
  assert.equal((await request('POST', 'connect')).payload.ok, true)
  const beforeQuery = { slots: structuredClone(bot.inventory.slots), packets: names.length, stops: stopCalls }
  const recipeQuery = await request('POST', 'query_recipe', { item: 'oak_planks', count: 5 })
  assert.equal(recipeQuery.payload.ok, true)
  assert.equal(recipeQuery.payload.result.recipes[0].total_output, 8)
  assert.deepEqual(recipeQuery.payload.result.recipes[0].ingredients[0],
    { item: 'oak_log', metadata: null, per_recipe: 1, required: 2, available: 1, missing: 1 })
  assert.equal(navigations, 0)
  assert.equal(bot.currentWindow, null)
  assert.deepEqual({ slots: bot.inventory.slots, packets: names.length, stops: stopCalls }, beforeQuery)
  assert.equal((await request('POST', 'query_recipe', { item: 'oak_planks', count: 0 })).payload.error.code, 'bad_args')
  const navigate = { x: 0, y: 64, z: 0, range: 1 }
  const stayed = await request('POST', 'move_to', navigate)
  assert.equal(stayed.payload.ok, true)
  assert.deepEqual(stayed.payload.result, { pos: [0, 64, 0], already_within_range: true, moved_distance: 0, distance_to_target: 0 })
  assert.equal(navigations, 1)
  nextPosition = new Vec3(2, 64, 0)
  const moved = (await request('POST', 'move_to', { x: 3, y: 64, z: 0, range: 1 })).payload.result
  assert.deepEqual(moved, { pos: [2, 64, 0], already_within_range: false, moved_distance: 2, distance_to_target: 1 })
  // A path search timeout retains the true cause and measured partial movement.
  navigationFailure = Object.assign(new Error('Took too long to decide path to goal'), { name: 'Timeout' })
  nextPosition = new Vec3(4, 64, 0)
  const failed = (await request('POST', 'move_to', { x: 20, y: 64, z: 0, range: 1 })).payload
  assert.equal(failed.error.code, 'timeout')
  assert.equal(failed.error.timeout_kind, 'path_search')
  assert.equal(failed.error.action_status, 'failed')
  assert.equal(clearedSearches, 1)
  assert.equal(failed.error.message, 'Took too long to decide path to goal')
  assert.deepEqual(failed.error.start_position, [2, 64, 0])
  assert.deepEqual(failed.error.pos, [4, 64, 0])
  assert.equal(failed.error.moved_distance, 2)
  assert.equal(failed.error.distance_to_target, 16)
  navigationFailure = undefined
  // Omitting y accepts a path endpoint at another height; supplying y still constrains it.
  bot.entity.position = new Vec3(0, 64, 0)
  nextPosition = new Vec3(2, 80, 0)
  const horizontal = (await request('POST', 'move_to', { x: 3, z: 0, range: 1 })).payload
  assert.equal(horizontal.ok, true)
  assert.deepEqual(horizontal.result, { pos: [2, 80, 0], already_within_range: false,
    moved_distance: Math.hypot(2, 16), distance_to_target: 1 })
  const wrongHeight = (await request('POST', 'move_to', { x: 3, y: 64, z: 0, range: 1 })).payload
  assert.equal(wrongHeight.error.code, 'path_not_found')
  assert.equal(wrongHeight.error.distance_to_target, Math.hypot(1, 16))
  nextPosition = undefined
  bot.entity.position = new Vec3(0, 64, 0)
  assert.equal((await request('GET', 'status')).payload.result.ready, true)
  const { blocks } = (await request('POST', 'find_blocks', { types: ['oak_log'] })).payload.result
  const ranked = (await request('POST', 'find_blocks', { types: ['oak_log'], for_collection: true })).payload.result
  assert.deepEqual(ranked.blocks, blocks)
  assert.deepEqual(ranked.warnings.filter((w: {message:string}) => /lava/i.test(w.message)).map((w: {position:unknown}) => w.position),
    [{x:2,y:64,z:2}])
  assert.deepEqual(blocks.map((block: { pos: number[] }) => block.pos), [[2, 64, 1]])
  assert.deepEqual((await request('POST', 'find_blocks', { types: ['stone'] })).payload.result.blocks, [])
  for (const type of ['木', '石', 'Oak Log', 'wood', 'toString']) {
    const invalid = (await request('POST', 'find_blocks', { types: [type] })).payload
    assert.equal(invalid.error.code, 'unknown_block')
    assert.equal(invalid.error.block, type)
  }
  assert.deepEqual((await request('POST', 'get_block', { pos: blocks[0].pos })).payload.result, {
    name: 'oak_log', pos: [2, 64, 1], properties: { axis: 'y' }, diggable: true, hardness: 2, harvest_tool_ok: true,
  })
  assert.equal((await request('POST', 'get_block', { pos: [0, 64, 0] })).payload.error.code, 'not_loaded')
  assert.deepEqual((await request('POST', 'get_entities', { types: ['hostile'] })).payload.result.entities, [])
  assert.equal((await request('POST', 'advancements')).payload.error.code, 'not_ready')
  advancements.update({ advancementMapping: [{ key: 'minecraft:story/root', value: { requirements: [['table']] } }],
    progressMapping: [{ key: 'minecraft:story/root', value: [{ criterionIdentifier: 'table', criterionProgress: 123n }] }] })
  assert.equal((await request('POST', 'advancements', { status: 'completed' })).payload.result.advancements[0].completed_at, 123)
  assert.equal((await request('POST', 'chat', { message: ' /give player diamond' })).payload.error.code, 'bad_args')
  assert.equal((await request('POST', 'chat', { message: 'hello' })).payload.result.sent, true)
  assert.equal((await request('POST', 'chat', { message: 'hello again' })).payload.error.code, 'rate_limited')
  assert.deepEqual(chats, ['hello'])
  bot.emit('messagestr', 'hello')
  bot.health = 18
  bot.emit('health')
  const first = (await request('GET', 'events?since=0&limit=1')).payload.result
  assert.equal(first.events[0].type, 'spawn')
  assert.equal(first.has_more, true)
  const second = (await request('POST', 'events?since=0&limit=1', { since: first.last_seq, limit: 2 })).payload.result
  assert.deepEqual(second.events.map((event: { type: string }) => event.type), ['chat', 'hurt'])
  assert.equal(second.events[1].damage, 2)
  assert.equal((await request('POST', 'dig', { pos: [2, 64] })).payload.error.code, 'bad_args')
  assert.equal((await request('POST', 'dig', { pos: blocks[0].pos })).payload.result.gained.oak_log, 1)
  assert.equal(digTarget, undefined)
  assert.equal((await request('POST', 'dig', { pos: blocks[0].pos, collection_target: 'oak_log' })).payload.result.gained.oak_log, 1)
  assert.equal(digTarget, 'oak_log')
  assert.equal((await request('GET', 'inventory')).payload.result.items[0].name, 'oak_log')
  digFailure = new ActionError('goal_not_reached', 'Pickup path ended early', {
    dug: 'oak_log', gained: {}, incomplete_stage: 'pickup',
  })
  assert.deepEqual((await request('POST', 'dig', { pos: blocks[0].pos })).payload.error, {
    code: 'goal_not_reached', message: 'Pickup path ended early', dug: 'oak_log', gained: {}, incomplete_stage: 'pickup',
  })
  digFailure = new ActionError('timeout', 'Search limit reached', { timeout_kind: 'path_search' })
  const searchFailure = (await request('POST', 'dig', { pos: blocks[0].pos })).payload.error
  assert.equal(searchFailure.timeout_kind, 'path_search')
  assert.equal(searchFailure.action_status, 'failed')
  digFailure = undefined
  assert.equal((await request('POST', 'dig', { pos: blocks[0].pos })).payload.ok, true)
  const window = await request('POST', 'window/view', { target: { pos: anvil.toArray() } })
  assert.equal(window.payload.result.window, 'anvil')
  assert.deepEqual(window.payload.result.sections, { input: [], material: [], output: [] })
  assert.equal(bot.currentWindow, null)
  const partial = await request('POST', 'window/act', { pos: anvil.toArray(), ops: [
    { op: 'text', value: 'test' }, { op: 'take', from: 'output', count: 1 },
  ] })
  assert.equal(partial.payload.error.code, 'missing_item')
  assert.equal(partial.payload.error.failed_op, 1)
  assert.deepEqual(partial.payload.error.done, [{ op: 'text', value: 'test' }])
  assert.deepEqual(names, ['test'])
  assert.equal(bot.currentWindow, null)
  pending = true
  const started = new Promise<void>(resolve => { onStart = resolve })
  const dig = request('POST', 'dig', { pos: blocks[0].pos })
  await started
  assert.equal((await request('GET', 'status')).payload.result.busy, 'dig')
  assert.equal((await request('POST', 'dig', { pos: blocks[0].pos })).payload.error.code, 'busy')
  assert.equal((await request('POST', 'move_to', navigate)).payload.error.code, 'busy')
  assert.equal((await request('POST', 'posture', { sneak: true })).payload.result.sneaking, true)
  assert.equal(sneaking, true)
  assert.equal((await request('POST', 'stop')).payload.result.stopped, true)
  assert.equal((await dig).payload.error.interrupted_by, 'stop')
  assert.equal(stopCalls, 1)
  assert.equal(sneaking, true)
  assert.equal((await request('GET', 'status')).payload.result.busy, null)
  pendingPartial = { timeout_kind: 'path_search', dug: 'oak_log', gained: { oak_log: 1 }, incomplete_stage: 'pickup' }
  const budgetFailure = (await request('POST', 'dig', { pos: blocks[0].pos, timeout: 1 })).payload.error
  assert.equal(budgetFailure.code, 'timeout')
  assert.equal(budgetFailure.timeout_kind, 'tool_budget')
  assert.equal(budgetFailure.action_status, 'timed_out')
  assert.deepEqual(budgetFailure.gained, { oak_log: 1 })
  assert.equal((await request('GET', 'status')).payload.result.busy, null)
  assert.equal((await request('POST', 'disconnect')).payload.ok, true)
  assert.equal((await request('POST', 'connect')).payload.ok, true)
})

// Offline block/inventory packets and pathfinder outcomes. No live server.
// Use prismarine-world's actual shape raycaster rather than mocking visibility.
function approachFixture(target: Vec3, feet = new Vec3(-212.5, 71, -298.5), obstacles: Vec3[] = []) {
  const World = createRequire(import.meta.url)('prismarine-world')('1.21.1')
  const world = new World(null).sync
  const solid = [target, ...obstacles]
  world.getBlock = (point: Vec3) => ({ position: point.floored(),
    shapes: solid.some(p => p.equals(point.floored())) ? [[0, 0, 0, 1, 1, 1]] : [] })
  const bot = Object.assign(new EventEmitter(), {
    entity: { position: feet, eyeHeight: 1.62 }, world,
    blockAt: (point: Vec3) => ({ name: 'oak_log', position: point.floored() }),
    canDigBlock: () => true,
    pathfinder: { goto: async (_goal: any): Promise<void> => { throw new Error('No route') } },
  })
  const game = Object.assign(Object.create(MineflayerGame.prototype), {
    bot, signal: new AbortController().signal,
  }) as MineflayerGame
  return { actions: new AgentActions(game), bot }
}

test('block approach accepts the visible overhead rollout log without moving', async () => {
  const target = new Vec3(-213, 74, -299)
  const { actions, bot } = approachFixture(target)
  bot.pathfinder.goto = async () => { assert.fail('A visible log in reach needs no approach') }
  assert.equal((await actions.approachBlock(target, new AbortController().signal)).name, 'oak_log')
})

// Use 1.21.11 state IDs, collision shapes and the real face raycaster.
function collectionFixture(feet = new Vec3(.5, 64, .5)) {
  const require = createRequire(import.meta.url)
  const registry = require('minecraft-data')('1.21.11')
  const Block = require('prismarine-block')('1.21.11')
  const world = new (require('prismarine-world')('1.21.11'))(null).sync
  const cells = new Map<string, string | null>()
  const set = (point: Vec3, name: string | null) => cells.set(point.toString(), name)
  world.getBlock = (point: Vec3) => {
    const pos = point.floored(), name = cells.get(pos.toString())
    if (name === null) return null
    const block = Block.fromStateId(registry.blocksByName[name ?? 'air'].defaultState, 0)
    block.position = pos
    return block
  }
  const digs: string[] = []
  const inventory: Record<string, number> = {}
  const bot = Object.assign(new EventEmitter(), {
    registry, world, entity: { position: feet, width: .6, eyeHeight: 1.62 }, blockAt: world.getBlock,
    heldItem: { type: registry.itemsByName.iron_pickaxe.id }, pathfinder: { bestHarvestTool: () => null,
      goto: async () => { throw new ActionError('path_not_found', 'No route') } },
    getControlState: () => false, canDigBlock: () => true, lookAt: async () => {},
    dig: async (block: any) => {
      digs.push(block.name)
      set(block.position, 'air')
      const drop = registry.items[block.drops[0]]?.name
      if (drop) inventory[drop] = (inventory[drop] ?? 0) + 1
    },
  })
  const game = Object.assign(Object.create(MineflayerGame.prototype), { bot, log: () => {}, inventory: () => ({...inventory}),
    signal: new AbortController().signal }) as MineflayerGame
  const actions = new AgentActions(game)
  const collect = (pos: Vec3, name: string, signal = new AbortController().signal) => game.digAt(pos, true, signal,
    (target, active) => actions.approachBlock(target, active), name)
  return { bot, game, set, digs, collect }
}

test('collection exposes rollout jungle log and mines ore through stone with verified target drops', async () => {
  const tree = collectionFixture(new Vec3(2.5,85,4.5))
  const log = new Vec3(3,85,5)
  tree.set(log, 'jungle_log')
  for (const [x,z] of [[3,4],[2,5],[3,5]]) tree.set(new Vec3(x,86,z), 'jungle_leaves')
  for (const [x,z] of [[3,4],[2,5]]) tree.set(new Vec3(x,85,z), 'jungle_leaves')
  tree.set(new Vec3(2,84,4), 'jungle_leaves')
  assert.equal((await tree.collect(log,'jungle_log')).gained.jungle_log,1)
  assert.deepEqual(tree.digs,['jungle_leaves','jungle_leaves','jungle_log'])

  const mine = collectionFixture(), ore = new Vec3(3,65,0), direct = new Vec3(0,65,2)
  mine.set(ore, 'iron_ore')
  mine.set(direct, 'iron_ore')
  mine.set(new Vec3(1,65,0), 'stone')
  mine.set(new Vec3(2,65,0), 'deepslate')
  assert.deepEqual(prioritizeCollection(mine.game.bot,[ore,direct],p=>p,new CollectionWarnings()),[direct,ore])
  const result = await mine.collect(ore,'iron_ore')
  assert.deepEqual(mine.digs,['stone','deepslate','iron_ore'])
  assert.deepEqual(result.gained, {raw_iron:1})
})

test('automatic excavation preserves the floor, avoids lava and falling blocks, and requires a safe complete plan', async () => {
  const canopy = collectionFixture(new Vec3(-30.5,127,8.5))
  const log = new Vec3(-31,124,8)
  canopy.set(log, 'spruce_log')
  canopy.set(log.offset(0,1,0), 'spruce_leaves')
  canopy.set(log.offset(0,2,0), 'spruce_leaves')
  await assert.rejects(canopy.collect(log,'spruce_log'), {code:'path_not_found'})
  assert.deepEqual(canopy.digs,[])

  const edge = collectionFixture(new Vec3(.92,64,.5)), floor = new Vec3(1,63,0)
  edge.set(floor,'stone')
  await assert.rejects(edge.collect(floor,'stone'), {code:'unsafe_dig'})
  assert.deepEqual(edge.digs,[])
  const ledge = collectionFixture()
  ledge.set(floor,'stone')
  await assert.rejects(ledge.collect(floor,'stone'), {code:'unsafe_dig', message:'Mining would open a drop beside the player'})
  assert.deepEqual(ledge.digs,[])
  const ore = new Vec3(3,65,0), first = new Vec3(1,65,0), last = new Vec3(2,65,0)
  for (const unsafe of [first, last, ore]) for (const [offset,name] of [
    [new Vec3(0,0,1),'lava'], [new Vec3(0,1,0),'sand'], [new Vec3(0,1,0),'white_concrete_powder'],
    [new Vec3(0,1,0),'anvil'], [new Vec3(0,0,-1),null], [new Vec3(0,0,1),'gravel'],
  ] as const) {
    const mine = collectionFixture()
    mine.set(ore,'iron_ore'); mine.set(first,'stone'); mine.set(last,'stone')
    mine.set(unsafe.plus(offset),name)
    assert.equal(collectionPlan(mine.game.bot,ore),null)
    await assert.rejects(mine.collect(ore,'iron_ore'))
    assert.deepEqual(mine.digs,[])
  }
  const chest = collectionFixture()
  chest.set(ore,'iron_ore'); chest.set(first,'chest')
  assert.equal(collectionPlan(chest.game.bot,ore),null)
  const tunnel = collectionFixture(), deepOre = new Vec3(4,65,0)
  tunnel.set(deepOre,'iron_ore')
  for (const x of [1,2,3]) tunnel.set(new Vec3(x,65,0),'stone')
  await assert.rejects(tunnel.collect(deepOre,'iron_ore'),{code:'path_not_found'})
  assert.deepEqual(tunnel.digs,[])
})

test('mining stops when a hazard arrives during the dig, and cancellation preserves its reason', async () => {
  for (const interrupt of [false,true]) {
    const {game, bot, set} = collectionFixture(), point = new Vec3(2,65,0)
    set(point,'stone')
    const signal = new AbortController()
    let announce!: () => void
    const started = new Promise<void>(resolve => { announce = resolve })
    bot.dig = block => new Promise((_resolve, reject) => {
      Object.assign(bot, {targetDigBlock:block, stopDigging: () => reject(new Error('Digging aborted'))})
      announce()
    })
    const warnings = new CollectionWarnings()
    const pending = digForCollection(game.bot, bot.blockAt(point), signal.signal, warnings)
    await started
    const reason = new ActionError('interrupted','Hurt')
    if (interrupt) signal.abort(reason)
    else { set(point.offset(0,0,1),'lava'); bot.emit('blockUpdate') }
    await assert.rejects(pending, interrupt ? (error: unknown) => error === reason : {code:'unsafe_dig'})
    if (!interrupt) assert.deepEqual(warnings.fields().warnings?.map(w => w.position),[{x:2,y:65,z:1}])
    assert.equal(bot.blockAt(point).name,'stone')
    assert.equal(bot.listenerCount('physicsTick'),0)
    assert.equal(bot.listenerCount('blockUpdate'),0)
  }
})

test('collection reports the lava cell next to an obstruction even when it selects a safe ore', async () => {
  const mine = collectionFixture(), covered = new Vec3(3,65,0), safe = new Vec3(0,65,-2)
  const lava = new Vec3(1,65,1)
  mine.set(covered,'iron_ore'); mine.set(safe,'iron_ore')
  mine.set(new Vec3(1,65,0),'stone'); mine.set(lava,'lava')
  mine.game.findBlocks = () => [covered,safe].map(position => ({name:'iron_ore',position,dimension:'overworld'}))
  const result = await mine.game.collect('iron_ore',1,8,new AbortController().signal)
  assert.equal(result.collected,1)
  assert.deepEqual(mine.digs,['iron_ore'])
  const warnings = result.warnings ?? []
  assert.equal(warnings.length,1)
  assert.match(warnings[0].message,/lava/i)
  assert.deepEqual(warnings[0].position,{x:1,y:65,z:1})
  await assert.rejects(mine.collect(covered,'iron_ore'),{
    code:'path_not_found',details:{warnings},
  })
  mine.set(lava,'air')
  const next = await mine.collect(covered,'iron_ore')
  assert.equal(Object.hasOwn(next,'warnings'),false)
})

test('interaction approach accepts a collisionless lever and still rejects an intervening wall', async () => {
  const target=new Vec3(2,64,0), feet=new Vec3(.5,64,.5)
  for (const blocked of [false,true]) {
    const {actions,bot}=approachFixture(target,feet,blocked ? [new Vec3(1,65,0)] : [])
    const read=bot.world.getBlock
    bot.world.getBlock=(point: Vec3) => point.floored().equals(target) ? {position:target,shapes:[]} : read(point)
    if (blocked) await assert.rejects(actions.approachBlock(target,new AbortController().signal),
      (error: unknown) => error instanceof ActionError && error.code==='path_not_found')
    else await actions.approachBlock(target,new AbortController().signal)
  }
})

test('block approach rejects occluded and distant targets even if canDigBlock would accept', async () => {
  const feet = new Vec3(.5, 64, .5)
  for (const [target, obstacles] of [
    [new Vec3(3, 65, 0), [new Vec3(1, 65, 0)]],
    [new Vec3(7, 65, 0), []],
  ] as [Vec3, Vec3[]][]) {
    const { actions } = approachFixture(target, feet, obstacles)
    await assert.rejects(actions.approachBlock(target, new AbortController().signal),
      (error: unknown) => error instanceof ActionError && error.code === 'path_not_found')
  }
})

test('block approach searches using visible eye geometry at candidate feet cells', async () => {
  const target = new Vec3(-213, 74, -299)
  const { actions, bot } = approachFixture(target, new Vec3(-220.5, 71, -298.5))
  bot.pathfinder.goto = async goal => {
    assert.equal(goal.isEnd(bot.entity.position.floored()), false)
    const arrival = new Vec3(-212.5, 71, -298.5)
    assert.equal(goal.isEnd(arrival.floored()), true)
    bot.entity.position = arrival
  }
  await actions.approachBlock(target, new AbortController().signal)
})

test('block approach rechecks actual fractional eyes after the pathfinder reaches a feet cell', async () => {
  const target = new Vec3(-4, 65, 0)
  const { actions, bot } = approachFixture(target, new Vec3(10.5, 64, .5))
  bot.pathfinder.goto = async goal => {
    // The node center meets the goal, but the actual position is farther away.
    bot.entity.position = new Vec3(.99, 64, .01)
    assert.equal(goal.isEnd(bot.entity.position.floored()), true)
  }
  await assert.rejects(actions.approachBlock(target, new AbortController().signal),
    (error: unknown) => error instanceof ActionError && error.code === 'out_of_reach')
})

test('block approach preserves cancellation even when the target is already visible', async () => {
  const target = new Vec3(-213, 74, -299)
  const { actions } = approachFixture(target)
  const reason = new ActionError('interrupted', 'Stopped')
  await assert.rejects(actions.approachBlock(target, AbortSignal.abort(reason)), error => error === reason)
})

function digFixture() {
  const target = new Vec3(2, 64, 1)
  const block = { name: 'oak_log', type: 1, position: target, diggable: true, drops: [1], canHarvest: () => true }
  let broken = false
  const inventory: Record<string, number> = {}
  const logs: { type: string; data: any }[] = []
  const bot = {
    entity: { id: 1, position: new Vec3(1.5, 64, .5) },
    entities: { 2: { id: 2, position: target.offset(.5, .1, .5), getDroppedItem: () => ({ name: 'oak_log' }) } },
    inventory: { items: () => Object.entries(inventory).map(([name, count]) => ({ name, count })) },
    registry: { items: { 1: { name: 'oak_log' } } }, heldItem: null,
    blockAt: () => broken ? { name: 'air', type: 0, position: target } : block,
    canDigBlock: () => true, getControlState: () => false,
    dig: async () => { broken = true },
    pathfinder: { bestHarvestTool: () => null, goto: async () => {}, setGoal: (_goal: unknown) => {} },
  }
  const game = Object.assign(Object.create(MineflayerGame.prototype), {
    bot, signal: new AbortController().signal,
    log: (type: string, data: any) => logs.push({ type, data }),
  }) as MineflayerGame
  return { game, bot, target, inventory, logs }
}

test('confirmed inventory pickup wins a path end error both before and after movement settles', async () => {
  for (const pickupDelay of [0, 75]) {
    const { game, bot, target, inventory, logs } = digFixture()
    bot.pathfinder.goto = async () => {
      if (pickupDelay) setTimeout(() => { inventory.oak_log = 1 }, pickupDelay)
      else inventory.oak_log = 1
      // goto returns while the bot is outside the exact drop cell.
    }
    const result = await game.digAt(target, true, new AbortController().signal)
    assert.equal(result.dug, 'oak_log')
    assert.deepEqual(result.gained, { oak_log: 1 })
    assert.equal(logs.find(entry => entry.type === 'navigation_started')?.data.entity_id, 2)
  }
})

test('movement ending without inventory evidence reports the confirmed dig and unfinished pickup', async () => {
  for (const reached of [true, false]) {
    const { game, bot, target, inventory } = digFixture()
    bot.pathfinder.goto = async () => {
      if (reached) bot.entity.position = target
      inventory.stick = 2 // Confirmed unrelated gain must also survive failure.
    }
    game.waitUntil = async (check, signal, timeout) => {
      game.check(signal)
      assert.equal(timeout, 5000)
      assert.equal(check(), false)
      throw new ActionError('effect_unconfirmed', 'No inventory increment before the bounded wait ended')
    }
    await assert.rejects(game.digAt(target, true, new AbortController().signal), (error: unknown) => {
      assert.ok(error instanceof ActionError)
      assert.equal(error.code, reached ? 'effect_unconfirmed' : 'goal_not_reached')
      const details = error.details as { dug: string; dig_ms: number; gained: Record<string, number>; incomplete_stage: string }
      assert.equal(details.dug, 'oak_log')
      assert.ok(details.dig_ms >= 0)
      assert.deepEqual(details.gained, { stick: 2 })
      assert.equal(details.incomplete_stage, 'pickup')
      return true
    })
  }
})

test('pickup pathfinder failures preserve their timeout/path category and confirmed dig', async () => {
  for (const [name, code] of [['Timeout', 'timeout'], ['NoPath', 'path_not_found']]) {
    const { game, bot, target } = digFixture()
    let cleared = 0
    bot.pathfinder.setGoal = goal => { assert.equal(goal, null); cleared++ }
    bot.pathfinder.goto = async () => { throw Object.assign(new Error('Path search failed'), { name }) }
    game.waitUntil = async () => { throw new ActionError('effect_unconfirmed', 'No pickup') }
    await assert.rejects(game.digAt(target, true, new AbortController().signal), (error: unknown) => {
      assert.ok(error instanceof ActionError)
      assert.equal(error.code, code)
      assert.equal((error.details as { dug: string }).dug, 'oak_log')
      assert.equal((error.details as { incomplete_stage: string }).incomplete_stage, 'pickup')
      assert.equal((error.details as { timeout_kind?: string }).timeout_kind, name === 'Timeout' ? 'path_search' : undefined)
      assert.equal(cleared, name === 'Timeout' ? 1 : 0)
      return true
    })
  }
})

test('native goto search timeout settles and clears its remaining route before another approach', async () => {
  const target = new Vec3(7, 65, 0)
  const { actions, bot } = approachFixture(target, new Vec3(.5, 64, .5))
  const goto = createRequire(import.meta.url)('mineflayer-pathfinder/lib/goto.js')
  let activeGoal: unknown, attempts = 0, cleared = 0
  Object.assign(bot.pathfinder, {
    setGoal: (goal: unknown) => {
      activeGoal = goal
      if (goal === null) { cleared++; return }
      attempts++
      queueMicrotask(() => bot.emit('path_update', { status: 'timeout', path: [{ x: 1, y: 64, z: 0 }] }))
    },
    goto: (goal: unknown) => {
      if (attempts) assert.equal(activeGoal, null)
      return goto(bot, goal)
    },
  })
  for (let i = 0; i < 2; i++) {
    await assert.rejects(actions.approachBlock(target, new AbortController().signal), (error: unknown) => {
      assert.ok(error instanceof ActionError)
      assert.equal(error.code, 'timeout')
      assert.deepEqual(error.details, { timeout_kind: 'path_search' })
      assert.equal(activeGoal, null)
      for (const event of ['path_update', 'goal_reached', 'goal_updated', 'path_stop']) assert.equal(bot.listenerCount(event), 0)
      return true
    })
  }
  assert.equal(attempts, 2)
  assert.equal(cleared, 2)
})

test('a low opening permits nearby pickup without entering the item cell or inventing a gain', async () => {
  const { game, bot, target, inventory } = digFixture()
  Object.assign(bot.entity, { onGround: true })
  const originalBlockAt = bot.blockAt
  Object.assign(bot, {
    blockAt: (point: Vec3) => point.y === 63 ? { name: 'stone', boundingBox: 'block' } : originalBlockAt(),
    lookAt: async () => {},
    setControlState: (control: string, value: boolean) => {
      if (control === 'forward' && value) inventory.oak_log = 1
    },
  })
  Object.assign(bot.pathfinder, { setGoal: () => {}, goto: async () => { throw new Error('Item cell has no standing space') } })
  const result = await game.digAt(target, true, new AbortController().signal)
  assert.deepEqual(result.gained, { oak_log: 1 })
  assert.deepEqual(bot.entity.position, new Vec3(1.5, 64, .5))
})

test('pickup follows the observed item when its initial cell changes', async () => {
  const { game, bot, target, inventory } = digFixture()
  bot.pathfinder.goto = async (goal?: any) => {
    const drop = bot.entities[2]
    drop.position = target.offset(2.5, .1, .5)
    assert.equal(goal.hasChanged(), true)
    assert.equal(goal.isEnd(drop.position.floored()), true)
    inventory.oak_log = 1
  }
  const result = await game.digAt(target, true, new AbortController().signal)
  assert.deepEqual(result.gained, { oak_log: 1 })
})

test('nearby placement excludes body overlap across a fractional block edge', async () => {
  const entity = { position: new Vec3(.95, 64, .5), width: .6, height: 1.8 }
  let selected: { x: number; y: number; z: number } | undefined
  const game = Object.assign(Object.create(MineflayerGame.prototype), {
    signal: new AbortController().signal,
    bot: { entity, inventory: { items: () => [{ name: 'crafting_table', count: 1 }] },
      blockAt: (p: Vec3) => p.y === 63 ? { name: 'stone', boundingBox: 'block' } : { name: 'air' } },
    place: async (_name: string, reference: { x: number; y: number; z: number }) => {
      selected = { ...reference, y: reference.y + 1 }
      return { position: selected }
    },
  }) as MineflayerGame
  await game.placeNearby('crafting_table', new AbortController().signal)
  assert.ok(selected)
  // Both x=0 and x=1 intersect the body at z=0; x=1 is the closest
  // incorrectly accepted candidate when only the floored feet are excluded.
  assert.ok(selected.z !== 0 || (selected.x !== 0 && selected.x !== 1))
})

test('pickup cancellation preserves partial effects through the scheduler and excludes later inventory changes', async () => {
  const { game, target, inventory } = digFixture()
  let disconnected = false
  const scheduler = new Scheduler(() => {}, () => { disconnected = true }, () => {})
  const result = await scheduler.run('dig', 'dig', {}, 25, new AbortController().signal,
    signal => game.digAt(target, true, signal))
  assert.equal(result.status, 'timed_out')
  assert.equal(result.error?.code, 'timeout')
  const details = result.error?.details as { dug: string; gained: Record<string, number>; incomplete_stage: string }
  assert.equal(details.dug, 'oak_log')
  assert.equal(details.incomplete_stage, 'pickup')
  assert.deepEqual(details.gained, {})
  assert.equal(disconnected, false)
  inventory.oak_log = 1
  assert.deepEqual(details.gained, {})
})

function deferredRoute() {
  let resolve!: () => void, reject!: (reason: Error) => void
  const promise = new Promise<void>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}

test('inventory gain stops an in-flight pickup route and waits for the cancelled goto', async () => {
  const { game, bot, target, inventory } = digFixture()
  const started = deferredRoute(), route = deferredRoute(), stopped = deferredRoute()
  bot.pathfinder.goto = () => { started.resolve(); return route.promise }
  bot.pathfinder.setGoal = goal => { assert.equal(goal, null); stopped.resolve() }
  let settled = false
  const dig = game.digAt(target, true, game.signal).finally(() => { settled = true })
  await started.promise
  inventory.oak_log = 1
  await stopped.promise
  assert.equal(settled, false)
  route.reject(new Error('GoalChanged'))
  assert.deepEqual((await dig).gained, { oak_log: 1 })
})

test('a stationary route replans once after the old goto settles, then reports a stall', async t => {
  const { actions, bot } = approachFixture(new Vec3(8, 64, 0))
  t.mock.timers.enable({ apis: ['setInterval'] })
  let now = 0, attempts = 0
  t.mock.method(performance, 'now', () => now)
  let route = deferredRoute()
  bot.pathfinder.goto = () => { attempts++; route = deferredRoute(); return route.promise }
  Object.assign(bot.pathfinder, { setGoal: () => route.reject(new Error('GoalChanged')) })
  const move = actions.approachBlock(new Vec3(8, 64, 0), new AbortController().signal)
  now = 3500
  t.mock.timers.tick(500)
  await Promise.resolve()
  assert.equal(attempts, 2)
  now = 8000
  t.mock.timers.tick(500)
  await assert.rejects(move, (e: unknown) => e instanceof ActionError && e.code === 'path_not_found' && (e.details as any).stalled)
})

test('block approach clears the obstructing leaf after path search fails', async () => {
  const tree = collectionFixture()
  const target = new Vec3(3, 65, 0)
  tree.set(target, 'oak_log')
  tree.set(new Vec3(1, 65, 0), 'oak_leaves')
  const actions = new AgentActions(tree.game)
  const reached = await actions.approachBlock(target, new AbortController().signal)
  assert.equal(reached.name, 'oak_log')
  assert.deepEqual(tree.digs, ['oak_leaves'])
})

test('stalled navigation releases nudge controls when the caller cancels', async t => {
  const { actions, bot } = approachFixture(new Vec3(8, 64, 0))
  t.mock.timers.enable({ apis: ['setInterval'] })
  let now = 0
  t.mock.method(performance, 'now', () => now)
  const route = deferredRoute(), nudged = deferredRoute(), controller = new AbortController()
  const controls = new Map<string, boolean>()
  bot.pathfinder.goto = () => route.promise
  Object.assign(bot.pathfinder, { setGoal: () => route.reject(new Error('GoalChanged')) })
  Object.assign(bot, { setControlState(name: string, active: boolean) {
    controls.set(name, active)
    if (active && name === 'left') nudged.resolve()
  } })
  const move = actions.approachBlock(new Vec3(8, 64, 0), controller.signal)
  now = 3500
  t.mock.timers.tick(500)
  await nudged.promise
  const reason = new ActionError('interrupted', 'stop')
  controller.abort(reason)
  await assert.rejects(move, error => error === reason)
  assert.deepEqual([...controls.values()], [false, false, false])
})
