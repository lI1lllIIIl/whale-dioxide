'use strict'

const assert = require('node:assert/strict')
const { EventEmitter, once } = require('node:events')
const fs = require('node:fs')
const http = require('node:http')
const os = require('node:os')
const path = require('node:path')
const { test } = require('node:test')
const mineflayer = require('mineflayer')
const { Vec3 } = require('vec3')
const { DEFAULTS, loadConfig } = require('../src/config')
const { ApiError, Session, api, configure } = require('../src/session')
const { dispatch } = require('../src/dispatch')
const web = require('../src/http')

function pathingBot() {
  return Object.assign(new EventEmitter(), {
    entity: { position: new Vec3(0, 64, 0) },
    game: { dimension: 'overworld' },
    pathfinder: { setGoal() {}, goto() { return Promise.resolve() } }
  })
}

test('chat bypasses the action lock without changing the running action or held keys', async t => {
  configure({ config: DEFAULTS, createReadiness: () => ({ guardsWorld: true, isReady: () => true }) })
  const s = new Session('token', 'ChatProbe', { name: 'ChatProbe' }, {})
  s.bot = { entity: { position: new Vec3(0, 64, 0) }, health: 20, chat: t.mock.fn() }
  s.worldReady = true
  const releaseHeld = t.mock.method(s, 'releaseHeld', () => assert.fail('chat released the held keys'))
  const posture = t.mock.method(s, 'applyPosture', () => {})
  let finish
  t.mock.method(api, 'control', () => new Promise(resolve => { finish = resolve }))

  const action = dispatch(s, 'control', { stop_on: ['hurt'] })
  const lock = s.busy
  const stopOn = s.activeStopOn
  assert.equal(lock.name, 'control')
  assert.equal((await dispatch(s, 'control', {})).body.error.code, 'busy')
  assert.deepEqual((await dispatch(s, 'chat', { message: 'Working' })).body.result, { sent: true })
  assert.equal((await dispatch(s, 'chat', { message: 'Still working' })).body.error.code, 'rate_limited')
  assert.equal(s.busy, lock)
  assert.equal(s.activeStopOn, stopOn)
  assert.equal(s.interruptedBy, null)
  assert.equal(posture.mock.callCount(), 0)
  finish({ controlled: true })
  assert.deepEqual((await action).body.result, { controlled: true })

  const held = { keys: ['sneak'] }
  s.heldControl = held
  s.lastChatAt = Date.now() - 1000
  s.bot.chat.mock.mockImplementation(() => assert.equal(s.busy, null))
  assert.equal((await dispatch(s, 'chat', { message: '/' })).body.error.code, 'bad_args')
  assert.deepEqual((await dispatch(s, 'chat', { message: 'Holding sneak' })).body.result, { sent: true })
  assert.equal(s.heldControl, held)
  assert.equal(releaseHeld.mock.callCount(), 0)
  assert.equal(posture.mock.callCount(), 1)
  s.alive = false
  assert.equal((await dispatch(s, 'chat', { message: 'Dead' })).body.error.code, 'dead')
  assert.equal(s.bot.chat.mock.callCount(), 2)
})

test('keep the teleport ID guard when the protocol packet table is unavailable', t => {
  const write = t.mock.fn()
  const client = Object.assign(new EventEmitter(), {
    state: 'play',
    write
  })
  const bot = Object.assign(new EventEmitter(), {
    version: 'unavailable-test-version', _client: client, loadPlugin() {}
  })
  t.mock.method(mineflayer, 'createBot', () => bot)
  configure({ config: DEFAULTS, createReadiness: () => ({ attach() {} }) })
  const session = new Session('test', 'PacketProbe', {}, {})
  session.connect()
  client.write('keep_alive', {})
  assert.equal(client.write('teleport_confirm', {}), false)
  assert.deepEqual(write.mock.calls.map(({ arguments: args }) => args[0]), ['keep_alive'])
  assert.equal(session.nearestHostile(24), null)
})

test('status distinguishes a pending direct login from a closed connection', async () => {
  const session = { profile: { name: 'ReconnectProbe' }, bot: { entity: undefined }, readiness: {} }
  assert.deepEqual(await api.status(session),
    { username: 'ReconnectProbe', ready: false, readiness_state: 'loading_world' })
  session.bot = null
  await assert.rejects(api.status(session), { code: 'not_connected' })
})

test('repeated deaths preserve the session and emit the usual death events', async t => {
  const client = Object.assign(new EventEmitter(), { state: 'play', write() {} })
  const bot = Object.assign(pathingBot(), {
    version: 'unavailable-test-version',
    _client: client,
    loadPlugin() {},
    quit: t.mock.fn()
  })
  t.mock.method(mineflayer, 'createBot', () => bot)
  configure({ config: DEFAULTS, createReadiness: () => ({ attach() {} }) })
  const session = new Session('test', 'DeathProbe', { name: 'DeathProbe' }, {})
  session.connect()
  const dimensions = ['overworld', 'the_nether', 'the_end', 'overworld']
  bot.game = {}
  for (const dimension of dimensions) {
    bot.game.dimension = dimension
    session.alive = true
    bot.emit('death')
    assert.equal(session.alive, false)
    assert.equal(session.bot, bot)
    assert.equal(session.lastDeath.dimension, dimension)
  }
  bot.game.dimension = 'the_end'
  assert.equal(session.lastDeath.dimension, 'overworld')
  assert.deepEqual(session.events.map(event => event.dimension), dimensions)
  assert.equal(bot.quit.mock.callCount(), 0)
  assert.deepEqual(session.events.map(event => event.type), ['death', 'death', 'death', 'death'])
  session.bot = null
  assert.deepEqual(await api.connect(session), { ok: true, reconnect: true })
})

test('disconnect aborts pending pathfinding and cleans up the original bot', { timeout: 1000 }, async () => {
  for (const y of [undefined, 64]) {
    const bot = pathingBot()
    const replacement = pathingBot()
    const s = { bot }
    const cleared = []
    bot.pathfinder.setGoal = goal => cleared.push(goal)
    bot.pathfinder.goto = () => new Promise(() => {})
    replacement.pathfinder.setGoal = () => assert.fail('cleared the new bot goal')
    const moving = api.move_to(s, { x: 10, y, z: 0 })
    s.bot = replacement
    bot.emit('end')
    await assert.rejects(moving, { code: 'not_connected' })
    assert.deepEqual(cleared, [null])
    assert.equal(bot.listenerCount('end'), 0)
    assert.equal(bot.listenerCount('path_reset'), 0)
  }
})

test('move_to validates coordinates before calling pathfinder', async t => {
  const bot = pathingBot()
  const goto = t.mock.method(bot.pathfinder, 'goto')
  for (const args of [{ z: 0 }, { x: 1 }, { x: 0, z: '' }, { x: 0, y: 'bad', z: 0 }]) {
    await assert.rejects(api.move_to({ bot }, args), { code: 'bad_args' })
  }
  assert.equal(goto.mock.callCount(), 0)
  await api.move_to({ bot }, { x: '10', z: '0' })
  assert.equal(goto.mock.calls[0].arguments[0].x, 10)
})

test('attack does not hit or clear a replacement bot after disconnect during aiming', async t => {
  const bot = pathingBot()
  const replacement = pathingBot()
  const s = { bot }
  const target = { type: 'hostile', position: new Vec3(1, 64, 0), height: 2, isValid: true }
  bot.entities = { 1: target }
  bot.inventory = { items: () => [] }
  bot.lookAt = async () => { s.bot = replacement }
  bot.attack = t.mock.fn()
  const go = t.mock.method(bot.pathfinder, 'setGoal')
  const newGoal = t.mock.method(replacement.pathfinder, 'setGoal')
  await assert.rejects(api.attack(s, { entity_id: 1 }), { code: 'not_connected' })
  assert.equal(bot.attack.mock.callCount(), 0)
  assert.equal(go.mock.calls.at(-1).arguments[0], null)
  assert.equal(newGoal.mock.callCount(), 0)
})

test('login rate-limit config rejects zero instead of silently defaulting', t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mc-api-config-'))
  const file = path.join(dir, 'config.json')
  t.after(() => { fs.unlinkSync(file); fs.rmdirSync(dir) })
  for (const key of Object.keys(DEFAULTS.http.loginRateLimit)) {
    fs.writeFileSync(file, JSON.stringify({ http: { loginRateLimit: { [key]: 0 } } }))
    assert.throws(() => loadConfig(file), new RegExp(key + ' must be a positive integer'))
  }
})

function login(port, body, headers) {
  return new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.2', port, path: '/api/v1/auth/login', method: 'POST', headers }, res => {
      let data = ''
      res.setEncoding('utf8')
      res.on('data', chunk => { data += chunk })
      res.on('end', () => resolve({ status: res.statusCode, body: JSON.parse(data) }))
      res.on('error', reject)
    })
    req.on('error', reject)
    for (const chunk of body) req.write(chunk)
    req.end()
  })
}

test('HTTP body limit covers declared and streamed sizes and preserves UTF-8', async t => {
  const authenticate = t.mock.fn(async () => { throw new ApiError('invalid_credentials', 'test login') })
  web.configure({
    config: {
      ...DEFAULTS,
      http: { host: '127.0.0.2', port: 0, loginRateLimit: { ...DEFAULTS.http.loginRateLimit, maxFailsPerIp: 1 } }
    },
    authProvider: { authenticate }
  })
  const server = web.start()
  t.after(() => new Promise(resolve => server.close(resolve)))
  await once(server, 'listening')
  const { port } = server.address()
  const limit = 1024 * 1024
  for (const headers of [{ 'Content-Length': limit + 1 }, { 'Transfer-Encoding': 'chunked' }]) {
    const result = await login(port, [Buffer.alloc(limit, 32), Buffer.from(' ')], headers)
    assert.equal(result.status, 413)
    assert.equal(result.body.error.code, 'body_too_large')
  }
  assert.equal(authenticate.mock.callCount(), 0)

  const boundary = Buffer.alloc(limit, 32)
  const json = Buffer.from('{"username":"玩家"}')
  json.copy(boundary)
  const split = json.indexOf(Buffer.from('玩')) + 1
  const response = await login(port, [boundary.subarray(0, split), boundary.subarray(split)], { 'Content-Length': limit })
  assert.equal(response.status, 401)
  assert.equal(authenticate.mock.calls[0].arguments[0].username, '玩家')
  const blocked = await login(port, [json], { 'Content-Length': json.length })
  assert.equal(blocked.status, 429)
})

test('advancements returns not_ready (not wrong_server) in direct mode while reloading chunks after respawn (b153265)', async () => {
  const { Vec3 } = require('vec3')
  const { configure, Session } = require('../src/session')
  const { dispatch } = require('../src/dispatch')
  configure({ config: {}, createReadiness: () => ({ guardsWorld: false, isReady: () => true }) })
  const s = new Session('tok', 'DirectBot', { name: 'DirectBot', id: '0000' }, {})
  s.bot = { entity: { position: new Vec3(0, 64, 0) } }
  s.advancementsReady = true
  s.worldReady = false

  const res = await dispatch(s, 'advancements', {})
  assert.equal(res.body.ok, false)
  assert.equal(res.body.error.code, 'not_ready')

  s.readiness = { guardsWorld: false, isReady: () => false }
  const res2 = await dispatch(s, 'advancements', {})
  assert.equal(res2.body.ok, false)
  assert.equal(res2.body.error.code, 'wrong_server')

  s.readiness = { guardsWorld: false, isReady: () => true }
  s.worldReady = true
  const res3 = await dispatch(s, 'advancements', {})
  assert.equal(res3.body.ok, true)
})

test('place syncs held_item_slot, retries with slot toggle on air refusal, and rejects wrong-block placement', async () => {
  const { Vec3 } = require('vec3')
  const { configure, Session } = require('../src/session')
  const { dispatch } = require('../src/dispatch')
  configure({ config: {}, createReadiness: () => ({ guardsWorld: false, isReady: () => true }) })

  // Case 1: first placeBlock fails (server still air due to hotbar desync), second succeeds after slot toggle
  const writes = []
  let placedBlock = { name: 'air', boundingBox: 'empty', position: new Vec3(2, 64, 0) }
  let placeCalls = 0
  const s = new Session('tok', 'PlaceBot', { name: 'PlaceBot', id: '0001' }, {})
  s.mcData = { blocksByName: { crafting_table: { id: 58 }, spruce_log: { id: 17 } } }
  s.worldReady = true
  s.bot = {
    entity: { position: new Vec3(0, 64, 0) },
    quickBarSlot: 2,
    currentWindow: null,
    _client: { write: (name, data) => writes.push([name, data]) },
    inventory: { items: () => [{ name: 'crafting_table', slot: 38, count: 1 }] },
    equip: async () => {},
    updateHeldItem: () => {},
    setControlState: () => {},
    blockAt: (p) => {
      if (p.x === 2 && p.y === 64 && p.z === 0) return placedBlock
      if (p.x === 2 && p.y === 63 && p.z === 0) return { name: 'grass_block', boundingBox: 'block', position: new Vec3(2, 63, 0) }
      return { name: 'air', boundingBox: 'empty', position: p }
    },
    placeBlock: async () => {
      placeCalls++
      if (placeCalls === 1) throw new Error('Server refused to place crafting_table at (2, 64, 0): the block is still air')
      placedBlock = { name: 'crafting_table', boundingBox: 'block', position: new Vec3(2, 64, 0) }
    },
  }
  const okRes = await dispatch(s, 'place', { item: 'crafting_table', x: 2, y: 64, z: 0 })
  assert.equal(okRes.body.ok, true)
  assert.equal(okRes.body.result.placed, 'crafting_table')
  assert.equal(placeCalls, 2)
  assert.ok(writes.some(([n, d]) => n === 'held_item_slot' && d.slotId === 3), 'expected toggle to slot 3 on retry')
  assert.ok(writes.some(([n, d]) => n === 'held_item_slot' && d.slotId === 2), 'expected sync back to slot 2')

  // Case 2: server places wrong block (spruce_log instead of crafting_table) -> must fail honestly with place_failed
  placedBlock = { name: 'air', boundingBox: 'empty', position: new Vec3(2, 64, 0) }
  s.bot.placeBlock = async () => {
    placedBlock = { name: 'spruce_log', boundingBox: 'block', position: new Vec3(2, 64, 0) }
  }
  const badRes = await dispatch(s, 'place', { item: 'crafting_table', x: 2, y: 64, z: 0 })
  assert.equal(badRes.body.ok, false)
  assert.equal(badRes.body.error.code, 'place_failed')
  assert.match(badRes.body.error.message, /spruce_log instead of crafting_table/)
})
