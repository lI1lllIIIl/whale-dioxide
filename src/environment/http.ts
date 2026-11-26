import { tickController } from '../../scripts/experiments/tick_interrupt/embedded.mjs'
import { createServer, type IncomingMessage } from 'node:http'
import { randomUUID } from 'node:crypto'
import { pathToFileURL } from 'node:url'
import { readConfig, type Config } from '../config.ts'
import type { Log } from '../contracts.ts'
import { ActionError, failure } from '../runtime/errors.ts'
import { Scheduler } from '../runtime/scheduler.ts'
import { MineflayerGame } from './mineflayer.ts'
import { AgentActions, entityRef } from './http-actions.ts'
import { AgentEvents, effects, entities, getBlock, getEntities, inventory, vehicle } from './http-observe.ts'
import { air, badArgs, isObject, name, number, pos, position, registryName, type Body } from './http-values.ts'
import { runWindow } from './http-window.ts'
import { queryRecipe } from './http-recipes.ts'
import { CollectionWarnings, prioritizeCollection } from './collection-dig.ts'

class RequestError extends ActionError {
  constructor(status: number, code: string, message: string) {
    super(code, message)
    this.status = status
  }
  status: number
}

const ageCrops = new Set(['wheat', 'carrots', 'potatoes', 'beetroots', 'nether_wart', 'cocoa', 'torchflower_crop', 'pitcher_crop', 'sweet_berry_bush'])
const neighbors = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const

async function readBody(request: IncomingMessage): Promise<Body> {
  const chunks: Buffer[] = []
  let bytes = 0
  for await (const chunk of request) {
    bytes += chunk.length
    if (bytes <= 65536) chunks.push(chunk)
  }
  if (bytes > 65536) throw new RequestError(400, 'bad_json', 'Request body exceeds 64 KiB')
  if (!bytes) return {}
  let value: unknown
  try { value = JSON.parse(Buffer.concat(chunks).toString('utf8')) }
  catch { throw new RequestError(400, 'bad_json', 'Request body is not valid JSON') }
  if (!isObject(value)) throw badArgs('Expected a JSON object')
  return value
}

function findBlocks({ bot }: MineflayerGame, body: Body) {
  const { types, radius = 16, limit = 20, properties, mature } = body
  if (types !== undefined && (!Array.isArray(types) || !types.length || types.some(type => typeof type !== 'string'))) {
    throw badArgs('types must be a non-empty array of block names')
  }
  if (typeof radius !== 'number' || !Number.isInteger(radius) || radius < 1 || radius > 64) throw badArgs('radius must be an integer from 1 to 64')
  if (typeof limit !== 'number' || !Number.isSafeInteger(limit) || limit < 1) throw badArgs('limit must be a positive integer')
  if (properties !== undefined && !isObject(properties)) throw badArgs('properties must be an object')
  if (mature !== undefined && typeof mature !== 'boolean') throw badArgs('mature must be a boolean')
  const ids = types === undefined ? null : new Set(types.map(value => {
    const name = registryName(value)
    if (!Object.hasOwn(bot.registry.blocksByName, name)) {
      throw new ActionError('unknown_block', 'Use an exact registry block name, e.g. oak_log; map symbols and display names are not names', { block: name })
    }
    return bot.registry.blocksByName[name]!.id
  }))
  const origin = bot.entity.position
  const positions = bot.findBlocks({
    matching: block => block !== null && !air.has(block.name) && (!ids || ids.has(block.type)),
    maxDistance: radius,
    count: types === undefined ? Infinity : limit,
    useExtraInfo: block => {
      const values = properties || mature === true ? block.getProperties() : {}
      if (properties && Object.entries(properties).some(([key, value]) => values[key] !== value)) return false
      if (mature === true) {
        const cropAge = bot.registry.blocks[block.type]?.states?.find(state => state.name === 'age')
        if (!ageCrops.has(block.name) || !cropAge || values.age !== cropAge.num_values - 1) return false
      }
      return neighbors.some(([x, y, z]) => {
        const neighbor = bot.blockAt(block.position.offset(x, y, z))
        return neighbor !== null && neighbor.transparent
      })
    },
  })
  const warnings = new CollectionWarnings()
  const ordered = types !== undefined && body.for_collection === true ? prioritizeCollection(bot, positions, point => point, warnings) : positions
  const entries = ordered.flatMap(point => {
    const block = bot.blockAt(point)
    return block ? [{ name: block.name, pos: pos(point), dist: Math.round(point.distanceTo(origin) * 10) / 10, properties: block.getProperties() }] : []
  })
  if (types !== undefined) return { total: entries.length, blocks: entries, ...warnings.fields() }
  const summary = new Map<string, { count: number; nearest: number[]; dist: number }>()
  for (const entry of entries) {
    const known = summary.get(entry.name)
    if (known) known.count++
    else summary.set(entry.name, { count: 1, nearest: entry.pos, dist: entry.dist })
  }
  return { radius, scanned: entries.length, blocks: Object.fromEntries(summary) }
}

export function createAgentHttpServer(config: Config, log: Log, connect = MineflayerGame.connect) {
  let nativeTicks: ReturnType<typeof tickController> | undefined
  let game: MineflayerGame | undefined
  let connecting: AbortController | undefined
  let scheduler: Scheduler | undefined
  let activeAction: string | null = null
  let actions: AgentActions | undefined
  let postureBusy = false
  const events = new AgentEvents()
  const gameConfig = { ...config, runtime: { ...config.runtime, stop_on_damage: false, respawn_on_death: true } }

  function disconnect() {
    connecting?.abort(new ActionError('interrupted', 'Connection was cancelled'))
    scheduler?.cancel(new ActionError('interrupted', 'Bot was disconnected'))
    nativeTicks?.stop()
    nativeTicks = undefined
    game?.disconnect()
    game = undefined
    actions = undefined
    scheduler = undefined
  }

  const routes: Record<string, 'GET' | 'POST' | 'BOTH'> = {
    '/ticks/start': 'POST', '/ticks/stop': 'POST', '/ticks/status': 'POST',
    '/connect': 'POST', '/disconnect': 'POST', '/status': 'GET', '/inventory': 'GET',
    '/find_blocks': 'POST', '/get_block': 'POST', '/get_entities': 'POST', '/events': 'BOTH', '/advancements': 'POST',
    '/move_to': 'POST', '/dig': 'POST', '/place': 'POST', '/interact': 'POST', '/use_item': 'POST',
    '/attack': 'POST', '/shoot': 'POST', '/craft': 'POST', '/query_recipe': 'POST', '/window/view': 'POST', '/window/act': 'POST',
    '/equip': 'POST', '/posture': 'POST', '/dismount': 'POST', '/drop': 'POST', '/chat': 'POST', '/stop': 'POST',
  }

  async function execute(path: string, body: Body) {
    if (path === '/connect') {
      if (game && !game.signal.aborted) return { ok: true, already_connected: true }
      if (connecting || activeAction) throw new ActionError('busy', 'The previous operation is still running')
      disconnect()
      const controller = new AbortController()
      connecting = controller
      try {
        const session = await connect(gameConfig, log, controller.signal)
        if (controller.signal.aborted) {
          session.disconnect()
          throw controller.signal.reason
        }
        game = session
        actions = new AgentActions(session)
        // Repeated deaths are game outcomes. Keep automatic respawn and the
        // event stream alive so an owning rollout can observe/score them.
        events.attach(session.bot, () => { if (game === session) session.stop() })
        scheduler = new Scheduler(() => session.stop(), () => session.disconnect(), log, config.runtime.cancellation_grace_ms)
        return { ok: true }
      } finally { connecting = undefined }
    }
    if (path === '/disconnect') {
      disconnect()
      return { ok: true }
    }

    if (path === '/events') return events.read(body)
    const session = game, operations = actions
    if (!session || session.signal.aborted || !scheduler || !operations) throw new ActionError('not_connected', 'Bot is not connected')
    if (path.startsWith('/ticks/')) {
      nativeTicks ??= tickController(session.bot)
      if (path === '/ticks/start') {
        if (typeof body.seed !== 'number' || !Number.isSafeInteger(body.seed)) throw badArgs('seed must be an integer')
        const ids = body.kill_entity_ids ?? []
        if (!Array.isArray(ids) || ids.some(id => !Number.isSafeInteger(id) || id < 1)) {
          throw badArgs('kill_entity_ids must be an array of positive integer entity IDs')
        }
        const lootIds = body.loot_target_entity_ids
        if (lootIds !== undefined && (!Array.isArray(lootIds) || !lootIds.every(id=>Number.isInteger(id) && id>0)))
          throw badArgs('loot_target_entity_ids must be an array of positive integer entity IDs')
        return await nativeTicks.start(body.seed, ids, lootIds)
      }
      if (path === '/ticks/stop') return body.if_safe === true ? nativeTicks.stopIfSafe() : nativeTicks.stopAndWait()
      return nativeTicks.status()
    }
    if (path === '/status') {
      const { bot } = session
      const items = inventory(session)
      const entity = bot.entity as typeof bot.entity & { isInWater?: boolean; isInLava?: boolean; attributes?: Record<string, { value: number; modifiers?: { operation: number; amount: number }[] }> }
      const mount = vehicle(bot)
      const nearest = entities(bot, 32, ['hostile'])[0]
      const armor = entity.attributes?.['minecraft:generic.armor'] ?? entity.attributes?.['generic.armor'] ??
        entity.attributes?.['minecraft:armor'] ?? entity.attributes?.armor
      const baseArmor = armor?.value ?? 0
      const modifiers = armor?.modifiers ?? []
      const flatArmor = baseArmor + modifiers.filter(modifier => modifier.operation === 0).reduce((sum, modifier) => sum + modifier.amount, 0)
      const scaledArmor = flatArmor * (1 + modifiers.filter(modifier => modifier.operation === 1).reduce((sum, modifier) => sum + modifier.amount, 0))
      const armorPoints = modifiers.filter(modifier => modifier.operation === 2).reduce((value, modifier) => value * (1 + modifier.amount), scaledArmor)
      return {
        username: bot.username, pos: pos(bot.entity.position), yaw: bot.entity.yaw, pitch: bot.entity.pitch,
        dimension: bot.game.dimension, gamemode: bot.game.gameMode, health: bot.health, food: bot.food,
        saturation: bot.foodSaturation, xp_level: bot.experience.level, xp_progress: bot.experience.progress,
        oxygen: bot.oxygenLevel, held: items.held, offhand: items.offhand, time_of_day: bot.time.timeOfDay,
        is_day: bot.time.isDay, on_ground: bot.entity.onGround, in_water: Boolean(entity.isInWater),
        in_lava: Boolean(entity.isInLava), alive: session.alive, ready: session.ready && session.alive, busy: activeAction,
        armor_points: Math.max(0, Math.min(20, armorPoints)), effects: effects(bot), on_fire: (Number(bot.entity.metadata?.[0]) & 1) !== 0,
        is_sleeping: Boolean(bot.isSleeping), in_vehicle: mount ? entityRef(mount) : null,
        submerged: bot.blockAt(bot.entity.position.offset(0, 1.62, 0))?.name === 'water',
        sneaking: operations.sneak, blocking: operations.shield && Boolean(bot.usingHeldItem) && !operations.using,
        using_item: operations.using ? { name: operations.using.name, elapsed_ms: Date.now() - operations.using.started } : null,
        raining: bot.isRaining, thundering: bot.thunderState > 0,
        biome: bot.blockAt(bot.entity.position)?.biome?.name,
        ...(nearest ? { nearest_hostile: { id: nearest.id, name: nearest.name, dist: nearest.dist } } : {}),
        ...(events.lastDeath ? { last_death: events.lastDeath } : {}),
      }
    }
    if (path === '/inventory') return inventory(session)
    if (path === '/find_blocks') return findBlocks(session, body)
    if (path === '/get_block') return getBlock(session, body)
    if (path === '/get_entities') return getEntities(session, body)
    if (path === '/advancements') return session.advancements.read(body)
    if (path === '/query_recipe') return queryRecipe(session.bot, body)
    if (path === '/posture') {
      if (!session.alive) throw new ActionError('dead', 'Bot is waiting to respawn')
      if (postureBusy) throw new ActionError('busy', 'A posture update is running')
      postureBusy = true
      try {
        return await operations.posture(body, AbortSignal.any([session.signal, session.actionSignal(),
          AbortSignal.timeout(config.runtime.tool_timeout_ms)]))
      } finally { postureBusy = false }
    }
    if (path === '/stop') {
      scheduler.cancel(new ActionError('interrupted', 'Action stopped by request', { interrupted_by: 'stop' }))
      if (!scheduler.active) { session.stop(); operations.restorePosture() }
      return { stopped: true }
    }

    if (activeAction) throw new ActionError('busy', 'Another action is running')
    if (!session.alive) throw new ActionError('dead', 'Bot is waiting to respawn')
    const combat = path === '/attack' || path === '/shoot'
    const stopOn = body.stop_on ?? (combat ? ['death'] : ['hurt', 'death'])
    if (!Array.isArray(stopOn) || stopOn.some(event => event !== 'hurt' && event !== 'death')) throw badArgs('stop_on accepts hurt and death')
    const actionName = path.slice(1)
    const timeout = body.timeout === undefined ? (path === '/attack' ? 20_000 : path === '/use_item' ? 30_000 : config.runtime.tool_timeout_ms) :
      number(body.timeout, 'timeout', 1, 300_000)
    const run = (signal: AbortSignal) => {
      if (path !== '/move_to' && path !== '/chat') operations.pauseShield()
      switch (path) {
        case '/move_to': return operations.move(body, signal)
        case '/dig': {
          const { collect = true, clear_path = false } = body
          if (typeof collect !== 'boolean') throw badArgs('collect must be a boolean')
          if (typeof clear_path !== 'boolean') throw badArgs('clear_path must be a boolean')
          const { x, y, z } = position(body)
          return session.digAt({ x, y, z }, collect, signal, (target, active) => operations.approachBlock(target, active),
            body.collection_target === undefined ? undefined : registryName(name(body.collection_target, 'collection_target')), clear_path)
        }
        case '/place': return operations.place(body, signal)
        case '/interact': return operations.interact(body, signal)
        case '/use_item': return operations.useItem(body, signal)
        case '/attack': return operations.attack(body, signal)
        case '/shoot': return operations.shoot(body, signal)
        case '/craft': return operations.craft(body, signal)
        case '/window/view': return runWindow(operations, body, false, signal)
        case '/window/act': return runWindow(operations, body, true, signal)
        case '/equip': return operations.equip(body, signal)
        case '/dismount': return operations.dismount(signal)
        case '/drop': return operations.drop(body, signal)
        case '/chat': return Promise.resolve(operations.chat(body))
        default: throw new RequestError(404, 'unknown_api', 'Unknown action')
      }
    }
    const action = new AbortController()
    let health = session.bot.health
    const onHealth = () => {
      if (session.bot.health > 0 && session.bot.health < health && stopOn.includes('hurt')) {
        action.abort(new ActionError('interrupted', 'Bot took damage', { interrupted_by: 'hurt', health: session.bot.health }))
      }
      health = session.bot.health
    }
    session.bot.on('health', onHealth)
    activeAction = actionName
    const id = randomUUID()
    try {
      const result = await scheduler.run(id, actionName, body, timeout,
        AbortSignal.any([session.signal, session.actionSignal(), action.signal]), run)
      if (result.status === 'succeeded') return result.data
      const error = result.error
      const code = error?.code ?? 'execution_error'
      const details = isObject(error?.details) ? error.details : {}
      if (code === 'timeout') {
        details.action_status = result.status
        if (result.status === 'timed_out') details.timeout_kind = 'tool_budget'
      }
      const interruption = code === 'death' ? 'death' : code === 'interrupted' ? details.interrupted_by : null
      if (interruption) throw new ActionError('interrupted', error?.message ?? 'Action interrupted', {
        ...details, interrupted_by: interruption, health: session.bot.health, pos: pos(session.bot.entity.position),
        nearest_hostile: entities(session.bot, 32, ['hostile'])[0] ?? null,
      })
      const mapped: Record<string, string> = {
        invalid_target: 'no_such_entity', target_lost: 'no_such_entity', combat_leash: 'out_of_range',
        target_occupied: 'occupied', unsupported_placement: 'place_failed', no_placement_site: 'no_support',
        missing_requirements: 'missing_ingredients', unknown_position: 'not_loaded', unknown_item: 'missing_item',
      }
      if (path === '/craft' && code === 'missing_requirements') Object.assign(details, {
        inventory: session.inventory(), example_recipe_needs: (details.alternatives as Body[] | undefined)?.[0]?.ingredients,
      })
      if (code === 'timeout' && path === '/move_to' && vehicle(session.bot)) throw new ActionError('drive_timeout', 'Vehicle did not reach its target', details)
      throw new ActionError(mapped[code] ?? code, error?.message ?? 'Action failed', details)
    } finally {
      scheduler.seen.delete(id)
      activeAction = null
      session.bot.off('health', onHealth)
      if (game === session) operations.restorePosture()
    }
  }

  const server = createServer(async (request, response) => {
    const started = performance.now()
    const reply = (status: number, payload: object) => {
      response.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' })
      response.end(JSON.stringify({ ...payload, ms: Math.round(performance.now() - started) }))
    }
    try {
      // Keep the unauthenticated service inaccessible to cross-origin pages and DNS rebinding.
      if (!/^(127\.0\.0\.1|localhost)(:\d+)?$/i.test(request.headers.host ?? '') ||
          (request.headers.origin && request.headers.origin !== `http://${request.headers.host}`)) {
        throw new RequestError(403, 'forbidden', 'Only loopback requests are accepted')
      }
      const url = new URL(request.url ?? '/', 'http://127.0.0.1')
      const path = url.pathname.slice('/api/v1'.length)
      if (!url.pathname.startsWith('/api/v1/') || !Object.hasOwn(routes, path) || (routes[path] !== request.method && !(routes[path] === 'BOTH' && ['GET', 'POST'].includes(request.method ?? '')))) {
        throw new RequestError(404, 'unknown_api', 'Unknown API method or path')
      }
      let body = request.method === 'POST' ? await readBody(request) : {}
      if (path === '/events') {
        const query: Body = {}
        for (const key of ['since', 'limit']) {
          const value = url.searchParams.get(key)
          if (value !== null) query[key] = /^\d+$/.test(value) ? Number(value) : value
        }
        body = { ...query, ...body }
      }
      const result = await execute(path, body)
      reply(200, { ok: true, result })
    } catch (error) {
      const { code, message, details } = failure(error)
      reply(error instanceof RequestError ? error.status : 200, {
        ok: false, error: { ...(isObject(details) ? details : {}), code, message },
      })
    }
  })
  return { server, disconnect }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , configPath, portArgument = '8080'] = process.argv
  const port = Number(portArgument)
  if (!configPath || !Number.isInteger(port) || port < 0 || port > 65535) {
    throw new Error('Usage: node src/environment/http.ts <config.json> [port]')
  }
  const config = await readConfig(configPath)
  const log: Log = (type, data) => console.error(JSON.stringify({ t: Date.now(), type, data }))
  const { server, disconnect } = createAgentHttpServer(config, log)
  server.listen(port, '127.0.0.1', () => {
    const address = server.address()
    if (address && typeof address !== 'string') console.log(`http://127.0.0.1:${address.port}/api/v1`)
  })
  const close = () => { disconnect(); server.close() }
  process.once('SIGINT', close)
  process.once('SIGTERM', close)
}
