import { followRoute } from './navigation.ts'
import { registryName } from './http-values.ts'
import { ItemTags } from './item-components.ts'
import { once } from 'node:events'
import { setTimeout as delay } from 'node:timers/promises'
import mineflayer, { type Bot, type EquipmentDestination } from 'mineflayer'
import pathfinderPlugin from 'mineflayer-pathfinder'
import { Vec3 } from 'vec3'
import type { GamePort, Inventory, Log, Position, WorldState } from '../contracts.ts'
import { ActionError } from '../runtime/errors.ts'
import { meleeAttack, attackableCategory } from './combat.ts'
import { arrowSolution, crossbowState, rangedVolley, type RangedWeapon } from './ranged.ts'
import type { Config } from '../config.ts'
import { itemKey, itemView, slotViews, moveSlots, swapSlots, transferTargets, storeCraftCursor, type SlotPort } from './inventory.ts'
import { findDryShore } from './recovery.ts'
import { intersectsPlayerCell } from './placement.ts'
import { clearCollectionObstructions, CollectionWarnings, digForCollection, prioritizeCollection } from './collection-dig.ts'
import { GoalVisibleBlock } from './block-goal.ts'
import { GlobalProgressTracker } from './global-progress.ts'
import { AgentAdvancements } from './http-advancements.ts'

const vec = (p: Position) => new Vec3(p.x, p.y, p.z)
const plain = (p: Position): Position => ({ x: p.x, y: p.y, z: p.z })
const distance = (a: Position, b: Position) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)
const faces: Record<string, Vec3> = {
  up: new Vec3(0, 1, 0), down: new Vec3(0, -1, 0), north: new Vec3(0, 0, -1),
  south: new Vec3(0, 0, 1), east: new Vec3(1, 0, 0), west: new Vec3(-1, 0, 0),
}

export class MineflayerGame implements GamePort {
  bot: Bot
  controller = new AbortController()
  signal = this.controller.signal
  ticks = 0
  ready = false
  combatActive = false
  alive = true
  life = new AbortController()
  progress = new GlobalProgressTracker()
  advancements = new AgentAdvancements()
  itemTags = new ItemTags()
  known = new Map<string, { dimension: string; position: Position }>()
  log: Log
  radius: number

  constructor(config: Config, log: Log) {
    this.log = log
    this.radius = config.observation.radius
    this.bot = mineflayer.createBot({
      host: config.server.host, port: config.server.port, username: config.server.username,
      version: config.server.version, auth: config.server.auth, respawn: config.runtime.respawn_on_death ?? false, logErrors: false,
    })
    const bot = this.bot
    bot.loadPlugin(pathfinderPlugin.pathfinder)
    bot._client.on('tags', packet => this.itemTags.update(packet, bot.registry))
    bot.on('physicsTick', () => { this.ticks++ })
    const abort = (code: string, message: string) => {
      this.log('environment_event', { code, message, tick: this.ticks })
      this.controller.abort(new ActionError(code, message))
      this.stop()
    }
    bot.on('error', error => abort('connection_error', error.message))
    bot.on('kicked', () => abort('kicked', 'Server rejected or removed the bot'))
    bot.on('end', () => abort('disconnected', 'Game connection ended'))
    bot._client.on('advancements', packet => {
      this.progress.advancement(packet as any)
      this.advancements.update(packet)
      this.log('advancement_update', {
        reset: packet.reset,
        advancements: packet.progressMapping?.map((entry: any) => entry.key) ?? [],
      })
    })
    bot.on('death', () => {
      this.progress.death(this.inventory(), bot.game.dimension, plain(bot.entity.position))
      if (!config.runtime.respawn_on_death) return abort('death', 'Bot died; automatic respawn is disabled')
      this.alive = false
      this.life.abort(new ActionError('death', 'Bot died; action stopped and respawn is pending', {
        death_position: plain(bot.entity.position), death_dimension: bot.game.dimension, recovery_seconds: 300,
      }))
      this.stop()
      this.log('environment_event', { code: 'death', message: 'Bot died; respawning', tick: this.ticks })
    })
    bot.on('spawn', () => {
      if (this.alive) return
      this.alive = true
      this.life = new AbortController()
      this.log('environment_event', { code: 'respawn', message: 'Bot respawned', tick: this.ticks })
    })
    let previousHealth: number | null = null
    bot.on('health', () => {
      this.log('health', { health: bot.health, food: bot.food, tick: this.ticks })
      if (config.runtime.stop_on_damage && !this.combatActive && previousHealth !== null && bot.health < previousHealth) {
        abort('damage', 'Damage interrupted the episode')
      }
      previousHealth = bot.health
    })
    bot.on('blockUpdate', (oldBlock, newBlock) => {
      if (oldBlock?.stateId !== newBlock?.stateId) this.log('block_update', {
        position: newBlock ? plain(newBlock.position) : oldBlock ? plain(oldBlock.position) : null,
        before: oldBlock?.name ?? null, after: newBlock?.name ?? null, tick: this.ticks,
      })
    })
    bot.on('playerCollect', (collector, entity) => {
      if (collector.id === bot.entity?.id) this.log('item_pickup', { entity_id: entity.id, tick: this.ticks })
    })
  }

  static async connect(config: Config, log: Log, parent: AbortSignal) {
    const game = new MineflayerGame(config, log)
    const signal = AbortSignal.any([parent, game.signal, AbortSignal.timeout(config.runtime.connect_timeout_ms)])
    const onAbort = () => game.disconnect()
    let rejectReady: () => void = () => {}
    signal.addEventListener('abort', onAbort, { once: true })
    try {
      signal.throwIfAborted()
      await once(game.bot, 'spawn', { signal })
      signal.throwIfAborted()
      const interrupted = new Promise<never>((_, reject) => {
        rejectReady = () => reject(signal.reason)
        signal.addEventListener('abort', rejectReady, { once: true })
      })
      // Disconnecting on timeout also closes a pending chunk load; it must not leave a live session behind.
      await Promise.race([game.bot.waitForChunksToLoad(), interrupted])
      signal.throwIfAborted()
      if (game.bot.version !== config.server.version) throw new ActionError('version_mismatch', 'Negotiated game version differs from the configured version')
      const movements = new pathfinderPlugin.Movements(game.bot)
      movements.canDig = false
      movements.allow1by1towers = false
      movements.allowParkour = false
      movements.scafoldingBlocks = []
      movements.maxDropDown = 2
      movements.infiniteLiquidDropdownDistance = false
      game.bot.pathfinder.setMovements(movements)
      game.bot.pathfinder.thinkTimeout = 5000
      game.bot.pathfinder.tickTimeout = 20
      await Promise.race([game.confirmInventory(signal), interrupted])
      game.ready = true
      log('connected', game.observe())
      return game
    } catch (error) {
      game.disconnect()
      throw error
    } finally {
      signal.removeEventListener('abort', onAbort)
      signal.removeEventListener('abort', rejectReady)
    }
  }

  inventory(): Inventory {
    const counts: Inventory = {}
    for (const item of this.bot.inventory.items()) counts[item.name] = (counts[item.name] ?? 0) + item.count
    return counts
  }

  actionSignal() { return this.life.signal }

  async waitUntilReady(signal: AbortSignal) {
    if (this.alive && this.bot.health > 0) return
    await once(this.bot, 'spawn', { signal })
  }

  globalProgress(finalize = false) {
    this.progress.observe(this.inventory())
    return this.progress.snapshot(finalize)
  }

  inspectInventory() {
    const bot = this.bot
    return { inventory_slots: slotViews(bot.inventory.slots, 0, bot.inventory.slots.length, true),
      hotbar_slots: slotViews(bot.inventory.slots, 36, 45),
      empty_inventory_slots: Array.from({ length: 36 }, (_, index) => index + 9).filter(slot => !bot.inventory.slots[slot]),
      held_slot: 36 + bot.quickBarSlot, cursor_item: itemView((bot.currentWindow ?? bot.inventory).selectedItem) }
  }

  observe(): WorldState {
    const bot = this.bot
    if (!bot.entity || !this.ready) throw new ActionError('not_ready', 'Bot has not finished spawning')
    const now = new Date().toISOString()
    this.progress.observe(this.inventory())
    const known: WorldState['known_blocks'] = []
    for (const [key, entry] of this.known) {
      if (entry.dimension !== bot.game.dimension) { this.known.delete(key); continue }
      if (distance(entry.position, bot.entity.position) > this.radius) continue
      const block = bot.blockAt(vec(entry.position))
      if (block) known.push({ name: block.name, position: plain(entry.position), observed_at: now })
    }
    return {
      connected: !this.signal.aborted, observed_at: now, tick: this.ticks, version: bot.version,
      dimension: bot.game.dimension, position: plain(bot.entity.position), health: bot.health,
      food: bot.food, inventory: this.inventory(), held_item: bot.heldItem?.name ?? null,
      ...this.inspectInventory(),
      time_of_day: bot.time.timeOfDay, known_blocks: known.slice(-32),
      nearby_entities: Object.values(bot.entities)
        .filter(entity => entity.id !== bot.entity.id && entity.isValid !== false && entity.position.distanceTo(bot.entity.position) <= 32)
        .sort((a, b) => a.position.distanceTo(bot.entity.position) - b.position.distanceTo(bot.entity.position))
        .map(entity => ({ id: entity.id, name: entity.name ?? entity.type, position: plain(entity.position),
          category: entity.kind ?? 'unknown', attackable: entity.type !== 'player' && entity.isValid !== false && entity.health !== 0 && attackableCategory(entity.kind),
          ...(entity.username ? { username: entity.username } : {}) })),
    }
  }

  // Harness-only terrain sample. It is intentionally separate from WorldState
  // so an existing trained checkpoint keeps the same model input contract.
  navigationProbe() {
    this.signal.throwIfAborted()
    if (!this.ready || !this.bot.entity) throw new ActionError('not_ready', 'Bot has not finished spawning')
    const bot = this.bot
    const origin = bot.entity.position
    const y = Math.floor(origin.y)
    const directions: Record<string, { status: string; target: Position | null }> = {}
    const headings: Record<string, [number, number]> = {
      N: [0, -1], NE: [1, -1], E: [1, 0], SE: [1, 1],
      S: [0, 1], SW: [-1, 1], W: [-1, 0], NW: [-1, -1],
    }
    const liquid = (name: string) => name === 'water' || name === 'bubble_column'
    for (const [name, [dx, dz]] of Object.entries(headings)) {
      let status = 'dry'
      let target: Position | null = null
      for (const distance of [3, 6, 9, 12]) {
        const point = new Vec3(Math.floor(origin.x + dx * distance), y, Math.floor(origin.z + dz * distance))
        const feet = bot.blockAt(point)
        const head = bot.blockAt(point.offset(0, 1, 0))
        const ground = bot.blockAt(point.offset(0, -1, 0))
        if (!feet || !head || !ground) { status = 'unknown'; break }
        if ([feet.name, head.name, ground.name].includes('lava')) { status = 'lava'; break }
        if (liquid(feet.name) || liquid(head.name)) { status = 'water'; break }
        if (feet.boundingBox === 'block' && head.boundingBox === 'block') { status = 'blocked'; break }
        if (ground.boundingBox !== 'block') {
          const below = bot.blockAt(point.offset(0, -2, 0))
          const deep = bot.blockAt(point.offset(0, -3, 0))
          if (!below || !deep) { status = 'unknown'; break }
          if (below.boundingBox !== 'block' && deep.boundingBox !== 'block') { status = 'drop'; break }
        }
        target = { x: point.x, y, z: point.z }
      }
      directions[name] = { status, target: status === 'dry' ? target : null }
    }
    const motion = bot.entity as typeof bot.entity & { isInWater?: boolean; isCollidedHorizontally?: boolean }
    return { in_water: Boolean(motion.isInWater),
      horizontal_collision: Boolean(motion.isCollidedHorizontally),
      on_ground: Boolean(bot.entity.onGround), directions }
  }

  async recoverNavigation(mode: 'shore' | 'backtrack', target: Position | null, signal: AbortSignal) {
    this.check(signal)
    const start = plain(this.bot.entity.position)
    if (mode === 'shore') {
      const motion = this.bot.entity as typeof this.bot.entity & { isInWater?: boolean }
      if (!motion.isInWater) throw new ActionError('not_in_water', 'Shore recovery requires the bot to be in water')
      target = findDryShore(start, point => this.bot.blockAt(vec(point)))
      if (!target) throw new ActionError('no_dry_shore', 'No loaded dry shore was found within eight blocks')
    } else if (mode === 'backtrack') {
      if (!target || ![target.x, target.y, target.z].every(Number.isFinite) || distance(start, target) > 24) {
        throw new ActionError('invalid_recovery_target', 'Backtrack target must be a known nearby position')
      }
    } else {
      throw new ActionError('invalid_recovery_mode', 'Unknown recovery mode')
    }
    this.log('navigation_recovery_started', { mode, start, target })
    await this.navigate(target, 2, signal)
    this.check(signal)
    const end = plain(this.bot.entity.position)
    if (mode === 'shore' && (this.bot.entity as typeof this.bot.entity & { isInWater?: boolean }).isInWater) {
      throw new ActionError('shore_unconfirmed', 'Bot remained in water after reaching the shore target')
    }
    const result = { mode, start, target, end, recovered: true }
    this.log('navigation_recovery_finished', result)
    return result
  }

  check(signal: AbortSignal) { signal.throwIfAborted(); this.signal.throwIfAborted() }

  async refreshInventory() { await this.confirmInventory(this.signal) }

  findBlocks(name: string, radius: number, limit: number) {
    this.signal.throwIfAborted()
    name = registryName(name)
    const type = this.bot.registry.blocksByName[name]
    if (!type) throw new ActionError('unknown_block', `Block is not in the negotiated registry: ${name}`)
    const positions = this.bot.findBlocks({ matching: type.id, maxDistance: Math.min(radius, this.radius), count: limit })
    for (const position of positions) {
      this.known.set(position.toString(), { dimension: this.bot.game.dimension, position: plain(position) })
      if (this.known.size > 128) this.known.delete(this.known.keys().next().value!)
    }
    return positions.map(position => ({ name, position: plain(position), dimension: this.bot.game.dimension }))
  }

  async navigate(position: Position, range: number, signal: AbortSignal) {
    this.check(signal)
    if (distance(position, this.bot.entity.position) > 32) throw new ActionError('target_too_far', 'Navigation is limited to 32 blocks per call')
    const goal = new pathfinderPlugin.goals.GoalNear(position.x, position.y, position.z, range)
    this.log('navigation_started', { position, range })
    await followRoute(this.bot, goal, AbortSignal.any([signal, this.signal]))
    this.check(signal)
    if (distance(position, this.bot.entity.position.floored()) > range) throw new ActionError('goal_not_reached', 'Path ended outside the requested goal')
    return { position: plain(this.bot.entity.position) }
  }

  async waitUntil(check: () => boolean, signal: AbortSignal, timeout = 2000) {
    const end = Date.now() + timeout
    while (!check()) {
      this.check(signal)
      if (Date.now() >= end) throw new ActionError('effect_unconfirmed', 'Expected game-state change was not observed')
      await delay(50, undefined, { signal })
    }
    this.check(signal)
  }

  private async confirmInventory(signal: AbortSignal) {
    await this.confirmWindow(this.bot.inventory, signal)
    this.log('inventory_confirmed', { inventory: this.inventory(), tick: this.ticks })
  }

  private async confirmWindow(window: Bot['inventory'], signal: AbortSignal) {
    this.check(signal)
    // Pinned Mineflayer 4.39.0 uses this same resync after table crafting.
    // Its modern-protocol click prediction must not become our success evidence.
    if (!this.bot.supportFeature('stateIdUsed')) throw new ActionError('unsupported_version', 'Inventory confirmation requires the modern window-state protocol')
    const bot = this.bot as Bot & { _syncWindow(window: Bot['inventory']): Promise<void> }
    await bot._syncWindow(window)
    this.check(signal)
  }

  private storageReady(signal: AbortSignal) {
    this.check(signal)
    if (this.bot.currentWindow) throw new ActionError('window_open', 'Close the current window before starting another inventory operation')
    if (this.bot.inventory.selectedItem) throw new ActionError('cursor_occupied', 'Inventory cursor must be empty')
    if (this.bot.usingHeldItem) throw new ActionError('item_in_use', 'Finish using the held item before manipulating inventory')
  }

  slotPort(window: Bot['inventory'], signal: AbortSignal): SlotPort {
    const active = () => {
      this.check(signal)
      if ((this.bot.currentWindow ?? this.bot.inventory) !== window) throw new ActionError('effect_unconfirmed', 'Inventory window changed during operation')
    }
    return { slots: () => window.slots, cursor: () => window.selectedItem,
      click: async (slot, button) => { active(); await this.bot.clickWindow(slot, button, 0); active() },
      confirm: async () => { active(); await delay(150, undefined, { signal }); await this.confirmWindow(window, signal); active() } }
  }

  async moveInventoryItem(source: number, target: number, count: number, key: string, signal: AbortSignal) {
    this.storageReady(signal)
    this.playerStorageSlot(source); this.playerStorageSlot(target)
    return moveSlots(this.slotPort(this.bot.inventory, signal), source, target, count, key, signal)
  }

  async swapInventorySlots(source: number, target: number, sourceKey: string, targetKey: string | null, signal: AbortSignal) {
    this.storageReady(signal)
    this.playerStorageSlot(source); this.playerStorageSlot(target)
    return swapSlots(this.slotPort(this.bot.inventory, signal), source, target, sourceKey, targetKey, signal)
  }

  private playerStorageSlot(slot: number) {
    if (!Number.isInteger(slot) || slot < 9 || slot > 44) throw new ActionError('invalid_slot', 'Player storage slots are 9..44 (hotbar 36..44)')
  }

  async equipInventoryItem(source: number, destination: string, key: string, signal: AbortSignal) {
    this.storageReady(signal); this.playerStorageSlot(source)
    const item = this.bot.inventory.slots[source]
    if (!item || itemKey(item) !== key) throw new ActionError('stale_slot', 'Observe again before equipping the selected stack')
    const armor: Record<string, RegExp> = { head: /(_helmet|_head|_skull)$|^carved_pumpkin$/,
      torso: /_chestplate$|^elytra$/, legs: /_leggings$/, feet: /_boots$/ }
    if (!['hand', 'off-hand', ...Object.keys(armor)].includes(destination) || (armor[destination] && !armor[destination].test(item.name))) {
      throw new ActionError('invalid_equipment', 'Item cannot be worn in the requested equipment slot')
    }
    await this.bot.equip(item, destination as EquipmentDestination)
    this.check(signal)
    await delay(150, undefined, { signal }); await this.confirmInventory(signal)
    const equipped = this.bot.inventory.slots[this.bot.getEquipmentDestSlot(destination as EquipmentDestination)]
    if (!equipped || itemKey(equipped) !== key) throw new ActionError('effect_unconfirmed', 'Server did not confirm the selected item in its equipment slot')
    return { source_slot: source, destination, item: itemView(equipped), held_slot: 36 + this.bot.quickBarSlot }
  }

  private async withStorage<T>(position: Position, signal: AbortSignal, action: (window: Bot['inventory']) => Promise<T>) {
    this.storageReady(signal)
    const block = this.blockInReach(position)
    if (!['chest', 'trapped_chest', 'barrel'].includes(block.name)) throw new ActionError('unsupported_container', 'Only chests, trapped chests and barrels are supported')
    this.stop()
    let window: Bot['inventory'] | null = null
    try {
      await this.bot.lookAt(block.position.offset(0.5, 0.5, 0.5), true); this.check(signal)
      window = await this.bot.openContainer(block)
      this.check(signal)
      return await action(window)
    } finally {
      // Opening may complete after cancellation; never leave that late window open.
      const current = window ?? this.bot.currentWindow
      if (current && current === this.bot.currentWindow) await this.bot.closeWindow(current)
    }
  }

  async inspectContainer(position: Position, signal: AbortSignal) {
    return this.withStorage(position, signal, async window => {
      await this.confirmWindow(window, signal)
      return { position, type: window.type, slot_count: window.inventoryStart,
        slots: slotViews(window.slots, 0, window.inventoryStart) }
    })
  }

  async transferContainerItem(position: Position, direction: 'deposit' | 'withdraw', source: number, count: number, key: string, signal: AbortSignal) {
    return this.withStorage(position, signal, async window => {
      if (direction === 'deposit') this.playerStorageSlot(source)
      else if (!Number.isInteger(source) || source < 0 || source >= window.inventoryStart) throw new ActionError('invalid_slot', 'Withdraw source must be a container slot')
      const sourceSlot = direction === 'deposit' ? window.inventoryStart + source - 9 : source
      const item = window.slots[sourceSlot]
      if (!item || itemKey(item) !== key) throw new ActionError('stale_slot', 'Inspect the source again: item identity changed')
      if (!Number.isInteger(count) || count < 1 || count > item.count) throw new ActionError('insufficient_items', 'Source has fewer items than requested')
      const start = direction === 'deposit' ? 0 : window.inventoryStart
      const end = direction === 'deposit' ? window.inventoryStart : window.inventoryEnd
      const targets = transferTargets(window.slots, item, count, start, end)
      let moved = 0
      try {
        for (const target of targets) {
          await moveSlots(this.slotPort(window, signal), sourceSlot, target.slot, target.count, key, signal)
          moved += target.count
        }
      } catch (error) {
        if (moved && error instanceof ActionError && error.code !== 'effect_unconfirmed' && !signal.aborted) {
          throw new ActionError('partial_transfer', 'Transfer stopped after confirmed partial progress', { moved, requested: count, cause: error.code })
        }
        throw error
      }
      this.log('container_transfer_confirmed', { position, direction, source_slot: source, item_key: key, moved })
      return { position, direction, source_slot: source, moved, item_key: key,
        slots: slotViews(window.slots, 0, window.inventoryStart) }
    })
  }

  async collect(name: string, count: number, radius: number, signal: AbortSignal) {
    const warnings = new CollectionWarnings()
    return warnings.report(() => this.collectCandidates(name, count, radius, signal, warnings))
  }

  private async collectCandidates(name: string, count: number, radius: number, signal: AbortSignal, warnings: CollectionWarnings) {
    this.check(signal)
    const bot = this.bot
    const candidates = prioritizeCollection(bot, this.findBlocks(name, radius, 16), candidate => vec(candidate.position), warnings)
    if (!candidates.length) throw new ActionError('not_found', 'No matching block is known in the search area')
    const first = bot.blockAt(vec(candidates[0].position))!
    if (!first.drops || first.drops.some(drop => typeof drop !== 'number')) throw new ActionError('unsupported_drops', 'Collection currently supports ordinary numeric block-drop definitions only')
    const drops = (first.drops as number[]).map(id => bot.registry.items[id]?.name).filter((item): item is string => Boolean(item))
    if (!drops.length) throw new ActionError('unsupported_drops', 'No ordinary block drops are defined for this collection task')
    const initial = this.inventory()
    const gained = () => {
      const current = this.inventory()
      return drops.reduce((total, item) => total + (current[item] ?? 0) - (initial[item] ?? 0), 0)
    }
    for (const candidate of candidates) {
      this.check(signal)
      if (gained() >= count) break
      const target = vec(candidate.position)
      let block
      let before: number
      try {
        await clearCollectionObstructions(this, target, name, signal, warnings)
        if (!GoalVisibleBlock.forBot(bot, target).visibleFrom(bot.entity.position)) await this.navigate(candidate.position, 2, signal)
        this.check(signal)
        block = bot.blockAt(target)
        if (!block || block.name !== name) continue
        const tool = bot.pathfinder.bestHarvestTool(block)
        if (tool && bot.heldItem?.type !== tool.type) { await bot.equip(tool, 'hand'); this.check(signal) }
        if (!block.canHarvest(bot.heldItem?.type ?? null)) throw new ActionError('missing_tool', 'Inventory has no usable harvesting tool')
        if (!bot.canDigBlock(block)) throw new ActionError('out_of_reach', 'Block cannot be mined from this position')
        before = gained()
        this.log('dig_started', { block: name, position: candidate.position })
        await digForCollection(bot, block, signal, warnings)
      } catch (error) {
        if (error instanceof ActionError && ['unsafe_dig', 'nothing_to_dig'].includes(error.code)) continue
        throw error
      }
      this.check(signal)
      if (bot.blockAt(block.position)?.type === block.type) throw new ActionError('effect_unconfirmed', 'Target block was not changed')
      // A broken block can throw its item beyond the block's pickup radius.
      // Follow the matching observed drop, rather than only the former block position.
      await this.collectDrop(block, drops, () => gained() > before, signal)
    }
    if (gained() < count) throw new ActionError('partial_collection', 'Available blocks did not yield the requested amount', { requested: count, collected: gained(), drops })
    return { collected: gained(), drops }
  }

  async digAt(position: Position, collect: boolean, signal: AbortSignal,
    approach?: (target: Vec3, signal: AbortSignal) => Promise<unknown>, collectionTarget?: string) {
    if (collectionTarget) {
      const warnings = new CollectionWarnings()
      return warnings.report(() => this.digTarget(position, collect, signal, approach, { name: collectionTarget, warnings }))
    }
    return this.digTarget(position, collect, signal, approach)
  }

  private async digTarget(position: Position, collect: boolean, signal: AbortSignal,
    approach?: (target: Vec3, signal: AbortSignal) => Promise<unknown>, collection?: { name: string; warnings: CollectionWarnings }) {
    this.check(signal)
    const bot = this.bot
    const target = vec(position).floored()
    const readTarget = () => {
      const block = bot.blockAt(target)
      if (!block) throw new ActionError('not_loaded', 'The target chunk is not loaded')
      if (['air', 'cave_air', 'void_air'].includes(block.name)) throw new ActionError('nothing_to_dig', 'Target is air')
      if (!block.diggable) throw new ActionError('undiggable', 'Target cannot be dug')
      if (collection && block.name !== collection.name) throw new ActionError('nothing_to_dig', 'Collection target changed')
      return block
    }
    let block = readTarget()
    if (collection) await clearCollectionObstructions(this, target, collection.name, signal, collection.warnings)
    if (approach || !bot.canDigBlock(block)) {
      try {
        if (approach) await approach(target, signal)
        else await this.navigate(target, 3, signal)
      }
      catch (error) {
        this.check(signal)
        if (error instanceof Error && ['NoPath', 'Timeout'].includes(error.name)) {
          const searchTimeout = error.name === 'Timeout'
          if (searchTimeout) bot.pathfinder.setGoal(null)
          throw new ActionError(searchTimeout ? 'timeout' : 'path_not_found', error.message,
            searchTimeout ? { timeout_kind: 'path_search' } : undefined)
        }
        if (error instanceof ActionError && ['target_too_far', 'goal_not_reached'].includes(error.code)) {
          throw new ActionError('path_not_found', error.message)
        }
        throw error
      }
      this.check(signal)
      block = readTarget()
    }
    const tool = bot.pathfinder.bestHarvestTool(block)
    if (tool && bot.heldItem !== tool) await bot.equip(tool, 'hand')
    this.check(signal)
    if (!bot.canDigBlock(block)) throw new ActionError('out_of_reach', 'Target cannot be reached')
    const canHarvest = block.canHarvest(bot.heldItem?.type ?? null)
    const held = bot.heldItem?.name ?? null
    const sneaked = bot.getControlState('sneak')
    const drops = (block.drops ?? []).map(entry => {
      const drop = typeof entry === 'number' ? entry : entry.drop
      return bot.registry.items[typeof drop === 'number' ? drop : drop.id]?.name
    }).filter((name): name is string => Boolean(name))
    const initial = this.inventory()
    const started = Date.now()
    if (collection) await digForCollection(bot, block, signal, collection.warnings)
    else await bot.dig(block)
    const digMs = Date.now() - started
    const changed = bot.blockAt(target)
    if (!changed) throw new ActionError('not_loaded', 'The target chunk unloaded before the dig could be verified')
    if (changed.type === block.type) throw new ActionError('effect_unconfirmed', 'Target block was not changed')
    const gained = () => Object.fromEntries(Object.entries(this.inventory()).map(([name, count]) => [name, count - (initial[name] ?? 0)] as const)
      .filter(([, count]) => count > 0))
    try {
      this.check(signal)
      if (collect && canHarvest && drops.length) {
        await this.collectDrop(block, drops, () => drops.some(name => (this.inventory()[name] ?? 0) > (initial[name] ?? 0)), signal)
      }
    } catch (error) {
      const code = error instanceof Error && error.name === 'Timeout' ? 'timeout' :
        error instanceof Error && error.name === 'NoPath' ? 'path_not_found' : 'execution_error'
      if (code === 'timeout') bot.pathfinder.setGoal(null)
      const cause = error instanceof ActionError ? error : new ActionError(code, error instanceof Error ? error.message : String(error),
        code === 'timeout' ? { timeout_kind: 'path_search' } : undefined)
      throw new ActionError(cause.code, cause.message, {
        ...(cause.details && typeof cause.details === 'object' ? cause.details : {}),
        dug: block.name, dig_ms: digMs, tool: held, gained: gained(), sneaked,
        incomplete_stage: collect && canHarvest && drops.length ? 'pickup' : 'post_dig',
      })
    }
    return { dug: block.name, dig_ms: digMs, tool: held, gained: gained(), sneaked,
      ...(!canHarvest ? { warning: 'No suitable harvesting tool' } : {}) }
  }

  private async collectDrop(block: NonNullable<ReturnType<Bot['blockAt']>>, drops: string[], pickedUp: () => boolean, signal: AbortSignal) {
    const bot = this.bot
    if (!pickedUp()) {
      const deadline = Date.now() + 5000
      let drop: (typeof bot.entities)[number] | undefined
      while (!pickedUp() && !drop && Date.now() < deadline) {
        this.check(signal)
        drop = Object.values(bot.entities).filter(entity => {
          const item = entity.getDroppedItem()
          return item && drops.includes(item.name) && entity.position.distanceTo(block.position) <= 6
        }).sort((a, b) => a.position.distanceTo(bot.entity.position) - b.position.distanceTo(bot.entity.position))[0]
        if (!drop) await delay(50, undefined, { signal })
      }
      if (drop && !pickedUp()) {
        this.log('pickup_target', { entity_id: drop.id, position: plain(drop.position) })
        if (await this.approachNearbyDrop(drop, pickedUp, signal)) return
        try {
          // Drops bounce and slide after spawning. Keep the goal bound to the
          // observed entity instead of walking to its stale initial cell.
          const goal = new pathfinderPlugin.goals.GoalFollow(drop, 1)
          this.log('navigation_started', { position: plain(drop.position.floored()), range: 1,
            entity_id: drop.id, purpose: 'pickup_approach' })
          await followRoute(bot, goal, AbortSignal.any([signal, this.signal]), pickedUp)
          this.check(signal)
          if (pickedUp()) return
          if (!goal.isEnd(bot.entity.position.floored() as unknown as Parameters<typeof goal.isEnd>[0])) {
            throw new ActionError('goal_not_reached', 'Path ended outside the current drop approach')
          }
          if (await this.approachNearbyDrop(drop, pickedUp, signal)) return
        } catch (error) {
          this.check(signal)
          if (await this.approachNearbyDrop(drop, pickedUp, signal)) return
          // The item can enter inventory just after pathfinding reports that
          // the bot did not reach the exact floored cell. Use the bounded
          // inventory wait below as the pickup decision in either case.
          try { await this.waitUntil(pickedUp, signal, 5000) }
          catch (waitError) {
            if (waitError instanceof ActionError && waitError.code === 'effect_unconfirmed') throw error
            throw waitError
          }
          return
        }
      }
    }
    await this.waitUntil(() => pickedUp(), signal, 5000)
  }

  private async approachNearbyDrop(drop: Bot['entity'], pickedUp: () => boolean, signal: AbortSignal) {
    const bot = this.bot, feet = bot.entity.position
    const dx = drop.position.x - feet.x, dz = drop.position.z - feet.z
    const horizontal = Math.hypot(dx, dz)
    const ground = bot.blockAt(feet.offset(0, -.1, 0).floored())
    if (!ground || ground.boundingBox !== 'block' || horizontal > 1.8 || horizontal < .05 ||
        drop.position.y < feet.y - .25 || drop.position.y > feet.y + 1.8) return false
    // A drop can be collectible at a low opening where a two-block-high
    // player cannot stand. Approach its actual position with normal collision
    // physics instead of requiring the exact floored item cell as a feet goal.
    bot.pathfinder.setGoal(null)
    const start = feet.clone()
    this.log('pickup_approach_started', { entity_id: drop.id, from: plain(start), target: plain(drop.position) })
    await bot.lookAt(new Vec3(drop.position.x, feet.y + 1.62, drop.position.z), true)
    this.check(signal)
    const until = Date.now() + 750
    try {
      while (!pickedUp() && Date.now() < until) {
        this.check(signal)
        if (bot.entities[drop.id] !== drop || drop.isValid === false) break
        const current = bot.entity.position
        const support = bot.blockAt(current.offset(dx / horizontal * .3, -.1, dz / horizontal * .3).floored())
        if (!support || support.boundingBox !== 'block' || ['lava', 'water'].includes(support.name)) break
        if (Math.hypot(drop.position.x - current.x, drop.position.z - current.z) < .15) break
        bot.setControlState('forward', true)
        await delay(50, undefined, { signal })
      }
    } finally {
      bot.setControlState('forward', false)
      this.log('pickup_approach_finished', { entity_id: drop.id, position: plain(bot.entity.position),
        moved_distance: start.distanceTo(bot.entity.position), picked_up: pickedUp() })
    }
    this.check(signal)
    return pickedUp()
  }

  blockInReach(position: Position) {
    const block = this.bot.blockAt(vec(position))
    if (!block) throw new ActionError('unknown_position', 'The target chunk is not loaded')
    if (distance(vec(position).offset(0.5, 0.5, 0.5), this.bot.entity.position.offset(0, 1.62, 0)) > 4.5) {
      throw new ActionError('out_of_reach', 'Navigate closer before interacting')
    }
    return block
  }

  async craft(name: string, count: number, tablePosition: Position | null, signal: AbortSignal) {
    this.storageReady(signal)
    const bot = this.bot
    const item = bot.registry.itemsByName[name]
    if (!item) throw new ActionError('unknown_item', `Unknown item: ${name}`)
    const table = tablePosition === null ? undefined : this.blockInReach(tablePosition)
    if (table && table.name !== 'crafting_table') throw new ActionError('invalid_table', 'The supplied position is not a crafting table')
    const recipe = bot.recipesFor(item.id, null, count, table ?? null)[0]
    if (!recipe) {
      const alternatives = bot.recipesAll(item.id, null, true).map(recipe => ({
        output_count: recipe.result.count,
        ingredients: recipe.delta.filter(delta => delta.count < 0).map(delta => ({
          item: bot.registry.items[delta.id]?.name ?? String(delta.id), per_recipe: -delta.count,
        })),
      }))
      throw new ActionError('missing_requirements', 'No usable recipe with the current inventory and table', { alternatives })
    }
    const before = this.inventory()[name] ?? 0
    const repetitions = Math.ceil(count / recipe.result.count)
    for (let index = 0; index < repetitions; index++) {
      // The pinned client's multi-craft loop predicts clicks without confirming
      // each inventory-only recipe. Resync each repetition before the next one.
      await bot.craft(recipe, 1, table)
      this.check(signal)
      // Let trailing result/slot packets drain before requesting a full resync;
      // otherwise an earlier window_items packet can satisfy _syncWindow.
      await delay(150, undefined, { signal })
      await this.confirmInventory(signal)
      const port = this.slotPort(bot.inventory, signal)
      const allowed = new Set([item.id, ...recipe.delta.map(delta => delta.id)])
      const settleCursor = async () => {
        const carried = port.cursor()
        if (carried && !allowed.has(carried.type)) throw new ActionError('effect_unconfirmed', 'Craft left an unexpected item on the cursor')
        if (carried) await storeCraftCursor(port, carried.type, signal)
      }
      // A rejected put-away can leave either the result or remaining inputs
      // carried. Store only items belonging to this recipe, confirming each click.
      await settleCursor()
      const expected = (index + 1) * recipe.result.count
      if (!table && (this.inventory()[name] ?? 0) - before < expected && port.slots()[0]?.type === item.id) {
        // The server may still have the real result in the 2x2 grid after the
        // client's result click was rejected while carrying leftover inputs.
        await port.click(0, 0)
        await port.confirm()
        await settleCursor()
      }
      await this.waitUntil(() => (this.inventory()[name] ?? 0) - before >= (index + 1) * recipe.result.count, signal)
    }
    await this.waitUntil(() => (this.inventory()[name] ?? 0) - before >= count, signal)
    return { item: name, produced: (this.inventory()[name] ?? 0) - before, recipe_repetitions: repetitions }
  }

  async equip(name: string, slot: string, signal: AbortSignal) {
    this.check(signal)
    const item = this.bot.inventory.items().find(item => item.name === name)
    if (!item) throw new ActionError('missing_item', `Not in inventory: ${name}`)
    const destination = slot as EquipmentDestination
    await this.bot.equip(item, destination)
    this.check(signal)
    await this.confirmInventory(signal)
    await this.waitUntil(() => {
      if (slot === 'hand') return this.bot.heldItem?.name === name
      return this.bot.inventory.slots[this.bot.getEquipmentDestSlot(destination)]?.name === name
    }, signal)
    return { item: name, slot }
  }

  async place(name: string, reference: Position, face: string, signal: AbortSignal) {
    this.check(signal)
    const type = this.bot.registry.blocksByName[name]
    if (!type) throw new ActionError('unsupported_placement', 'Placement currently supports block items only')
    const block = this.blockInReach(reference)
    const target = block.position.plus(faces[face])
    if (intersectsPlayerCell(target, this.bot.entity)) throw new ActionError('blocked_by_self', 'Bot body overlaps the destination')
    const initialCount = this.inventory()[name] ?? 0
    const old = this.bot.blockAt(target)
    if (!old || !['air', 'cave_air', 'void_air'].includes(old.name)) throw new ActionError('target_occupied', 'Placement requires a known air block')
    await this.equip(name, 'hand', signal)
    this.check(signal)
    await this.bot.placeBlock(block, faces[face])
    this.check(signal)
    await this.waitUntil(() => this.bot.blockAt(target)?.type === type.id, signal)
    await delay(150, undefined, { signal })
    await this.confirmInventory(signal)
    await this.waitUntil(() => initialCount - (this.inventory()[name] ?? 0) >= 1, signal)
    return { item: name, position: plain(target) }
  }

  async interact(position: Position, signal: AbortSignal) {
    this.check(signal)
    const block = this.blockInReach(position)
    if (this.bot.currentWindow) throw new ActionError('window_open', 'Close the previous episode or use a dedicated container skill before another interaction')
    try {
      await this.bot.activateBlock(block)
      this.check(signal)
      await this.waitUntil(() => Boolean(this.bot.currentWindow) || this.bot.blockAt(block.position)?.stateId !== block.stateId, signal)
      const window = this.bot.currentWindow as Bot['currentWindow'] // The server may open it while activateBlock is awaiting.
      return { position, block: this.bot.blockAt(block.position)?.name ?? null, window: window?.type ?? null }
    } finally {
      const window = this.bot.currentWindow as Bot['currentWindow']
      if (window) await this.bot.closeWindow(window)
    }
  }

  async placeNearby(name: string, signal: AbortSignal) {
    this.check(signal)
    if (!this.bot.inventory.items().some(item => item.name === name)) throw new ActionError('missing_item', `Not in inventory: ${name}`)
    const origin = vec(plain(this.bot.entity.position.floored()))
    const candidates: Vec3[] = []
    for (let x = -3; x <= 3; x++) for (let z = -3; z <= 3; z++) for (let y = -2; y <= 0; y++) {
      const reference = origin.offset(x, y, z)
      const target = reference.offset(0, 1, 0)
      const ground = this.bot.blockAt(reference)
      const air = this.bot.blockAt(target)
      if (!ground || ground.boundingBox !== 'block' || !air || air.name !== 'air') continue
      if (intersectsPlayerCell(target, this.bot.entity)) continue
      if (distance(reference.offset(0.5, 0.5, 0.5), this.bot.entity.position.offset(0, 1.62, 0)) > 4.5) continue
      candidates.push(reference)
    }
    candidates.sort((a, b) => distance(a, this.bot.entity.position) - distance(b, this.bot.entity.position))
    if (!candidates.length) throw new ActionError('no_placement_site', 'No reachable air block above solid ground')
    return this.place(name, plain(candidates[0]), 'up', signal)
  }

  async smelt(name: string, fuel: string, count: number, position: Position, signal: AbortSignal) {
    this.check(signal)
    const outputs: Record<string, string> = { raw_iron: 'iron_ingot', raw_gold: 'gold_ingot', raw_copper: 'copper_ingot' }
    const output = outputs[name]
    if (!output || !['coal', 'charcoal'].includes(fuel) || count < 1 || count > 8) throw new ActionError('unsupported_recipe', 'Unsupported smelting input, fuel or count')
    const block = this.blockInReach(position)
    if (block.name !== 'furnace') throw new ActionError('invalid_furnace', 'A normal furnace is required')
    if ((this.inventory()[name] ?? 0) < count || (this.inventory()[fuel] ?? 0) < 1) throw new ActionError('missing_requirements', 'Need input items and one coal or charcoal')
    if (this.bot.currentWindow) throw new ActionError('window_open', 'Another container is open')
    const before = this.inventory()[output] ?? 0
    const furnace = await this.bot.openFurnace(block)
    let loaded = false
    try {
      this.check(signal)
      if (furnace.inputItem() || furnace.outputItem() || furnace.fuelItem()) throw new ActionError('furnace_not_empty', 'Use an empty furnace to avoid mixing jobs')
      await furnace.putInput(this.bot.registry.itemsByName[name].id, null, count)
      loaded = true
      this.check(signal)
      await furnace.putFuel(this.bot.registry.itemsByName[fuel].id, null, 1)
      await this.waitUntil(() => furnace.outputItem()?.name === output && furnace.outputItem().count >= count,
        signal, count * 12000 + 10000)
      await furnace.takeOutput()
      this.check(signal)
      await furnace.close()
      await delay(150, undefined, { signal })
      await this.confirmInventory(signal)
      await this.waitUntil(() => (this.inventory()[output] ?? 0) - before >= count, signal, 5000)
      return { input: name, item: output, produced: (this.inventory()[output] ?? 0) - before, furnace_position: position }
    } catch (error) {
      // Loading a furnace changes persistent world state even if a later click fails.
      if (loaded && !signal.aborted) throw new ActionError('effect_unconfirmed', 'Smelting job was interrupted after loading; inspect the furnace and inventory before continuing', { cause: String(error), furnace_position: position })
      throw error
    } finally {
      if (this.bot.currentWindow) await this.bot.closeWindow(this.bot.currentWindow)
    }
  }

  async attackEntity(id: number, leash: number, minHealth: number, signal: AbortSignal) {
    this.check(signal)
    const bot = this.bot, target = bot.entities[id]
    if (!target || target === bot.entity || target.type === 'player' || !attackableCategory(target.kind) || target.isValid === false || target.health === 0) {
      throw new ActionError('invalid_target', 'Choose an observed non-player living mob')
    }
    const combined = AbortSignal.any([signal, this.signal])
    const aim = () => target.position.offset(0, Math.min(target.height / 2, 1), 0)
    const inReach = () => {
      const eye = bot.entity.position.offset(0, 1.62, 0), point = aim(), delta = point.minus(eye), length = delta.norm()
      return length <= 3 && (length === 0 || !bot.world.raycast(eye, delta.scaled(1 / length), length))
    }
    const weapon = bot.heldItem?.name ?? null
    this.combatActive = true
    this.log('combat_started', { target_id: id, target_name: target.name, weapon, leash_radius: leash, min_health: minHealth })
    try {
      const result = await meleeAttack({
        target: () => bot.entities[id] === target && target.isValid !== false ?
          { id, name: target.name ?? target.type, position: plain(target.position), attackable: true } : null,
        player: () => ({ position: plain(bot.entity.position), health: bot.health }),
        inReachAndVisible: inReach,
        look: () => bot.lookAt(aim(), true), hit: () => {
          this.check(combined); bot.attack(target)
          this.log('combat_attack', { target_id: id, weapon, position: plain(target.position), health: bot.health })
        },
        follow: () => bot.pathfinder.setGoal(new pathfinderPlugin.goals.GoalFollow(target, 1), true),
        stop: () => this.stop(),
        listen: (dead, hurt) => {
          const onDead = (entity: typeof target) => { if (entity === target) { this.log('combat_target_dead', { target_id: id }); dead() } }
          const onHurt = (entity: typeof target) => { if (entity === target) { this.log('combat_target_hurt', { target_id: id }); hurt() } }
          bot.on('entityDead', onDead); bot.on('entityHurt', onHurt)
          return () => { bot.removeListener('entityDead', onDead); bot.removeListener('entityHurt', onHurt) }
        },
      }, leash, minHealth, combined)
      this.log('combat_finished', { ...result, weapon, health: bot.health })
      return { ...result, weapon, health: bot.health }
    } finally { this.combatActive = false }
  }

  async rangedAttack(id: number, weapon: RangedWeapon, shots: number, maxDistance: number, minHealth: number, signal: AbortSignal) {
    this.check(signal)
    const bot = this.bot, target = bot.entities[id]
    if (!target || target === bot.entity || target.type === 'player' || !attackableCategory(target.kind) || target.isValid === false || target.health === 0) {
      throw new ActionError('invalid_target', 'Choose an observed non-player living mob')
    }
    if (bot.currentWindow) throw new ActionError('window_open', 'Close the container before ranged combat')
    const owned = bot.inventory.items().find(item => item.name === weapon)
    if (!owned) throw new ActionError('missing_weapon', 'Requested ranged weapon is not in inventory')
    if (owned.enchants.length) throw new ActionError('unsupported_enchantment', 'First ranged implementation supports unenchanted weapons only')
    if (bot.inventory.slots.some(item => item && ['spectral_arrow', 'tipped_arrow', ...(weapon === 'crossbow' ? ['firework_rocket'] : [])].includes(item.name))) {
      throw new ActionError('unsupported_ammunition', 'Remove alternative arrow types/fireworks before this ordinary-arrow skill')
    }
    const combined = AbortSignal.any([signal, this.signal])
    const ammo = () => bot.inventory.slots.reduce((sum, item) => sum + (item?.name === 'arrow' ? item.count : 0), 0)
    const loaded = () => crossbowState(bot.heldItem?.nbt)
    const validateLoaded = () => {
      const state = loaded()
      if (state.charged && (state.projectiles.length !== 1 || state.projectiles[0] !== 'minecraft:arrow')) {
        throw new ActionError('unsupported_ammunition', 'Loaded crossbow must contain exactly one ordinary arrow')
      }
      return state.charged
    }
    let beforeAmmo = 0
    this.combatActive = true
    try {
      this.stop()
      await this.equip(weapon, 'hand', combined)
      const result = await rangedVolley({
        target: () => bot.entities[id] === target && target.isValid !== false ?
          { id, name: target.name ?? target.type, position: plain(target.position), attackable: true } : null,
        player: () => ({ position: plain(bot.entity.position), health: bot.health }), ticks: () => this.ticks,
        prepare: () => {
          this.check(combined)
          if (bot.heldItem?.name !== weapon) throw new ActionError('weapon_changed', 'Held weapon changed')
          if (!(weapon === 'crossbow' && validateLoaded()) && ammo() < 1) throw new ActionError('missing_ammunition', 'An ordinary arrow is required')
          beforeAmmo = ammo()
        },
        loaded: validateLoaded, beginUse: () => { this.check(combined); bot.activateItem() },
        endUse: () => bot.deactivateItem(),
        cancelUse: () => {
          if (bot.usingHeldItem) {
            // Switching slots cancels drawing. Releasing a drawn bow directly
            // would fire it during cancellation, even after target/health loss.
            bot.setQuickBarSlot((bot.quickBarSlot+1)%9)
            bot.deactivateItem()
          }
        },
        aim: async () => {
          const eye = bot.entity.position.offset(0, (bot.entity as typeof bot.entity & { eyeHeight?: number }).eyeHeight ?? 1.62, 0)
          const origin = eye.offset(0, -.1, 0)
          const point = target.position.offset(0, Math.min(target.height*.55, 1), 0)
          const solution = arrowSolution(plain(origin), plain(point), plain(target.velocity), weapon === 'bow' ? 3 : 3.15)
          for (let i=1; i<solution.path.length; i++) {
            const from = vec(solution.path[i-1]), to = vec(solution.path[i]), delta = to.minus(from), length = delta.norm()
            const block = bot.blockAt(to)
            if (!block) throw new ActionError('unknown_trajectory', 'Projectile arc enters unloaded terrain')
            if (['water', 'lava', 'bubble_column'].includes(block.name)) throw new ActionError('unsupported_medium', 'Air-only trajectory crosses liquid')
            if (length && bot.world.raycast(from, delta.scaled(1/length), length)) throw new ActionError('trajectory_blocked', 'Predicted projectile arc is blocked')
          }
          this.log('ranged_aim', { target_id: id, origin: plain(origin), target_position: plain(point),
            target_velocity: plain(target.velocity), flight_ticks: solution.flightTicks, launch: solution.launch })
          await bot.lookAt(eye.plus(vec(solution.launch).scaled(4)), true)
          return solution.flightTicks
        },
        fire: () => {
          this.check(combined)
          if (bot.heldItem?.name !== weapon) throw new ActionError('weapon_changed', 'Held weapon changed before release')
          if (weapon === 'bow') bot.deactivateItem()
          else {
            if (!validateLoaded()) throw new ActionError('weapon_not_loaded', 'Crossbow lost its loaded arrow')
            bot.activateItem(); bot.deactivateItem()
          }
          this.log('ranged_shot', { target_id: id, weapon, ammunition_before: beforeAmmo })
        },
        confirmed: () => weapon === 'bow' ? ammo() < beforeAmmo : !loaded().charged,
        stop: () => this.stop(),
        listen: (dead, hurt) => {
          const onDead = (entity: typeof target) => { if (entity === target) { this.log('ranged_target_dead', { target_id: id }); dead() } }
          const onHurt = (entity: typeof target) => { if (entity === target) { this.log('ranged_target_hurt', { target_id: id }); hurt() } }
          bot.on('entityDead', onDead); bot.on('entityHurt', onHurt)
          return () => { bot.removeListener('entityDead', onDead); bot.removeListener('entityHurt', onHurt) }
        },
      }, weapon, shots, maxDistance, minHealth, combined)
      this.log('ranged_finished', { ...result, health: bot.health })
      return { ...result, health: bot.health, arrows_remaining: ammo() }
    } finally { this.combatActive = false }
  }

  stop() {
    this.bot.pathfinder?.setGoal(null)
    if (this.bot.targetDigBlock) this.bot.stopDigging()
    this.bot.clearControlStates?.()
  }

  disconnect() {
    this.stop()
    if (!this.signal.aborted) this.controller.abort(new ActionError('disconnected', 'Game connection was closed'))
    this.bot.end('AIMC episode ended')
  }
}
