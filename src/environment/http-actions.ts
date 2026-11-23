import { setTimeout as delay } from 'node:timers/promises'
import type { Bot } from 'mineflayer'
import pathfinder from 'mineflayer-pathfinder'
import { Vec3 } from 'vec3'
import { ActionError } from '../runtime/errors.ts'
import type { MineflayerGame } from './mineflayer.ts'
import { followRoute } from './navigation.ts'
import { clearCollectionObstructions, CollectionWarnings } from './collection-dig.ts'
import { GoalVisibleBlock } from './block-goal.ts'
import { intersectsPlayerCell } from './placement.ts'
import { arrowSolution, crossbowState } from './ranged.ts'
import { effects, itemPayload, vehicle } from './http-observe.ts'
import { air, badArgs, isObject, name, number, pos, position, registryName, round, type Body } from './http-values.ts'

const { Goal, GoalNear, GoalNearXZ, GoalFollow } = pathfinder.goals
const destinations = ['hand', 'off-hand', 'head', 'torso', 'legs', 'feet'] as const
const faces = ['up', 'down', 'north', 'south', 'east', 'west']
const directions = [new Vec3(0, 1, 0), new Vec3(0, -1, 0), new Vec3(0, 0, -1), new Vec3(0, 0, 1), new Vec3(1, 0, 0), new Vec3(-1, 0, 0)]
type Entity = Bot['entity']

export function entityRef(entity: Entity) { return { id: entity.id, name: entity.name ?? entity.type } }
export const hasPosition = (body: Body) => ['pos', 'x', 'y', 'z'].some(key => Object.hasOwn(body, key))

export function gained(game: MineflayerGame, before: Record<string, number>, sign = 1) {
  const after = game.inventory()
  return Object.fromEntries([...new Set([...Object.keys(before), ...Object.keys(after)])]
    .map(item => [item, sign * ((after[item] ?? 0) - (before[item] ?? 0))] as const)
    .filter(([, count]) => count > 0))
}

export class AgentActions {
  readonly game: MineflayerGame
  sneak = false
  shield = false
  using: { name: string; started: number } | null = null
  lastChat = -Infinity

  constructor(game: MineflayerGame) {
    this.game = game
    this.bot._client?.on('set_passengers', (packet: { entityId: number; passengers: number[] }) => {
      const mount = vehicle(this.bot)
      if (mount?.id !== packet.entityId || packet.passengers.includes(this.bot.entity.id)) return
      Object.assign(this.bot, { vehicle: null })
      Object.assign(this.bot.entity, { vehicle: null })
      this.bot.emit('dismount', mount)
    })
    for (const event of ['death', 'spawn', 'end'] as const) this.bot.on(event, () => {
      this.sneak = false; this.shield = false; this.using = null
    })
  }

  get bot() { return this.game.bot }
  check(signal: AbortSignal) { this.game.check(signal) }
  entity(value: unknown) {
    const id = number(value, 'entity_id', 0, 2147483647), target = this.bot.entities[id]
    if (!target || target === this.bot.entity || target.isValid === false) throw new ActionError('no_such_entity', 'The target entity is unavailable')
    return target
  }

  async go(goal: InstanceType<typeof Goal>, signal: AbortSignal) {
    this.check(signal)
    try { await followRoute(this.bot, goal, AbortSignal.any([signal, this.game.signal])) }
    catch (error) {
      this.check(signal)
      if (error instanceof ActionError) throw error
      throw new ActionError('path_not_found', error instanceof Error ? error.message : 'No route to the target')
    }
    this.check(signal)
    if (!goal.isEnd(this.bot.entity.position.floored() as unknown as Parameters<typeof goal.isEnd>[0])) throw new ActionError('path_not_found', 'Path ended outside the goal')
  }

  async approachBlock(point: Vec3, signal: AbortSignal) {
    this.check(signal)
    const block = this.bot.blockAt(point)
    if (!block) throw new ActionError('not_loaded', 'The target chunk is not loaded')
    const target = point.floored()
    const goal = GoalVisibleBlock.forBot(this.bot, target)
    if (!goal.visibleFrom(this.bot.entity.position)) {
      try {
        await this.go(goal, signal)
      } catch (error) {
        if (!(error instanceof ActionError && error.code === 'path_not_found' && !block.name?.endsWith('_leaves'))) throw error
        const leaves = Array.from(goal.faceHits(this.bot.entity.position), hit => this.bot.blockAt(hit.block.position))
        if (!leaves.some(leaf => leaf?.name.endsWith('_leaves'))) throw error
        await clearCollectionObstructions(this.game, target, block.name, signal, new CollectionWarnings(), true)
        if (!goal.visibleFrom(this.bot.entity.position)) throw error
      }
    }
    this.check(signal)
    if (!goal.visibleFrom(this.bot.entity.position)) throw new ActionError('out_of_reach', 'No target face is visible within reach')
    return this.game.blockInReach(target)
  }

  async approachEntity(target: Entity, signal: AbortSignal) {
    if (target.position.distanceTo(this.bot.entity.position) > 3) await this.go(new GoalFollow(target, 2), signal)
    if (this.bot.entities[target.id] !== target || target.isValid === false) throw new ActionError('no_such_entity', 'The target disappeared')
  }

  pauseShield() {
    if (this.shield && this.bot.usingHeldItem && !this.using) this.bot.deactivateItem()
  }

  restorePosture() {
    if (!this.game.alive || this.game.signal.aborted) return
    if (this.bot.getControlState('sneak') !== this.sneak) this.bot.setControlState('sneak', this.sneak)
    if (this.shield && this.bot.inventory.slots[45]?.name === 'shield') {
      this.bot.setControlState('sprint', false)
      if (!this.bot.usingHeldItem && !this.using) this.bot.activateItem(true)
    }
  }

  async posture(body: Body, signal: AbortSignal) {
    const { sneak = false, shield = false } = body
    if (typeof sneak !== 'boolean' || typeof shield !== 'boolean') throw badArgs('sneak and shield must be booleans')
    if (shield && this.bot.inventory.slots[45]?.name !== 'shield') await this.game.equip('shield', 'off-hand', signal)
    this.check(signal)
    if (this.shield && !shield && !this.using) this.bot.deactivateItem()
    this.sneak = sneak
    this.shield = shield
    this.restorePosture()
    return { sneaking: sneak, blocking: shield, offhand: itemPayload(this.bot.inventory.slots[45], 45) }
  }

  async move(body: Body, signal: AbortSignal) {
    const bot = this.bot, mount = vehicle(bot), from = bot.game.dimension
    const range = number(body.range ?? 1, 'range', 0, 128, false)
    const target = body.entity_id === undefined ? undefined : this.entity(body.entity_id)
    if (target && hasPosition(body)) throw badArgs('Choose either coordinates or entity_id')
    const horizontal = !target && !Object.hasOwn(body, 'pos') && !Object.hasOwn(body, 'y')
    const point = target?.position ?? position(horizontal ? { ...body, y: bot.entity.position.y } : body)
    const start = vector(bot.entity.position)
    const goal = target ? new GoalFollow(target, range) :
      horizontal ? new GoalNearXZ(Math.floor(point.x), Math.floor(point.z), range) : new GoalNear(Math.floor(point.x), Math.floor(point.y), Math.floor(point.z), range)
    const distance = () => {
      if (mount) {
        const current = bot.entity.position, destination = target?.position ?? point
        return Math.hypot(current.x - destination.x, current.z - destination.z)
      }
      const current = vector(bot.entity.position).floored(), destination = vector(target?.position ?? point).floored()
      return horizontal ? Math.hypot(current.x - destination.x, current.z - destination.z) : current.distanceTo(destination)
    }
    const alreadyWithinRange = mount ? Math.hypot(start.x - point.x, start.z - point.z) <= Math.max(range, 0.15) :
      goal.isEnd(start.floored() as unknown as Parameters<typeof goal.isEnd>[0])
    const feedback = () => ({ already_within_range: alreadyWithinRange,
      moved_distance: from === bot.game.dimension ? start.distanceTo(vector(bot.entity.position)) : null,
      distance_to_target: from === bot.game.dimension ? distance() : null })
    try {
      if (mount) {
        const started = Date.now()
        const speed = /boat/.test(mount.name ?? '') ? 8 : mount.name === 'strider' ? 4 : mount.name === 'pig' ? 5 : 9
        try {
          while (true) {
            this.check(signal)
            if (vehicle(bot) !== mount) throw new ActionError('dismounted', 'Bot lost its vehicle')
            const current = target ? this.entity(target.id).position : point
            const delta = vector(current).minus(vector(bot.entity.position))
            const dist = Math.hypot(delta.x, delta.z)
            if (dist <= Math.max(range, 0.15)) {
              return { drove: true, vehicle: entityRef(mount), pos: pos(bot.entity.position), dist: round(dist), ms: Date.now() - started, ...feedback() }
            }
            await bot.lookAt(new Vec3(current.x, bot.entity.position.y + 1.62, current.z), true)
            this.check(signal)
            bot.moveVehicle(0, Math.min(1, Math.max(0.2, dist / speed)))
            await delay(50, undefined, { signal })
          }
        } finally { if (vehicle(bot) === mount) bot.moveVehicle(0, 0) }
      }
      await this.go(goal, signal)
      if (target) this.entity(target.id)
      const to = bot.game.dimension
      return { pos: pos(bot.entity.position), ...feedback(), ...(from === to ? {} : { dimension_changed: { from, to } }) }
    } catch (error) {
      if (error instanceof ActionError) {
        error.details = { ...(typeof error.details === 'object' && error.details ? error.details : {}),
          start_position: pos(start), pos: pos(bot.entity.position), dimension: bot.game.dimension,
          ...feedback(), ...(from === bot.game.dimension ? {} : { dimension_changed: { from, to: bot.game.dimension } }) }
      }
      throw error
    }
  }

  async dismount(signal: AbortSignal) {
    const mount = vehicle(this.bot)
    if (!mount) throw new ActionError('not_in_vehicle', 'Bot is not riding')
    this.bot.dismount()
    try { await this.game.waitUntil(() => !vehicle(this.bot), signal) }
    catch (error) { this.check(signal); throw new ActionError('dismount_failed', 'Server did not confirm dismount') }
    return { dismounted: true, vehicle: entityRef(mount), pos: pos(this.bot.entity.position) }
  }

  async equip(body: Body, signal: AbortSignal) {
    const item = registryName(name(body.item, 'item')), slot = name(body.slot ?? 'hand', 'slot')
    const destination = destinations.find(candidate => candidate === slot)
    if (!destination) throw badArgs('Unknown equipment slot')
    if (this.bot.inventory.slots[this.bot.getEquipmentDestSlot(destination)]?.name !== item) await this.game.equip(item, destination, signal)
    const value = itemPayload(this.bot.inventory.slots[this.bot.getEquipmentDestSlot(destination)])
    return destination === 'hand' ? { held: value } : { equipped: value }
  }

  async place(body: Body, signal: AbortSignal) {
    const item = registryName(name(body.item, 'item')), bot = this.bot
    const target = hasPosition(body) ? position(body).floored() : null
    if (!target) {
      bot.setControlState('sneak', true)
      try { const result = await this.game.placeNearby(item, signal); return { placed: item, pos: pos(result.position), sneaked: true } }
      finally { bot.setControlState('sneak', this.sneak) }
    }
    const existing = bot.blockAt(target)
    if (!existing) throw new ActionError('not_loaded', 'The target chunk is not loaded')
    if (!air.has(existing.name)) throw new ActionError('occupied', 'The destination is occupied')
    const supports = directions.map((direction, index) => ({ point: target.minus(direction), face: faces[index] }))
      .filter(({ point }) => bot.blockAt(point)?.boundingBox === 'block')
      .sort((a, b) => a.point.distanceTo(vector(bot.entity.position)) - b.point.distanceTo(vector(bot.entity.position)))
    if (!supports.length) throw new ActionError('no_support', 'No solid neighbor can support the placement')
    // Use a support visible from this stance before pathfinding to a nearer, hidden one.
    let support = supports.find(candidate => GoalVisibleBlock.forBot(bot, candidate.point).visibleFrom(bot.entity.position))
    if (!support) {
      for (const candidate of supports) {
        try { await this.approachBlock(candidate.point, signal); support = candidate; break }
        catch (error) { this.check(signal); if (!(error instanceof ActionError) || !['path_not_found', 'out_of_reach'].includes(error.code)) throw error }
      }
    }
    if (!support) throw new ActionError('path_not_found', 'No supporting face could be reached')
    const { point, face } = support
    if (intersectsPlayerCell(target, bot.entity)) throw new ActionError('blocked_by_self', 'Bot body overlaps the destination')
    bot.setControlState('sneak', true)
    try {
      await this.game.place(item, point, face, signal)
      return { placed: item, pos: pos(target), sneaked: true }
    } catch (error) {
      this.check(signal)
      if (bot.currentWindow) throw new ActionError('use_window_api', 'Use window/view or window/act')
      throw error
    } finally {
      if (bot.currentWindow) await bot.closeWindow(bot.currentWindow)
      bot.setControlState('sneak', this.sneak)
    }
  }

  async interact(body: Body, signal: AbortSignal) {
    const bot = this.bot, item = body.item === undefined ? undefined : registryName(name(body.item, 'item'))
    const target = body.entity_id === undefined ? undefined : this.entity(body.entity_id)
    if (target && hasPosition(body)) throw badArgs('Choose either coordinates or entity_id')
    const point = target ? undefined : position(body).floored()
    if (target) await this.approachEntity(target, signal)
    const block = point && await this.approachBlock(point, signal)
    if (target && ['villager', 'wandering_trader'].includes(target.name ?? '')) throw new ActionError('use_window_api', 'Use window/view or window/act')
    if (block?.name.endsWith('_bed') && !item) {
      if (bot.isSleeping) { await bot.wake(); return { woke: true } }
      await bot.sleep(block); return { slept: true }
    }
    if (item) await this.game.equip(item, 'hand', signal)
    const before = this.game.inventory(), mount = vehicle(bot), above = point && bot.blockAt(point.offset(0, 1, 0))
    const previousEntities = new Set(Object.keys(bot.entities))
    let entityChanged = false
    const onUpdate = (updated: Entity) => { if (updated === target) entityChanged = true }
    if (target) bot.on('entityUpdate', onUpdate)
    try {
      if (target) await bot.activateEntity(target)
      else if (block) await bot.activateBlock(block)
      const changed = () => bot.currentWindow || vehicle(bot) !== mount || Object.keys(gained(this.game, before)).length ||
        Object.keys(gained(this.game, before, -1)).length || (point && (bot.blockAt(point)?.stateId !== block?.stateId ||
          bot.blockAt(point.offset(0, 1, 0))?.stateId !== above?.stateId)) ||
        (target && (entityChanged || Object.keys(bot.entities).some(id => !previousEntities.has(id))))
      try { await this.game.waitUntil(() => Boolean(changed()), signal, 900) }
      catch (error) {
        this.check(signal)
        if (target && bot.entities[target.id] !== target) throw new ActionError('no_such_entity', 'The target disappeared')
        throw new ActionError('cannot_interact', 'No interaction was confirmed')
      }
      if (bot.currentWindow) throw new ActionError('use_window_api', 'Use window/view or window/act')
      const used = gained(this.game, before, -1), acquired = gained(this.game, before)
      const mounted = vehicle(bot)
      if (target) return { entity: entityRef(target), in_vehicle: mounted ? entityRef(mounted) : null,
        ...(mounted !== mount ? { vehicle_changed: true } : {}), used, gained: acquired }
      const after = point && bot.blockAt(point), newAbove = point && bot.blockAt(point.offset(0, 1, 0))
      return { block: block?.name, before: block?.getProperties(), after: after && { name: after.name, properties: after.getProperties() },
        above: { before: above?.name, after: newAbove?.name, properties: newAbove?.getProperties() }, changed: Boolean(changed()), used }
    } finally {
      if (target) bot.off('entityUpdate', onUpdate)
      if (bot.currentWindow) await bot.closeWindow(bot.currentWindow)
    }
  }

  async craft(body: Body, signal: AbortSignal) {
    const item = registryName(name(body.item, 'item')), count = number(body.count ?? 1, 'count', 1, 64), bot = this.bot
    const type = bot.registry.itemsByName[item]
    if (!type) throw new ActionError('no_recipe', 'Unknown recipe output')
    let table: Vec3 | null = null
    if (!bot.recipesFor(type.id, null, count, null).length) {
      const recipes = bot.recipesAll(type.id, null, true)
      if (!recipes.length) throw new ActionError('no_recipe', 'No known recipe produces this item')
      const tableRecipe = recipes.some(recipe => recipe.requiresTable)
      if (tableRecipe && !bot.recipesFor(type.id, null, count, true).length) {
        // Let the existing crafter report missing ingredients, including its recipe diagnostics.
        return this.game.craft(item, count, null, signal)
      }
      if (tableRecipe) {
        const found = bot.findBlock({ matching: bot.registry.blocksByName.crafting_table.id, maxDistance: 32 })
        if (!found) throw new ActionError('need_crafting_table', 'No loaded crafting table is nearby')
        table = found.position
        await this.approachBlock(table, signal)
      }
    }
    const before = this.game.inventory()
    await this.game.craft(item, count, table, signal)
    const inventory = this.game.inventory()
    return { crafted: item, gained: (inventory[item] ?? 0) - (before[item] ?? 0), used_table: table !== null, inventory }
  }

  async drop(body: Body, signal: AbortSignal) {
    const nameValue = registryName(name(body.item, 'item')), count = number(body.count ?? 1, 'count', 1, 2304)
    const bot = this.bot, before = this.game.inventory()[nameValue] ?? 0
    const item = bot.inventory.items().find(item => item.name === nameValue)
    if (!item || before < count) throw new ActionError('missing_item', 'Not enough items to drop')
    await bot.toss(item.type, null, count)
    await this.game.waitUntil(() => (this.game.inventory()[nameValue] ?? 0) <= before - count, signal)
    return { inventory: this.game.inventory() }
  }

  chat(body: Body) {
    const message = name(body.message, 'message')
    if (message.trimStart().startsWith('/') || /[\r\n\0]/.test(message) || message.length > 100) {
      throw new ActionError('bad_args', 'Chat accepts up to 100 characters and no commands or newlines', { got: message.length })
    }
    const now = Date.now(), wait = this.lastChat + 1000 - now
    if (wait > 0) throw new ActionError('rate_limited', `retry in ${wait}ms`, { retry_after_ms: wait })
    this.bot.chat(message)
    this.lastChat = now
    return { sent: true }
  }

  async attack(body: Body, signal: AbortSignal) {
    const bot = this.bot, target = this.entity(body.entity_id), started = Date.now()
    const weapon = bot.inventory.items().filter(item => /_(sword|axe)$/.test(item.name))
      .sort((a, b) => meleePower(b.name) - meleePower(a.name))[0]
    if (weapon) await this.game.equip(weapon.name, 'hand', signal)
    await this.approachEntity(target, signal)
    const result = await this.game.attackEntity(target.id, Infinity, 0, signal)
    const lootUntil = Date.now() + 1000
    const before = this.game.inventory()
    while (Date.now() < lootUntil && !Object.keys(gained(this.game, before)).length) {
      const drop = Object.values(bot.entities).find(entity => entity.name === 'item' && entity.position.distanceTo(target.position) <= 4)
      if (drop) {
        try { await this.go(new GoalNear(Math.floor(drop.position.x), Math.floor(drop.position.y), Math.floor(drop.position.z), 0), signal) }
        catch { this.check(signal) }
        break
      }
      await delay(50, undefined, { signal })
    }
    return { killed: result.death_confirmed, hits: result.hurt_events_observed, ms: Date.now() - started, inventory: this.game.inventory() }
  }

  private aimPoint(target: Body) {
    if (target.entity_id !== undefined && hasPosition(target)) throw badArgs('Choose either coordinates or entity_id')
    const entity = target.entity_id === undefined ? null : this.entity(target.entity_id)
    return { point: entity ? entity.position.offset(0, entity.height * .5, 0) : position(target),
      velocity: entity?.velocity ?? new Vec3(0, 0, 0) }
  }

  async shoot(body: Body, signal: AbortSignal) {
    const weapon = registryName(name(body.weapon ?? 'bow', 'weapon')), bot = this.bot
    if (!['bow', 'crossbow', 'trident'].includes(weapon)) throw badArgs('weapon must be bow, crossbow, or trident')
    const charge = number(body.charge_ms ?? (weapon === 'bow' ? 1100 : 500), 'charge_ms', 1, 10000)
    this.aimPoint(body)
    await this.game.equip(weapon, 'hand', signal)
    const before = this.game.inventory(), charged = () => crossbowState(bot.heldItem?.nbt).charged
    const arrows = ['arrow', 'spectral_arrow', 'tipped_arrow'].some(item => (before[item] ?? 0) > 0) || /arrow$/.test(bot.inventory.slots[45]?.name ?? '')
    if (weapon !== 'trident' && !arrows && !(weapon === 'crossbow' && (charged() || before.firework_rocket || bot.inventory.slots[45]?.name === 'firework_rocket'))) {
      throw new ActionError('missing_ammo', 'No suitable ammunition is available')
    }
    const seen = new Set(Object.keys(bot.entities))
    let drawing = false
    this.using = { name: weapon, started: Date.now() }
    try {
      const needsCharge = weapon !== 'crossbow' || !charged()
      const quickCharge = bot.heldItem?.enchants.find(enchant => enchant.name === 'quick_charge')?.lvl ?? 0
      const chargeDuration = !needsCharge ? 0 : weapon === 'crossbow' ? Math.max(1250 - 250 * quickCharge, charge) :
        weapon === 'trident' ? Math.max(500, charge) : charge
      if (needsCharge) {
        bot.activateItem()
        drawing = true
        await delay(chargeDuration, undefined, { signal })
      }
      if (weapon === 'crossbow' && needsCharge) {
        bot.deactivateItem()
        drawing = false
        await this.game.waitUntil(charged, signal)
      }
      const { point, velocity } = this.aimPoint(body)
      const eye = bot.entity.position.offset(0, 1.62, 0)
      const chargeFraction = Math.min(1, charge / 1000)
      const rocket = weapon === 'crossbow' && crossbowState(bot.heldItem?.nbt).projectiles.includes('minecraft:firework_rocket')
      const speed = weapon === 'bow' ? chargeFraction * (chargeFraction + 2) : weapon === 'trident' ? 2.5 : rocket ? 1.6 : 3.15
      let solution: ReturnType<typeof arrowSolution>
      try { solution = arrowSolution(eye.offset(0, -.1, 0), point, velocity, speed, rocket ? 0 : .05, rocket ? 1 : .99) }
      catch { throw new ActionError('out_of_range', 'No projectile trajectory reaches the target') }
      for (let index = 1; index < solution.path.length; index++) {
        const previous = solution.path[index - 1], next = solution.path[index]
        const from = new Vec3(previous.x, previous.y, previous.z), to = new Vec3(next.x, next.y, next.z)
        const delta = to.minus(from), length = delta.norm()
        if (!bot.blockAt(to) || (length && bot.world.raycast(from, delta.scaled(1 / length), length))) {
          throw new ActionError('out_of_range', 'Predicted projectile path is blocked or unknown')
        }
      }
      const { launch } = solution
      const expected = vector(point).plus(vector(velocity).scaled(solution.flightTicks)), end = solution.path.at(-1)!
      const miss = Math.hypot(end.x - expected.x, end.y - expected.y, end.z - expected.z)
      await bot.lookAt(eye.offset(launch.x, launch.y, launch.z), true)
      this.check(signal)
      if (drawing) { bot.deactivateItem(); drawing = false }
      if (weapon === 'crossbow') {
        await this.game.waitUntil(charged, signal)
        bot.activateItem()
        bot.deactivateItem()
      }
      const projectiles = () => Object.values(bot.entities).filter(entity => !seen.has(String(entity.id)) &&
        ['arrow', 'spectral_arrow', 'trident', 'firework_rocket'].includes(entity.name ?? '') && entity.position.distanceTo(eye) < 16)
        .map(entity => ({ ...entityRef(entity), pos: pos(entity.position) }))
      let observed: ReturnType<typeof projectiles> = []
      await this.game.waitUntil(() => {
        observed = projectiles()
        return observed.length > 0 || (weapon === 'crossbow' ? !charged() : Object.keys(gained(this.game, before, -1)).length > 0)
      }, signal)
      return { fired: true, weapon, target: pos(point), dist: round(eye.distanceTo(point)), charge_ms: chargeDuration,
        aim: { flight_ticks: solution.flightTicks, elevation_degrees: Math.atan2(launch.y, Math.hypot(launch.x, launch.z)) * 180 / Math.PI, predicted_miss: miss },
        projectiles: observed, used: gained(this.game, before, -1) }
    } finally {
      if (drawing && !this.game.signal.aborted && this.game.alive) {
        bot.setQuickBarSlot((bot.quickBarSlot + 1) % 9)
        bot.deactivateItem()
      }
      this.using = null
    }
  }

  async useItem(body: Body, signal: AbortSignal) {
    const bot = this.bot, item = registryName(name(body.item, 'item')), source = body.source ?? 'hand'
    if (source !== 'hand' && source !== 'off-hand') throw badArgs('source must be hand or off-hand')
    const target = body.target
    if (target !== undefined && !isObject(target)) throw badArgs('target must be an object')
    const ms = number(body.ms ?? 1000, 'ms', 1, 10000)
    const point = target && this.aimPoint(target).point
    if (!point && ['spyglass', 'splash_potion', 'lingering_potion', 'ender_eye', 'fishing_rod'].includes(item)) {
      throw badArgs('This item requires a target position or entity')
    }
    const foods = bot.registry.foodsByName
    const consuming = Boolean(foods[item]) || ['potion', 'milk_bucket', 'honey_bottle'].includes(item)
    const throwables = ['ender_pearl', 'ender_eye', 'snowball', 'egg', 'wind_charge', 'splash_potion', 'lingering_potion', 'firework_rocket', 'experience_bottle']
    const timed = ['shield', 'spyglass'].includes(item)
    const placeVehicle = /(?:boat|raft|minecart)$/.test(item)
    if (['flint_and_steel', 'water_bucket', 'lava_bucket', 'bone_meal'].includes(item) || /(_seeds|_hoe)$/.test(item)) {
      throw new ActionError('need_block_target', 'Use interact with a block target')
    }
    if (!consuming && !timed && !placeVehicle && !throwables.includes(item) && !['fishing_rod', 'goat_horn'].includes(item)) {
      throw new ActionError('cannot_use', 'This item has no supported use in air')
    }
    if (consuming && foods[item] && !['golden_apple', 'enchanted_golden_apple', 'chorus_fruit', 'honey_bottle'].includes(item) && bot.food >= 20 && bot.game.gameMode !== 'creative') {
      throw new ActionError('not_hungry', 'Food level is already full')
    }
    if (point) await bot.lookAt(point, true)
    this.check(signal)
    if ((source === 'hand' ? bot.heldItem : bot.inventory.slots[45])?.name !== item) await this.game.equip(item, source, signal)
    const before = this.game.inventory(), food = bot.food, health = bot.health, origin = bot.entity.position.clone()
    const started = Date.now(), seen = new Set(Object.keys(bot.entities))
    const slot = () => source === 'hand' ? bot.heldItem : bot.inventory.slots[45]
    const initialCount = slot()?.count ?? 0
    const changed = () => slot()?.name !== item || (slot()?.count ?? 0) < initialCount
    this.using = { name: item, started }
    let release = false
    try {
      if (consuming) {
        bot.activateItem(source === 'off-hand')
        release = true
        await this.game.waitUntil(() => changed() || bot.food > food || (!this.bot.usingHeldItem && bot.game.gameMode === 'creative'), signal, 30_000)
        return { used: item, food_before: food, food: bot.food, health_before: health, health: bot.health, effects: effects(bot) }
      }
      if (item === 'fishing_rod') {
        if (source === 'off-hand') throw new ActionError('cannot_use', 'Fishing requires a rod in the main hand')
        const onAbort = () => {
          if (this.game.alive && !this.game.signal.aborted && Object.values(bot.entities)
            .some(entity => !seen.has(String(entity.id)) && entity.name === 'fishing_bobber')) bot.activateItem()
        }
        signal.addEventListener('abort', onAbort, { once: true })
        try {
          await bot.fish()
          const waitMs = Date.now() - started
          try { await this.game.waitUntil(() => Boolean(Object.keys(gained(this.game, before)).length), signal, 1500) }
          catch { this.check(signal) }
          const caught = gained(this.game, before)
          return { used: item, caught: Object.keys(caught).length ? caught : null, wait_ms: waitMs }
        } finally { signal.removeEventListener('abort', onAbort) }
      }
      if (placeVehicle && /minecart$/.test(item)) {
        const rail = point ? bot.blockAt(point.floored()) : bot.blockAtCursor(5)
        if (!rail || !rail.name.endsWith('rail')) throw new ActionError('need_block_target', 'Minecart placement requires a rail target')
        if (source === 'off-hand') throw new ActionError('cannot_use', 'Minecart placement requires the main hand')
        await bot.activateBlock(rail)
      } else {
        bot.activateItem(source === 'off-hand')
        release = true
      }
      if (timed) {
        await delay(ms, undefined, { signal })
        return item === 'shield' ? { used: item, blocked_ms: Date.now() - started } :
          { used: item, observed_ms: Date.now() - started, ...(target ? { target } : {}) }
      }
      if (item === 'goat_horn') {
        await delay(ms, undefined, { signal })
        return { used: item }
      }
      const spawned = (matches: (name: string) => boolean) => Object.values(bot.entities)
        .find(entity => !seen.has(String(entity.id)) && matches(entity.name ?? '') && entity.position.distanceTo(origin) <= 16)
      if (placeVehicle) {
        let placed: Entity | undefined
        await this.game.waitUntil(() => Boolean(placed = spawned(candidate => /boat|raft|minecart/.test(candidate))), signal)
        return { used: item, entity: entityRef(placed!), pos: pos(placed!.position) }
      }
      await this.game.waitUntil(changed, signal)
      if (item === 'ender_pearl') {
        try { await this.game.waitUntil(() => bot.entity.position.distanceTo(origin) > 5, signal, 12_000) }
        catch { this.check(signal) }
        return { used: item, thrown: true, teleported: bot.entity.position.distanceTo(origin) > 5, pos: pos(bot.entity.position) }
      }
      if (item === 'ender_eye') {
        let eye: Entity | undefined
        await this.game.waitUntil(() => Boolean(eye = spawned(candidate => candidate === 'eye_of_ender')), signal)
        let last = eye!.position.clone()
        while (bot.entities[eye!.id] === eye && eye!.isValid !== false) {
          last = eye!.position.clone()
          await delay(50, undefined, { signal })
        }
        const delta = last.minus(origin)
        return { used: item, thrown: true, landed_at: pos(last), eye_vector: pos(delta),
          bearing_deg: (Math.atan2(-delta.x, delta.z) * 180 / Math.PI + 360) % 360 }
      }
      return { used: item, thrown: true, gained: gained(this.game, before) }
    } finally {
      if (release && this.game.alive && !this.game.signal.aborted) bot.deactivateItem()
      this.using = null
    }
  }
}

function meleePower(name: string) {
  const material = name.split('_')[0]
  return (['wooden', 'golden', 'stone', 'iron', 'diamond', 'netherite'].indexOf(material) + 1) * 2 +
    (name.endsWith('_sword') ? 1 : 0)
}

function vector({ x, y, z }: { x: number; y: number; z: number }) { return new Vec3(x, y, z) }
