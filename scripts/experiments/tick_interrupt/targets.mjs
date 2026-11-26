import { moveTickStack, pendingSlotMove } from './inventory.mjs'
import { entities } from '../../../src/environment/http-observe.ts'
import { entityInSight } from '../../../src/environment/sight.ts'

import { clearSight, mobHealth } from './shield.mjs'

export const HANDOFF = '<交回>'
export const HOSTILE_HEALTH_SCHEMA = 'hostile_health_v1'

export function tracksTargetLoot(protocol) {
  return protocol === 'survival_food_v2' || protocol === 'survival_food_v3' || protocol === 'survival_food_v4'
}

const MELEE_COOLDOWN_CAP = 20

export function meleeCooldownTicks(itemName) {
  if (!itemName) return 5
  if (itemName.endsWith('_sword')) return 12
  if (itemName.endsWith('_axe')) return 20
  if (itemName.endsWith('_pickaxe')) return 17
  if (itemName.endsWith('_shovel')) return 20
  return 5
}

export function meleeCooldownTracker(bot) {
  let lastResetTick = -MELEE_COOLDOWN_CAP
  let lastSlot = null
  return {
    reset(physicsTick) {
      lastResetTick = physicsTick
      lastSlot = bot.quickBarSlot ?? null
    },
    observe(physicsTick, weaponName) {
      const slot = bot.quickBarSlot ?? null
      if (lastSlot !== null && slot !== lastSlot) lastResetTick = physicsTick
      lastSlot = slot
      const cooldown = meleeCooldownTicks(weaponName)
      const elapsed = Math.max(0, physicsTick - lastResetTick)
      return {
        ticks_since_attack: Math.min(MELEE_COOLDOWN_CAP, elapsed),
        cooldown_ticks: cooldown,
        ready: elapsed >= cooldown,
      }
    },
  }
}

export function survivalFoodTracker(bot, objective, meats, protocol = 'survival_food_v1') {
  const wanted = new Set(meats)
  const hunt = objective === 'hunt_animal'
  const allDrops = tracksTargetLoot(protocol)
  let picked = false
  return {
    collect(collector, item) {
      if (collector.id === bot.entity.id && item.name === 'item' && wanted.has(item.getDroppedItem()?.name)) picked = true
    },
    observe(lootFrame) {
      const armor = [5, 6, 7, 8].map(slot => bot.inventory.slots[slot]?.name ?? null)
      if (!hunt && !allDrops) return {objective, armor}
      const origin = bot.entity.position.floored()
      const item_drops = [], food_drops = []
      for (const item of entities(bot, 16, ['item'])) {
        const name = bot.entities[item.id]?.getDroppedItem()?.name
        if (!name || (!allDrops && !wanted.has(name))) continue
        const [x, y, z] = item.pos.map(Math.floor)
        const drop = {name, dx:x-origin.x, dy:y-origin.y, dz:z-origin.z}
        if (allDrops) drop.target_source=lootFrame?.owns(bot.entities[item.id].uuid) ?? null
        if (allDrops) item_drops.push(drop)
        if (hunt && wanted.has(name)) food_drops.push(drop)
      }
      return {objective, armor, ...(hunt && {food_drops, meat_picked:picked}), ...(allDrops && {item_drops, target_picked:lootFrame?.counts.player_picked_by_item ?? null})}
    },
  }
}

// A training/evaluation episode may expire only after one unbroken safe window.
export class SafeHandoffWindow {
  since = null

  reset() { this.since = null }

  observe(now, eligible) {
    if (!eligible) this.reset()
    else this.since ??= now
    return this.since === null ? 0 : now - this.since
  }
}

export class KillRequest {
  constructor(ids = []) {
    this.pending = new Set(ids)
    this.assigned = this.pending.size
    this.kills = 0
    this.lastHitByBot = new Set()
    this.lastSeen = new Map()
  }

  get remaining() { return this.assigned - this.kills }
  get uncreditedDeaths() { return this.remaining - this.pending.size }

  startTracking(visibleIds, now) {
    if (![...this.pending].every(id => visibleIds.has(id))) return false
    this.lastSeen = new Map([...this.pending].map(id => [id, now]))
    return true
  }

  lostTarget(visibleIds, now) {
    for (const [id, last] of this.lastSeen) {
      if (this.pending.has(id) && visibleIds.has(id)) this.lastSeen.set(id, now)
      else if (now - last >= 30000) return {id, elapsed: now - last}
    }
    return null
  }

  damage(packet, playerId) {
    if (!this.pending.has(packet.entityId)) return
    if (packet.sourceCauseId === playerId + 1) this.lastHitByBot.add(packet.entityId)
    else this.lastHitByBot.delete(packet.entityId)
  }

  died(id) {
    if (!this.pending.delete(id)) return false
    if (!this.lastHitByBot.delete(id)) return false
    this.lastSeen.delete(id)
    this.kills++
    return true
  }

  gone(id) {
    // Unloading an entity ends our damage history, but does not prove it died.
    this.lastHitByBot.delete(id)
  }
}

export function canMelee(bot, entity) {
  if (!entity?.isValid || mobHealth(bot, entity) <= 0) return false
  const eye = bot.entity.position.offset(0, bot.entity.eyeHeight, 0)
  const half = entity.width / 2
  const min = entity.position.offset(-half, 0, -half)
  const max = entity.position.offset(half, entity.height, half)
  const nearest = eye.max(min).min(max)
  if (eye.distanceTo(nearest) > 3) return false
  if (clearSight(bot, eye, nearest)) return true
  // A ledge can hide the nearest point while leaving part of the mob exposed.
  return [.85, .5, .15].some(height => {
    const point = entity.position.offset(0, entity.height * height, 0)
    return eye.distanceTo(point) <= 3 && clearSight(bot, eye, point)
  })
}

export function interruptMobs(bot, requested) {
  return entities(bot, 32, ['hostile', 'animal'])
    .map(mob => {
      const entity = bot.entities[mob.id]
      if (requested?.has(mob.id) && mobHealth(bot, entity) > 0) {
        return {...mob, requested:true, line_of_sight:entityInSight(bot, entity)}
      }
      return {...mob, requested:false}
    })
    .filter(entity => entity.type === 'hostile' || entity.requested)
    .sort((a, b) => bot.entities[a.id].position.distanceTo(bot.entity.position) -
                   bot.entities[b.id].position.distanceTo(bot.entity.position) || a.id - b.id)
}

export function visibleHuntTargets(bot, request, mobs = interruptMobs(bot, request.pending)) {
  return new Set(mobs.filter(mob => mob.requested && mob.line_of_sight !== false).map(mob => mob.id))
}

// Hostile reach and projectile aiming use their own geometry checks.
export function passesHuntSightCheck(mob) {
  return mob.type === 'hostile' || mob.line_of_sight !== false
}

export function creeperPrimed(bot, entity) {
  const keys = bot.registry.entitiesByName.creeper.metadataKeys
  return entity.metadata[keys.indexOf('swell_dir')] > 0 || Boolean(entity.metadata[keys.indexOf('is_ignited')])
}

export function handoffBlocked(bot, mobs, context = null) {
  const strict = context?.strictHandoff === true
  const threats = strict ? entities(bot, 20, ['hostile']) : (mobs ?? entities(bot, 10, ['hostile']))
  const player = bot.entity
  const eye = player.position.offset(0, player.eyeHeight, 0)
  const hostileNear = threats.some(mob => {
    if (mob.type !== 'hostile') return false
    const entity = bot.entities[mob.id]
    if (!entity || mobHealth(bot, entity) <= 0) return false
    const distance = player.position.distanceTo(entity.position)
    if (!strict && distance > 10) return false
    if (strict) {
      if (distance <= 12 || (entity.name === 'creeper' && creeperPrimed(bot, entity))) return true
      const velocity = entity.velocity
      if (velocity && (player.position.x - entity.position.x) * velocity.x +
          (player.position.z - entity.position.z) * velocity.z > 0) return true
    }
    return clearSight(bot, eye, entity.position.offset(0, entity.height * .85, 0))
  })
  if (hostileNear) return true
  if (!context) return false
  if (context.request?.pending?.size) {
    for (const id of context.request.pending) {
      const entity = bot.entities[id]
      if (entity?.isValid && mobHealth(bot, entity) > 0) return true
    }
  }
  const sf = context.survivalFoodObservation
  if (sf?.objective === 'hunt_animal' && !sf.meat_picked) {
    const pickedMeat = sf.target_picked && Object.keys(sf.target_picked).some(name => context.meats?.has(name))
    if (!pickedMeat && (sf.food_drops?.some(drop => drop.target_source !== false) || context.recentTargetKill)) {
      return true
    }
  }
  return false
}

export function damageFromHostile(bot, packet) {
  const attacker = packet.sourceCauseId - 1
  return packet.entityId === bot.entity.id &&
    entities(bot, Infinity, ['hostile']).some(mob => mob.id === attacker)
}


export function tickMeleeHand(bot, swordPriority) {
  let staging = false
  const bestSword = items => {
    for (const name of swordPriority) {
      const sword = items.find(item => item.name === name)
      if (sword) return sword
    }
    return null
  }
  return {
    bestSword,
    select() {
      if (staging || pendingSlotMove(bot)) return false
      const sword = bestSword(bot.inventory.items()), first = bot.QUICK_BAR_START
      const slot = sword?.slot ?? bot.inventory.firstEmptyHotbarSlot()
      if (slot != null && slot >= first && slot < first + 9) {
        bot.setQuickBarSlot(slot - first)
        return true
      }
      const source = sword ? sword.slot : first
      const destination = sword ? first : bot.inventory.firstEmptySlotRange(bot.inventory.inventoryStart, first)
      if (destination != null) {
        staging = true
        moveTickStack(bot, source, destination).finally(() => { staging = false })
      }
      return false
    },
  }
}

export function tickEquipment(bot, meleeHand, shield, bowState) {
  const items = bot.inventory.items()
  return {
    best_sword: meleeHand.bestSword(items)?.name ?? null,
    has_shield: shield.state().equipped || items.some(item => item.name === 'shield'),
    has_bow: items.some(item => item.name === 'bow') || bot.inventory.slots[45]?.name === 'bow',
    arrows: bowState.arrows,
  }
}
