import { componentView } from './item-components.ts'
import { entityInSight } from './sight.ts'
import type { Bot } from 'mineflayer'
import type { MineflayerGame } from './mineflayer.ts'
import { ActionError } from '../runtime/errors.ts'
import { itemView } from './inventory.ts'
import { badArgs, number, pos, position, round, type Body } from './http-values.ts'

type Entity = Bot['entity']
type Item = NonNullable<Bot['heldItem']>
type Event = { seq: number; t: number; type: string } & Body

function category(entity: Entity) {
  if (entity.type === 'player') return 'player'
  if (entity.name === 'item') return 'item'
  const kind = entity.kind?.toLowerCase() ?? ''
  if (entity.type === 'hostile' || ['hostile', 'hostile mobs', 'monsters'].includes(kind)) return 'hostile'
  if (['animal', 'water_creature', 'ambient', 'water_ambient'].includes(entity.type) || ['animal', 'animals'].includes(kind)) return 'animal'
  return 'other'
}

export function entities(bot: Bot, radius: number, types?: string[]) {
  return Object.values(bot.entities ?? {}).filter(entity => entity !== bot.entity && entity.isValid !== false)
    .map(entity => ({ entity, type: category(entity), dist: entity.position.distanceTo(bot.entity.position) }))
    .filter(({ entity, type, dist }) => dist <= radius && (!types || types.includes(type) || types.includes(entity.name ?? '')))
    .sort((a, b) => a.dist - b.dist)
    .map(({ entity, type, dist }) => {
      const dropped = type === 'item' ? entity.getDroppedItem() : null
      return { id: entity.id, type, name: entity.username ?? entity.name ?? entity.type,
        pos: [entity.position.x, entity.position.y, entity.position.z],
        dist: round(dist), health: entity.health, ...(dropped ? { item: `${dropped.name}x${dropped.count}` } : {}) }
    })
}

export function itemPayload(item: Item | null | undefined, slot?: number, registry?: any) {
  const view = itemView(item)
  if (!view || !item) return null
  const native = componentView(item, registry)
  const maximum = native.components?.['minecraft:max_damage']
  const damage = native.components?.['minecraft:damage']
  const enchants = native.components?.['minecraft:enchantments']
  const nativeDurability = native.components ? (maximum === undefined ? { durability: null } :
    typeof damage === 'number' ? { durability: [maximum - damage, maximum] } : {}) : null
  const data = item.nbt?.type === 'compound' ? item.nbt.value as Record<string, { value?: unknown }> : undefined
  const blockEntity = data?.BlockEntityTag?.value as Record<string, { value?: unknown }> | undefined
  return { name: view.name, count: view.count, slot: slot ?? item.slot,
    ...(native.components ? { _predicate: native } : {}),
    ...(nativeDurability ?? (view.durability?.remaining != null ? { durability: [view.durability.remaining, view.durability.maximum] } : view.durability === null ? { durability: null } : {})),
    ...(native.components ? (enchants ? { enchantments: Object.entries(enchants).map(([name, level]) => ({ name, level })) } : {}) : { enchantments: view.enchants }),
    ...(item.customName ? { custom_name: item.customName } : {}),
    ...(data?.Potion?.value ? { potion: data.Potion.value } : {}),
    ...(blockEntity?.Patterns?.value ? { banner_patterns: blockEntity.Patterns.value } : {}),
  }
}

export function inventory({ bot, itemTags }: MineflayerGame) {
  const at = (slot: number) => itemPayload(bot.inventory.slots[slot], slot, bot.registry)
  const storage = Array.from({ length: 36 }, (_, index) => at(9 + index))
  const items = storage.filter(item => item !== null)
  return { item_tags: itemTags?.items ?? null, enchantment_tags: itemTags?.enchantments ?? null, items, armor: { head: at(5), chest: at(6), legs: at(7), feet: at(8) },
    offhand: at(45), held: at(36 + bot.quickBarSlot), empty_slots: storage.length - items.length }
}

export function getBlock({ bot }: MineflayerGame, body: Body) {
  const point = position(body).floored(), block = bot.blockAt(point)
  if (!block) throw new ActionError('not_loaded', 'The target chunk is not loaded')
  const properties = block.getProperties()
  const age = bot.registry.blocks[block.type]?.states?.find(state => state.name === 'age')
  return { name: block.name, pos: pos(point), properties, diggable: block.diggable, hardness: block.hardness,
    harvest_tool_ok: block.canHarvest(bot.heldItem?.type ?? null),
    ...(age && typeof properties.age === 'number' ? { growth: [properties.age, age.num_values - 1], mature: properties.age === age.num_values - 1 } : {}) }
}

export function getEntities({ bot }: MineflayerGame, body: Body) {
  const radius = number(body.radius ?? 32, 'radius', 1, 128, false)
  const types = body.types
  if (types !== undefined && (!Array.isArray(types) || types.some(value => typeof value !== 'string'))) throw badArgs('types must be an array of entity names or categories')
  return { origin: [bot.entity.position.x, bot.entity.position.y, bot.entity.position.z],
    radius, entities: entities(bot, radius, types).map(row => row.type === 'animal' || row.type === 'hostile'
      ? { ...row, line_of_sight: entityInSight(bot, bot.entities[row.id]) } : row) }
}

export function effects(bot: Bot) {
  return Object.values(bot.entity.effects ?? {}).map(effect => effectData(bot, effect))
}

function effectData(bot: Bot, effect: { id: number; amplifier: number; duration: number }) {
  return { name: bot.registry.effects?.[effect.id]?.name ?? String(effect.id), level: effect.amplifier + 1, duration_s: round(effect.duration / 20) }
}

export class AgentEvents {
  private dimension?: () => string | undefined
  private events: Event[] = []
  private seq = 0
  lastDeath?: Body
  private deaths: number[] = []

  add(type: string, fields: Body = {}) {
    this.events.push({ ...(this.dimension ? { dimension: this.dimension() } : {}), ...fields, seq: ++this.seq, t: Date.now(), type })
    if (this.events.length > 5000) this.events.shift()
  }

  attach(bot: Bot, onDeathLoop: () => void) {
    this.dimension = () => bot.game?.dimension
    let health = bot.health
    let damageSources: Body[] = []
    // The packet identifies the responsible entity (including a projectile's
    // owner). Nearby hostiles are only a guess and must not label escape reward.
    bot._client.on('damage_event', (packet: { entityId: number; sourceCauseId: number; sourceDirectId: number; sourceTypeId: number }) => {
      if (typeof bot.entity.id !== 'number' || packet.entityId !== bot.entity.id) return
      const attacker = packet.sourceCauseId > 0 ? bot.entities[packet.sourceCauseId - 1] : undefined
      const source = { t: Date.now(), source_type_id: packet.sourceTypeId,
        responsible_entity_id: packet.sourceCauseId > 0 ? packet.sourceCauseId - 1 : null,
        direct_entity_id: packet.sourceDirectId > 0 ? packet.sourceDirectId - 1 : null,
        attacker_name: attacker?.name ?? null, attacker_type: attacker ? category(attacker) : 'unknown' }
      damageSources.push(source)
      this.add('damage_source', source)
    })
    this.add('spawn', { pos: pos(bot.entity.position) })
    bot.on('messagestr', text => this.add('chat', { text }))
    bot.on('health', () => {
      if (bot.health < health) {
        // Keep raw evidence. Missing, stale or conflicting packet attribution
        // remains unknown instead of treating a nearby mob as the attacker.
        const sources = damageSources.filter(source => Date.now() - Number(source.t) <= 1000)
        const types = sources.map(source => source.attacker_type)
        const monster = types.length && types.every(type => type === 'hostile') ? true :
          types.length && types.every(type => type !== 'hostile' && type !== 'unknown') ? false : null
        this.add('hurt', { health: bot.health, damage: health - bot.health,
          monster_damage: monster, damage_sources: sources,
          likely_attacker: entities(bot, 16, ['hostile'])[0] ?? null })
      }
      damageSources = []
      health = bot.health
    })
    bot.on('spawn', () => { damageSources = []; this.add('spawn', { pos: pos(bot.entity.position) }) })
    bot.on('death', () => {
      const t = Date.now(), point = pos(bot.entity.position)
      const items: Record<string, number> = {}
      for (const item of (bot.inventory?.slots ?? []).slice(5, 46)) {
        if (item) items[item.name] = (items[item.name] ?? 0) + item.count
      }
      // Modern servers can clear inventory before the death health packet.
      // An empty client inventory here cannot prove there were no drops.
      this.lastDeath = { pos: point, t, dimension: bot.game?.dimension,
        ...(Object.keys(items).length ? { items } : {}) }
      this.add('death', { pos: point, dropped_items_at: point, items })
      this.deaths = this.deaths.filter(time => t - time < 60_000)
      this.deaths.push(t)
      if (this.deaths.length >= 3) {
        this.add('death_loop', { deaths: this.deaths.length })
        onDeathLoop()
      }
    })
    bot.on('playerCollect', (collector, dropped) => {
      if (collector !== bot.entity) return
      const item = dropped.getDroppedItem()
      if (item) this.add('pickup', { item: item.name, count: item.count })
    })
    bot.on('entityEffect', (entity, effect) => { if (entity === bot.entity) this.add('effect_start', effectData(bot, effect)) })
    bot.on('entityEffectEnd', (entity, effect) => { if (entity === bot.entity) this.add('effect_end', effectData(bot, effect)) })
    bot.on('sleep', () => this.add('sleep'))
    bot.on('wake', () => this.add('wake'))
    bot.on('mount', () => this.add('vehicle', { action: 'mount', name: vehicle(bot)?.name }))
    bot.on('dismount', entity => this.add('vehicle', { action: 'dismount', name: entity?.name }))
    bot.on('kicked', reason => this.add('kicked', { reason: String(reason) }))
    bot.on('end', reason => this.add('disconnected', { reason }))
  }

  read(body: Body) {
    const since = number(body.since ?? 0, 'since', 0, Number.MAX_SAFE_INTEGER)
    const limit = number(body.limit ?? 50, 'limit', 1, 500)
    const matching = this.events.filter(event => event.seq > since)
    const events = matching.slice(0, limit)
    return { since, last_seq: events.at(-1)?.seq ?? this.seq, total: matching.length, events,
      has_more: matching.length > limit, read_at_unix_ms: Date.now() }
  }
}

export function vehicle(bot: Bot) {
  return (bot as Bot & { vehicle?: Entity }).vehicle
}
