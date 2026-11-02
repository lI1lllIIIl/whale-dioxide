import type { GamePort, HandoffRequest, Position, Schema, ToolResult, ToolSpec } from './contracts.ts'
import { ActionError, failure } from './runtime/errors.ts'
import { Scheduler } from './runtime/scheduler.ts'

const text: Schema = { type: 'string', minLength: 1, maxLength: 80 }
const integer = (minimum: number, maximum: number): Schema => ({ type: 'integer', minimum, maximum })
const object = (properties: Record<string, Schema>): Schema => ({
  type: 'object', properties, required: Object.keys(properties), additionalProperties: false,
})
const position = object({ x: integer(-30000000, 30000000), y: integer(-2048, 2048), z: integer(-30000000, 30000000) })
const key: Schema = { type: 'string', minLength: 16, maxLength: 16 }
const storageSlot = integer(9, 44)
const report: Schema = { type: 'string', minLength: 1, maxLength: 1000 }

export const toolSpecs: ToolSpec[] = [
  { name: 'inspect_inventory', description: 'Read occupied player inventory/equipment slots, all hotbar slots, empty storage slots, selected hand slot and cursor. Every item includes its item_key, durability (null for non-durable items), and enchantments. Slots 9..35 are storage; 36..44 hotbar; armor 5..8 and off-hand 45.', parameters: object({}) },
  { name: 'move_inventory_item', description: 'Move exactly count items from one player storage/hotbar slot to another empty or matching slot. Copy expected_item_key from a fresh observation. Never drops items; occupied incompatible destinations require swap_inventory_slots. Armor/off-hand/crafting slots are excluded.',
    parameters: object({ source_slot: storageSlot, target_slot: storageSlot, count: integer(1, 64), expected_item_key: key }) },
  { name: 'swap_inventory_slots', description: 'Swap complete stacks in player storage/hotbar, including different-durability tools of the same name. Copy both item keys from observation; target_item_key is null for an empty target. Matching stacks should use move_inventory_item.',
    parameters: object({ source_slot: storageSlot, target_slot: storageSlot, source_item_key: key, target_item_key: { ...key, type: ['string', 'null'] } }) },
  { name: 'equip_inventory_item', description: 'Equip the exact observed player storage/hotbar stack by slot and item_key, to choose between same-name tools with different durability. Does not repair or obtain items.',
    parameters: object({ source_slot: storageSlot, destination: { type: 'string', enum: ['hand', 'off-hand', 'head', 'torso', 'legs', 'feet'] }, expected_item_key: key }) },
  { name: 'inspect_container', description: 'Open a reachable chest/double chest/trapped chest/barrel, read all container slots including durability and item_key, then close. Does not walk, transfer or craft. Container slot numbers are separate from player inventory slot numbers.', parameters: object({ position }) },
  { name: 'transfer_container_item', description: 'Move exactly count from one observed source stack, opening and closing the reachable chest/barrel automatically. withdraw: source_slot is a container slot. deposit: source_slot is player inventory 9..44. Destinations are selected automatically, merging only identical items. Copy expected_item_key from observation/inspect_container. Needs destination capacity; never drops items.',
    parameters: object({ position, direction: { type: 'string', enum: ['deposit', 'withdraw'] }, source_slot: integer(0, 53), count: integer(1, 64), expected_item_key: key }) },
  { name: 'handoff', description: 'Stop the actor subtask and return control to its caller/planner with a structured report. Runtime attaches current observation and recent actual tool results. This is a terminal handoff request, not proof of success or that a planner has accepted it. Describe progress, attempted recovery, blocker and needed help honestly.',
    parameters: object({ reason: { type: 'string', enum: ['missing_resources', 'path_blocked', 'tool_unusable', 'inventory_blocked', 'unsafe', 'unsupported', 'budget', 'other'] }, progress: report, attempts: report, blocker: report, requested_help: report }) },
  { name: 'ranged_attack', description: 'Stationary bounded volley at an observed non-player mob. Equips an owned unenchanted bow/crossbow; requires ordinary arrows (or an arrow-loaded crossbow). Predicts an air trajectory; no chasing. Stops if target is closer than 3 blocks, out of range, blocked, lost, or health reaches min_health. shots_sent is not hits; death_confirmed requires a server death event. May finish at shot budget without killing.',
    parameters: object({ entity_id: integer(0, 2147483647), weapon: { type: 'string', enum: ['bow', 'crossbow'] },
      max_shots: integer(1, 16), max_distance: integer(4, 16), min_health: integer(1, 20) }) },
  { name: 'attack_entity', description: 'Melee a nearby non-player mob by observed entity_id until server-confirmed death. Equip a weapon first, otherwise uses the held item/bare hand. Bounded chase from starting position; stops at min_health (1..20 half-hearts). Target loss is not a kill. No ranged combat or automatic loot collection.',
    parameters: object({ entity_id: integer(0, 2147483647), leash_radius: integer(1, 16), min_health: integer(1, 20) }) },
  { name: 'observe', description: 'Read current client-known state. Unloaded regions are unknown.', parameters: object({}) },
  { name: 'find_blocks', description: 'Search loaded chunks within a bounded radius; this is not restricted to line of sight.',
    parameters: object({ block: text, radius: integer(1, 32), limit: integer(1, 16) }) },
  { name: 'navigate', description: 'Walk within range of a position, without digging or placing blocks.',
    parameters: object({ position, range: { type: 'number', minimum: 0, maximum: 3 } }) },
  { name: 'collect_blocks', description: 'Collect at least count newly acquired drop items from a block type in a bounded area. Does not acquire missing tools.',
    parameters: object({ block: text, count: integer(1, 16), radius: integer(1, 32) }) },
  { name: 'craft', description: 'Produce at least count NEW output items, rounding up to whole recipes. Does not acquire ingredients or walk to a table. table_position must be null for inventory crafting.',
    parameters: object({ item: text, count: integer(1, 64), table_position: { ...position, type: ['object', 'null'] } }) },
  { name: 'place_block', description: 'Equip and place a block against the specified reference face, in reach and into air.',
    parameters: object({ item: text, reference_position: position, face: { type: 'string', enum: ['up', 'down', 'north', 'south', 'east', 'west'] } }) },
  { name: 'equip', description: 'Equip an inventory item and verify its destination slot.',
    parameters: object({ item: text, slot: { type: 'string', enum: ['hand', 'head', 'torso', 'legs', 'feet', 'off-hand'] } }) },
  { name: 'interact', description: 'Activate a reachable block; success requires a changed block state or opened window. Does not transfer items.',
    parameters: object({ position }) },
  { name: 'place_nearby', description: 'Place an owned crafting_table or furnace on nearby solid ground, outside the player body. Returns its position. Does not craft the item.',
    parameters: object({ item: { type: 'string', enum: ['crafting_table', 'furnace'] } }) },
  { name: 'smelt', description: 'Smelt raw_iron, raw_gold or raw_copper in an empty, reachable placed furnace. Needs count input items and one coal/charcoal. Waits for real output and transfers it to inventory. count means output items.',
    parameters: object({ item: { type: 'string', enum: ['raw_iron', 'raw_gold', 'raw_copper'] },
      fuel: { type: 'string', enum: ['coal', 'charcoal'] }, count: integer(1, 8), furnace_position: position }) },
]

// Validates exactly the JSON Schema subset used by the registered tools.
export function validate(schema: Schema, value: unknown, path = 'arguments'): void {
  const types = Array.isArray(schema.type) ? schema.type : [schema.type]
  const actual = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value
  if (!types.includes(actual) && !(actual === 'number' && Number.isInteger(value) && types.includes('integer'))) {
    throw new ActionError('invalid_arguments', `${path} has an invalid type`)
  }
  if (schema.enum && !schema.enum.includes(value)) throw new ActionError('invalid_arguments', `${path} is not an allowed value`)
  if (typeof value === 'number' && (!Number.isFinite(value) || value < (schema.minimum ?? -Infinity) || value > (schema.maximum ?? Infinity))) {
    throw new ActionError('invalid_arguments', `${path} is out of range`)
  }
  if (typeof value === 'string' && (value.length < (schema.minLength ?? 0) || value.length > (schema.maxLength ?? Infinity))) {
    throw new ActionError('invalid_arguments', `${path} has an invalid length`)
  }
  if (actual === 'object') {
    const record = value as Record<string, unknown>
    for (const key of schema.required ?? []) if (!Object.hasOwn(record, key)) throw new ActionError('invalid_arguments', `${path}.${key} is required`)
    for (const [key, child] of Object.entries(record)) {
      const childSchema = schema.properties?.[key]
      if (!childSchema) throw new ActionError('invalid_arguments', `${path}.${key} is not a registered parameter`)
      validate(childSchema, child, `${path}.${key}`)
    }
  }
}

export async function callTool(game: GamePort, scheduler: Scheduler, id: string, name: string,
                               args: unknown, timeoutMs: number, signal: AbortSignal): Promise<ToolResult> {
  try {
    const spec = toolSpecs.find(tool => tool.name === name)
    if (!spec) throw new ActionError('unknown_tool', `Unregistered tool: ${name}`)
    validate(spec.parameters, args)
    const a = args as Record<string, any>
    return await scheduler.run(id, name, args, timeoutMs, signal, async taskSignal => {
      const before = game.observe()
      let result: unknown
      switch (name) {
        case 'observe': result = before; break
        case 'inspect_inventory':
          if (!game.inspectInventory) throw new ActionError('unsupported_skill', 'Environment does not expose inventory slots')
          result = game.inspectInventory(); break
        case 'move_inventory_item':
          if (!game.moveInventoryItem) throw new ActionError('unsupported_skill', 'Environment does not implement inventory movement')
          result = await game.moveInventoryItem(a.source_slot, a.target_slot, a.count, a.expected_item_key, taskSignal); break
        case 'swap_inventory_slots':
          if (!game.swapInventorySlots) throw new ActionError('unsupported_skill', 'Environment does not implement slot swaps')
          result = await game.swapInventorySlots(a.source_slot, a.target_slot, a.source_item_key, a.target_item_key, taskSignal); break
        case 'equip_inventory_item':
          if (!game.equipInventoryItem) throw new ActionError('unsupported_skill', 'Environment does not implement exact-slot equipment')
          result = await game.equipInventoryItem(a.source_slot, a.destination, a.expected_item_key, taskSignal); break
        case 'inspect_container':
          if (!game.inspectContainer) throw new ActionError('unsupported_skill', 'Environment does not implement container inspection')
          result = await game.inspectContainer(a.position, taskSignal); break
        case 'transfer_container_item':
          if (!game.transferContainerItem) throw new ActionError('unsupported_skill', 'Environment does not implement container transfer')
          result = await game.transferContainerItem(a.position, a.direction, a.source_slot, a.count, a.expected_item_key, taskSignal); break
        case 'handoff': game.stop(); result = { kind: 'handoff', request: args as HandoffRequest }; break
        case 'ranged_attack':
          if (!game.rangedAttack) throw new ActionError('unsupported_skill', 'Environment does not implement ranged combat')
          result = await game.rangedAttack(a.entity_id, a.weapon, a.max_shots, a.max_distance, a.min_health, taskSignal); break
        case 'attack_entity':
          if (!game.attackEntity) throw new ActionError('unsupported_skill', 'Environment does not implement combat')
          result = await game.attackEntity(a.entity_id, a.leash_radius, a.min_health, taskSignal); break
        case 'find_blocks': result = game.findBlocks(a.block, a.radius, a.limit); break
        case 'navigate': result = await game.navigate(a.position as Position, a.range, taskSignal); break
        case 'collect_blocks': result = await game.collect(a.block, a.count, a.radius, taskSignal); break
        case 'craft': result = await game.craft(a.item, a.count, a.table_position, taskSignal); break
        case 'place_block': result = await game.place(a.item, a.reference_position, a.face, taskSignal); break
        case 'equip': result = await game.equip(a.item, a.slot, taskSignal); break
        case 'interact': result = await game.interact(a.position, taskSignal); break
        case 'place_nearby':
          if (!game.placeNearby) throw new ActionError('unsupported_skill', 'Environment does not implement nearby placement')
          result = await game.placeNearby(a.item, taskSignal); break
        case 'smelt':
          if (!game.smelt) throw new ActionError('unsupported_skill', 'Environment does not implement smelting')
          result = await game.smelt(a.item, a.fuel, a.count, a.furnace_position, taskSignal); break
      }
      taskSignal.throwIfAborted()
      return { result, before, after: game.observe() }
    }, !['observe', 'inspect_inventory', 'handoff', 'find_blocks', 'navigate'].includes(name))
  } catch (error) {
    return { call_id: id, tool: name, status: signal.aborted ? 'cancelled' : 'failed',
      started_at: new Date().toISOString(), elapsed_ms: 0, error: failure(error) }
  }
}
