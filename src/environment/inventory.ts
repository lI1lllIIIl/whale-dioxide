import { createHash } from 'node:crypto'
import type { ItemStack, ItemSlot } from '../contracts.ts'
import { ActionError } from '../runtime/errors.ts'

export type SlotItem = {
  type: number; name: string; count: number; metadata: number; nbt?: unknown
  stackSize: number; maxDurability?: number; durabilityUsed?: number | null
  enchants?: { name: string; lvl: number }[]
}
function canonical(value: any): any {
  if (typeof value === 'bigint') return value.toString()
  if (Array.isArray(value)) return value.map(canonical)
  if (value && typeof value === 'object') return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]))
  return value
}
export function itemKey(item: SlotItem): string {
  return createHash('sha256').update(JSON.stringify(canonical([item.type, item.metadata, item.nbt ?? null]))).digest('hex').slice(0, 16)
}
export function itemView(item: SlotItem | null | undefined): ItemStack | null {
  if (!item) return null
  const maximum = item.maxDurability
  const used = typeof item.durabilityUsed === 'number' && Number.isFinite(item.durabilityUsed) ? item.durabilityUsed : null
  return { name: item.name, count: item.count, item_key: itemKey(item),
    durability: maximum && maximum > 0 ? { maximum, used, remaining: used === null ? null : Math.max(0, maximum - used) } : null,
    enchants: (item.enchants ?? []).map(enchant => ({ name: enchant.name, level: enchant.lvl })) }
}
export function slotViews(slots: (SlotItem | null)[], start = 0, end = slots.length, occupiedOnly = false): ItemSlot[] {
  return Array.from({ length: end - start }, (_, index) => ({ slot: start + index, item: itemView(slots[start + index]) }))
    .filter(slot => !occupiedOnly || slot.item !== null)
}
export type SlotPort = {
  slots(): (SlotItem | null)[]; cursor(): SlotItem | null
  click(slot: number, button: 0 | 1): Promise<void>; confirm(): Promise<void>
}

// A modern server can reject the predicted put-away of recipe output or
// leftover inputs. Call only after a full resync with a validated recipe item.
export async function storeCraftCursor(port: SlotPort, outputType: number, signal: AbortSignal) {
  signal.throwIfAborted()
  const initial = port.cursor()
  if (!initial) return
  if (initial.type !== outputType) throw new ActionError('effect_unconfirmed', 'Craft left an unexpected item on the cursor')
  const key = itemKey(initial)
  const targets = Array.from({ length: 36 }, (_, i) => i + 9)
    .sort((a, b) => Number(!port.slots()[a]) - Number(!port.slots()[b]))
  for (const target of targets) {
    signal.throwIfAborted()
    const cursor = port.cursor()
    if (!cursor) return
    if (itemKey(cursor) !== key) throw new ActionError('effect_unconfirmed', 'Craft output cursor changed unexpectedly')
    const destination = port.slots()[target]
    if (destination && itemKey(destination) !== key) continue
    const before = destination?.count ?? 0
    const moved = Math.min(cursor.count, (destination?.stackSize ?? cursor.stackSize) - before)
    if (moved <= 0) continue
    const remaining = cursor.count - moved
    await port.click(target, 0)
    await port.confirm()
    signal.throwIfAborted()
    const after = port.slots()[target], carried = port.cursor()
    if (!after || itemKey(after) !== key || after.count !== before + moved ||
        (remaining === 0 ? carried !== null : !carried || itemKey(carried) !== key || carried.count !== remaining)) {
      throw new ActionError('effect_unconfirmed', 'Server did not confirm storing the crafted cursor item')
    }
  }
  if (port.cursor()) throw new ActionError('effect_unconfirmed', 'No player storage capacity for crafted output')
}
function sourceItem(port: SlotPort, source: number, key: string): SlotItem {
  if (port.cursor()) throw new ActionError('cursor_occupied', 'Inventory operation requires an empty cursor')
  const item = port.slots()[source]
  if (!item || itemKey(item) !== key) throw new ActionError('stale_slot', 'Observe again: source slot no longer contains the expected item')
  return item
}
function countAt(port: SlotPort, slot: number, key: string) {
  const item = port.slots()[slot]
  return item && itemKey(item) === key ? item.count : 0
}
function total(port: SlotPort, key: string) { return port.slots().reduce((sum, item) => sum + (item && itemKey(item) === key ? item.count : 0), 0) }

export async function moveSlots(port: SlotPort, source: number, target: number, count: number, key: string, signal: AbortSignal,
                                consumed?: () => number) {
  signal.throwIfAborted()
  if (source === target) throw new ActionError('same_slot', 'Source and target must differ')
  const item = sourceItem(port, source, key), targetItem = port.slots()[target]
  if (!Number.isInteger(count) || count < 1 || count > item.count) throw new ActionError('insufficient_items', 'Source slot has fewer items than requested')
  if (targetItem && itemKey(targetItem) !== key) throw new ActionError('slot_occupied', 'Destination holds a different item; use swap_inventory_slots')
  const beforeSource = item.count, beforeTarget = targetItem?.count ?? 0, beforeTotal = total(port, key)
  if (beforeTarget + count > item.stackSize) throw new ActionError('destination_full', 'Destination slot cannot hold the requested count')
  const click = async (slot: number, button: 0 | 1) => { signal.throwIfAborted(); await port.click(slot, button); signal.throwIfAborted() }
  await click(source, 0)
  if (count === beforeSource) await click(target, 0)
  else for (let index = 0; index < count; index++) await click(target, 1)
  if (port.cursor()) await click(source, 0)
  await port.confirm(); signal.throwIfAborted()
  const used = consumed?.() ?? 0
  if (!Number.isInteger(used) || used < 0 || used > count || port.cursor() || (beforeSource === count && port.slots()[source]) ||
      countAt(port, source, key) !== beforeSource - count || countAt(port, target, key) !== beforeTarget + count - used || total(port, key) !== beforeTotal - used) {
    throw new ActionError('effect_unconfirmed', 'Server slot state did not confirm the exact item transfer')
  }
  return { source_slot: source, target_slot: target, moved: count, item: itemView(port.slots()[target]),
    ...(used ? { consumed: used } : {}) }
}

export async function swapSlots(port: SlotPort, source: number, target: number, sourceKey: string, targetKey: string | null, signal: AbortSignal) {
  signal.throwIfAborted()
  if (source === target) throw new ActionError('same_slot', 'Source and target must differ')
  const item = sourceItem(port, source, sourceKey), other = port.slots()[target]
  if ((other ? itemKey(other) : null) !== targetKey) throw new ActionError('stale_slot', 'Observe again: target slot changed')
  if (sourceKey === targetKey) throw new ActionError('same_item', 'Matching stacks should be moved or split, not swapped')
  const a = item.count, b = other?.count ?? 0
  for (const slot of [source, target, ...(other ? [source] : [])]) {
    signal.throwIfAborted(); await port.click(slot, 0); signal.throwIfAborted()
  }
  await port.confirm(); signal.throwIfAborted()
  if (port.cursor() || countAt(port, target, sourceKey) !== a || (targetKey ? countAt(port, source, targetKey) !== b : Boolean(port.slots()[source]))) {
    throw new ActionError('effect_unconfirmed', 'Server did not confirm swapped stacks')
  }
  return { source_slot: source, target_slot: target, source_item: itemView(port.slots()[source]), target_item: itemView(port.slots()[target]) }
}

export function transferTargets(slots: (SlotItem | null)[], item: SlotItem, count: number, start: number, end: number) {
  const key = itemKey(item), targets: { slot: number; count: number }[] = []
  let remaining = count
  for (const empty of [false, true]) for (let slot = start; slot < end && remaining; slot++) {
    const current = slots[slot]
    if (empty ? Boolean(current) : !current || itemKey(current) !== key) continue
    const amount = Math.min(remaining, item.stackSize - (current?.count ?? 0))
    if (amount > 0) { targets.push({ slot, count: amount }); remaining -= amount }
  }
  if (remaining) throw new ActionError('destination_full', 'Destination has insufficient matching stack or empty-slot capacity')
  return targets
}
