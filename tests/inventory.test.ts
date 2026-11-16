import { test } from 'node:test'
import assert from 'node:assert/strict'
import { itemView, itemKey, moveSlots, swapSlots, transferTargets, storeCraftCursor, type SlotItem, type SlotPort } from '../src/environment/inventory.ts'
import { ActionError } from '../src/runtime/errors.ts'
import { callTool, toolSpecs, validate } from '../src/tools.ts'
import { Scheduler } from '../src/runtime/scheduler.ts'
import { MineflayerGame } from '../src/environment/mineflayer.ts'

const signal = () => new AbortController().signal
const stack = (type = 1, count = 10, damage?: number): SlotItem => ({ type, name: damage === undefined ? 'stone' : 'iron_pickaxe',
  count, metadata: 0, nbt: damage === undefined ? null : { Damage: damage }, stackSize: damage === undefined ? 64 : 1,
  maxDurability: damage === undefined ? 0 : 250, durabilityUsed: damage, enchants: [] })

// Test-only click interpreter. Confirmation can be replaced by a simulated
// server rejection; these tests are not real protocol acceptance.
function windowPort(initial: (SlotItem | null)[]) {
  const slots = structuredClone(initial)
  let cursor: SlotItem | null = null, clicks = 0, confirmations = 0
  const port: SlotPort = { slots: () => slots, cursor: () => cursor,
    click: async (slot, button) => {
      clicks++
      const target = slots[slot]
      if (!cursor) { cursor = target; slots[slot] = null; return }
      if (button === 1) {
        if (!target) slots[slot] = { ...cursor, count: 1 }
        else target.count++
        cursor.count--; if (!cursor.count) cursor = null
      } else if (target && itemKey(target) === itemKey(cursor)) {
        const moved = Math.min(target.stackSize - target.count, cursor.count)
        target.count += moved; cursor.count -= moved; if (!cursor.count) cursor = null
      } else { slots[slot] = cursor; cursor = target }
    }, confirm: async () => { confirmations++ } }
  return { port, slots, clicks: () => clicks, confirmations: () => confirmations }
}

test('inventory and hotbar observations distinguish same-name tools by damage and report non-durable items', () => {
  const low = stack(2, 1, 249), fresh = stack(2, 1, 0)
  assert.equal(itemView(low)?.durability?.remaining, 1)
  assert.equal(itemView(fresh)?.durability?.remaining, 250)
  assert.notEqual(itemKey(low), itemKey(fresh))
  assert.equal(itemKey({ ...fresh, count: 4 }), itemKey(fresh))
  assert.equal(itemView(stack())?.durability, null)
  const game = Object.create(MineflayerGame.prototype) as MineflayerGame
  const slots = Array<SlotItem | null>(46).fill(null); slots[36] = low; slots[37] = fresh
  game.bot = { inventory: { slots, selectedItem: null }, currentWindow: null, quickBarSlot: 0 } as any
  const view = game.inspectInventory()
  assert.deepEqual(view.inventory_slots.find(x => x.slot === 36)?.item, view.hotbar_slots[0].item)
  assert.equal(view.held_slot, 36); assert.equal(view.hotbar_slots.length, 9)
  assert.equal(view.empty_inventory_slots.includes(36), false)
})

test('partial moves conserve exact items and clear the cursor after server confirmation', async () => {
  const w = windowPort([stack(), null])
  const result = await moveSlots(w.port, 0, 1, 4, itemKey(w.slots[0]!), signal())
  assert.equal(result.moved, 4); assert.equal(w.slots[0]?.count, 6); assert.equal(w.slots[1]?.count, 4)
  assert.equal(w.port.cursor(), null); assert.equal(w.confirmations(), 1)
})

test('fuel transfer accepts one immediately consumed item only with observed burning evidence', async () => {
  for (const burning of [false, true]) {
    const w = windowPort([stack(1, 2), null])
    w.port.confirm = async () => { w.slots[1]!.count--; if (!w.slots[1]!.count) w.slots[1] = null }
    const operation = moveSlots(w.port,0,1,1,itemKey(w.slots[0]!),signal(),() => burning ? 1 : 0)
    if (burning) {
      const result=await operation
      assert.equal(result.moved,1);assert.equal(result.consumed,1)
      assert.equal(w.slots[0]?.count,1);assert.equal(w.slots[1],null)
    } else await assert.rejects(operation,(error: unknown) => error instanceof ActionError && error.code==='effect_unconfirmed')
  }
})

test('stale identity, insufficient source and full/incompatible destination cannot send clicks', async () => {
  for (const [source, target, count, key] of [[stack(), null, 1, 'wrong'], [stack(), null, 11, itemKey(stack())],
    [stack(), stack(1, 64), 1, itemKey(stack())], [stack(), stack(2), 1, itemKey(stack())]] as const) {
    const w = windowPort([source, target])
    await assert.rejects(moveSlots(w.port, 0, 1, count, key, signal()), ActionError)
    assert.equal(w.clicks(), 0)
  }
})

test('a rejected server move is not reported as success', async () => {
  const w = windowPort([stack(), null]), key = itemKey(stack())
  w.port.confirm = async () => { w.slots[0] = stack(); w.slots[1] = null }
  await assert.rejects(moveSlots(w.port, 0, 1, 4, key, signal()), /Server slot state/)
})

test('slot swap preserves different-durability tools instead of merging names', async () => {
  const a = stack(2, 1, 249), b = stack(2, 1, 0), w = windowPort([a, b])
  await swapSlots(w.port, 0, 1, itemKey(a), itemKey(b), signal())
  assert.equal(itemView(w.slots[0])?.durability?.remaining, 250)
  assert.equal(itemView(w.slots[1])?.durability?.remaining, 1)
  assert.equal(w.port.cursor(), null)
})

test('container destination planning counts merge capacity and rejects full containers before clicks', () => {
  assert.deepEqual(transferTargets([stack(1, 62), null], stack(), 4, 0, 2), [{ slot: 0, count: 2 }, { slot: 1, count: 2 }])
  assert.throws(() => transferTargets([stack(1, 64), stack(2, 64)], stack(), 1, 0, 2), /insufficient/)
  assert.deepEqual(transferTargets([stack(2, 1, 249), null], stack(2, 1, 0), 1, 0, 2), [{ slot: 1, count: 1 }])
})

test('cancellation after a click is returned after cleanup without disconnecting', async () => {
  const w = windowPort([stack(), null]), parent = new AbortController()
  const click = w.port.click; w.port.click = async (...args) => { await click(...args); parent.abort(new Error('cancelled')) }
  let disconnected = false
  const scheduler = new Scheduler(() => {}, () => { disconnected = true }, () => {})
  const result = await scheduler.run('move', 'move_inventory_item', {}, 1000, parent.signal,
    task => moveSlots(w.port, 0, 1, 4, itemKey(stack()), task))
  assert.equal(result.status, 'cancelled'); assert.equal(disconnected, false)
  assert.equal(scheduler.poisoned, false); assert.equal(w.clicks(), 1)
  assert.equal((await scheduler.run('next', 'observe', {}, 100, signal(), async () => 'ok')).status, 'succeeded')
})

test('inventory tool routing deduplicates calls and rejects protected slots', async () => {
  let calls = 0
  const game: any = { observe: () => ({}), moveInventoryItem: async () => { calls++; return { moved: 1 } } }
  const scheduler = new Scheduler(() => {}, () => {}, () => {})
  const args = { source_slot: 9, target_slot: 36, count: 1, expected_item_key: itemKey(stack()) }
  assert.equal((await callTool(game, scheduler, 'id', 'move_inventory_item', args, 100, signal())).status, 'succeeded')
  await callTool(game, scheduler, 'id', 'move_inventory_item', args, 100, signal())
  assert.equal(calls, 1)
  assert.throws(() => validate(toolSpecs.find(x => x.name === 'move_inventory_item')!.parameters, { ...args, source_slot: -999 }), /range/)
})


test('confirmed crafted cursor is stored using only player slots, merging before empty storage', async () => {
  const slots = Array(46).fill(null); slots[0] = stack(3, 1); slots[9] = stack(3, 63)
  const w = windowPort(slots)
  // Pick up a simulated server-confirmed crafted output, then remove its old slot.
  w.slots[45] = stack(3, 4); await w.port.click(45, 0)
  await storeCraftCursor(w.port, 3, signal())
  assert.equal(w.port.cursor(), null)
  assert.equal(w.slots[0]?.count, 1) // crafting output slot is never clicked
  assert.equal(w.slots[9]?.count, 64)
  assert.equal(w.slots[10]?.count, 3)
  assert.equal(w.confirmations(), 2)
})

test('craft cursor storage rejects unexpected output, full storage and unconfirmed clicks', async () => {
  const slots = Array(46).fill(null); slots[45] = stack(3, 1)
  const unexpected = windowPort(slots); await unexpected.port.click(45, 0)
  await assert.rejects(storeCraftCursor(unexpected.port, 4, signal()), /unexpected item/)
  assert.equal(unexpected.clicks(), 1)
  const rejected = windowPort(slots); await rejected.port.click(45, 0)
  rejected.port.click = async () => {}
  await assert.rejects(storeCraftCursor(rejected.port, 3, signal()), /did not confirm/)
  assert.equal(rejected.port.cursor()?.count, 1)
  const full = windowPort(slots); await full.port.click(45, 0)
  for (let i = 9; i <= 44; i++) full.slots[i] = stack(1, 64)
  await assert.rejects(storeCraftCursor(full.port, 3, signal()), /No player storage capacity/)
  assert.equal(full.clicks(), 1)
})

test('craft reconciles leftover input cursor and a server result not taken by the client', async () => {
  for (const resultStillInGrid of [false, true]) {
    const slots = Array(46).fill(null)
    const w = windowPort(slots)
    const recipe = { result: { id: 3, count: 1 }, delta: [{ id: 1, count: -4 }, { id: 3, count: 1 }] }
    const game: any = {
      storageReady() { assert.equal(w.port.cursor(), null) }, check() {},
      inventory() { return { crafting_table: w.slots.slice(9, 45).reduce((n, item) => n + (item?.type === 3 ? item.count : 0), 0) } },
      confirmInventory: async () => {}, slotPort: () => w.port,
      waitUntil: async (predicate: () => boolean) => { assert.ok(predicate()) },
      bot: { inventory: {}, registry: { itemsByName: { crafting_table: { id: 3 } } }, recipesFor: () => [recipe],
        craft: async () => {
          // Server state after a failed predicted put-away: 16 unused planks
          // carried, one real result either stored or waiting in grid slot 0.
          w.slots[9] = stack(1, 16); await w.port.click(9, 0)
          w.slots[resultStillInGrid ? 0 : 10] = stack(3, 1)
        } },
    }
    const result: any = await MineflayerGame.prototype.craft.call(game, 'crafting_table', 1, null, signal())
    assert.equal(result.produced, 1)
    assert.equal(w.port.cursor(), null)
    assert.equal(w.slots.slice(9, 45).reduce((n, item) => n + (item?.type === 1 ? item.count : 0), 0), 16)
    assert.equal(w.slots[0], null)
  }
})
