import type { Bot, EnchantmentTable, Furnace, Villager } from 'mineflayer'
import { ActionError, failure } from '../runtime/errors.ts'
import { itemKey, moveSlots, transferTargets } from './inventory.ts'
import { AgentActions, hasPosition } from './http-actions.ts'
import { itemPayload } from './http-observe.ts'
import { badArgs, isObject, name, number, position, registryName, type Body } from './http-values.ts'

type Window = NonNullable<Bot['currentWindow']>
type Item = NonNullable<Window['slots'][number]>
type Range = [number, number]

const layouts: Record<string, Record<string, Range>> = {
  furnace: { input: [0, 1], fuel: [1, 2], output: [2, 3] },
  crafting_table: { output: [0, 1], input: [1, 10] },
  crafting: { output: [0, 1], input: [1, 10] },
  enchanting_table: { input: [0, 1], lapis: [1, 2] },
  enchantment: { input: [0, 1], lapis: [1, 2] },
  anvil: { input: [0, 1], material: [1, 2], output: [2, 3] },
  grindstone: { input: [0, 2], output: [2, 3] },
  smithing: { template: [0, 1], input: [1, 2], material: [2, 3], output: [3, 4] },
  stonecutter: { input: [0, 1], output: [1, 2] },
  loom: { banner: [0, 1], dye: [1, 2], pattern: [2, 3], output: [3, 4] },
  brewing_stand: { bottles: [0, 3], ingredient: [3, 4], fuel: [4, 5] },
  beacon: { payment: [0, 1] },
  villager: { input: [0, 2], output: [2, 3] },
  merchant: { input: [0, 2], output: [2, 3] },
}

function layout(window: Window) {
  const type = String(window.type).replace(/^minecraft:/, '')
  if (/furnace|smoker/.test(type)) return layouts.furnace
  return layouts[type] ?? { storage: [0, window.inventoryStart] as Range }
}

function snapshot(window: Window, target: string) {
  const sections = Object.fromEntries(Object.entries(layout(window)).map(([label, [start, end]]) =>
    [label, window.slots.slice(start, end).map((item, index) => itemPayload(item, index + start)).filter(Boolean)]))
  const info: Body = {}
  if ('fuel' in window && 'progress' in window) {
    const furnace = window as Furnace
    Object.assign(info, { burning: furnace.fuel > 0, progress: furnace.progress ?? 0, fuel_left: furnace.fuel ?? 0 })
  }
  if ('enchantments' in window) info.options = (window as EnchantmentTable).enchantments
  if ('trades' in window) info.options = (window as Villager).trades.map((trade, option) => ({
    option, input: [itemPayload(trade.inputItem1), itemPayload(trade.inputItem2)].filter(Boolean),
    output: itemPayload(trade.outputItem), disabled: trade.tradeDisabled,
  }))
  return { window: String(window.type).replace(/^minecraft:/, ''), target, sections, info }
}

export async function runWindow(actions: AgentActions, body: Body, act: boolean, signal: AbortSignal) {
  const bot = actions.bot, game = actions.game, target = body.target ?? body
  if (!isObject(target)) throw badArgs('target must be an object')
  if ([hasPosition(target), target.entity_id !== undefined, target.block !== undefined].filter(Boolean).length !== 1) {
    throw badArgs('Choose exactly one of target.pos, target.entity_id, or target.block')
  }
  const ops = act ? body.ops : []
  if (!Array.isArray(ops) || ops.length > 64) throw badArgs('ops must be an array of up to 64 operations')
  if (bot.currentWindow) throw new ActionError('busy', 'Another window is open')
  let label: string
  let window: Window
  try {
    if (target.entity_id !== undefined) {
      const entity = actions.entity(target.entity_id)
      if (!['villager', 'wandering_trader'].includes(entity.name ?? '')) throw new ActionError('cannot_interact', 'Entity has no supported window')
      await actions.approachEntity(entity, signal)
      label = entity.name!
      window = await bot.openVillager(entity)
    } else {
      const blockName = target.block === undefined ? null : name(target.block, 'block')
      const blockId = blockName ? bot.registry.blocksByName[blockName]?.id : undefined
      if (blockName && blockId === undefined) throw badArgs('Unknown block name')
      const point = blockId === undefined ? position(target) : bot.findBlock({ matching: blockId, maxDistance: 32 })?.position
      if (!point) throw new ActionError('not_loaded', 'No matching block was found nearby')
      const block = await actions.approachBlock(point, signal)
      label = block.name
      if (!/chest|barrel|shulker_box|furnace|smoker|crafting_table|enchanting_table|anvil|grindstone|smithing_table|stonecutter|loom|brewing_stand|beacon|dispenser|dropper|hopper/.test(label)) {
        throw new ActionError('cannot_interact', 'Block has no supported window')
      }
      if (/furnace|smoker/.test(label)) window = await bot.openFurnace(block)
      else if (label === 'enchanting_table') window = await bot.openEnchantmentTable(block)
      else window = await bot.openBlock(block)
      if (label === 'smithing_table' && window.inventoryStart === 3 && window.slots.length === 40) {
        // The pinned window registry still describes the pre-template layout.
        window.inventoryStart = 4
        window.inventoryEnd = 40
        window.hotbarStart = 31
        window.craftingResultSlot = 3
      }
    }
    actions.check(signal)
    const done = []
    for (let index = 0; index < ops.length; index++) {
      try {
        const operation = ops[index]
        if (!isObject(operation)) throw badArgs('Window operation must be an object')
        actions.check(signal)
        done.push(await apply(actions, window, operation, signal))
      } catch (error) {
        actions.check(signal)
        const issue = failure(error)
        throw new ActionError(issue.code, issue.message, { ...asBody(issue.details), failed_op: index, done, window: snapshot(window, label) })
      }
    }
    return { ...snapshot(window, label), ...(act ? { done } : {}) }
  } finally {
    const open = bot.currentWindow as Window | null
    if (open && !game.signal.aborted) await bot.closeWindow(open)
  }
}

function asBody(value: unknown) { return isObject(value) ? value : {} }

async function apply(actions: AgentActions, window: Window, op: Body, signal: AbortSignal) {
  const { bot, game } = actions
  const type = String(window.type).replace(/^minecraft:/, ''), sections = layout(window)
  if (op.op === 'text') {
    if (type !== 'anvil') throw badArgs('text is only supported by anvil windows')
    if (typeof op.value !== 'string' || op.value.length > 35) throw badArgs('Anvil name must be a string of up to 35 characters')
    if (bot.supportFeature('useMCItemName')) {
      bot._client.registerChannel('MC|ItemName', 'string')
      bot._client.writeChannel('MC|ItemName', op.value)
    } else bot._client.write('name_item', { name: op.value })
    if (window.slots[0] && op.value) {
      await game.waitUntil(() => {
        const title = window.slots[2]?.customName
        return Boolean(title && title.includes(op.value as string))
      }, signal)
    }
    return { op: 'text', value: op.value }
  }
  if (op.op === 'select') {
    const option = number(op.option, 'option', 0, 127), times = number(op.times ?? 1, 'times', 1, 64)
    if ('trades' in window) await bot.trade(window as Villager, option, times)
    else if ('enchant' in window && times === 1) await (window as EnchantmentTable).enchant(option)
    else if (['stonecutter', 'loom'].includes(type) && times === 1) {
      const output = sections.output[0]
      bot._client.write('enchant_item', { windowId: window.id, enchantment: option })
      await game.waitUntil(() => Boolean(window.slots[output]), signal)
    } else if (type === 'beacon' && times === 1) {
      if (!window.slots[0]) throw new ActionError('missing_item', 'Beacon needs a payment item')
      bot._client.write('set_beacon_effect', { primary_effect: option, secondary_effect: undefined })
      await game.waitUntil(() => !window.slots[0] || bot.currentWindow !== window, signal)
    } else throw badArgs('select is unavailable for this window or times value')
    return { op: 'select', option, times }
  }
  if (op.op !== 'put' && op.op !== 'take') throw badArgs('Expected put, take, select or text')
  const put = op.op === 'put', item = put || op.item !== undefined ? registryName(name(op.item, 'item')) : undefined
  const count = number(op.count ?? 1, 'count', 1, 2304)
  const selector = put ? op.to : op.from
  if (selector !== undefined && typeof selector !== 'string') throw badArgs('Section name must be a string')
  const section = selector === undefined ? sections.storage ?? sections.input ?? sections.output : sections[selector]
  if (!section || !Array.isArray(section)) throw badArgs('Unknown window section')
  if (op.enchanted !== undefined && typeof op.enchanted !== 'boolean') throw badArgs('enchanted must be a boolean')
  if (op.potion !== undefined) name(op.potion, 'potion')
  if (op.custom_name !== undefined && typeof op.custom_name !== 'string') throw badArgs('custom_name must be a string')
  if (put && sections.output && section === sections.output) throw badArgs('Cannot put items into output slots')
  let [first, last] = section
  if (op.slot !== undefined) {
    first = number(op.slot, 'slot', first, last - 1)
    last = first + 1
  }
  const player: Range = [window.inventoryStart, window.inventoryEnd]
  const source: Range = put ? player : [first, last], dest: Range = put ? [first, last] : player
  const matches = (stack: Item) => {
    const view = itemPayload(stack)
    return (!item || stack.name === item) && (op.potion === undefined || view?.potion === op.potion) &&
      (op.enchanted === undefined || Boolean(view?.enchantments?.length) === op.enchanted) &&
      (op.custom_name === undefined || view?.custom_name === op.custom_name)
  }
  const stacks = window.slots.slice(...source).filter((stack): stack is Item => Boolean(stack && matches(stack)))
  if (stacks.reduce((sum, stack) => sum + stack.count, 0) < count) throw new ActionError('missing_item', 'Source has fewer matching items than requested')
  let moved = 0
  try {
    for (const stack of stacks) {
      const amount = Math.min(count - moved, stack.count)
      if (!amount) break
      if (!put && sections.output === section && !['furnace', 'blast_furnace', 'smoker'].includes(type)) {
        // Result slots consume the recipe when clicked and cannot receive a cursor remainder.
        if (amount !== stack.count) throw badArgs('Recipe output must be taken as a whole stack')
        const port = game.slotPort(window, signal)
        transferTargets(window.slots, stack, amount, ...dest)
        const key = itemKey(stack)
        const countInInventory = () => window.slots.slice(...dest)
          .reduce((sum, item) => sum + (item && itemKey(item) === key ? item.count : 0), 0)
        const before = countInInventory()
        await bot.putAway(stack.slot)
        await port.confirm()
        if (window.selectedItem || countInInventory() < before + amount) {
          throw new ActionError('effect_unconfirmed', 'Server did not confirm taking the recipe output')
        }
        moved += amount
      } else {
        const targets = transferTargets(window.slots, stack, amount, ...dest)
        for (const target of targets) {
          const furnace = put && section === sections.fuel && ['furnace', 'blast_furnace', 'smoker'].includes(type)
            ? window as Furnace : null
          const fuelBefore = furnace?.fuel ?? 0
          // A working furnace can consume the inserted fuel before the next
          // slot confirmation. Only its observed burn-start/refill permits
          // one consumed item; ordinary storage still conserves exact counts.
          await moveSlots(game.slotPort(window, signal), stack.slot, target.slot, target.count, itemKey(stack), signal,
            furnace ? () => furnace.fuel > fuelBefore ? 1 : 0 : undefined)
          moved += target.count
        }
      }
    }
  } catch (error) {
    if (!moved) throw error
    const issue = failure(error)
    throw new ActionError(issue.code, issue.message, { moved, requested: count })
  }
  return { op: op.op, item, count: moved }
}
