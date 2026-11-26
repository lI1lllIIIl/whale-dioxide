import { moveTickStack, pendingSlotMove } from './inventory.mjs'
// Only ordinary foods from the harness priority list enter this controller.
export function foodController(bot, priorities) {
  let active = null
  let moving = false
  let lastFood = null
  const events = []
  const selected = () => {
    const items = bot.inventory.items()
    for (const name of priorities) {
      const item = items.find(stack => stack.name === name)
      if (item) return item
    }
  }
  const count = name => bot.inventory.items().reduce((n, item) => n + (item.name === name ? item.count : 0), 0)
  function state() {
    const food = selected()
    return {health: bot.health, hunger: bot.food, available: food?.name ?? null,
      eating: Boolean(active || moving), can_eat: Boolean(food && bot.food < 20 && !active && !moving && !pendingSlotMove(bot))}
  }
  function interrupt() {
    if (!active) return
    const meal = active
    active = null
    if (meal.started) bot.deactivateItem()
    events.push({kind:'interrupted', item:meal.name})
  }
  // Minecraft's own use-finished status acknowledges completion, including
  // a completion that crosses a local cancellation in flight.
  bot._client.on('entity_status', p => {
    if (p.entityId !== bot.entity?.id || p.entityStatus !== 9 || !lastFood) return
    events.push({kind:'consumed', item:lastFood.name, count_before:lastFood.before})
    if (active === lastFood) active = null
    lastFood = null
  })
  async function use(meal, item) {
    try {
      const first = bot.QUICK_BAR_START
      if (item.slot < first || item.slot >= first + 9) {
        // Combat owns slots 0 and 1. Staging in slot 2 never displaces its weapon or blocks.
        moving = true
        try { if (!await moveTickStack(bot, item.slot, first + 2)) return } finally { moving = false }
        if (active !== meal) return
        item = bot.inventory.slots[first + 2]
      }
      if (item?.name !== meal.name || bot.food >= 20) return
      bot.setQuickBarSlot(item.slot - first)
      meal.before = count(meal.name)
      meal.started = true
      lastFood = meal
      events.push({kind:'started', item:meal.name, count_before:meal.before})
      await bot.consume()
    } catch (error) {
      if (active === meal) events.push({kind:'failed', item:meal.name, reason:String(error)})
    } finally {
      if (active === meal) active = null
    }
  }
  function start() {
    if (!state().can_eat) return 'eat_unavailable'
    if (bot.targetDigBlock) bot.stopDigging()
    const item = selected()
    active = {name:item.name,started:false}
    void use(active,item)
    return 'eat_requested'
  }
  return {state, start, interrupt, drain:() => events.splice(0)}
}
