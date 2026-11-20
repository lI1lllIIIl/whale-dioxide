import conversions from 'mineflayer/lib/conversions.js'
import { aimProjectile } from '../../../src/environment/ranged.ts'
import { ActionError } from '../../../src/runtime/errors.ts'

export function creeperPrimed(bot, entity) {
  const keys = bot.registry.entitiesByName.creeper.metadataKeys
  return entity.metadata[keys.indexOf('swell_dir')] > 0 || Boolean(entity.metadata[keys.indexOf('is_ignited')])
}

export function bowController(bot) {
  let pending = null
  const events = []
  const bowSlot = () => bot.inventory.slots.slice(bot.QUICK_BAR_START, bot.QUICK_BAR_START + 9)
    .findIndex(item => item?.name === 'bow')
  function state(tick) {
    const arrows = bot.inventory.items().reduce((n, item) => n + (item.name === 'arrow' ? item.count : 0), 0)
    return { equipped: bowSlot() >= 0, arrows, drawing: pending !== null,
      target_slot: pending?.slot ?? null, draw_ticks: pending ? Math.min(20,tick-pending.start) : 0 }
  }
  function aim(entity) {
    try { return aimProjectile(bot, entity, 3) }
    catch (error) { if (error instanceof ActionError) return null; throw error }
  }
  function start(entity, slot, tick) {
    bot.setQuickBarSlot(bowSlot())
    bot.activateItem()
    pending = { id: entity.id, slot, start: tick }
    return 'bow_draw_started'
  }
  function cancel() {
    if (!pending) return
    events.push({kind:'cancelled',target_id:pending.id})
    bot.setQuickBarSlot(0)
    bot.deactivateItem()
    pending = null
  }
  function advance(tick, mobs) {
    if (!pending) return
    const target = mobs.find(m=>m.id===pending.id && m.health>0)
    if (!target || bot.heldItem?.name!=='bow') { cancel(); return }
    if (tick-pending.start<20) return
    const solution = aim(bot.entities[pending.id])
    if (!solution) { cancel(); return }
    const { yaw, pitch, onGround } = bot.entity
    void bot.lookAt(solution.lookAt, true)
    // The normal movement packet is sent on the next physics tick, after this action.
    bot._client.write('look', { yaw: conversions.toNotchianYaw(bot.entity.yaw),
      pitch: conversions.toNotchianPitch(bot.entity.pitch), onGround })
    bot.deactivateItem()
    void bot.look(yaw, pitch, true)
    // Restore the server orientation too when the next movement packet has no rotation.
    bot._client.write('look', { yaw: conversions.toNotchianYaw(yaw), pitch: conversions.toNotchianPitch(pitch), onGround })
    events.push({kind:'released',target_id:pending.id})
    pending = null
  }
  return { state, start, cancel, aim, advance, drain: () => events.splice(0) }
}
