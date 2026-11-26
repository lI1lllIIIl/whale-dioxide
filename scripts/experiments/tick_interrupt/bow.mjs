import conversions from 'mineflayer/lib/conversions.js'
import { aimProjectile } from '../../../src/environment/ranged.ts'
import { ActionError } from '../../../src/runtime/errors.ts'
import { moveTickStack, pendingSlotMove } from './inventory.mjs'
import { passesHuntSightCheck } from './targets.mjs'

export { creeperPrimed } from './targets.mjs'

export function bowController(bot) {
  let pending = null
  const events = []
  const bowSlot = () => bot.inventory.slots.slice(bot.QUICK_BAR_START, bot.QUICK_BAR_START + 9)
    .findIndex(item => item?.name === 'bow')
  const storedBow = () => bot.inventory.items().find(item => item.name === 'bow') ??
    (bot.inventory.slots[45]?.name === 'bow' ? bot.inventory.slots[45] : null)
  function state(tick) {
    const offhand = bot.inventory.slots[45]
    const arrows = bot.inventory.items().reduce((n, item) => n + (item.name === 'arrow' ? item.count : 0),
      offhand?.name === 'arrow' ? offhand.count : 0)
    const equipped = bowSlot() >= 0
    return { equipped, available: equipped || Boolean(!pendingSlotMove(bot) && storedBow()),
      arrows, drawing: pending !== null, target_slot: pending?.slot ?? null,
      draw_ticks: pending?.start != null ? Math.min(20,tick-pending.start) : 0 }
  }
  function aim(entity) {
    try { return aimProjectile(bot, entity, 3) }
    catch (error) { if (error instanceof ActionError) return null; throw error }
  }
  function start(entity, slot, tick) {
    if (pending) return 'bow_unavailable'
    const hotbar = bowSlot()
    if (hotbar >= 0) {
      bot.setQuickBarSlot(hotbar)
      bot.activateItem()
      pending = { id: entity.id, slot, start: tick }
      return 'bow_draw_started'
    }
    const bow = storedBow()
    if (!bow || pendingSlotMove(bot)) return 'bow_unavailable'
    const destination = bot.inventory.firstEmptyHotbarSlot() ?? bot.QUICK_BAR_START + 7
    const shot = { id:entity.id, slot, start:null, ready:false }
    pending = shot
    void moveTickStack(bot,bow.slot,destination).then(ok => {
      if (pending !== shot) return
      if (ok) shot.ready = true
      else cancel()
    })
    return 'bow_equipping'
  }
  function cancel() {
    if (!pending) return
    events.push({kind:'cancelled',target_id:pending.id})
    if (pending.start !== null) {
      bot.setQuickBarSlot(bot.quickBarSlot === 0 ? 1 : 0)
      bot.deactivateItem()
    }
    pending = null
  }
  function advance(tick, mobs) {
    if (!pending) return
    const target = mobs.find(m=>m.id===pending.id && m.health>0 && passesHuntSightCheck(m))
    if (!target) { cancel(); return }
    if (pending.start === null) {
      if (!pending.ready) return
      const hotbar = bowSlot()
      if (hotbar < 0 || !state(tick).arrows) { cancel(); return }
      bot.setQuickBarSlot(hotbar)
      bot.activateItem()
      pending.start = tick
      return
    }
    if (bot.heldItem?.name!=='bow') { cancel(); return }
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
