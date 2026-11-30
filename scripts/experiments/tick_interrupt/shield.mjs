import { moveTickStack, pendingSlotMove } from './inventory.mjs'
import { clearSight } from '../../../src/environment/sight.ts'
export { clearSight }

// 1.20.4 synchronizes hand use via the living entity flags and equipment slots.
function useFlags(bot, entity, type) {
  const keys = bot.registry?.entitiesByName?.[type]?.metadataKeys
  const key = Array.isArray(keys) ? keys.indexOf('living_entity_flags') : -1
  return key >= 0 ? (entity.metadata?.[key] ?? 0) : 0
}

export function mobHealth(bot, entity) {
  const keys = bot.registry?.entitiesByName?.[entity?.name]?.metadataKeys
  const key = Array.isArray(keys) ? keys.indexOf('health') : -1
  return key >= 0 ? (entity.metadata?.[key] ?? entity.health) : entity.health
}

export function bowObservation(bot, entity) {
  const hands = entity.equipment
  const bow = [0, 1].some(slot => hands[slot]?.name === 'bow')
  const flags = useFlags(bot, entity, entity.name)
  const drawing = Boolean(flags & 1) && hands[(flags & 2) ? 1 : 0]?.name === 'bow'
  const eye = entity.position.offset(0, 1.74, 0)
  const target = bot.entity.position.offset(0, 1.62, 0)
  const lineOfSight = clearSight(bot, eye, target)
  return { bow, line_of_sight: lineOfSight, drawing }
}

export function shieldController(bot) {
  let raised = false, yaw = 0, pitch = 0, cooldown = 0, equipping = null
  const equipped = () => bot.inventory.slots[45]?.name === 'shield'
  function lower() {
    if (equipping) { equipping = null; return true }
    if (!raised) return false
    bot.deactivateItem()
    raised = false
    void bot.look(yaw, pitch, true)
    return true
  }
  bot._client.on('set_cooldown', packet => {
    if (packet.itemID !== bot.registry.itemsByName.shield.id) return
    cooldown = packet.cooldownTicks
    if (cooldown) lower()
  })
  function state() {
    const worn = equipped()
    return { equipped: worn, raised, cooldown, equipping: Boolean(equipping),
      can_raise: !raised && !equipping && !cooldown && (worn ||
        (!pendingSlotMove(bot) && bot.inventory.items().some(item => item.name === 'shield'))),
      using_offhand: (useFlags(bot, bot.entity, 'player') & 3) === 3 && equipped() }
  }
  function face(mobs) {
    const hostiles = mobs.filter(m => {
      const entity = bot.entities[m.id]
      return m.type === 'hostile' && entity?.isValid && !(mobHealth(bot, entity) <= 0)
    })
    const threat = hostiles.find(m => m.archery?.drawing && m.archery.line_of_sight) ?? hostiles[0]
    if (threat) {
      const entity = bot.entities[threat.id]
      if (entity) void bot.lookAt(entity.position.offset(0, entity.height / 2, 0), true)
    }
  }
  function activate(mobs) {
    yaw = bot.entity.yaw; pitch = bot.entity.pitch
    raised = true
    face(mobs)
    bot.setControlState('sprint', false)
    bot.activateItem(true)
  }
  return { state, lower,
    raise(mobs) {
      if (raised || equipping || cooldown) return 'shield_unavailable'
      if (equipped()) { activate(mobs); return 'shield_raised' }
      const shield = bot.inventory.items().find(item => item.name === 'shield')
      if (!shield || pendingSlotMove(bot)) return 'shield_unavailable'
      const request = {ready:false}
      equipping = request
      void moveTickStack(bot, shield.slot, 45).then(ok => {
        if (equipping !== request) return
        if (ok) request.ready = true
        else equipping = null
      })
      return 'shield_equipping'
    },
    tick(mobs) {
      cooldown = Math.max(0, cooldown - 1)
      if (equipping?.ready) {
        equipping = null
        if (equipped() && !cooldown) { activate(mobs); return }
      }
      if (raised && !equipped()) lower()
      if (raised) face(mobs)
    }
  }
}

// Choose the nearest of eight horizontal key combinations for a world direction.
export function moveFacing(bot, dx, dz) {
  const yaw = bot.entity.yaw
  const forward = -dx * Math.sin(yaw) - dz * Math.cos(yaw)
  const right = dx * Math.cos(yaw) - dz * Math.sin(yaw)
  const threshold = Math.sin(Math.PI / 8)
  if (Math.abs(forward) >= threshold) bot.setControlState(forward > 0 ? 'forward' : 'back', true)
  if (Math.abs(right) >= threshold) bot.setControlState(right > 0 ? 'right' : 'left', true)
}
