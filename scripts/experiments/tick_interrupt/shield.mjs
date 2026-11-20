// 1.20.4 synchronizes hand use via the living entity flags and equipment slots.
function useFlags(bot, entity, type) {
  const key = bot.registry.entitiesByName[type].metadataKeys.indexOf('living_entity_flags')
  return entity.metadata[key] ?? 0
}

export function bowObservation(bot, entity) {
  const hands = entity.equipment
  const bow = [0, 1].some(slot => hands[slot]?.name === 'bow')
  const flags = useFlags(bot, entity, entity.name)
  const drawing = Boolean(flags & 1) && hands[(flags & 2) ? 1 : 0]?.name === 'bow'
  const eye = entity.position.offset(0, 1.74, 0)
  const target = bot.entity.position.offset(0, 1.62, 0)
  const delta = target.minus(eye), distance = delta.norm()
  const lineOfSight = distance === 0 || !bot.world.raycast(eye, delta.scaled(1 / distance), distance)
  return { bow, line_of_sight: lineOfSight, drawing }
}

export function shieldController(bot) {
  let raised = false, yaw = 0, pitch = 0, cooldown = 0
  const equipped = () => bot.inventory.slots[45]?.name === 'shield'
  function lower() {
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
    return { equipped: equipped(), raised, cooldown,
      using_offhand: (useFlags(bot, bot.entity, 'player') & 3) === 3 && equipped() }
  }
  function face(mobs) {
    const threat = mobs.find(m => m.archery?.drawing && m.archery.line_of_sight) ?? mobs[0]
    if (threat) {
      const entity = bot.entities[threat.id]
      if (entity) void bot.lookAt(entity.position.offset(0, entity.height / 2, 0), true)
    }
  }
  return { state, lower,
    raise(mobs) {
      if (raised || !equipped() || cooldown) return false
      yaw = bot.entity.yaw; pitch = bot.entity.pitch
      raised = true
      face(mobs)
      bot.setControlState('sprint', false)
      bot.activateItem(true)
      return true
    },
    tick(mobs) {
      cooldown = Math.max(0, cooldown - 1)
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
