// Hazard observations use loaded blocks only, with no world-height guesses.
export function hazardState(bot) {
  const origin = bot.entity.position.floored()
  const rows = []
  for (let dz=-4;dz<=4;dz++) {
    const row = []
    for (let dx=-4;dx<=4;dx++) {
      let value = '?'
      for (let y=origin.y-1;y>=bot.game.minY;y--) {
        const block = bot.blockAt(origin.offset(dx,y-origin.y,dz),false)
        if (!block) break
        if (block.boundingBox === 'block') {
          const drop = origin.y-y-1
          value = drop === 0 ? '.' : String(drop)
          break
        }
      }
      row.push(value)
    }
    rows.push(row.join(' '))
  }
  return {
    hazard_observation_schema:'hazard_depth_v1',
    drop_map:{radius:4, rows},
    environment_state:{
      on_fire:Boolean(Number(bot.entity.metadata[0]) & 1),
      oxygen:bot.oxygenLevel ?? 20,
      in_water:Boolean(bot.entity.isInWater),
      in_lava:Boolean(bot.entity.isInLava),
    },
  }
}

export function floatInWater(bot) {
  bot.setControlState('jump',Boolean(bot.entity.isInWater))
}
