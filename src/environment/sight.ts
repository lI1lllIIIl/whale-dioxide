import type { Bot } from 'mineflayer'
type Position = Bot['entity']['position']

export function clearSight(bot: Bot, from: Position, to: Position) {
  const delta = to.minus(from), distance = delta.norm()
  return distance === 0 || !bot.world.raycast(from, delta.scaled(1 / distance), distance)
}

export function entityInSight(bot: Bot, entity: Bot['entity']) {
  const player = bot.entity as Bot['entity'] & { eyeHeight: number }
  const eye = player.position.offset(0, player.eyeHeight, 0)
  return [.85, .5, .15].some(height =>
    clearSight(bot, eye, entity.position.offset(0, entity.height * height, 0)))
}
