// moveSlotItem uses the player's one carried cursor for up to three window clicks.
const moves = new WeakMap()

export function pendingSlotMove(bot) { return moves.get(bot) }

export function moveTickStack(bot, source, destination) {
  if (moves.has(bot)) return Promise.resolve(false)
  const move = bot.moveSlotItem(source, destination)
    .then(() => true, error => { console.error(error); return false })
    .finally(() => moves.delete(bot))
  moves.set(bot, move)
  return move
}
