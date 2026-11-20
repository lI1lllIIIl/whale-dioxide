import { setTimeout as delay } from 'node:timers/promises'
import type { Bot } from 'mineflayer'
import { Vec3 } from 'vec3'
import { ActionError } from '../runtime/errors.ts'

type Goal = Parameters<Bot['pathfinder']['goto']>[0]

/** Own each route until goto settles, including cancellation and replanning. */
export async function followRoute(bot: Bot, goal: Goal, signal: AbortSignal, pickedUp?: () => boolean) {
  const current = () => new Vec3(bot.entity.position.x, bot.entity.position.y, bot.entity.position.z)
  let anchor = current(), lastMove = performance.now(), replanned = false
  let nudges = 0
  for (;;) {
    signal.throwIfAborted()
    if (pickedUp?.()) return
    let stop: 'pickup' | 'replan' | 'stalled' | undefined
    const cancel = () => bot.pathfinder.setGoal(null)
    const timer = setInterval(() => {
      if (stop) return
      if (pickedUp?.()) stop = 'pickup'
      else {
        const position = current(), now = performance.now()
        if (position.distanceTo(anchor) >= .4) {
          anchor = position
          lastMove = now
          replanned = false
        }
        if (now - lastMove >= (pickedUp ? 7000 : 8000)) stop = 'stalled'
        else if (!replanned && now - lastMove >= (pickedUp ? 2200 : 3500)) stop = 'replan'
      }
      if (stop) cancel()
    }, pickedUp ? 150 : 500)
    signal.addEventListener('abort', cancel, { once: true })
    try {
      await bot.pathfinder.goto(goal)
    } catch (error) {
      signal.throwIfAborted()
      if (!stop && !pickedUp?.()) {
        if (error instanceof Error && error.name === 'Timeout') {
          cancel()
          throw new ActionError('timeout', error.message, { timeout_kind: 'path_search' })
        }
        throw error
      }
    } finally {
      clearInterval(timer)
      signal.removeEventListener('abort', cancel)
      if (bot.pathfinder.goal === goal) cancel()
    }
    signal.throwIfAborted()
    if (stop === 'pickup' || pickedUp?.()) return
    if (stop === 'stalled') throw new ActionError('path_not_found', 'No movement after replanning the route', { stalled: true })
    if (stop !== 'replan') return
    // The old goto has settled, so its cleanup cannot cancel the nudge or the new route.
    if (nudges < 2 && typeof bot.setControlState === 'function') {
      const controls = pickedUp ? ['jump', 'forward'] as const :
        ['jump', 'forward', nudges % 2 === 0 ? 'left' : 'right'] as const
      nudges++
      try {
        for (const control of controls) bot.setControlState(control, true)
        await delay(450, undefined, { signal })
      } catch (error) {
        signal.throwIfAborted()
        throw error
      } finally {
        for (const control of controls) bot.setControlState(control, false)
      }
    }
    replanned = true
  }
}
