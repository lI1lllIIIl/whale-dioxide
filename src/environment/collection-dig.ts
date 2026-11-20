import type { Bot } from 'mineflayer'
import type { Block } from 'prismarine-block'
import { Vec3 } from 'vec3'
import { ActionError, failure } from '../runtime/errors.ts'
import { GoalVisibleBlock } from './block-goal.ts'
import { intersectsPlayerCell } from './placement.ts'
import type { Position } from '../contracts.ts'
import type { MineflayerGame } from './mineflayer.ts'

// Clearance is local to a known collection target. Utility blocks and ores
// can be requested as targets, but are not incidental excavation material.
const terrain = new Set(['stone', 'deepslate', 'granite', 'andesite', 'diorite', 'tuff', 'calcite',
  'dripstone_block', 'sandstone', 'red_sandstone', 'dirt', 'grass_block', 'coarse_dirt', 'rooted_dirt',
  'podzol', 'mycelium', 'clay', 'sand', 'red_sand', 'gravel', 'netherrack', 'blackstone', 'basalt', 'end_stone'])
const gravity = new Set(['sand', 'red_sand', 'gravel', 'suspicious_sand', 'suspicious_gravel',
  'anvil', 'chipped_anvil', 'damaged_anvil', 'dragon_egg', 'scaffolding'])
const adjacent = [new Vec3(0, 1, 0), new Vec3(0, -1, 0), new Vec3(1, 0, 0), new Vec3(-1, 0, 0),
  new Vec3(0, 0, 1), new Vec3(0, 0, -1)]
const maxClearance = 2

type DigWarning = { message: string; position: Position }

export class CollectionWarnings {
  private observed = new Map<string, DigWarning>()

  add(message: string, position: Vec3) {
    this.observed.set(`${message}|${position}`, { message, position: { x: position.x, y: position.y, z: position.z } })
  }

  fields(): { warnings?: DigWarning[] } {
    return this.observed.size ? { warnings: [...this.observed.values()] } : {}
  }

  async report<T extends object>(operation: () => Promise<T>) {
    try {
      return { ...await operation(), ...this.fields() }
    } catch (error) {
      if (!this.observed.size) throw error
      const { code, message, details } = failure(error)
      throw new ActionError(code, message, { ...(details && typeof details === 'object' ? details : {}), ...this.fields() })
    }
  }
}

function digHazard(bot: Bot, point: Vec3, warnings?: CollectionWarnings): string | undefined {
  let first: string | undefined
  const warn = (reason: string, position: Vec3, message = reason) => {
    first ??= reason
    warnings?.add(message, position)
  }
  // Check the entire footprint, including feet straddling a block edge.
  const footprint = { position: bot.entity.position.offset(0, -1, 0), width: bot.entity.width, height: 1 }
  if (intersectsPlayerCell(point, footprint)) warn('Block supports the player', point)
  for (const offset of adjacent) {
    const position = point.plus(offset)
    const neighbor = bot.blockAt(position, false)
    if (!neighbor) { warn('Adjacent terrain is unloaded', position); continue }
    if (neighbor.name === 'lava') warn('Adjacent lava', position, 'Lava can flow into the dig site. Leave the bordering block intact.')
    if (offset.y === -1 && neighbor.boundingBox !== 'block' &&
        intersectsPlayerCell(point, { ...footprint, width: (footprint.width ?? .6) + 2 })) {
      warn('Mining would open a drop beside the player', point)
    }
    if (gravity.has(neighbor.name) || neighbor.name.endsWith('_concrete_powder')) {
      if (offset.y === 1) {
        warn('Block supports falling material', position, `The ${neighbor.name} here can fall if its support is mined.`)
        continue
      }
      // A neighbor update can also start a naturally suspended sand/gravel fall.
      const support = bot.blockAt(neighbor.position.offset(0, -1, 0), false)
      if (!support || support.boundingBox === 'empty') {
        warn('Adjacent falling material lacks support', position, `The ${neighbor.name} here has no confirmed support and may fall.`)
      }
    }
    if (offset.y === -1 && neighbor.name === 'pointed_dripstone' && neighbor.getProperties().vertical_direction === 'down') {
      warn('Block supports a hanging stalactite', position, 'The hanging stalactite here can fall if its support is mined.')
    }
  }
  return first
}

// Breadth first across the (at most three) visible target faces. A plan is
// usable only if every obstruction itself has an exposed face at that step.
export function collectionPlan(bot: Bot, target: Vec3, limit = maxClearance, warnings?: CollectionWarnings): Vec3[] | null {
  const feet = bot.entity.position
  const goal = GoalVisibleBlock.forBot(bot, target)
  if (digHazard(bot, target, warnings)) return null
  const plans: Vec3[][] = [[]]
  for (const removed of plans) {
    const hits = Array.from(goal.faceHits(feet, removed), hit => hit.block)
    if (!hits.length) continue
    if (hits.some(hit => hit.position.equals(target))) return removed
    if (removed.length === limit) continue
    for (const [index, hit] of hits.entries()) {
      if (hits.findIndex(other => other.position.equals(hit.position)) !== index) continue
      if (!hit.diggable || !(terrain.has(hit.name) || hit.name.endsWith('_leaves'))) continue
      if (digHazard(bot, hit.position, warnings) || !GoalVisibleBlock.forBot(bot, hit.position).visibleFrom(feet, removed)) continue
      plans.push([...removed, hit.position])
    }
  }
  return null
}

export function prioritizeCollection<T>(bot: Bot, candidates: T[], position: (candidate: T) => Position, warnings: CollectionWarnings) {
  return candidates.map(candidate => {
    const {x, y, z} = position(candidate)
    return { candidate, cost: collectionPlan(bot, new Vec3(x, y, z), maxClearance, warnings)?.length ?? Infinity }
  })
    .sort((a, b) => a.cost - b.cost).map(entry => entry.candidate)
}

// Equip/rotation may yield to game updates. Check immediately before the dig
// packet and stop an active dig if a fluid, gravity block or the player moves.
export async function digForCollection(bot: Bot, block: Block, signal: AbortSignal, warnings: CollectionWarnings) {
  signal.throwIfAborted()
  const goal = GoalVisibleBlock.forBot(bot, block.position)
  const face = goal.visibleFace(bot.entity.position)
  if (!face) throw new ActionError('out_of_reach', 'Collection block is not visible')
  await bot.lookAt(face, true)
  signal.throwIfAborted()
  const current = bot.blockAt(block.position)
  if (!current) throw new ActionError('not_loaded', 'Collection block unloaded before mining')
  if (current.type !== block.type) throw new ActionError('nothing_to_dig', 'Collection block changed before mining')
  if (!goal.visibleFrom(bot.entity.position)) throw new ActionError('out_of_reach', 'Collection block is no longer visible')
  let hazard = digHazard(bot, block.position, warnings)
  if (hazard) throw new ActionError('unsafe_dig', hazard)
  let replaced = false
  const stop = () => { if (bot.targetDigBlock?.position.equals(block.position)) bot.stopDigging() }
  const recheck = () => {
    if (!bot.targetDigBlock?.position.equals(block.position)) return
    hazard = digHazard(bot, block.position, warnings)
    if (hazard) stop()
  }
  const blockUpdate = (_old: Block | null, updated: Block) => {
    if (updated?.position.equals(block.position) && updated.type !== block.type) {
      // Mineflayer resolves the active dig on an air update.
      if (updated.type !== 0) { replaced = true; stop() }
    } else recheck()
  }
  bot.on('blockUpdate', blockUpdate)
  bot.on('physicsTick', recheck)
  signal.addEventListener('abort', stop, { once: true })
  try {
    await bot.dig(current, 'ignore')
  } catch (error) {
    signal.throwIfAborted()
    if (replaced) throw new ActionError('nothing_to_dig', 'Collection block was replaced during mining')
    if (hazard) throw new ActionError('unsafe_dig', hazard)
    throw error
  } finally {
    bot.off('blockUpdate', blockUpdate)
    bot.off('physicsTick', recheck)
    signal.removeEventListener('abort', stop)
  }
}

export async function clearCollectionObstructions(game: MineflayerGame, target: Vec3, name: string, signal: AbortSignal, warnings: CollectionWarnings, leavesOnly = false) {
  const bot = game.bot
  for (let remaining = maxClearance; remaining > 0; remaining--) {
    signal.throwIfAborted()
    if (bot.blockAt(target)?.name !== name) throw new ActionError('nothing_to_dig', 'Collection target changed')
    const hazard = digHazard(bot, target, warnings)
    if (hazard) throw new ActionError('unsafe_dig', hazard)
    const plan = collectionPlan(bot, target, remaining, warnings)
    if (leavesOnly && plan?.some(point => !bot.blockAt(point)?.name.endsWith('_leaves'))) return
    const next = plan?.[0]
    if (!next) return
    const block = bot.blockAt(next)!
    const tool = bot.pathfinder.bestHarvestTool(block)
    if (tool && bot.heldItem !== tool) {
      await bot.equip(tool, 'hand')
      signal.throwIfAborted()
      if (bot.blockAt(target)?.name !== name || !collectionPlan(bot, target, remaining, warnings)?.[0]?.equals(next)) return
    }
    await digForCollection(bot, block, signal, warnings)
    signal.throwIfAborted()
    const changed = bot.blockAt(next)
    if (!changed || changed.type === block.type) throw new ActionError('effect_unconfirmed', 'Obstruction removal was not confirmed')
    game.log('collection_obstruction_cleared', { target, target_block: name, position: next, block: block.name })
  }
}
