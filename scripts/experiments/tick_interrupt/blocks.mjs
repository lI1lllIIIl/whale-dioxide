import { moveTickStack, pendingSlotMove } from './inventory.mjs'
import { Vec3 } from 'vec3'
import { intersectsPlayerCell } from '../../../src/environment/placement.ts'

export const dirs = { 东: [1,0], 西: [-1,0], 南: [0,1], 北: [0,-1] }
const faces = [new Vec3(0,1,0),new Vec3(0,-1,0),new Vec3(1,0,0),new Vec3(-1,0,0),new Vec3(0,0,1),new Vec3(0,0,-1)]

export function buildingStack(items,stones){
  return items.find(i=>i.name==='dirt') ?? items.find(i=>stones.has(i.name)) ??
    items.find(i=>i.name.endsWith('_planks'))
}

// The bit order follows the block tokens in the checkpoint's action vocabulary.
export function blockController(bot, actions, stones, interruptItemUse) {
  const targets = new Map()
  for (const action of actions) {
    const match = /^<([挖放])([东西南北])([+-]\d)>$/.exec(action)
    if (!match) continue
    const [, op, direction, height] = match
    const [dx, dz] = dirs[direction]
    targets.set(action, { dig: op === '挖', dx, dy: Number(height), dz, bit: 1 << targets.size })
  }
  let pendingPlace = false

  function inspect(origin, target, stack) {
    const pos = origin.offset(target.dx, target.dy, target.dz)
    const block = bot.blockAt(pos)
    if (target.dig) {
      if (!block || block.boundingBox === 'empty' || !bot.canDigBlock(block)) return { error: 'no_diggable_block' }
      return { block }
    }
    if (!block || block.boundingBox !== 'empty' || pendingPlace || intersectsPlayerCell(pos, bot.entity))
      return { error: 'place_unavailable' }
    if (stack && !pendingSlotMove(bot)) {
      for (const face of faces) {
        const support = bot.blockAt(pos.minus(face))
        if (support?.boundingBox === 'block') return { face, support }
      }
    }
    return { error: 'no_support_or_item' }
  }

  return {
    mask(origin) {
      const stack = buildingStack(bot.inventory.items(), stones)
      let bits = 0
      for (const target of targets.values()) {
        if (!inspect(origin, target, stack).error) bits |= target.bit
      }
      return bits
    },
    dispatch(action, origin) {
      const target = targets.get(action)
      const stack = target.dig ? null : buildingStack(bot.inventory.items(), stones)
      const { error, block, face, support } = inspect(origin, target, stack)
      if (error) return error
      if (target.dig) {
        if (bot.targetDigBlock?.position.equals(block.position)) return 'continued_dig'
        if (bot.targetDigBlock) bot.stopDigging()
        interruptItemUse()
        bot.setQuickBarSlot(0)
        bot.dig(block,'ignore').catch(()=>{})
        return 'dig_started'
      }
      const first = bot.QUICK_BAR_START
      if (stack.slot < first || stack.slot >= first+9) {
        pendingPlace = true
        moveTickStack(bot,stack.slot,first+1).finally(()=>{pendingPlace=false})
        return 'staging_block'
      }
      interruptItemUse()
      if (bot.targetDigBlock) bot.stopDigging()
      bot.setQuickBarSlot(stack.slot-first)
      pendingPlace = true
      bot._placeBlockWithOptions(support,face,{forceLook:'ignore',swingArm:'right'})
        .catch(()=>{}).finally(()=>{pendingPlace=false})
      return 'place_sent'
    }
  }
}
