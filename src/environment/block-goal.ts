import pathfinder from 'mineflayer-pathfinder'
import type { Block } from 'prismarine-block'
import type { Bot } from 'mineflayer'
import { Vec3 } from 'vec3'

const { GoalLookAtBlock } = pathfinder.goals

// Keep the pathfinder's face-raycast contract and heuristic, but measure reach
// from the eyes. GoalLookAtBlock in 2.4.5 adds eye height to the target instead.
export class GoalVisibleBlock extends GoalLookAtBlock {
  static forBot(bot: Bot, point: Vec3) {
    const entity = bot.entity
    const eyeHeight = 'eyeHeight' in entity && typeof entity.eyeHeight === 'number' ? entity.eyeHeight : 1.62
    return new GoalVisibleBlock(point.floored(), bot.world, { reach: 4, entityHeight: eyeHeight })
  }

  *faceHits(feet: { x: number; y: number; z: number }, removed: readonly Vec3[] = []): Generator<{block: Block; face: Vec3}> {
    const eye = new Vec3(feet.x, feet.y + this.entityHeight, feet.z)
    const center = new Vec3(this.pos.x + .5, this.pos.y + .5, this.pos.z + .5)
    for (const axis of ['y', 'x', 'z'] as const) {
      const delta = eye[axis] - center[axis]
      if (Math.abs(delta) <= .5) continue
      const face = center.clone()
      face[axis] += Math.sign(delta) * .5
      if (eye.distanceTo(face) > this.reach) continue
      const hit = this.world.raycast(eye, face.minus(eye).normalize(), this.reach,
        (block: Block, iter: { intersect(shapes: Block['shapes'], offset: Block['position']): unknown }) => {
        if (removed.some(point => point.equals(block.position))) return false
        // Levers, crops and similar selectable blocks have no collision
        // shapes. Match their loaded target cell, as Mineflayer.canSeeBlock
        // does, while retaining real shape occlusion for intervening blocks.
        if (!block.shapes.length && block.position.x === this.pos.x &&
            block.position.y === this.pos.y && block.position.z === this.pos.z) return true
        return Boolean(iter.intersect(block.shapes, block.position))
      })
      if (hit) yield {block: hit, face}
    }
  }

  visibleFrom(feet: { x: number; y: number; z: number }, removed: readonly Vec3[] = []) {
    return this.visibleFace(feet, removed) !== undefined
  }

  visibleFace(feet: { x: number; y: number; z: number }, removed: readonly Vec3[] = []) {
    for (const {block, face} of this.faceHits(feet, removed)) if (this.pos.equals(block.position)) return face
  }

  override isEnd(node: Parameters<InstanceType<typeof GoalLookAtBlock>['isEnd']>[0]) {
    // Search nodes are feet cells; actual entity positions already have xz offsets.
    return this.visibleFrom(new Vec3(node.x + .5, node.y, node.z + .5))
  }
}
