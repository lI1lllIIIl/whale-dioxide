import pathfinder from 'mineflayer-pathfinder'
import { Vec3 } from 'vec3'

const { GoalLookAtBlock } = pathfinder.goals

// Keep the pathfinder's face-raycast contract and heuristic, but measure reach
// from the eyes. GoalLookAtBlock in 2.4.5 adds eye height to the target instead.
export class GoalVisibleBlock extends GoalLookAtBlock {
  visibleFrom(feet: { x: number; y: number; z: number }) {
    const eye = new Vec3(feet.x, feet.y + this.entityHeight, feet.z)
    const center = new Vec3(this.pos.x + .5, this.pos.y + .5, this.pos.z + .5)
    for (const axis of ['y', 'x', 'z'] as const) {
      const delta = eye[axis] - center[axis]
      if (Math.abs(delta) <= .5) continue
      const face = center.clone()
      face[axis] += Math.sign(delta) * .5
      if (eye.distanceTo(face) > this.reach) continue
      const hit = this.world.raycast(eye, face.minus(eye).normalize(), this.reach)
      if (hit?.position.equals(this.pos)) return true
    }
    return false
  }

  override isEnd(node: Parameters<InstanceType<typeof GoalLookAtBlock>['isEnd']>[0]) {
    // Search nodes are feet cells; actual entity positions already have xz offsets.
    return this.visibleFrom(new Vec3(node.x + .5, node.y, node.z + .5))
  }
}
