import type { Position } from '../contracts.ts'

// Feet can straddle a block edge. Flooring the player's position misses the
// occupied neighboring cell and lets automatic placement choose its own body.
export function intersectsPlayerCell(target: Position, entity: { position: Position; width?: number; height?: number }) {
  const half = (entity.width ?? .6) / 2, height = entity.height ?? 1.8
  const p = entity.position
  return target.x < p.x + half && target.x + 1 > p.x - half &&
    target.z < p.z + half && target.z + 1 > p.z - half &&
    target.y < p.y + height && target.y + 1 > p.y
}
