import type { Position } from '../contracts.ts'

type Block = { name: string; boundingBox: string } | null
const directions = [[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]]
const liquid = (block: Block) => block && ['water', 'lava', 'bubble_column'].includes(block.name)

// Only return a standable, currently loaded dry cell. The pathfinder decides
// whether it is reachable; this scan never moves or digs.
export function findDryShore(origin: Position, blockAt: (position: Position) => Block, radius = 8): Position | null {
  const base = Math.floor(origin.y)
  for (let distance = 2; distance <= radius; distance++) {
    for (const [dx, dz] of directions) {
      const x = Math.floor(origin.x + dx * distance), z = Math.floor(origin.z + dz * distance)
      for (const y of [base, base + 1, base - 1]) {
        const ground = blockAt({ x, y: y - 1, z })
        const feet = blockAt({ x, y, z })
        const head = blockAt({ x, y: y + 1, z })
        if (!ground || !feet || !head || liquid(ground) || liquid(feet) || liquid(head)) continue
        if (ground.boundingBox === 'block' && feet.boundingBox !== 'block' && head.boundingBox !== 'block') {
          return { x, y, z }
        }
      }
    }
  }
  return null
}
