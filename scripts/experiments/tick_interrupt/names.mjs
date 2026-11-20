import { randomInt } from 'node:crypto'

// Input entities are in ascending distance order, with entity ID as the tie breaker.
export class EntityNames {
  constructor() {
    this.assigned = new Map()
  }

  update(mobs) {
    const present = new Set(mobs.map(m => m.id))
    const counts = Array(24).fill(0)
    for (const [id, name] of this.assigned) {
      if (present.has(id)) counts[name - 1]++
      else this.assigned.delete(id)
    }
    const nearest = new Map()
    for (const mob of mobs) {
      let name = this.assigned.get(mob.id)
      if (name === undefined) {
        const minimum = Math.min(...counts)
        const candidates = []
        for (let i = 0; i < counts.length; i++) {
          if (counts[i] === minimum) candidates.push(i + 1)
        }
        name = candidates[randomInt(candidates.length)]
        this.assigned.set(mob.id, name)
        counts[name - 1]++
      }
      mob.slot = name
      if (!nearest.has(name)) nearest.set(name, mob.id)
    }
    return nearest
  }
}
