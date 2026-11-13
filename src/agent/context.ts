import type { ToolResult, WorldState } from '../contracts.ts'

// Render the same compass layout as the Python harness, keeping raw game state
// available to controllers, evaluators and disk records.
export function modelObservation(state: WorldState) {
  type Entity = WorldState['nearby_entities'][number]
  type Group = { type: string; count: number; nearest: (Omit<Entity, 'name' | 'category'> & { dist: number })[] }
  const headings = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
  const sectors: Record<string, Record<string, Group>> = Object.fromEntries(headings.map(name => [name, {}]))
  const origin = state.position
  const entries = state.nearby_entities.map(entity => ({ entity,
    distance: Math.hypot(entity.position.x - origin.x, entity.position.y - origin.y, entity.position.z - origin.z) }))
    .filter(entry => entry.distance <= 32).sort((a, b) => a.distance - b.distance)
  for (const { entity, distance } of entries) {
    const dx = entity.position.x - origin.x, dz = entity.position.z - origin.z
    const angle = dx || dz ? Math.atan2(dx, -dz) * 180 / Math.PI : 0
    const direction = headings[(Math.floor((angle + 22.5) / 45) + 8) % 8]
    const group = sectors[direction][entity.name] ??= { type: entity.category ?? 'unknown', count: 0, nearest: [] }
    group.count++
    if (group.nearest.length < 2) {
      const { name, category, ...details } = entity
      group.nearest.push({ ...details, dist: Math.round(distance * 10) / 10 })
    }
  }
  return { ...state, nearby_entities: { radius: 32, origin, axes: 'N=-Z,E=+X', distance: '3d', scope: 'client_tracked', count: entries.length, sectors } }
}

// Latest state is sent separately; disk records retain the full before/after.
export function modelToolFeedback(result: ToolResult) {
  if (!result.data || typeof result.data !== 'object') return result
  const data = result.data as { result?: unknown }
  return { ...result, data: ['observe', 'inspect_inventory'].includes(result.tool)
    ? { observation_in_current_state: true } : { result: data.result } }
}
