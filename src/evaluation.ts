import type { WorldState } from './contracts.ts'
import type { Criterion } from './config.ts'

export function evaluate(initial: WorldState | null, final: WorldState | null, criterion: Criterion) {
  if (!initial?.connected || !final?.connected) return { success: null, criterion, evidence: { reason: 'no_live_final_state' } }
  if (criterion.kind === 'connected') return { success: true, criterion, evidence: { version: final.version, dimension: final.dimension } }
  const item = criterion.item!
  const before = initial.inventory[item] ?? 0
  const after = final.inventory[item] ?? 0
  return { success: after - before >= criterion.count, criterion, evidence: { item, before, after, delta: after - before } }
}
