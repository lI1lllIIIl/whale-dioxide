import type { HandoffRequest, ToolResult, WorldState } from '../contracts.ts'
import type { Condition, Task } from './tasks.ts'

export type Attempt = { result: ToolResult; arguments: unknown }
function subset(expected: any, actual: any): boolean {
  if (expected && typeof expected === 'object') return Boolean(actual && typeof actual === 'object') &&
    Object.entries(expected).every(([key, value]) => Object.hasOwn(actual, key) && subset(value, actual[key]))
  return expected === actual
}
function at(a: any, b: any) { return a && b && a.x === b.x && a.y === b.y && a.z === b.z }
export function conditionMet(condition: Condition, initial: WorldState, state: WorldState, attempts: Attempt[]): boolean {
  switch (condition.kind) {
    case 'confirmed_kill': return attempts.some(attempt => {
      const data = (attempt.result.data as any)?.result
      return ['attack_entity', 'ranged_attack'].includes(attempt.result.tool) && attempt.result.status === 'succeeded' &&
        data?.target_name === condition.entity && data?.death_confirmed === true
    })
    case 'inventory_gain': return (state.inventory[condition.item] ?? 0) - (initial.inventory[condition.item] ?? 0) >= condition.count
    case 'inventory_count': return (state.inventory[condition.item] ?? 0) === condition.count
    case 'at_position': return Math.hypot(Math.floor(state.position.x) - condition.position.x, Math.floor(state.position.y) - condition.position.y, Math.floor(state.position.z) - condition.position.z) <= condition.range
    case 'slot_item': {
      const item = state.inventory_slots?.find(slot => slot.slot === condition.slot)?.item
      return Boolean(item && item.name === condition.item && item.count === condition.count &&
        (!condition.min_durability || (item.durability?.remaining ?? -1) >= condition.min_durability))
    }
    case 'held_item': {
      const item = state.inventory_slots?.find(slot => slot.slot === state.held_slot)?.item
      return Boolean(item && item.name === condition.item && (!condition.min_durability || (item.durability?.remaining ?? -1) >= condition.min_durability))
    }
    case 'tool_result': return attempts.some(attempt => attempt.result.tool === condition.tool && attempt.result.status === condition.status &&
      (!condition.error_code || attempt.result.error?.code === condition.error_code) && subset(condition.arguments, attempt.arguments))
    case 'container_count': {
      // These snapshots come from the real executor's server-confirmed window,
      // not from the model's requested count or its completion statement.
      for (const attempt of [...attempts].reverse()) {
        if (!['inspect_container', 'transfer_container_item'].includes(attempt.result.tool) || attempt.result.status !== 'succeeded') continue
        const data = (attempt.result.data as any)?.result
        if (!at(data?.position, condition.position) || !Array.isArray(data?.slots)) continue
        return data.slots.reduce((sum: number, slot: any) => sum + (slot.item?.name === condition.item ? slot.item.count : 0), 0) === condition.count
      }
      return false
    }
  }
}
export function justifiedHandoff(task: Task, request: HandoffRequest | null, initial: WorldState, state: WorldState, attempts: Attempt[]) {
  const rule = task.handoff_rule
  return Boolean(request && rule && request.reason === rule.reason && rule.evidence.every(condition => conditionMet(condition, initial, state, attempts)))
}
