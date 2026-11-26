import type { Bot } from 'mineflayer'

export interface TickStatus {
  ticks: number
  dispatched: number
  forced: number
  dispatch: Record<string, number>
  actions: Record<string, number>
  mean_latency_ms: number | null
  firstFrame: { tick: number; input_tokens: number; action: string; dispatch: string } | null
  handoff_at_ms: number | null
  target_loot_available?: boolean
  target_loot_at_handoff?: { revision: number; target_deaths: number; player_killed_targets: number; dropped_units: number; player_picked_units: number; dropped_by_item: Record<string, number>; player_picked_by_item: Record<string, number> }
  requested_remaining: number
  failed_hunt?: { reason: string; entity_id?: number; elapsed_ms?: number; remaining: number; kills: number; uncredited: number }
  target_kills: number
  uncredited_target_deaths: number
  dead: boolean
  error: string | null
  version: number
}

export function tickController(bot: Bot): {
  start(seed: number, targetIds?: number[], lootTargetIds?: number[]): Promise<{ version: number; can_handoff: boolean; target_loot_available?: boolean; targets_unsupported?: boolean; targets_not_visible?: boolean; defending?: boolean }>
  status(): TickStatus
  stopIfSafe(): TickStatus | Promise<TickStatus>
  stopAndWait(): Promise<TickStatus>
  stop(): TickStatus
}
