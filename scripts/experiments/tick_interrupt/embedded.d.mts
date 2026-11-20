import type { Bot } from 'mineflayer'

export interface TickStatus {
  ticks: number
  dispatched: number
  forced: number
  dispatch: Record<string, number>
  actions: Record<string, number>
  mean_latency_ms: number | null
  firstFrame: { tick: number; input_tokens: number; action: string; dispatch: string } | null
  dead: boolean
  error: string | null
  version: number
}

export function tickController(bot: Bot): {
  start(seed: number): Promise<{ version: number }>
  status(): TickStatus
  stop(): TickStatus
}
