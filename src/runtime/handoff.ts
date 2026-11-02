import type { HandoffRequest, HandoffPacket, ToolResult, WorldState } from '../contracts.ts'

export function handoffRequest(result: ToolResult | null): HandoffRequest | null {
  if (result?.tool !== 'handoff' || result.status !== 'succeeded') return null
  const data = result.data as { result?: { kind?: string; request?: HandoffRequest } } | undefined
  return data?.result?.kind === 'handoff' ? data.result.request ?? null : null
}
export function handoffPacket(request: HandoffRequest, observation: WorldState, history: ToolResult[]): HandoffPacket {
  return structuredClone({ actor_report: request, observation, recent_tool_results: history.slice(-12) })
}
