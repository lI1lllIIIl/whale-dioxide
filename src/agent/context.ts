import type { ToolResult } from '../contracts.ts'

// Latest state is sent separately; disk records retain the full before/after.
export function modelToolFeedback(result: ToolResult) {
  if (!result.data || typeof result.data !== 'object') return result
  const data = result.data as { result?: unknown }
  return { ...result, data: ['observe', 'inspect_inventory'].includes(result.tool)
    ? { observation_in_current_state: true } : { result: data.result } }
}
