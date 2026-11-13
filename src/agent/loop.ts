import { readFileSync } from 'node:fs'
import type { Config } from '../config.ts'
import type { GamePort, Log, Message, ModelPort, ToolResult } from '../contracts.ts'
import { ActionError, failure } from '../runtime/errors.ts'
import { Scheduler } from '../runtime/scheduler.ts'
import { callTool, toolSpecs } from '../tools.ts'
import { evaluate } from '../evaluation.ts'
import { handoffRequest, handoffPacket } from '../runtime/handoff.ts'
import { modelObservation, modelToolFeedback } from './context.ts'

const instructions = readFileSync(new URL('../../configs/policy/system-prompt.txt', import.meta.url), 'utf8').trim()

export async function runAgent(game: GamePort, scheduler: Scheduler, model: ModelPort,
                               config: Config, signal: AbortSignal, log: Log) {
  const history: Message[][] = []
  const initial = game.observe()
  const seen = new Set<string>()
  const recent: ToolResult[] = []
  let calls = 0
  for (let turn = 0; turn < config.agent.max_turns; turn++) {
    signal.throwIfAborted()
    const observation: Message = { role: 'user', content: JSON.stringify({ goal: config.agent.goal, state: modelObservation(game.observe()) }) }
    const retained = history.slice(-config.agent.history_turns)
    let messages: Message[]
    while (true) {
      messages = [{ role: 'system', content: instructions }, ...retained.flat(), observation]
      if (JSON.stringify({ messages, tools: toolSpecs }).length <= config.agent.max_context_chars) break
      if (!retained.length) throw new ActionError('context_budget', 'Current observation alone exceeds the configured context budget')
      retained.shift() // Drop complete turns, preserving assistant/tool result pairs.
    }
    log('model_request', { turn, messages })
    const reply = await model.complete(messages, toolSpecs, signal)
    signal.throwIfAborted() // A late model response must not start a cancelled game action.
    log('model_response', { turn, ...reply })
    const requested = reply.message.tool_calls ?? []
    if (!requested.length) return { reason: 'model_finished', turns: turn + 1, tool_calls: calls, text: reply.message.content }
    const batch: Message[] = [{ role: 'user', content: JSON.stringify({ goal: config.agent.goal }) }, { ...reply.message, content: null }]
    for (const call of requested) {
      signal.throwIfAborted()
      let result: ToolResult
      if (requested.length > 1 || seen.has(call.id)) {
        result = { call_id: call.id, tool: call.function.name, status: 'failed', started_at: new Date().toISOString(), elapsed_ms: 0,
          error: { code: requested.length > 1 ? 'multiple_calls' : 'duplicate_call_id', message: 'Use one new call ID per turn; no action was executed' } }
      } else {
        seen.add(call.id)
        try {
          const args = JSON.parse(call.function.arguments)
          log('tool_request', { id: call.id, tool: call.function.name, args })
          result = await callTool(game, scheduler, call.id, call.function.name, args, config.runtime.tool_timeout_ms, signal)
        } catch (error) {
          result = { call_id: call.id, tool: call.function.name, status: 'failed', started_at: new Date().toISOString(), elapsed_ms: 0, error: failure(error) }
        }
      }
      calls++
      log('tool_result', result)
      batch.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify(modelToolFeedback(result)) })
      if (scheduler.poisoned) throw new ActionError('session_invalid', 'A cancelled operation required session disconnection')
      if (result.status === 'succeeded' && config.evaluation.success.kind === 'inventory_gain' &&
          evaluate(initial, game.observe(), config.evaluation.success).success) {
        return { reason: 'goal_satisfied', turns: turn + 1, tool_calls: calls, text: null }
      }
      const request = handoffRequest(result)
      if (request) return { reason: 'handoff_requested', turns: turn + 1, tool_calls: calls, text: null,
        handoff: handoffPacket(request, game.observe(), recent) }
      recent.push(result); if (recent.length > 12) recent.shift()
    }
    history.push(batch)
    if (history.length > config.agent.history_turns) history.shift()
  }
  return { reason: 'turn_budget', turns: config.agent.max_turns, tool_calls: calls, text: null }
}
