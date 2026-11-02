import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { resolve } from 'node:path'
import { randomUUID } from 'node:crypto'
import { readConfig } from './config.ts'
import { toolSpecs, callTool } from './tools.ts'
import { Scheduler } from './runtime/scheduler.ts'
import { ActionError, failure } from './runtime/errors.ts'
import { ChatModel } from './agent/model.ts'
import { runAgent } from './agent/loop.ts'
import { evaluate } from './evaluation.ts'
import { openRecord } from './recording.ts'
import type { GamePort, ToolResult, WorldState } from './contracts.ts'
import { handoffRequest, handoffPacket } from './runtime/handoff.ts'

const root = fileURLToPath(new URL('../', import.meta.url))
const usage = `AIMC (Node 24+)
  node src/cli.ts tools
  node src/cli.ts validate --config configs/text-smoke.json
  node src/cli.ts call --config CONFIG --run-dir PREPARED_DIR --tool observe --args '{}'
  node src/cli.ts script --config CONFIG --run-dir PREPARED_DIR --plan plans/wood-to-table.json
  node src/cli.ts run --config CONFIG --run-dir PREPARED_DIR
Only call/script/run connect to a Minecraft server. run also calls the configured model service.`

async function main() {
  const [command, ...rest] = process.argv.slice(2)
  if (!command || command === '--help') { console.log(usage); return }
  if (command === 'tools') { console.log(JSON.stringify(toolSpecs, null, 2)); return }
  if (!['validate', 'call', 'script', 'run'].includes(command)) throw new Error(usage)
  const flags: Record<string, string> = {}
  for (let index = 0; index < rest.length; index += 2) {
    const key = rest[index]
    if (!['--config', '--run-dir', '--tool', '--args', '--plan'].includes(key) || rest[index + 1] === undefined || Object.hasOwn(flags, key)) throw new Error('Invalid or duplicate command-line option')
    flags[key] = rest[index + 1]
  }
  if (!flags['--config']) throw new Error('--config is required')
  const config = await readConfig(resolve(flags['--config']))
  if (command === 'validate') { console.log(`OK ${config.experiment_id}: text observations and function calls`); return }
  if (!flags['--run-dir']) throw new Error('--run-dir must point to a fresh prepared record')
  const model = command === 'run' ? new ChatModel(config.model) : null
  let plan: { tool: string; args: unknown }[] = []
  if (command === 'script') {
    if (!flags['--plan']) throw new Error('--plan is required for script mode')
    plan = JSON.parse(await readFile(resolve(flags['--plan']), 'utf8'))
    if (!Array.isArray(plan) || !plan.length || plan.length > config.agent.max_turns || plan.some(call => !call || typeof call.tool !== 'string' || typeof call.args !== 'object')) throw new Error('Invalid or oversized hand-written plan')
  } else if (command === 'call') {
    if (!flags['--tool'] || !flags['--args']) throw new Error('--tool and --args are required')
    plan = [{ tool: flags['--tool'], args: JSON.parse(flags['--args']) }]
  }
  const record = await openRecord(root, flags['--run-dir'], config)
  const operator = new AbortController()
  const interrupt = () => operator.abort(new ActionError('operator_cancelled', 'Operator requested a stop'))
  process.once('SIGINT', interrupt)
  process.once('SIGTERM', interrupt)
  const budget = AbortSignal.timeout(config.runtime.run_timeout_ms)
  const outer = AbortSignal.any([operator.signal, budget])
  let game: GamePort | null = null
  let initial: WorldState | null = null
  let final: WorldState | null = null
  let error: ReturnType<typeof failure> | null = null
  let ending: Record<string, unknown> = { reason: 'not_started' }
  let toolCalls = 0
  let modelCalls = 0
  const actionMemory: ToolResult[] = []
  const started = Date.now()
  const log = (type: string, data: unknown) => {
    record.log(type, data)
    if (type === 'model_request') modelCalls++
    if (type === 'tool_result') { toolCalls++; actionMemory.push(data as ToolResult); if (actionMemory.length > 12) actionMemory.shift() }
  }
  try {
    const { MineflayerGame } = await import('./environment/mineflayer.ts')
    game = await MineflayerGame.connect(config, log, outer)
    const signal = AbortSignal.any([outer, game.signal])
    initial = game.observe()
    const session = game
    const scheduler = new Scheduler(() => session.stop(), () => session.disconnect(), log, config.runtime.cancellation_grace_ms)
    if (model) ending = await runAgent(game, scheduler, model, config, signal, log)
    else {
      for (const entry of plan) {
        signal.throwIfAborted()
        const id = randomUUID()
        log('tool_request', { id, ...entry })
        const result = await callTool(game, scheduler, id, entry.tool, entry.args, config.runtime.tool_timeout_ms, signal)
        log('tool_result', result)
        if (result.status !== 'succeeded') throw new ActionError(result.error?.code ?? 'tool_failed', result.error?.message ?? 'Scripted tool failed', result)
        const request = handoffRequest(result)
        if (request) {
          ending = { reason: 'handoff_requested', handoff: handoffPacket(request, game.observe(), actionMemory.slice(0, -1)) }
          break
        }
      }
      if (ending.reason !== 'handoff_requested') ending = { reason: 'script_finished' }
    }
    signal.throwIfAborted()
  } catch (caught) {
    error = failure(caught)
    log('episode_error', error)
  } finally {
    try { game?.stop(); final = game?.observe() ?? null } catch { final = null }
    const score = evaluate(initial, final, config.evaluation.success)
    try { game?.disconnect() } catch (caught) { log('disconnect_error', failure(caught)) }
    const reason = error?.code ?? String(ending.reason)
    const status = error ? (operator.signal.aborted || budget.aborted ? 'interrupted' : 'failed') : score.success === true ? 'completed' : ending.reason === 'handoff_requested' ? 'handed_off' : 'failed'
    const result = { mode: command, ...score, reason, error, ending, wall_ms: Date.now() - started,
      tool_calls: toolCalls, model_calls: modelCalls, initial_state: initial, final_state: final,
      model_service: model ? { endpoint: model.endpoint, requested_model: model.model, api_key_present: Boolean(model.key) } : null }
    await record.finish(status, result, { goal: config.agent.goal, recent_actions: actionMemory, known_blocks: final?.known_blocks ?? [] })
    process.removeListener('SIGINT', interrupt)
    process.removeListener('SIGTERM', interrupt)
    console.log(JSON.stringify({ status, success: score.success, reason, run_dir: resolve(flags['--run-dir']) }, null, 2))
    if (status !== 'completed') process.exitCode = 1
  }
}

main().catch(error => { console.error(failure(error)); process.exitCode = 1 })
