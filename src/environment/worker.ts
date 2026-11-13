// Thin game RPC only. State machines, conversations and model routing live in Python.
import { createInterface } from 'node:readline'
import { readConfig } from '../config.ts'
import { callTool, toolSpecs } from '../tools.ts'
import { Scheduler } from '../runtime/scheduler.ts'
import { ActionError, failure } from '../runtime/errors.ts'
import type { GamePort } from '../contracts.ts'

const config = await readConfig(process.argv[2])
const shutdown = new AbortController()
const log = (type: string, data: unknown) => { process.stderr.write(JSON.stringify({ type, data }) + '\n') }
console.log = (...args) => { process.stderr.write(args.join(' ') + '\n') }
let game: GamePort | null = null
let scheduler: Scheduler | null = null
function close() { game?.stop(); game?.disconnect(); game = null; scheduler = null }
async function request(message: any) {
  switch (message.method) {
    case 'spec': return { tools: toolSpecs }
    case 'connect': {
      if (game) throw new Error('Close the previous game session first')
      const { MineflayerGame } = await import('./mineflayer.ts')
      game = await MineflayerGame.connect(config, log, shutdown.signal)
      const session = game
      scheduler = new Scheduler(() => session.stop(), () => session.disconnect(), log, config.runtime.cancellation_grace_ms)
      return { observation: game.observe() }
    }
    case 'observe':
      if (!game) throw new Error('No active game session')
      game.signal.throwIfAborted()
      if (game.waitUntilReady) await game.waitUntilReady(AbortSignal.any([
        shutdown.signal, game.signal, AbortSignal.timeout(config.runtime.connect_timeout_ms)]))
      return game.observe()
    case 'progress':
      if (!game?.globalProgress) throw new Error('Global progress is unavailable')
      return game.globalProgress(message.finalize === true)
    case 'navigation_probe':
      if (!game?.navigationProbe) throw new Error('Navigation probe is unavailable')
      game.signal.throwIfAborted()
      return game.navigationProbe()
    case 'recover': {
      if (!game?.recoverNavigation || !scheduler) throw new Error('Navigation recovery is unavailable')
      if (typeof message.call_id !== 'string' || !message.call_id) throw new Error('Missing recovery call ID')
      if (message.mode !== 'shore' && message.mode !== 'backtrack') throw new Error('Invalid recovery mode')
      const result = await scheduler.run(message.call_id, 'navigation_recovery',
        { mode: message.mode, target: message.target ?? null }, Math.min(config.runtime.tool_timeout_ms, 15000),
        AbortSignal.any([shutdown.signal, game.signal]), signal => game!.recoverNavigation!(message.mode, message.target ?? null, signal))
      log('navigation_recovery_result', result)
      if (scheduler.poisoned || game.signal.aborted) throw new ActionError('session_invalid', 'Recovery disconnected the game session', result)
      return result
    }
    case 'step': {
      if (!game || !scheduler) throw new Error('No active game session')
      if (typeof message.call_id !== 'string' || !message.call_id) throw new Error('Missing call ID')
      game.signal.throwIfAborted()
      const actionSignals = [shutdown.signal, game.signal]
      if (game.actionSignal) actionSignals.push(game.actionSignal())
      const result = await callTool(game, scheduler, message.call_id, message.tool, message.args,
        config.runtime.tool_timeout_ms, AbortSignal.any(actionSignals))
      if (game.waitUntilReady && !game.signal.aborted) await game.waitUntilReady(AbortSignal.any([
        shutdown.signal, game.signal, AbortSignal.timeout(config.runtime.connect_timeout_ms)]))
      log('game_tool_result', result)
      if (scheduler.poisoned || game.signal.aborted) throw new ActionError('session_invalid', 'Game session disconnected; no further actions permitted', result)
      return result
    }
    case 'close': close(); return { closed: true }
    default: throw new Error('Unknown game RPC method')
  }
}
const lines = createInterface({ input: process.stdin, crlfDelay: Infinity })
const stop = () => { shutdown.abort(); close(); lines.close() }
process.once('SIGINT', stop); process.once('SIGTERM', stop)
try {
  for await (const line of lines) {
    let message: any
    try {
      if (line.length > 250000) throw new Error('RPC request too large')
      message = JSON.parse(line)
      if (typeof message.id !== 'string' || !message.id) throw new Error('Missing request ID')
      const result = await request(message)
      process.stdout.write(JSON.stringify({ id: message.id, result }) + '\n')
    } catch (error) {
      log('game_rpc_error', failure(error))
      process.stdout.write(JSON.stringify({ id: message?.id ?? null, error: failure(error) }) + '\n')
    }
  }
} finally { stop() }
