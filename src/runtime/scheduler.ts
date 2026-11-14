import { ActionError, failure } from './errors.ts'
import type { Log, ToolResult } from '../contracts.ts'

// A timed-out operation retains ownership until it settles or its session is disconnected.
export class Scheduler {
  active: AbortController | null = null
  poisoned = false
  stop: () => void
  disconnect: () => void
  log: Log
  graceMs: number
  seen = new Map<string, { signature: string; result: Promise<ToolResult> }>()

  constructor(stop: () => void, disconnect: () => void, log: Log, graceMs = 1000) {
    this.stop = stop
    this.disconnect = disconnect
    this.log = log
    this.graceMs = graceMs
  }

  cancel(reason = new ActionError('cancelled', 'Operator cancelled the task')) {
    this.active?.abort(reason)
  }

  run(id: string, tool: string, args: unknown, timeoutMs: number, parent: AbortSignal,
      execute: (signal: AbortSignal) => Promise<unknown>): Promise<ToolResult> {
    const signature = JSON.stringify([tool, args])
    const previous = this.seen.get(id)
    if (previous) {
      if (previous.signature !== signature) throw new ActionError('call_id_conflict', 'Call ID was reused with different arguments')
      return previous.result
    }
    if (this.poisoned) throw new ActionError('session_invalid', 'The interrupted operation required disconnection; create a new episode')
    if (this.active) throw new ActionError('busy', 'Another tool owns this bot')
    parent.throwIfAborted()
    const controller = new AbortController()
    this.active = controller
    const result = this.execute(id, tool, timeoutMs, parent, controller, execute)
    this.seen.set(id, { signature, result })
    return result
  }

  private async execute(id: string, tool: string, timeoutMs: number, parent: AbortSignal,
                        controller: AbortController, execute: (signal: AbortSignal) => Promise<unknown>): Promise<ToolResult> {
    const started = Date.now()
    const base = { call_id: id, tool, started_at: new Date(started).toISOString() }
    const abortFromParent = () => controller.abort(parent.reason)
    parent.addEventListener('abort', abortFromParent, { once: true })
    const timer = setTimeout(() => controller.abort(new ActionError('timeout', 'Tool time budget exhausted')), timeoutMs)
    let onAbort: () => void = () => {}
    const interrupted = new Promise<never>((_, reject) => {
      onAbort = () => reject(controller.signal.reason)
      controller.signal.addEventListener('abort', onAbort, { once: true })
    })
    const operation = Promise.resolve().then(() => {
      controller.signal.throwIfAborted()
      return execute(controller.signal)
    })
    // Attach rejection handling before racing: late failures must not become unhandled rejections.
    const settled = operation.then(() => ({ done: true, error: null as unknown }), error => ({ done: true, error }))
    try {
      const data = await Promise.race([operation, interrupted])
      controller.signal.throwIfAborted()
      return { ...base, status: 'succeeded', elapsed_ms: Date.now() - started, data }
    } catch (error) {
      if (controller.signal.aborted) {
        try { this.stop() } catch (stopError) { this.log('stop_error', failure(stopError)) }
        let graceTimer: ReturnType<typeof setTimeout> | undefined
        const drained = await Promise.race([settled, new Promise<{ done: false; error: null }>(resolve => {
          graceTimer = setTimeout(() => resolve({ done: false, error: null }), this.graceMs)
        })])
        clearTimeout(graceTimer)
        if (!drained.done) {
          this.poisoned = true
          this.disconnect()
          this.log('session_disconnected', { reason: 'operation_did_not_settle', call_id: id })
        }
        const reason = failure(controller.signal.reason)
        // An operation may have confirmed a partial effect before observing
        // cancellation. Preserve only details it reported before the response.
        const partial = drained.error instanceof ActionError ? drained.error.details : null
        if (drained.done && partial && typeof partial === 'object') {
          reason.details = { ...partial, ...(reason.details && typeof reason.details === 'object' ? reason.details : {}) }
        }
        return { ...base, status: reason.code === 'timeout' ? 'timed_out' : 'cancelled',
          elapsed_ms: Date.now() - started, error: reason }
      }
      return { ...base, status: 'failed', elapsed_ms: Date.now() - started, error: failure(error) }
    } finally {
      clearTimeout(timer)
      parent.removeEventListener('abort', abortFromParent)
      controller.signal.removeEventListener('abort', onAbort)
      this.active = null
    }
  }
}
