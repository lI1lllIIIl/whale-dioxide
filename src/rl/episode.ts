import type { Config } from '../config.ts'
import type { GamePort, Log, ToolResult, WorldState } from '../contracts.ts'
import { Scheduler } from '../runtime/scheduler.ts'
import { ActionError, failure } from '../runtime/errors.ts'
import { callTool } from '../tools.ts'
import { RewardTracker } from './reward.ts'
import type { Task } from './tasks.ts'
import { handoffRequest, handoffPacket } from '../runtime/handoff.ts'

export class Episode {
  game: GamePort; task: Task; config: Config; log: Log; now: () => number
  tracker: RewardTracker; scheduler: Scheduler; controller = new AbortController()
  timer: ReturnType<typeof setTimeout>; started: number; steps = 0; ended = false
  calls = new Map<string, { signature: string; response: Promise<unknown> }>()
  busy = false
  history: ToolResult[] = []
  constructor(game: GamePort, task: Task, config: Config, log: Log, now = Date.now) {
    this.game = game; this.task = task; this.config = config; this.log = log; this.now = now; this.started = now()
    this.tracker = new RewardTracker(task, game.observe(), this.started)
    this.scheduler = new Scheduler(() => game.stop(), () => game.disconnect(), log, config.runtime.cancellation_grace_ms)
    this.timer = setTimeout(() => this.controller.abort(new ActionError('episode_budget', 'Episode wall-clock budget exhausted')), task.max_ms)
  }
  observation() { return this.game.observe() }
  async step(id: string, tool: string, args: unknown, rejectReason?: string): Promise<any> {
    const signature = JSON.stringify([tool, args, rejectReason])
    const previous = this.calls.get(id)
    if (previous) {
      if (previous.signature !== signature) throw new Error('RL step ID reused with different arguments')
      return previous.response
    }
    if (!id || this.ended || this.busy) throw new Error('Episode is closed or busy, or call ID is empty')
    this.busy = true
    const response = this.execute(id, tool, args, rejectReason).finally(() => { this.busy = false })
    this.calls.set(id, { signature, response })
    return response
  }
  private async execute(id: string, tool: string, args: unknown, rejectReason?: string) {
    let result: ToolResult | null = null
    let state: WorldState | null = null
    const expired = () => this.controller.signal.aborted || this.now() - this.started >= this.task.max_ms
    const stop = tool === '__finish__' && !expired() && !rejectReason
    if (!expired() && !this.game.signal.aborted) {
      this.steps++
      if (rejectReason) result = { call_id: id, tool, status: 'failed', started_at: new Date().toISOString(), elapsed_ms: 0,
        error: { code: 'invalid_model_action', message: rejectReason } }
      else if (!stop) result = await callTool(this.game, this.scheduler, id, tool, args, this.task.tool_timeout_ms,
        AbortSignal.any([this.controller.signal, this.game.signal]))
    }
    try { state = this.game.observe() } catch { state = null }
    // A disconnected/poisoned session cannot supply valid success evidence.
    if (this.game.signal.aborted || this.scheduler.poisoned) state = state ? { ...state, connected: false } : null
    const abortError = this.game.signal.aborted ? failure(this.game.signal.reason) : null
    const ownBudgetDisconnect = expired() && abortError?.code === 'disconnected' && result?.error?.code === 'episode_budget'
    const dead = !ownBudgetDisconnect && Boolean(this.game.signal.aborted || this.scheduler.poisoned || !state?.connected || state.health <= 0)
    const truncated = expired() || this.steps >= this.task.max_steps
    const request = handoffRequest(result)
    const handedOff = request && state && !dead ? handoffPacket(request, state, this.history) : null
    const scored = this.tracker.update(state, this.now(), dead || stop || truncated || Boolean(handedOff), Boolean(rejectReason || (result && result.status !== 'succeeded')), result, args, request)
    const terminated = scored.success || dead || stop || Boolean(handedOff)
    const reason = scored.success ? 'goal_satisfied' : dead ? 'environment_terminated' : handedOff ? 'handoff_requested' : stop ? 'policy_finished' :
      truncated ? (expired() ? 'wall_budget' : 'step_budget') : 'continue'
    this.ended = terminated || truncated
    if (this.ended) { clearTimeout(this.timer); this.game.stop() }
    const transition = { observation: state, ...scored, terminated, truncated: truncated && !terminated, reason,
      handoff: handedOff,
      environment_error: abortError,
      step: this.steps, elapsed_ms: this.now() - this.started, tool_result: result }
    this.log('rl_transition', transition)
    if (result) { this.history.push(result); if (this.history.length > 12) this.history.shift() }
    return transition
  }
  close() {
    clearTimeout(this.timer); this.ended = true
    this.controller.abort(new ActionError('episode_closed', 'Episode closed'))
    this.game.disconnect()
  }
}
