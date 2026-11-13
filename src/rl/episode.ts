import type { Config } from '../config.ts'
import type { GamePort, Log, ToolResult, WorldState } from '../contracts.ts'
import { Scheduler } from '../runtime/scheduler.ts'
import { ActionError, failure } from '../runtime/errors.ts'
import { callTool, validate } from '../tools.ts'
import { RewardTracker } from './reward.ts'
import type { Task } from './tasks.ts'
import { handoffRequest, handoffPacket } from '../runtime/handoff.ts'
import { isStage1, switchModeSpec } from './stage1.ts'

export class Episode {
  game: GamePort; task: Task; config: Config; log: Log; now: () => number
  tracker: RewardTracker; scheduler: Scheduler; controller = new AbortController()
  timer: ReturnType<typeof setTimeout>; started: number; steps = 0; ended = false
  goalAchievedAtStep: number | null = null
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
    let decision = false
    const expired = () => this.controller.signal.aborted || this.now() - this.started >= this.task.max_ms
    const stop = tool === '__finish__' && !expired() && !rejectReason
    if (!expired() && !this.game.signal.aborted) {
      this.steps++
      decision = true
      if (rejectReason) result = { call_id: id, tool, status: 'failed', started_at: new Date().toISOString(), elapsed_ms: 0,
        error: { code: 'invalid_model_action', message: rejectReason } }
      else if (!stop) {
        if (isStage1(this.task) && ['switch_mode', 'handoff'].includes(tool)) {
          try {
            if (tool === 'handoff') throw new ActionError('unknown_tool', 'Use switch_mode in phase-one tasks')
            validate(switchModeSpec.parameters, args)
            const a = args as { mode: string; payload: string | null }
            if (a.mode !== 'thinking') throw new ActionError('unsupported_mode', 'Only thinking transitions are enabled in phase one')
            this.game.stop()
            result = { call_id: id, tool, status: 'succeeded', started_at: new Date().toISOString(), elapsed_ms: 0,
              data: { result: { kind: 'mode_switch', from: 'task', to: 'thinking', payload: a.payload } } }
          } catch (error) {
            result = { call_id: id, tool, status: 'failed', started_at: new Date().toISOString(), elapsed_ms: 0, error: failure(error) }
          }
        } else result = await callTool(this.game, this.scheduler, id, tool, args, this.task.tool_timeout_ms,
          AbortSignal.any([this.controller.signal, this.game.signal]))
      }
    }
    try { state = this.game.observe() } catch { state = null }
    // A disconnected/poisoned session cannot supply valid success evidence.
    if (this.game.signal.aborted || this.scheduler.poisoned) state = state ? { ...state, connected: false } : null
    const abortError = this.game.signal.aborted ? failure(this.game.signal.reason) : null
    const ownBudgetDisconnect = expired() && abortError?.code === 'disconnected' && result?.error?.code === 'episode_budget'
    const dead = !ownBudgetDisconnect && Boolean(this.game.signal.aborted || this.scheduler.poisoned || !state?.connected || state.health <= 0)
    const request = handoffRequest(result)
    const handedOff = request && state && !dead ? handoffPacket(request, state, this.history) : null
    const switched = result?.tool === 'switch_mode' && result.status === 'succeeded' && state && !dead ? (result.data as any).result : null
    const postGoalDecision = this.goalAchievedAtStep !== null && this.steps > this.goalAchievedAtStep
    const stepBudget = this.steps >= this.task.max_steps
    const scored = this.tracker.update(state, this.now(), dead || stop || expired() || stepBudget || postGoalDecision || Boolean(handedOff || switched), Boolean(rejectReason || (result && result.status !== 'succeeded')), result, args, request, Boolean(switched), decision)
    if (scored.goal_achieved && this.goalAchievedAtStep === null) this.goalAchievedAtStep = this.steps
    const truncated = expired() || (stepBudget && !scored.goal_achieved) || (postGoalDecision && !scored.success)
    const terminated = scored.success || dead || stop || Boolean(handedOff || switched)
    const reason = scored.success ? 'goal_satisfied' : dead ? 'environment_terminated' : switched ? 'thinking_requested' : handedOff ? 'handoff_requested' : stop ? 'policy_finished' :
      scored.goal_achieved && !truncated ? 'goal_achieved_pending_switch' :
      truncated ? (expired() ? 'wall_budget' : 'step_budget') : 'continue'
    this.ended = terminated || truncated
    if (this.ended) { clearTimeout(this.timer); this.game.stop() }
    const transition = { observation: state, ...scored, terminated, truncated: truncated && !terminated, reason,
      handoff: handedOff, mode_switch: switched,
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
