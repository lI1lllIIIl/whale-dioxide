import type { HandoffRequest, Inventory, ToolResult, WorldState } from '../contracts.ts'
import type { Task } from './tasks.ts'
import { conditionMet, justifiedHandoff, type Attempt } from './conditions.ts'
import { isStage1 } from './stage1.ts'

function transferOutcome(payload: string): 'success' | 'blocked' | null {
  try {
    const value = JSON.parse(payload)
    if (value?.outcome === 'success' || value?.outcome === 'blocked') return value.outcome
  } catch {}
  const match = payload.match(/\boutcome\s*[=:]\s*["']?(success|blocked)\b/i)
  return match ? match[1].toLowerCase() as 'success' | 'blocked' : null
}

export class RewardTracker {
  task: Task
  initial: Inventory
  credited = new Set<string>()
  successCredited = false
  goalAchieved = false
  lastMs: number
  total = 0
  initialState: WorldState
  attempts: Attempt[] = []
  constructor(task: Task, initial: WorldState, now: number) {
    this.task = task; this.initial = { ...initial.inventory }; this.lastMs = now
    this.initialState = structuredClone(initial)
    if (task.scenario && (!task.conditions || task.conditions.every(condition => conditionMet(condition, initial, initial, [])))) throw new Error('Scenario missing resolved conditions or already satisfied at reset')
  }
  update(state: WorldState | null, now: number, failed: boolean, invalid: boolean, result?: ToolResult | null, args?: unknown, request: HandoffRequest | null = null, thinking = false, decision = false) {
    if (result) this.attempts.push({ result, arguments: args })
    const elapsed = Math.max(0, now - this.lastMs) / 1000
    this.lastMs = Math.max(now, this.lastMs)
    const components: Record<string, number> = { time: -elapsed * this.task.reward.per_second }
    if (decision) components.step = -(this.task.reward.step_cost ?? 0)
    const newlyCompleted: string[] = []
    const live = Boolean(state?.connected && state.health > 0)
    if (live && state) for (const milestone of this.task.milestones) {
      const gain = milestone.items.reduce((sum, item) => sum + Math.max(0, (state.inventory[item] ?? 0) - (this.initial[item] ?? 0)), 0)
      if (!this.credited.has(milestone.id) && gain >= milestone.count) {
        this.credited.add(milestone.id); newlyCompleted.push(milestone.id); components[milestone.id] = milestone.weight
      }
    }
    const worldSuccess = Boolean(live && state && (this.task.scenario ? this.task.conditions!.every(condition => conditionMet(condition, this.initialState, state, this.attempts)) :
      this.task.target && (state.inventory[this.task.target.item] ?? 0) - (this.initial[this.task.target.item] ?? 0) >= this.task.target.count))
    const goalWasAchieved = this.goalAchieved
    if (worldSuccess) this.goalAchieved = true
    const accepted = Boolean(live && state && justifiedHandoff(this.task, request, this.initialState, state, this.attempts))
    const payload = typeof args === 'object' && args !== null && typeof (args as any).payload === 'string' ? (args as any).payload.trim() : ''
    const outcome = transferOutcome(payload)
    const stage1 = isStage1(this.task)
    const blockedThinking = Boolean(!this.goalAchieved && this.task.handoff_rule &&
      this.task.handoff_rule.evidence.every(condition => conditionMet(condition, this.initialState, state!, this.attempts)))
    const thinkingAccepted = Boolean(thinking && stage1 && live && state &&
      (this.goalAchieved ? outcome === 'success' : blockedThinking && outcome === 'blocked'))
    const success = stage1 ? Boolean(this.goalAchieved && thinkingAccepted) : worldSuccess
    if (success && !this.successCredited) { components.success = this.task.reward.success; this.successCredited = true }
    if (accepted && !this.successCredited) { components.handoff = this.task.reward.success; this.successCredited = true }
    if (thinkingAccepted && !this.successCredited) { components.thinking = this.task.reward.success; this.successCredited = true }
    if (failed && !success && !accepted && !thinkingAccepted && (!this.goalAchieved || goalWasAchieved)) components.failure = this.task.reward.failure
    if (invalid) components.invalid_action = this.task.reward.invalid_action
    const reward = Object.values(components).reduce((sum, value) => sum + value, 0)
    this.total += reward
    return { reward, total_reward: this.total, components, newly_completed: newlyCompleted,
      completed: [...this.credited], goal_achieved: this.goalAchieved, success, handoff_accepted: accepted, thinking_accepted: thinkingAccepted }
  }
}
