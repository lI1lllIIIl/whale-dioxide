import type { ToolSpec } from '../contracts.ts'
import type { Task } from './tasks.ts'

export const isStage1 = (task: Task) => task.scenario?.startsWith('stage1-') === true
// Same envelope as the Python harness. Only thinking is executable in phase one.
export const switchModeSpec: ToolSpec = {
  name: 'switch_mode', description: 'End this atomic task and return control to thinking. After completing the goal, this call is required to receive success credit. Include the completed goal and observed evidence in payload. It may also report a proven blocker. Thinking is not executed during phase-one training.',
  parameters: { type: 'object', additionalProperties: false, required: ['mode', 'payload'], properties: {
    mode: { type: 'string', enum: ['task', 'thinking', 'interrupt'] },
    payload: { type: 'string', maxLength: 8192, description: 'Required context transfer. For success include outcome=success, completed_goal, evidence, and request=choose_next_subgoal. For a blocker include outcome=blocked, goal, evidence, and request=replan.' },
  } },
}
export function stage1Tools(tools: ToolSpec[]) { return [...tools.filter(t => t.name !== 'handoff'), switchModeSpec] }
