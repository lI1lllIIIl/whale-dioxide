import type { ToolSpec } from '../contracts.ts'
import type { Task } from './tasks.ts'

export const isStage1 = (task: Task) => task.scenario?.startsWith('stage1-') === true
// Same envelope as the Python harness. Only thinking is executable in phase one.
export const switchModeSpec: ToolSpec = {
  name: 'switch_mode', description: 'Stop this atomic task and request thinking mode to reassess. Thinking is not executed during phase-one training. Interrupt mode is reserved for later emergency training. This is not task completion.',
  parameters: { type: 'object', additionalProperties: false, required: ['mode', 'payload'], properties: {
    mode: { type: 'string', enum: ['task', 'thinking', 'interrupt'] },
    payload: { type: ['string', 'null'], maxLength: 8192, description: 'Optional explicit transfer text. Domain format is reserved.' },
  } },
}
export function stage1Tools(tools: ToolSpec[]) { return [...tools.filter(t => t.name !== 'handoff'), switchModeSpec] }
