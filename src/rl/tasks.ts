import { readFile } from 'node:fs/promises'
import { toolSpecs, validate } from '../tools.ts'
import type { Schema } from '../contracts.ts'

export type Condition =
  | { kind: 'inventory_gain'; item: string; count: number }
  | { kind: 'inventory_count'; item: string; count: number }
  | { kind: 'at_position'; position: { x: number; y: number; z: number }; range: number }
  | { kind: 'slot_item'; slot: number; item: string; count: number; min_durability: number }
  | { kind: 'held_item'; item: string; min_durability: number }
  | { kind: 'container_count'; position: { x: number; y: number; z: number }; item: string; count: number }
  | { kind: 'tool_result'; tool: string; status: 'succeeded' | 'failed'; error_code: string | null; arguments: Record<string, unknown> }
  | { kind: 'confirmed_kill'; entity: string }
export type Variant = { goal: string; conditions: Condition[]; handoff_rule: { reason: string; evidence: Condition[] } | null }

export type Milestone = { id: string; items: string[]; count: number; weight: number }
export type Task = {
  id: string; goal: string; fixtures: { train: string; eval: string }
  target?: { item: string; count: number }; milestones: Milestone[]
  scenario?: string; variants?: { train: Variant; eval: Variant }
  conditions?: Condition[]; handoff_rule?: Variant['handoff_rule']
  max_steps: number; max_ms: number; tool_timeout_ms: number
  reward: { success: number; failure: number; invalid_action: number; per_second: number; step_cost?: number }
}
export type Tasks = { schema_version: 1 | 2; tasks: Task[] }
const text: Schema = { type: 'string', minLength: 1, maxLength: 500 }
const integer = (minimum: number, maximum: number): Schema => ({ type: 'integer', minimum, maximum })
const number = (minimum: number, maximum: number): Schema => ({ type: 'number', minimum, maximum })
const object = (properties: Record<string, Schema>): Schema => ({ type: 'object', properties, required: Object.keys(properties), additionalProperties: false })
const rewardSchema: Schema = { ...object({ success: number(0, 10), failure: number(-10, 0),
  invalid_action: number(-1, 0), per_second: number(0, 0.1), step_cost: number(0, 1) }),
  required: ['success', 'failure', 'invalid_action', 'per_second'] }
const taskSchema = object({ id: text, goal: text, fixtures: object({ train: text, eval: text }),
  target: object({ item: text, count: integer(1, 64) }), max_steps: integer(1, 200), max_ms: integer(1000, 3600000),
  tool_timeout_ms: integer(1000, 300000), reward: rewardSchema })
const milestoneSchema = object({ id: text, count: integer(1, 4096), weight: number(0, 10) })
const safeId = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$/
const position = object({ x: integer(-30000000, 30000000), y: integer(-2048, 2048), z: integer(-30000000, 30000000) })
const conditionSchemas: Record<Condition['kind'], Schema> = {
  confirmed_kill: object({ kind: { type: 'string', enum: ['confirmed_kill'] }, entity: text }),
  inventory_gain: object({ kind: { type: 'string', enum: ['inventory_gain'] }, item: text, count: integer(1, 64) }),
  inventory_count: object({ kind: { type: 'string', enum: ['inventory_count'] }, item: text, count: integer(0, 4096) }),
  at_position: object({ kind: { type: 'string', enum: ['at_position'] }, position, range: number(0, 3) }),
  slot_item: object({ kind: { type: 'string', enum: ['slot_item'] }, slot: integer(0, 45), item: text, count: integer(1, 64), min_durability: integer(0, 10000) }),
  held_item: object({ kind: { type: 'string', enum: ['held_item'] }, item: text, min_durability: integer(0, 10000) }),
  container_count: object({ kind: { type: 'string', enum: ['container_count'] }, position, item: text, count: integer(0, 4096) }),
  tool_result: object({ kind: { type: 'string', enum: ['tool_result'] }, tool: text,
    status: { type: 'string', enum: ['succeeded', 'failed'] }, error_code: { type: ['string', 'null'], minLength: 1, maxLength: 80 } }),
}
function conditions(input: Condition[], allowEmpty = false) {
  if (!Array.isArray(input) || input.length > 16 || (!input.length && !allowEmpty)) throw new Error('Invalid task conditions')
  for (const condition of input) {
    if (!condition || !Object.hasOwn(conditionSchemas, condition.kind)) throw new Error('Unknown task condition')
    if (condition.kind === 'tool_result') {
      const { arguments: args, ...rest } = condition
      validate(conditionSchemas.tool_result, rest)
      if (!args || Array.isArray(args) || typeof args !== 'object' || JSON.stringify(args).length > 2000) throw new Error('Invalid required tool arguments')
      const spec = toolSpecs.find(spec => spec.name === condition.tool)
      if (!spec) throw new Error('Task condition references unknown tool')
      validate({ ...spec.parameters, required: [] }, args)
    } else validate(conditionSchemas[condition.kind], condition)
  }
}
function variant(input: Variant) {
  if (!input || Object.keys(input).sort().join(',') !== 'conditions,goal,handoff_rule') throw new Error('Invalid scenario variant')
  validate(text, input.goal); conditions(input.conditions)
  if (input.handoff_rule !== null) {
    const rule = input.handoff_rule
    if (Object.keys(rule).sort().join(',') !== 'evidence,reason') throw new Error('Invalid handoff rule')
    validate({ type: 'string', enum: ['missing_resources', 'path_blocked', 'tool_unusable', 'inventory_blocked', 'unsafe', 'unsupported', 'budget', 'other'] }, rule.reason)
    conditions(rule.evidence)
  }
}
export function parseTasks(input: unknown): Tasks {
  const data = input as Tasks
  if (!data || ![1, 2].includes(data.schema_version) || Object.keys(data).some(key => !['schema_version', 'tasks'].includes(key)) ||
      !Array.isArray(data.tasks) || !data.tasks.length) throw new Error('Invalid RL task catalogue')
  const ids = new Set<string>()
  for (const task of data.tasks) {
    if (!task || !Array.isArray(task.milestones) || (data.schema_version === 1 && !task.milestones.length)) throw new Error('Task requires milestones')
    const { milestones, ...rest } = task
    if (data.schema_version === 1) validate(taskSchema, rest, 'task')
    else {
      const { scenario, variants, ...base } = rest
      const { target: unused, ...properties } = taskSchema.properties!
      validate(object(properties), base, 'task')
      if (typeof scenario !== 'string' || !safeId.test(scenario) || !variants || Object.keys(variants).sort().join(',') !== 'eval,train') throw new Error('Invalid scenario reference')
      variant(variants.train); variant(variants.eval)
    }
    if (!safeId.test(task.id) || ids.has(task.id) || !safeId.test(task.fixtures.train) || !safeId.test(task.fixtures.eval) ||
        task.fixtures.train === task.fixtures.eval) throw new Error('Task and fixture IDs must be safe, distinct identifiers')
    ids.add(task.id)
    const events = new Set<string>()
    for (const milestone of milestones) {
      const { items, ...fields } = milestone
      validate(milestoneSchema, fields, 'milestone')
      if (!Array.isArray(items) || !items.length || items.some(item => typeof item !== 'string' || !/^[a-z0-9_]+$/.test(item)) || events.has(milestone.id)) throw new Error('Invalid or duplicate milestone')
      events.add(milestone.id)
    }
  }
  return data
}
export function effectiveTask(task: Task, split: 'train' | 'eval'): Task {
  return task.variants ? { ...task, ...task.variants[split] } : task
}
export async function readTasks(path: string) { return parseTasks(JSON.parse(await readFile(path, 'utf8'))) }
