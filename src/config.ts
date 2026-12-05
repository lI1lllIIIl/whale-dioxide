import { readFile } from 'node:fs/promises'
import type { Schema } from './contracts.ts'
import { validate } from './tools.ts'

export type Criterion = { kind: 'connected' | 'inventory_gain'; item: string | null; count: number }
export type Config = {
  schema_version: 2
  experiment_id: string
  status: 'planned'
  server: { host: string; port: number; username: string; version: string; auth: 'offline' | 'microsoft' }
  observation: { radius: number }
  runtime: { connect_timeout_ms: number; tool_timeout_ms: number; cancellation_grace_ms: number; run_timeout_ms: number; stop_on_damage: boolean; respawn_on_death?: boolean }
  agent: { goal: string; max_turns: number; history_turns: number; max_context_chars: number }
  model: { endpoint_env: string; model_env: string; api_key_env: string; timeout_ms: number; max_completion_tokens: number }
  evaluation: { fixture_id: string; world_seed: number | null; success: Criterion }
}
const str: Schema = { type: 'string', minLength: 1, maxLength: 500 }
const num = (minimum: number, maximum: number): Schema => ({ type: 'integer', minimum, maximum })
const obj = (properties: Record<string, Schema>): Schema => ({ type: 'object', properties, required: Object.keys(properties), additionalProperties: false })
const runtimeSchema = { ...obj({ connect_timeout_ms: num(1000, 120000), tool_timeout_ms: num(100, 300000),
  cancellation_grace_ms: num(10, 5000), run_timeout_ms: num(1000, 86400000), stop_on_damage: { type: 'boolean' },
  respawn_on_death: { type: 'boolean' } }),
  required: ['connect_timeout_ms', 'tool_timeout_ms', 'cancellation_grace_ms', 'run_timeout_ms', 'stop_on_damage'] }
export const configSchema = obj({
  schema_version: { type: 'integer', enum: [2] }, experiment_id: str, status: { type: 'string', enum: ['planned'] },
  server: obj({ host: str, port: num(1, 65535), username: str, version: str, auth: { type: 'string', enum: ['offline', 'microsoft'] } }),
  observation: obj({ radius: num(1, 32) }),
  runtime: runtimeSchema,
  agent: obj({ goal: str, max_turns: num(1, 200), history_turns: num(1, 12), max_context_chars: num(2000, 200000) }),
  model: obj({ endpoint_env: str, model_env: str, api_key_env: str, timeout_ms: num(100, 300000), max_completion_tokens: num(64, 8192) }),
  evaluation: obj({ fixture_id: str, world_seed: { type: ['integer', 'null'] },
    success: obj({ kind: { type: 'string', enum: ['connected', 'inventory_gain'] }, item: { ...str, type: ['string', 'null'] }, count: num(1, 4096) }) }),
})

export function parseConfig(input: unknown): Config {
  validate(configSchema, input, 'config')
  const config = input as Config
  if (config.evaluation.success.kind === 'inventory_gain' && config.evaluation.success.item === null) throw new Error('inventory_gain requires an item name')
  return config
}
export async function readConfig(path: string) { return parseConfig(JSON.parse(await readFile(path, 'utf8'))) }
