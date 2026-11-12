import { ActionError } from '../runtime/errors.ts'
import { badArgs, isObject, type Body } from './http-values.ts'

type Display = { title?: unknown; frameType?: number }
type Definition = { requirements?: string[][]; displayData?: Display }
type Criterion = { criterionIdentifier: string; criterionProgress?: number | bigint | [number, number] | null }
type Packet = {
  reset?: boolean
  identifiers?: string[]
  advancementMapping?: { key: string; value: Definition }[]
  progressMapping?: { key: string; value: Criterion[] }[]
}

function timestamp(value: Criterion['criterionProgress']) {
  if (value == null) return null
  return Array.isArray(value) ? Number((BigInt(value[0]) << 32n) | BigInt(value[1] >>> 0)) : Number(value)
}

function title(value: unknown): string | undefined {
  if (typeof value === 'string') {
    try { return title(JSON.parse(value)) ?? value }
    catch { return value }
  }
  if (!isObject(value)) return undefined
  if (typeof value.text === 'string') return value.text
  if (typeof value.translate === 'string') return value.translate
  if (typeof value.value === 'string') return value.value
  if (isObject(value.value)) return title(value.value.text ?? value.value.translate)
  return undefined
}

export class AgentAdvancements {
  private definitions = new Map<string, Definition>()
  private progress = new Map<string, Map<string, number | null>>()
  private packets = 0
  private updatedAt: number | null = null

  update(packet: Packet) {
    this.packets++
    this.updatedAt = Date.now()
    if (packet.reset) { this.definitions.clear(); this.progress.clear() }
    for (const id of packet.identifiers ?? []) { this.definitions.delete(id); this.progress.delete(id) }
    for (const { key, value } of packet.advancementMapping ?? []) this.definitions.set(key, value)
    for (const { key, value } of packet.progressMapping ?? []) {
      this.progress.set(key, new Map(value.map(criterion => [criterion.criterionIdentifier, timestamp(criterion.criterionProgress)])))
    }
  }

  read(body: Body) {
    const { status = 'all', include_recipes = false } = body
    if (!['all', 'completed', 'in_progress', 'pending'].includes(String(status)) || typeof include_recipes !== 'boolean') {
      throw badArgs('Invalid advancement status or include_recipes')
    }
    if (!this.packets) throw new ActionError('not_ready', 'No advancement packets have arrived')
    const all = [...this.definitions].filter(([id]) => include_recipes || !id.includes(':recipes/')).map(([id, definition]) => {
      const progress = this.progress.get(id) ?? new Map<string, number | null>()
      const groups = definition.requirements ?? []
      const matched = groups.map(group => group.map(key => progress.get(key)).filter((time): time is number => time != null))
      const complete = Boolean(groups.length && matched.every(group => group.length))
      const state: 'completed' | 'in_progress' | 'pending' = complete ? 'completed' : matched.some(group => group.length) ? 'in_progress' : 'pending'
      return { id, title: title(definition.displayData?.title) ?? id, frame: ['task', 'challenge', 'goal'][definition.displayData?.frameType ?? 0] ?? 'task',
        status: state, completed_at: complete ? Math.max(...matched.map(group => Math.min(...group))) : null,
        progress: Object.fromEntries([...new Set(groups.flat())].map(key => [key, progress.get(key) ?? null])) }
    })
    const summary = { total: all.length, completed: 0, in_progress: 0, pending: 0 }
    for (const advancement of all) summary[advancement.status]++
    return { ready: true, updated_at: this.updatedAt, packets_received: this.packets, summary,
      advancements: status === 'all' ? all : all.filter(advancement => advancement.status === status) }
  }
}
