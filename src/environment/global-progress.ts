import type { Inventory, Position } from '../contracts.ts'

type AdvancementPacket = {
  reset?: boolean
  advancementMapping?: { key: string, value: { requirements?: string[][] } }[]
  identifiers?: string[]
  progressMapping?: { key: string, value: { criterionIdentifier: string, criterionProgress: unknown }[] }[]
}

const weights: Record<string, { id: string, weight: number }> = {
  'minecraft:story/root': { id: 'crafting_table', weight: 0.02 },
  'minecraft:story/upgrade_tools': { id: 'stone_pickaxe', weight: 0.03 },
  'minecraft:story/iron_tools': { id: 'iron_pickaxe', weight: 0.05 },
  'minecraft:story/obtain_armor': { id: 'iron_armor', weight: 0.05 },
  'minecraft:story/shiny_gear': { id: 'diamond_armor', weight: 0.03 },
  'minecraft:nether/root': { id: 'enter_nether', weight: 0.08 },
  'minecraft:nether/find_fortress': { id: 'find_fortress', weight: 0.10 },
  'minecraft:nether/obtain_blaze_rod': { id: 'blaze_rod', weight: 0.10 },
  'minecraft:story/follow_ender_eye': { id: 'find_stronghold', weight: 0.14 },
  'minecraft:end/kill_dragon': { id: 'kill_dragon', weight: 0.30 },
}

// Values estimate lost long-horizon work, not Minecraft market prices.
const strategicValue: Record<string, number> = {
  blaze_rod: 0.04, blaze_powder: 0.02, ender_pearl: 0.015, ender_eye: 0.04,
  diamond: 0.01, diamond_pickaxe: 0.05, iron_pickaxe: 0.02,
  diamond_helmet: 0.03, diamond_chestplate: 0.05, diamond_leggings: 0.04, diamond_boots: 0.03,
  iron_helmet: 0.01, iron_chestplate: 0.02, iron_leggings: 0.015, iron_boots: 0.01,
  shield: 0.015, obsidian: 0.005, flint_and_steel: 0.01,
}

type PendingDeath = {
  deadline: number
  dimension: string
  position: Position
  before: Inventory
  recovered: Inventory
}

export class GlobalProgressTracker {
  requirements = new Map<string, string[][]>()
  criteria = new Map<string, Set<string>>()
  completed = new Set<string>()
  credited = new Set<string>()
  initialized = false
  deaths = 0
  total = 0
  unread = 0
  events: unknown[] = []
  pendingDeath: PendingDeath | null = null

  private add(reward: number, event: unknown) {
    this.total += reward
    this.unread += reward
    this.events.push(event)
  }

  advancement(packet: AdvancementPacket) {
    if (packet.reset) {
      this.requirements.clear(); this.criteria.clear(); this.completed.clear()
    }
    for (const id of packet.identifiers ?? []) {
      this.requirements.delete(id); this.criteria.delete(id); this.completed.delete(id)
    }
    for (const entry of packet.advancementMapping ?? []) this.requirements.set(entry.key, entry.value.requirements ?? [])
    for (const entry of packet.progressMapping ?? []) {
      this.criteria.set(entry.key, new Set(entry.value.filter(item => item.criterionProgress != null)
        .map(item => item.criterionIdentifier)))
    }
    const nowCompleted = new Set<string>()
    for (const [id, groups] of this.requirements) {
      const progress = this.criteria.get(id) ?? new Set<string>()
      if (groups.length && groups.every(group => group.some(name => progress.has(name)))) nowCompleted.add(id)
    }
    if (!this.initialized) {
      this.initialized = true
      for (const id of nowCompleted) {
        this.completed.add(id)
        if (weights[id]) this.credited.add(weights[id].id)
      }
      return
    }
    for (const id of nowCompleted) {
      if (this.completed.has(id)) continue
      this.completed.add(id)
      const milestone = weights[id]
      if (milestone && !this.credited.has(milestone.id)) {
        this.credited.add(milestone.id)
        this.add(milestone.weight, { kind: 'milestone', source: 'advancement', advancement: id, ...milestone })
      }
    }
  }

  observe(inventory: Inventory, now = Date.now()) {
    // Vanilla has no dedicated obtain-ender-pearl advancement.
    if ((inventory.ender_pearl ?? 0) > 0 && !this.credited.has('ender_pearl')) {
      this.credited.add('ender_pearl')
      this.add(0.10, { kind: 'milestone', source: 'inventory', id: 'ender_pearl', weight: 0.10 })
    }
    if (this.pendingDeath) {
      for (const [item, count] of Object.entries(this.pendingDeath.before)) {
        this.pendingDeath.recovered[item] = Math.max(this.pendingDeath.recovered[item] ?? 0, Math.min(count, inventory[item] ?? 0))
      }
      if (now >= this.pendingDeath.deadline) this.settleDeath('recovery_budget')
    }
  }

  death(inventory: Inventory, dimension: string, position: Position, now = Date.now()) {
    if (this.pendingDeath) this.settleDeath('next_death')
    this.deaths++
    this.add(-0.05, { kind: 'death', component: 'base', death: this.deaths, reward: -0.05 })
    this.pendingDeath = { deadline: now + 300_000, dimension, position: { ...position }, before: { ...inventory }, recovered: {} }
  }

  settleDeath(reason: string) {
    const pending = this.pendingDeath
    if (!pending) return
    let loss = 0
    const lost: Inventory = {}
    for (const [item, unit] of Object.entries(strategicValue)) {
      const count = Math.max(0, (pending.before[item] ?? 0) - (pending.recovered[item] ?? 0))
      if (count) { lost[item] = count; loss += count * unit }
    }
    loss = Math.min(0.25, loss)
    if (loss > 0) this.add(-loss, { kind: 'death', component: 'unrecovered_items', death: this.deaths,
      reason, reward: -loss, lost, death_dimension: pending.dimension, death_position: pending.position })
    this.pendingDeath = null
  }

  snapshot(finalize = false) {
    if (finalize) this.settleDeath('rollout_end')
    const result = { reward: this.unread, total_reward: this.total, deaths: this.deaths,
      completed: [...this.credited], events: this.events.splice(0),
      recovery: this.pendingDeath ? { death: this.deaths, dimension: this.pendingDeath.dimension,
        position: this.pendingDeath.position, seconds_remaining: Math.max(0, (this.pendingDeath.deadline-Date.now())/1000) } : null }
    this.unread = 0
    return result
  }
}
