export type Position = { x: number; y: number; z: number }
export type Inventory = Record<string, number>
export type ItemStack = {
  name: string; count: number; item_key: string
  durability: { maximum: number; used: number | null; remaining: number | null } | null
  enchants: { name: string; level: number }[]
}
export type ItemSlot = { slot: number; item: ItemStack | null }
export type InventoryView = {
  inventory_slots: ItemSlot[]; hotbar_slots: ItemSlot[]; empty_inventory_slots: number[]
  held_slot: number; cursor_item: ItemStack | null
}
export type HandoffRequest = {
  reason: 'missing_resources' | 'path_blocked' | 'tool_unusable' | 'inventory_blocked' | 'unsafe' | 'unsupported' | 'budget' | 'other'
  progress: string; attempts: string; blocker: string; requested_help: string
}
export type HandoffPacket = { actor_report: HandoffRequest; observation: WorldState; recent_tool_results: ToolResult[] }
export type WorldState = {
  connected: boolean
  observed_at: string
  tick: number
  version: string
  dimension: string
  position: Position
  health: number
  food: number
  inventory: Inventory
  held_item: string | null
  inventory_slots?: ItemSlot[]
  hotbar_slots?: ItemSlot[]
  empty_inventory_slots?: number[]
  held_slot?: number
  cursor_item?: ItemStack | null
  time_of_day: number
  known_blocks: { name: string; position: Position; observed_at: string }[]
  nearby_entities: { id: number; name: string; position: Position; category?: string; attackable?: boolean; username?: string }[]
}
export type Log = (type: string, data: unknown) => void
export type GamePort = {
  signal: AbortSignal
  actionSignal?(): AbortSignal
  waitUntilReady?(signal: AbortSignal): Promise<void>
  globalProgress?(finalize?: boolean): unknown
  observe(): WorldState
  navigationProbe?(): unknown
  recoverNavigation?(mode: 'shore' | 'backtrack', target: Position | null, signal: AbortSignal): Promise<unknown>
  findBlocks(block: string, radius: number, limit: number): unknown
  navigate(position: Position, range: number, signal: AbortSignal): Promise<unknown>
  collect(block: string, count: number, radius: number, signal: AbortSignal): Promise<unknown>
  craft(item: string, count: number, table: Position | null, signal: AbortSignal): Promise<unknown>
  place(item: string, reference: Position, face: string, signal: AbortSignal): Promise<unknown>
  equip(item: string, slot: string, signal: AbortSignal): Promise<unknown>
  interact(position: Position, signal: AbortSignal): Promise<unknown>
  placeNearby?(item: string, signal: AbortSignal): Promise<unknown>
  smelt?(item: string, fuel: string, count: number, furnace: Position, signal: AbortSignal): Promise<unknown>
  attackEntity?(id: number, leash: number, minHealth: number, signal: AbortSignal): Promise<unknown>
  rangedAttack?(id: number, weapon: 'bow' | 'crossbow', shots: number, range: number, minHealth: number, signal: AbortSignal): Promise<unknown>
  inspectInventory?(): InventoryView
  moveInventoryItem?(source: number, target: number, count: number, key: string, signal: AbortSignal): Promise<unknown>
  swapInventorySlots?(source: number, target: number, sourceKey: string, targetKey: string | null, signal: AbortSignal): Promise<unknown>
  equipInventoryItem?(source: number, destination: string, key: string, signal: AbortSignal): Promise<unknown>
  inspectContainer?(position: Position, signal: AbortSignal): Promise<unknown>
  transferContainerItem?(position: Position, direction: 'deposit' | 'withdraw', source: number, count: number, key: string, signal: AbortSignal): Promise<unknown>
  stop(): void
  disconnect(): void
}
export type ToolResult = {
  call_id: string
  tool: string
  status: 'succeeded' | 'failed' | 'cancelled' | 'timed_out'
  started_at: string
  elapsed_ms: number
  data?: unknown
  error?: { code: string; message: string; details?: unknown }
}
export type Schema = {
  type: string | string[]
  description?: string
  properties?: Record<string, Schema>
  required?: string[]
  additionalProperties?: false
  enum?: unknown[]
  minimum?: number
  maximum?: number
  minLength?: number
  maxLength?: number
}
export type ToolSpec = { name: string; description: string; parameters: Schema }
export type ToolCall = { id: string; type: 'function'; function: { name: string; arguments: string } }
export type Message = {
  role: 'system' | 'user' | 'assistant' | 'tool'
  content: string | null
  tool_calls?: ToolCall[]
  tool_call_id?: string
}
export type ModelReply = { message: Message; usage: unknown; resolved_model?: string; response_id?: string }
export type ModelPort = {
  complete(messages: Message[], tools: ToolSpec[], signal: AbortSignal): Promise<ModelReply>
}
