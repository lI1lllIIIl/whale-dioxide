/** Mock transport, real prismarine items and HTTP serializers; no game connection. */
import { createRequire } from 'node:module'
import { EventEmitter } from 'node:events'
import { inventory, AgentEvents } from '../../src/environment/http-observe.ts'
import { ItemTags } from '../../src/environment/item-components.ts'
const require = createRequire(import.meta.url)
const registry = require('prismarine-registry')('1.21.11')
const Item = require('prismarine-item')(registry)
const bot: any = new EventEmitter()
bot._client = new EventEmitter()
bot.entity = { id: 1, position: { x: -50.512345678, y: 70.123456, z: 9.555555 }, effects: {} }
bot.game = { dimension: 'overworld' }; bot.health = 20; bot.registry = registry; bot.quickBarSlot = 0
bot.inventory = { slots: Array(46).fill(null) }; bot.entities = {}
if (process.argv[2] === 'death') {
  const events = new AgentEvents(); events.attach(bot, () => {})
  bot.emit('death'); console.log(JSON.stringify(events.lastDeath))
} else {
  const count = Number(process.argv[2] ?? 36)
  for (let i = 0; i < count; i++) {
    const item = new Item(registry.itemsByName.oak_log.id, 64)
    item.slot = 9 + i; bot.inventory.slots[9 + i] = item
  }
  const itemTags = new ItemTags()
  itemTags.items = { 'minecraft:logs': ['minecraft:oak_log'] }
  console.log(JSON.stringify(inventory({ bot, itemTags } as any)))
}
