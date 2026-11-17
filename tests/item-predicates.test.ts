import assert from 'node:assert/strict'
import { componentView, ItemTags } from '../src/environment/item-components.ts'

const registry: any = { version: { minecraftVersion: '1.21.11' }, items: { 1: { name: 'oak_log' }, 2: { name: 'birch_log' } },
  enchantments: { 0: { name: 'efficiency' } } }
const tags = new ItemTags()
assert.equal(tags.items, null)
tags.update({ tags: [{ tagType: 'minecraft:item', tags: [{ tagName: 'minecraft:logs', entries: [1, 2] }] }] }, registry)
assert.deepEqual(tags.items, { 'minecraft:logs': ['minecraft:oak_log','minecraft:birch_log'] })
assert.deepEqual(tags.visibleItems(new Set(['minecraft:oak_log'])), { 'minecraft:logs': ['minecraft:oak_log'] })
assert.deepEqual(tags.visibleItems(new Set()), { 'minecraft:logs': [] })
const item: any = { name: 'diamond_pickaxe', components: [{ type: 'damage', data: 51 },
  { type: 'enchantments', data: { enchantments: [{ id: 0, level: 2 }] } }], removedComponents: ['repair_cost'] }
const view = componentView(item, registry)
assert.equal(view.components?.['minecraft:max_damage'], 1561)
assert.equal(view.components?.['minecraft:damage'], 51)
assert.deepEqual(view.components?.['minecraft:enchantments'], { 'minecraft:efficiency': 2 })
assert(!view.component_presence?.includes('minecraft:repair_cost'))
assert.equal(view.components_complete, true)
assert(!('known_components' in view))
item.components.push({ type: 'tool', data: { invalid_wire_not_native_json: true } })
const partial = componentView(item, registry)
assert(partial.component_presence?.includes('minecraft:tool'))
assert(partial.unknown_components?.includes('minecraft:tool'))
assert.deepEqual(componentView(item, { version: { minecraftVersion: '1.20.4' } }), {})
console.log('item predicate component/tag observations passed')
