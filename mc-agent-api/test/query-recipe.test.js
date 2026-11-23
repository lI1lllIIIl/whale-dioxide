'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const { dispatch } = require('../src/dispatch')

function makeSession (counts = {}) {
  const itemsByName = {
    oak_log: { id: 1, name: 'oak_log' },
    oak_planks: { id: 2, name: 'oak_planks' },
    crafting_table: { id: 3, name: 'crafting_table' },
    stick: { id: 4, name: 'stick' },
    iron_ingot: { id: 5, name: 'iron_ingot' },
    iron_pickaxe: { id: 6, name: 'iron_pickaxe' },
  }
  const items = Object.fromEntries(Object.values(itemsByName).map(it => [it.id, it]))
  const recipeMap = {
    2: [{ result: { id: 2, count: 4 }, requiresTable: false, ingredients: [{ id: 1, count: 1, metadata: null }] }],
    3: [{ result: { id: 3, count: 1 }, requiresTable: false, inShape: [[{ id: 2, count: 1 }, { id: 2, count: 1 }], [{ id: 2, count: 1 }, { id: 2, count: 1 }]] }],
    6: [{ result: { id: 6, count: 1 }, requiresTable: true, inShape: [[{ id: 5, count: 1 }, { id: 5, count: 1 }, { id: 5, count: 1 }], [{ id: -1 }, { id: 4, count: 1 }, { id: -1 }], [{ id: -1 }, { id: 4, count: 1 }, { id: -1 }]] }],
  }
  return {
    alive: true,
    busy: { name: 'move_to', t: Date.now() },
    worldReady: true,
    readiness: { guardsWorld: false, isReady: () => true },
    isReady: () => true,
    log: () => {},
    mcData: { itemsByName, items },
    bot: {
      version: '1.21.11',
      entity: { position: { x: 0, y: 64, z: 0 } },
      world: {},
      blockAt: () => null,
      inventory: {
        count: (id) => counts[items[id]?.name] || 0,
      },
      recipesAll: (id) => recipeMap[id] || [],
    },
  }
}

test('query_recipe is read-only and reports exact ingredients, shortfall, and table requirement', async () => {
  const s = makeSession({ oak_log: 2, iron_ingot: 2, stick: 2 })
  const rPlanks = await dispatch(s, 'query_recipe', { item: 'minecraft:oak_planks', count: 4 })
  assert.equal(rPlanks.status, 200)
  assert.equal(rPlanks.body.ok, true)
  assert.equal(rPlanks.body.result.recipes[0].materials_sufficient, true)
  assert.equal(rPlanks.body.result.recipes[0].output_count, 4)

  const rTable = await dispatch(s, 'query_recipe', { item: 'crafting_table', count: 1 })
  assert.equal(rTable.status, 200)
  assert.equal(rTable.body.ok, true)
  assert.equal(rTable.body.result.recipes[0].materials_sufficient, false)
  assert.deepEqual(rTable.body.result.recipes[0].ingredients[0], {
    item: 'oak_planks', metadata: null, per_recipe: 4, required: 4, available: 0, missing: 4,
  })

  const rPick = await dispatch(s, 'query_recipe', { item: 'iron_pickaxe', count: 1 })
  assert.equal(rPick.body.ok, true)
  assert.equal(rPick.body.result.recipes[0].requires_table, true)
  assert.equal(rPick.body.result.recipes[0].materials_sufficient, false)
})

test('query_recipe returns recoverable unknown_item instead of 404 unknown_api', async () => {
  const s = makeSession()
  const r = await dispatch(s, 'query_recipe', { item: 'nonexistent_widget', count: 1 })
  assert.equal(r.status, 200)
  assert.equal(r.body.ok, false)
  assert.equal(r.body.error.code, 'unknown_item')
})
