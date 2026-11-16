import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { test } from 'node:test'
import type { Bot } from 'mineflayer'
import { queryRecipe } from '../src/environment/http-recipes.ts'

const require = createRequire(import.meta.url)

function fixture(inventory: Record<string, number>, version = '1.21.11') {
  const registry = require('minecraft-data')(version)
  const { Recipe } = require('prismarine-recipe')(registry)
  const forbidden = () => { throw new Error('Recipe lookup must not perform a game action') }
  const bot = { registry, version,
    recipesAll: (id: number, metadata: number | null, table: boolean) => {
      assert.equal(table, true) // Include table recipes even without a placed table.
      return Recipe.find(id, metadata)
    },
    inventory: { count: (id: number) => inventory[registry.items[id].name] ?? 0 },
    craft: forbidden, findBlock: forbidden, openBlock: forbidden, clickWindow: forbidden,
    pathfinder: { goto: forbidden },
  } as unknown as Bot
  return { bot, inventory }
}

test('recipe query rounds output batches and uses current materials, not existing output holdings', () => {
  for (const version of ['1.20.4', '1.21.11']) {
    const { bot, inventory } = fixture({ oak_planks: 3, stick: 20 }, version)
    const before = structuredClone(inventory)
    const result = queryRecipe(bot, { item: 'minecraft:stick', count: 5 })
    const recipe = result.recipes[0]
    assert.equal(result.minecraft_version, version)
    assert.equal(result.item, 'stick')
    assert.equal(recipe.output_count, 4)
    assert.equal(recipe.repetitions, 2)
    assert.equal(recipe.total_net_output, 8)
    assert.equal(recipe.requires_table, false)
    assert.deepEqual(recipe.ingredients, [{ item: 'oak_planks', metadata: null, per_recipe: 2,
      required: 4, available: 3, missing: 1 }])
    assert.equal(recipe.materials_sufficient, false)
    inventory.oak_planks = 4
    assert.equal(queryRecipe(bot, { item: 'stick', count: 5 }).recipes[0].materials_sufficient, true)
    inventory.oak_planks = 3
    assert.deepEqual(inventory, before)
  }
})

test('recipe query keeps material alternatives separate and reports table requirements without visiting one', () => {
  const { bot } = fixture({ blackstone: 3, stick: 2 })
  const result = queryRecipe(bot, { item: 'stone_pickaxe', count: 1 })
  assert.equal(result.total_recipes, 3)
  assert.deepEqual(result.recipes.map(recipe => recipe.ingredients.find(i => i.item !== 'stick')?.item).sort(),
    ['blackstone', 'cobbled_deepslate', 'cobblestone'])
  assert.equal(result.recipes[0].materials_sufficient, true)
  assert.equal(result.recipes[0].requires_table, true)
  assert.equal(result.recipes[1].materials_sufficient, false)
})

test('recipe query retains the seed template and reports net gains for duplication recipes', () => {
  const { bot } = fixture({ netherite_upgrade_smithing_template: 1, diamond: 21, netherrack: 3 })
  const recipe = queryRecipe(bot, { item: 'netherite_upgrade_smithing_template', count: 3 }).recipes[0]
  assert.equal(recipe.output_count, 2)
  assert.equal(recipe.net_output_count, 1)
  assert.equal(recipe.repetitions, 3)
  assert.equal(recipe.total_net_output, 3)
  assert.equal(recipe.ingredients.find(i => i.item === 'netherite_upgrade_smithing_template')?.required, 1)
  assert.equal(recipe.ingredients.find(i => i.item === 'diamond')?.required, 21)
  assert.equal(recipe.materials_sufficient, true)
})

test('recipe query distinguishes unknown items from known items with no crafting recipe', () => {
  const { bot } = fixture({})
  assert.throws(() => queryRecipe(bot, { item: 'not_an_item', count: 1 }), { code: 'unknown_item' })
  const result = queryRecipe(bot, { item: 'cobblestone', count: 1 })
  assert.equal(result.total_recipes, 0)
  assert.deepEqual(result.recipes, [])
  assert.equal(result.next_offset, null)
  for (const count of [0, -1, 1.5, 65, '1']) {
    assert.throws(() => queryRecipe(bot, { item: 'stick', count }), { code: 'bad_args' })
  }
})

test('recipe query pages alternatives without losing or duplicating variants', () => {
  const { bot } = fixture({})
  const all = queryRecipe(bot, { item: 'wooden_pickaxe', count: 1, limit: 32 })
  const recipes: typeof all.recipes = []
  let offset: number | null = 0
  while (offset !== null) {
    const page = queryRecipe(bot, { item: 'wooden_pickaxe', count: 1, limit: 2, offset })
    assert.ok(page.recipes.length <= 2)
    recipes.push(...page.recipes)
    offset = page.next_offset
  }
  assert.deepEqual(recipes, all.recipes)
  assert.equal(recipes.length, all.total_recipes)
  assert.deepEqual(queryRecipe(bot, { item: 'wooden_pickaxe', offset: 999 }).recipes, [])
})
