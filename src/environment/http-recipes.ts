import type { Bot } from 'mineflayer'
import type { Recipe } from 'prismarine-recipe'
import { ActionError } from '../runtime/errors.ts'
import { name, number, registryName, type Body } from './http-values.ts'

/** Read the same crafting registry as craft(), without opening a window or moving. */
export function queryRecipe(bot: Bot, body: Body) {
  const itemName = registryName(name(body.item, 'item'))
  const count = number(body.count ?? 1, 'count', 1, 64)
  const limit = number(body.limit ?? 8, 'limit', 1, 32)
  const offset = number(body.offset ?? 0, 'offset', 0, Number.MAX_SAFE_INTEGER)
  const item = bot.registry.itemsByName[itemName]
  if (!item) throw new ActionError('unknown_item', `Unknown item: ${itemName}`)

  const variants = bot.recipesAll(item.id, null, true).map(recipe => {
    const inputs = recipeInputs(recipe)
    const reusedOutput = inputs.filter(input => input.id === item.id).reduce((sum, input) => sum + input.per_recipe, 0)
    const netOutput = recipe.result.count - reusedOutput
    const repetitions = Math.ceil(count / netOutput)
    // Read gross inputs, not net inventory deltas: returned containers and
    // ingredients also appearing in the output are still required to craft.
    const ingredients = inputs.map(input => {
      const returned = (recipe.outShape?.flat() ?? []).filter(output => output.id === input.id &&
        (input.metadata === null || output.metadata === input.metadata)).reduce((sum, output) => sum + output.count, 0) +
        (input.id === recipe.result.id ? recipe.result.count : 0)
      const required = input.per_recipe + Math.max(0, input.per_recipe - returned) * (repetitions - 1)
      const available = bot.inventory.count(input.id, input.metadata)
      return { item: bot.registry.items[input.id].name, metadata: input.metadata,
        per_recipe: input.per_recipe, required, available, missing: Math.max(0, required - available) }
    })
    return { output_count: recipe.result.count, net_output_count: netOutput,
      repetitions, total_output: repetitions * recipe.result.count, total_net_output: repetitions * netOutput,
      requires_table: recipe.requiresTable, ingredients,
      materials_sufficient: ingredients.every(input => input.missing === 0) }
  })
  // Multiple registry entries can describe the same material requirements.
  const unique = [...new Map(variants.map(recipe => [JSON.stringify(recipe), recipe])).values()]
  const missing = (recipe: typeof unique[number]) => recipe.ingredients.reduce((sum, input) => sum + input.missing, 0)
  unique.sort((a, b) => missing(a) - missing(b) || Number(a.requires_table) - Number(b.requires_table))
  const recipes = unique.slice(offset, offset + limit)
  return { item: itemName, requested_count: count, count_semantics: 'new_output_items',
    source: 'client_crafting_registry', minecraft_version: bot.version,
    total_recipes: unique.length, offset,
    next_offset: offset + recipes.length < unique.length ? offset + recipes.length : null, recipes }
}

function recipeInputs(recipe: Recipe) {
  const inputs = new Map<string, { id: number; metadata: number | null; per_recipe: number }>()
  for (const input of recipe.inShape?.flat() ?? recipe.ingredients ?? []) {
    if (input.id < 0) continue
    const metadata = input.metadata ?? null
    const key = `${input.id}:${metadata}`
    const current = inputs.get(key) ?? { id: input.id, metadata, per_recipe: 0 }
    current.per_recipe += Math.abs(input.count)
    inputs.set(key, current)
  }
  return [...inputs.values()].sort((a, b) => a.id - b.id || (a.metadata ?? -1) - (b.metadata ?? -1))
}
