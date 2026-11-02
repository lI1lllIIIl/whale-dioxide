// JSONL stdio bridge. Starting this process alone never starts Minecraft or connects a bot.
import { createInterface } from 'node:readline'
import { readConfig } from '../config.ts'
import { readTasks, effectiveTask, parseTasks, type Task } from './tasks.ts'
import { isStage1, stage1Tools } from './stage1.ts'
import { Episode } from './episode.ts'
import { toolSpecs } from '../tools.ts'
import { failure } from '../runtime/errors.ts'
import type { GamePort } from '../contracts.ts'

const [configFile, tasksFile] = process.argv.slice(2)
if (!configFile || !tasksFile) throw new Error('Usage: node src/rl/worker.ts CONFIG TASKS')
const config = await readConfig(configFile)
const catalogue = await readTasks(tasksFile)
const tools = catalogue.tasks.every(isStage1) ? stage1Tools(toolSpecs) : toolSpecs
if (catalogue.tasks.some(isStage1) && !catalogue.tasks.every(isStage1)) throw new Error('Do not mix phase-one and legacy task interfaces')
let episode: Episode | null = null
let connecting: GamePort | null = null
let preparedTask: Task | null = null
const shutdown = new AbortController()
const log = (type: string, data: unknown) => process.stderr.write(JSON.stringify({ type, data }) + '\n')
// Third-party diagnostic output must not corrupt the RPC channel.
console.log = (...args) => { process.stderr.write(args.join(' ') + '\n') }
async function begin() {
  if (!connecting || !preparedTask || episode) throw new Error('No prepared scenario')
  const game = connecting as import('../environment/mineflayer.ts').MineflayerGame
  await game.refreshInventory()
  for (const name of ['oak_log', 'birch_log', 'stone', 'coal_ore', 'iron_ore', 'crafting_table', 'furnace', 'chest', 'barrel', 'gold_block']) game.findBlocks(name, config.observation.radius, 2)
  episode = new Episode(game, preparedTask, config, log); connecting = null; preparedTask = null
  return { observation: episode.observation(), task: episode.task, tools }
}
async function request(message: any) {
  switch (message.method) {
    case 'spec': return { tools, tasks: catalogue.tasks }
    case 'connect': {
      if (episode || connecting) throw new Error('Close previous episode before reset')
      let task = catalogue.tasks.find(task => task.id === message.task_id)
      if (!task) throw new Error('Unknown task')
      if (message.task_override !== undefined) {
        const replacement = parseTasks({ schema_version: 2, tasks: [message.task_override] }).tasks[0]
        if (!isStage1(task) || replacement.id !== task.id || replacement.scenario !== task.scenario ||
            JSON.stringify(replacement.fixtures) !== JSON.stringify(task.fixtures)) throw new Error('Invalid generated task override')
        task = replacement
      } else if (isStage1(task)) throw new Error('Phase-one tasks require a generated instance')
      const { MineflayerGame } = await import('../environment/mineflayer.ts')
      connecting = await MineflayerGame.connect(config, log, shutdown.signal)
      if (task.scenario) {
        if (!message.defer_start || !['train', 'eval'].includes(message.split)) throw new Error('Actor scenarios require controller setup before begin')
        preparedTask = effectiveTask(task, message.split)
        return { observation: connecting.observe(), task: preparedTask, tools, prepared: true }
      }
      // Deterministic client-state preprocessing, not a whole-world oracle.
      for (const name of ['oak_log', 'birch_log', 'spruce_log', 'jungle_log', 'dark_oak_log', 'acacia_log',
        'stone', 'coal_ore', 'iron_ore', 'crafting_table', 'furnace']) connecting.findBlocks(name, config.observation.radius, 2)
      episode = new Episode(connecting, task, config, log); connecting = null
      return { observation: episode.observation(), task, tools }
    }
    case 'begin': return begin()
    case 'step':
      if (!episode) throw new Error('No active episode')
      return episode.step(message.call_id, message.tool, message.args, message.reject_reason)
    case 'close': episode?.close(); episode = null; connecting?.disconnect(); connecting = null; preparedTask = null; return { closed: true }
    default: throw new Error('Unknown RPC method')
  }
}
const lines = createInterface({ input: process.stdin, crlfDelay: Infinity })
const stop = () => { shutdown.abort(); episode?.close(); connecting?.disconnect(); lines.close() }
process.once('SIGTERM', stop); process.once('SIGINT', stop)
try {
  for await (const line of lines) {
    let message: any
    try {
      if (line.length > 250000) throw new Error('RPC request too large')
      message = JSON.parse(line)
      const result = await request(message)
      process.stdout.write(JSON.stringify({ id: message.id, result }) + '\n')
    } catch (error) { process.stdout.write(JSON.stringify({ id: message?.id ?? null, error: failure(error) }) + '\n') }
  }
} finally { stop() }
