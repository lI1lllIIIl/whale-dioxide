import { readTasks } from './tasks.ts'
import { readConfig } from '../config.ts'
const [environment, tasks] = process.argv.slice(2)
if (!environment || !tasks) throw new Error('Usage: node src/rl/check.ts ENVIRONMENT TASKS')
await readConfig(environment)
const catalogue = await readTasks(tasks)
console.log(`OK RL environment and ${catalogue.tasks.length} task definitions; no game connection`)
