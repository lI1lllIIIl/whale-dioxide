import { readdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { spawnSync } from 'node:child_process'

const root = fileURLToPath(new URL('../', import.meta.url))
function files(directory) {
  return readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
    const path = resolve(directory, entry.name)
    return entry.isDirectory() ? files(path) : /\.(ts|mjs)$/.test(entry.name) ? [path] : []
  })
}
for (const path of [...files(resolve(root, 'src')), ...files(resolve(root, 'tests')), resolve(root, 'scripts/check.mjs')]) {
  const result = spawnSync(process.execPath, ['--check', path], { stdio: 'inherit' })
  if (result.status !== 0) process.exit(result.status ?? 1)
}
console.log('Native TypeScript syntax checks passed. This does not replace tsc type checking.')
