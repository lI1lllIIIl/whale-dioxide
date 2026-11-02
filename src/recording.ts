import { createHash } from 'node:crypto'
import { readFile, rename, writeFile } from 'node:fs/promises'
import { openSync, writeSync, closeSync } from 'node:fs'
import { resolve, sep } from 'node:path'
import type { Config } from './config.ts'
import type { Log } from './contracts.ts'

const hash = (bytes: string | Buffer) => createHash('sha256').update(bytes).digest('hex')
const json = (data: unknown) => JSON.stringify(data, null, 2) + '\n'
const csv = (values: unknown[]) => values.map(value => '"' + String(value ?? '').replaceAll('"', '""') + '"').join(',') + '\n'

export async function openRecord(root: string, directory: string, config: Config) {
  const dir = resolve(directory)
  const manifestPath = resolve(dir, 'manifest.json')
  const manifest = JSON.parse(await readFile(manifestPath, 'utf8'))
  if (manifest.schema_version !== 2 || manifest.status !== 'planned') throw new Error('Use a fresh schema-v2 planned run directory prepared by workspace.py')
  const configBytes = await readFile(resolve(dir, 'config.json'))
  if (hash(configBytes) !== manifest.config_sha256 || JSON.stringify(JSON.parse(configBytes.toString())) !== JSON.stringify(config)) {
    throw new Error('Run configuration does not match its prepared snapshot')
  }
  const snapshot = manifest.workspace_snapshot
  if (hash(await readFile(resolve(dir, snapshot.archive))) !== snapshot.archive_sha256) throw new Error('Workspace source archive checksum mismatch')
  if (hash(await readFile(resolve(dir, 'sources.json'))) !== manifest.sources_sha256) throw new Error('Source catalogue checksum mismatch')
  for (const [name, expected] of Object.entries(snapshot.files_sha256)) {
    const file = resolve(root, name)
    if (!file.startsWith(resolve(root) + sep)) throw new Error('Invalid snapshot source path')
    if (hash(await readFile(file)) !== expected) throw new Error(`Source changed after preparation: ${name}; prepare a new run`)
  }
  const descriptor = openSync(resolve(dir, 'events.jsonl'), 'wx')
  let closed = false
  const log: Log = (type, data) => {
    if (closed) return // Disconnect events may arrive after the episode has been finalized.
    writeSync(descriptor, JSON.stringify({ timestamp: new Date().toISOString(), type, data }) + '\n')
  }
  async function saveManifest() {
    const temporary = manifestPath + '.tmp'
    await writeFile(temporary, json(manifest))
    await rename(temporary, manifestPath)
  }
  manifest.status = 'running'
  manifest.started_at_utc = new Date().toISOString()
  manifest.runtime = { node: process.version, platform: process.platform, game_connection_verified: false }
  await saveManifest()
  return {
    log,
    async finish(status: string, result: Record<string, unknown>, memory: unknown) {
      try {
        log('episode_result', result)
        manifest.status = status
        manifest.finished_at_utc = new Date().toISOString()
        manifest.runtime.game_connection_verified = result.initial_state !== null
        manifest.result = result
        manifest.model_service = result.model_service ?? null
        await saveManifest()
        await writeFile(resolve(dir, 'memory.json'), json(memory))
        await writeFile(resolve(dir, 'result.json'), json(result))
        const header = await readFile(resolve(root, 'templates/episodes.csv'), 'utf8')
        await writeFile(resolve(dir, 'episodes.csv'), header + csv([
          manifest.run_id, config.experiment_id, result.mode, status, result.success,
          result.reason, config.evaluation.fixture_id, config.evaluation.world_seed,
          result.wall_ms, result.tool_calls, result.model_calls, 'events.jsonl', 'result.json',
        ]))
        await writeFile(resolve(dir, 'report.md'), `# 实验记录：${manifest.run_id}\n\n` +
          `状态：${status}；独立评分：${String(result.success)}。\n\n` +
          `结束原因：${String(result.reason)}。本轮为一个 episode，未自动重置服务器世界。\n\n` +
          '完整模型与工具轨迹见 events.jsonl；评分依据和初末状态见 result.json。\n' +
          '源码、配置和来源记录保存在本目录。不要把工具返回成功等同于完整通关。\n')
      } finally { closed = true; closeSync(descriptor) }
    },
  }
}
