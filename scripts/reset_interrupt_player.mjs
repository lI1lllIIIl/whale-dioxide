/** Restore exact initial state in the offline player's own NBT file. */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { fileURLToPath } from 'node:url'
import nbt from 'prismarine-nbt'

export function offlineUUID(username) {
  const bytes = crypto.createHash('md5').update('OfflinePlayer:' + username).digest()
  bytes[6] = (bytes[6] & 0x0f) | 0x30
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = bytes.toString('hex')
  return `${hex.slice(0,8)}-${hex.slice(8,12)}-${hex.slice(12,16)}-${hex.slice(16,20)}-${hex.slice(20)}`
}

export function resetPlayer(parsed, initial) {
  if (!Number.isFinite(initial.health) || initial.health < 1 || initial.health > 20 ||
      !Number.isInteger(initial.food) || initial.food < 0 || initial.food > 20 ||
      !Number.isFinite(initial.saturation) || initial.saturation < 0 || initial.saturation > 20 ||
      Object.values(initial.position).some(n => !Number.isFinite(n)) ||
      initial.xp_level !== 0 || initial.selected_slot !== 0) throw Error('Invalid initial state')
  const v = parsed.value
  const tag = (key, type, value) => { v[key] = { type, value } }
  tag('Health', 'float', initial.health)
  tag('foodLevel', 'int', initial.food)
  tag('foodSaturationLevel', 'float', initial.saturation)
  tag('foodExhaustionLevel', 'float', 0)
  tag('foodTickTimer', 'int', 0)
  tag('XpLevel', 'int', 0); tag('XpP', 'float', 0); tag('XpTotal', 'int', 0)
  tag('SelectedItemSlot', 'int', 0)
  tag('Pos', 'list', { type:'double', value:['x','y','z'].map(k => initial.position[k]) })
  tag('Rotation', 'list', { type:'float', value:[initial.yaw, initial.pitch] })
  tag('Motion', 'list', { type:'double', value:[0,0,0] })
  tag('Dimension', 'string', 'minecraft:overworld')
  tag('AbsorptionAmount', 'float', 0)
  tag('FallDistance', 'float', 0); tag('Fire', 'short', -20); tag('Air', 'short', 300)
  tag('DeathTime', 'short', 0); tag('HurtTime', 'short', 0); tag('HurtByTimestamp', 'int', 0)
  tag('OnGround', 'byte', 1); tag('playerGameType', 'int', 0)
  tag('ActiveEffects', 'list', { type:'compound', value:[] })
  tag('active_effects', 'list', { type:'compound', value:[] })
  const items = Object.entries(initial.inventory)
  if (items.length > 9 || items.some(([name,count]) => !/^[a-z0-9_]+$/.test(name) || !Number.isInteger(count) || count < 1 || count > 64)) throw Error('Invalid inventory')
  tag('Inventory', 'list', { type:'compound', value:items.map(([name,count], slot) => ({
    Slot:{type:'byte',value:slot}, id:{type:'string',value:'minecraft:'+name}, Count:{type:'byte',value:count},
  })) })
  return parsed
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [server, username] = process.argv.slice(2)
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'runs') + path.sep
  if (!server || !path.resolve(server).startsWith(root) || !/^AIMCI[0-9]{2}$/.test(username)) throw Error('Use an owned interrupt worker under runs/')
  const initial = JSON.parse(fs.readFileSync(0, 'utf8'))
  const file = path.join(server, 'world/playerdata', offlineUUID(username)+'.dat')
  const parsed = (await nbt.parse(fs.readFileSync(file))).parsed
  const data = zlib.gzipSync(nbt.writeUncompressed(resetPlayer(parsed, initial), 'big'))
  const temporary = file+'.interrupt-tmp'
  fs.writeFileSync(temporary, data, { flag:'wx' }); fs.renameSync(temporary, file)
  console.log(JSON.stringify({ reset:true, player_uuid:offlineUUID(username), sha256:crypto.createHash('sha256').update(data).digest('hex') }))
}
