/** Adjust only the disposable level clone for vanilla's first server tick. */
import fs from 'node:fs/promises'
import zlib from 'node:zlib'
import nbt from 'prismarine-nbt'

const file = process.argv[2]
const { parsed } = await nbt.parse(await fs.readFile(file))
const data = parsed.value.Data.value
const rules = data.game_rules.value
const temporaryRules = ['minecraft:advance_time', 'minecraft:advance_weather']
const original = Object.fromEntries(temporaryRules.map(name => [name, Boolean(rules[name].value)]))
for (const name of temporaryRules) rules[name].value = 0
// Level time increments once on startup. Daylight and weather are held by
// their native game rules until the restored world has been verified.
data.Time.value -= 1n
await fs.writeFile(file, zlib.gzipSync(nbt.writeUncompressed(parsed, 'big')))
console.log(JSON.stringify(original))
