// Preflight surveyed spawn positions with the same voxel raycast as the client.
import fs from 'node:fs'
import { createRequire } from 'node:module'
import minecraftData from 'minecraft-data'
import prismarineBlock from 'prismarine-block'
import { Vec3 } from 'vec3'
import { clearSight } from '../../../src/environment/sight.ts'
import { patch } from './natural_sites.mjs'

const require = createRequire(import.meta.url)
const { raycast } = require('prismarine-world/src/worldsync.js').prototype
const version = '1.20.4'
const Block = prismarineBlock(version)
const registry = minecraftData(version)
const names = ['zombie','husk','skeleton','spider','creeper','chicken','pig','cow','sheep']
const [root,input,anchorsFile,optionsFile,output] = process.argv.slice(2)
const sites = JSON.parse(fs.readFileSync(input)).filter(s=>s.split==='train')
const anchors = JSON.parse(fs.readFileSync(anchorsFile))
const options = JSON.parse(fs.readFileSync(optionsFile))
const evidence = {}
const point = text => new Vec3(...text.split(' ').map(Number))
for (const anchor of anchors) {
  const group = sites.filter(s=>s.zone===anchor.zone && s.feature===anchor.feature)
  if (!group.length) continue
  const {blockState} = patch(anchor, root)
  const states = new Map()
  let missing
  const world = {
    raycast,
    getBlock(p) {
      p=p.floored()
      const state=blockState(p.x,p.y,p.z)
      if (!state) {
        missing=true
        return null
      }
      if (!states.has(state)) {
        const type=registry.blocksByName[state.Name.slice(10)]
        states.set(state,Block.fromProperties(type.id,state.Properties ?? {},0))
      }
      return states.get(state)
    },
  }
  for (const site of group) {
    const eye = point(site.player).offset(0,1.62,0)
    const positions = new Set(options[site.id].flat())
    evidence[site.id]=Object.fromEntries([...positions].map(pos=>{
      const feet=point(pos)
      const visible=names.filter(name=>{
        missing=false
        const target=feet.offset(0,registry.entitiesByName[name].height*.85,0)
        return clearSight({world},eye,target) && !missing
      })
      return [pos,visible]
    }))
  }
}
fs.writeFileSync(output,JSON.stringify(evidence)+'\n')
