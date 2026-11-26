// Survey natural hazard edges from the saved Overworld, with dry connected starts.
import fs from 'node:fs'
import minecraftData from 'minecraft-data'
import { patch } from './natural_sites.mjs'

const cardinal = [[1,0],[-1,0],[0,1],[0,-1]]
const air = new Set(['air','cave_air','void_air','short_grass','grass','tall_grass','fern'])
const data = minecraftData('1.20.4')
const hazards = ['cliff','water','lava']
const index = p => p.join(',')
const position = ([x,y,z]) => [x+.5,y,z+.5].join(' ')
const distance = (a,b) => Math.hypot(...a.map((x,i) => x-b[i]))

function survey(anchor, root) {
  const { block, height } = patch(anchor, root)
  const [ax,az] = anchor.center
  const candidates = Object.fromEntries(hazards.map(name => [name, []]))
  function stand(x,y,z) {
    const floor = block(x,y-1,z)
    return data.blocksByName[floor]?.boundingBox === 'block'
      && !/leaves|log|fence|wall|slab|stairs|cactus|magma|campfire|powder_snow|ice/.test(floor)
      && air.has(block(x,y,z)) && air.has(block(x,y+1,z))
  }
  function routes(start) {
    const queue = [[start]]
    const seen = new Set([index(start)])
    for (const route of queue) {
      const [x,y,z] = route.at(-1)
      if (route.length >= 8) continue
      for (const [dx,dz] of cardinal) {
        for (const step of [0,1,-1]) {
          const cell = [x+dx,y+step,z+dz]
          if (!stand(...cell)) continue
          if (step === 1 && !air.has(block(x,y+2,z))) continue
          if (step === -1 && !air.has(block(cell[0],y+1,cell[2]))) continue
          const k = index(cell)
          if (!seen.has(k)) {
            seen.add(k)
            queue.push([...route,cell])
          }
          break
        }
      }
    }
    return queue
  }
  function evidence(start, dx, dz, name) {
    const [x,y,z] = start
    const u = x+dx, w = z+dz
    if (!air.has(block(u,y+1,w))) return null
    if (name === 'cliff') {
      if (!Array.from({length:7},(_,i) => block(u,y-i,w)).every(b => air.has(b))) return null
      for (let v=y-7;v>=Math.max(-63,y-32);v--) {
        const floor = block(u,v,w)
        if (air.has(floor)) continue
        return data.blocksByName[floor]?.boundingBox === 'block' && floor !== 'water' && floor !== 'lava'
          ? { xyz:[u,v+1,w], drop_blocks:y-v-1, landing_floor:floor } : null
      }
      return null
    }
    if (!air.has(block(u,y,w)) && block(u,y,w)!==name) return null
    const wet = [y,y-1].find(v => block(u,v,w)===name)
    if (wet === undefined) return null
    if (name==='water' && block(u,wet-1,w)!=='water') return null
    return { xyz:[u,wet,w], depth_at_least:name==='water' ? 2 : 1 }
  }
  function submit(start, dx, dz, name, witness) {
    const [x,y,z] = start
    const traversable = routes(start)
    const escape = traversable
      .filter(route => route.length>=4 && distance(start,route.at(-1))>=3
        && (route[1][0]-x)*dx+(route[1][2]-z)*dz<0)
      .sort((a,b) => distance(b.at(-1),witness.xyz)-distance(a.at(-1),witness.xyz))[0]
    if (!escape) return
    const opening = traversable
      .filter(route => distance(start,route.at(-1))>=2.5 && distance(start,route.at(-1))<=6)
      .map(route => route.at(-1))
      .filter(([u,v,w]) => distance([u,v,w],witness.xyz)>=2.5
        && cardinal.every(([a,b]) => air.has(block(u+a,v,w+b)) && air.has(block(u+a,v+1,w+b))))
      .sort((a,b) => distance(a,start)-distance(b,start))
    if (!opening.length) return
    const kind = height(x,z)-y > 8 ? 'cave' : 'surface'
    candidates[name].push({
      id:[anchor.split,name,...start].join('_'), split:anchor.split, zone:anchor.zone,
      kind,feature:name, xyz:start, player:position(start), mobs:opening.slice(0,6).map(position),
      floor:block(x,y-1,z), hazard:{type:name,direction:[dx,dz],...witness},
      dry_escape_route:escape,
    })
  }
  for (let x=ax-49;x<=ax+49;x++) for (let z=az-49;z<=az+49;z++) {
    const y = height(x,z)
    if (y === -1000) continue
    for (let v=y-2;v<=y;v++) {
      if (!stand(x,v,z)) continue
      for (const [dx,dz] of cardinal) {
        for (const type of ['cliff','water']) {
          const found=evidence([x,v,z],dx,dz,type)
          if (found) submit([x,v,z],dx,dz,type,found)
        }
      }
    }
    for (let v=-61;v<=y+1;v++) {
      if (block(x,v,z)!=='lava' || block(x,v+1,z)==='lava') continue
      for (const [dx,dz] of cardinal) for (const h of [v,v+1]) {
        const start=[x-dx,h,z-dz]
        if (!stand(...start)) continue
        const found=evidence(start,dx,dz,'lava')
        if (found) submit(start,dx,dz,'lava',found)
      }
    }
  }
  return candidates
}

const [root, anchorsPath, output] = process.argv.slice(2)
const anchors = JSON.parse(fs.readFileSync(anchorsPath))
const surveyed = anchors.map(anchor => ({anchor,candidates:survey(anchor,root)}))
const selected = []
for (const group of surveyed) {
  const {anchor,candidates} = group
  for (const name of hazards) {
    let count = 0
    for (const site of candidates[name]) {
      if (selected.some(p => p.split===site.split && p.feature===name && distance(p.xyz,site.xyz)<12)) continue
      selected.push(site)
      if (++count === 3) break
    }
  }
  console.log(anchor.zone, anchor.feature, Object.fromEntries(hazards.map(k => [k,candidates[k].length])))
}
fs.writeFileSync(output, JSON.stringify(selected,null,2)+'\n')
