// Read the saved 1.20.4 chunks and select connected spawn cells in generated terrain.
import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { pathToFileURL } from 'node:url'
import nbt from 'prismarine-nbt'
import minecraftData from 'minecraft-data'

const root = process.argv[2]
const data = minecraftData('1.20.4')
const passable = new Set(['air','cave_air','short_grass','grass','tall_grass','fern'])
const rock = new Set(['stone','deepslate','andesite','diorite','granite','tuff','calcite','dripstone_block'])
const mod = (x,n) => ((x % n) + n) % n
const key = (x,z) => x+','+z
const pos = ([x,y,z]) => [x+.5,y,z+.5].join(' ')
function unpack(words,bits,index) {
  const per = Math.floor(64/bits)
  return Number((BigInt(words[Math.floor(index/per)]) >> BigInt((index%per)*bits)) & ((1n<<BigInt(bits))-1n))
}
export function patch(anchor, worldRoot = root) {
  const chunks = new Map(), regions = new Map(), pieces = [], [ax,az] = anchor.center
  for (let cx=Math.floor((ax-60)/16);cx<=Math.floor((ax+60)/16);cx++) {
    for (let cz=Math.floor((az-60)/16);cz<=Math.floor((az+60)/16);cz++) {
      const file=path.join(worldRoot,'survey/server/world/region',`r.${Math.floor(cx/32)}.${Math.floor(cz/32)}.mca`)
      if (!fs.existsSync(file)) continue
      if (!regions.has(file)) regions.set(file,fs.readFileSync(file))
      const bytes=regions.get(file), offset=bytes.readUIntBE(4*(mod(cx,32)+32*mod(cz,32)),3)*4096
      if (!offset) continue
      const size=bytes.readUInt32BE(offset)
      if (bytes[offset+4]!==2) throw Error('Expected zlib Anvil chunk: '+file)
      const ch=nbt.simplify(nbt.parseUncompressed(zlib.inflateSync(bytes.subarray(offset+5,offset+4+size))))
      if (ch.Status!=='minecraft:full') continue
      const sections=new Map()
      for (const sec of ch.sections) {
        const state=sec.block_states
        if (state) sections.set(sec.Y,{palette:state.palette,names:state.palette.map(p=>p.Name.slice(10)),bits:Math.max(4,Math.ceil(Math.log2(state.palette.length))),words:state.data})
      }
      chunks.set(key(cx,cz),{sections,height:ch.Heightmaps.WORLD_SURFACE})
      for (const [id,start] of Object.entries(ch.structures?.starts ?? {})) {
        if (start.id==='INVALID') continue
        for (const child of start.Children ?? []) {
          pieces.push({structure:id,piece:child.pool_element?.location ?? child.id,box:child.BB,start:[cx,cz]})
        }
      }
    }
  }
  function column(x,z) {return chunks.get(key(Math.floor(x/16),Math.floor(z/16)))}
  function block(x,y,z) {
    const s=column(x,z)?.sections.get(Math.floor(y/16))
    if (!s) return null
    return s.names[s.words ? unpack(s.words,s.bits,mod(y,16)*256+mod(z,16)*16+mod(x,16)) : 0]
  }
  function blockState(x,y,z) {
    const s=column(x,z)?.sections.get(Math.floor(y/16))
    if (!s) return null
    const i=s.words ? unpack(s.words,s.bits,mod(y,16)*256+mod(z,16)*16+mod(x,16)) : 0
    return s.palette[i]
  }
  function height(x,z) {const c=column(x,z);return c ? unpack(c.height,9,mod(x,16)+16*mod(z,16))-64 : -1000}
  return {block,blockState,height,pieces}
}
function choose(anchor,kind,world,existingSites) {
  const {block,height,pieces}=world, [ax,az]=anchor.center
  const structured=kind==='structure', subset=pieces.filter(p=>p.structure==='minecraft:'+anchor.feature)
  const covers=(p,x,y,z)=>{const [a,b,c,d,e,f]=p.box;return x>=a&&x<=d&&z>=c&&z<=f&&y>=b&&y<=e+1}
  function open(x,y,z) {return passable.has(block(x,y,z))&&passable.has(block(x,y+1,z))}
  function footing(x,y,z) {
    const b=block(x,y-1,z)
    return open(x,y,z) && data.blocksByName[b]?.boundingBox==='block' && !/leaves|log|fence|wall|slab|stairs|cactus|magma|campfire|powder_snow/.test(b)
  }
  function clearForMob(x,y,z) {
    for(let dx=-1;dx<=1;dx++) for(let dz=-1;dz<=1;dz++) if(!open(x+dx,y,z+dz))return false
    return true
  }
  function belongs(x,y,z) {
    if (structured) return subset.some(p=>covers(p,x,y,z))
    if (pieces.some(p=>covers(p,x,y,z))) return false
    if (kind==='surface')return y>=height(x,z)-2 && y<=height(x,z)
    if(y>height(x,z)-10 || !rock.has(block(x,y-1,z)))return false
    for(let dy=2;dy<=18;dy++) if(rock.has(block(x,y+dy,z)))return true
    return false
  }
  function targets(x,y,z,nearLimit=3) {
    const q=[[x,y,z,0]],seen=new Set([q[0].slice(0,3).join(',')]),near=[],far=[]
    for(let i=0;i<q.length;i++){
      const [u,v,w,dist]=q[i],radius=Math.hypot(u-x,v-y,w-z)
      if(radius>=1.8 && radius<=7 && belongs(u,v,w) && clearForMob(u,v,w)) {
        if(radius<=nearLimit) near.push([u,v,w])
        if(radius>=3.5) far.push([u,v,w])
      }
      if(dist>=8)continue
      for(const [dx,dz] of [[1,0],[-1,0],[0,1],[0,-1]]){
        for(const dy of [0,1,-1]){
          const a=u+dx,b=v+dy,c=w+dz,k=[a,b,c].join(',')
          if(!footing(a,b,c))continue
          if(!seen.has(k)){seen.add(k);q.push([a,b,c,dist+1])}
          break
        }
      }
    }
    const pairs=[]
    for (const a of near) {
      for (const b of far) {
        if (Math.hypot(a[0]-b[0],a[2]-b[2])>=3) {
          pairs.push([a,b])
          if (!existingSites) return pairs
        }
      }
    }
    return pairs
  }
  if (existingSites) {
    return existingSites.map(site => {
      let pairs = targets(...site.xyz)
      if (new Set(pairs.map(([near]) => pos(near))).size < 2) pairs = targets(...site.xyz, 4)
      if (new Set(pairs.map(([near]) => pos(near))).size === 1) {
        // Tight mineshafts can have just one clear near cell. The 3×3
        // clearance check also leaves room for these sub-block offsets.
        return [site.id, pairs.flatMap(pair => [-0.18, 0, 0.18].flatMap(dx =>
          [-0.18, 0, 0.18].map(dz => pair.map(([x,y,z]) =>
            [(x+.5+dx).toFixed(2), y, (z+.5+dz).toFixed(2)].join(' ')))))]
      }
      return [site.id, pairs.map(pair => pair.map(pos))]
    })
  }
  const candidates=[]
  if(structured) {
    for(const p of subset) {
      const [x0,y0,z0,x1,y1,z1]=p.box
      for(let x=Math.max(ax-51,x0);x<=Math.min(ax+51,x1);x++)
        for(let z=Math.max(az-51,z0);z<=Math.min(az+51,z1);z++)
          for(let y=y0;y<=y1+1;y++)candidates.push([x,y,z])
    }
  } else {
    for(let dx=-47;dx<=47;dx+=3)for(let dz=-47;dz<=47;dz+=3){
      const x=ax+dx,z=az+dz,h=height(x,z)
      for(let y=kind==='surface'?h:h-10;y>=(kind==='surface'?h-2:-50);y--)candidates.push([x,y,z])
    }
  }
  const selected=[]
  for(const [x,y,z] of candidates) {
    if(selected.some(s=>Math.hypot(s.xyz[0]-x,s.xyz[2]-z)<15))continue
    if(!footing(x,y,z)||!belongs(x,y,z))continue
    const [mobs]=targets(x,y,z)
    if(!mobs)continue
    const witness=structured?subset.find(p=>covers(p,x,y,z)):null
    const seal=structured?subset.filter(p=>mobs.some(([a,b,c])=>covers(p,a,b,c))):[]
    selected.push({kind,zone:anchor.zone,split:anchor.split,feature:anchor.feature,xyz:[x,y,z],
      player:pos([x,y,z]),mobs:mobs.map(pos),surface_y:height(x,z),floor:block(x,y-1,z),
      roof:kind==='cave'?Array.from({length:17},(_,i)=>[y+2+i,block(x,y+2+i,z)]).find(([,b])=>rock.has(b)):null,
      structure_piece:witness,target_pieces:seal})
    if(selected.length===5)break
  }
  return selected
}
function writeSpawnOptions(sitesPath, anchorsPath, outputPath) {
  const sites = JSON.parse(fs.readFileSync(sitesPath)).filter(site => site.split === 'train')
  const anchors = JSON.parse(fs.readFileSync(anchorsPath))
  const options = {}
  for (const anchor of anchors) {
    const matching = sites.filter(site => site.zone === anchor.zone && site.feature === anchor.feature)
    if (!matching.length) continue
    const world = patch(anchor)
    for (const kind of new Set(matching.map(site => site.kind))) {
      const group = matching.filter(site => site.kind === kind)
      for (const [id, pairs] of choose(anchor, kind, world, group)) {
        if (pairs.length < 2) throw Error('Too few valid spawn layouts for ' + id)
        options[id] = pairs
      }
    }
  }
  if (Object.keys(options).length !== sites.length) throw Error('Missing training site spawn layouts')
  fs.writeFileSync(outputPath, JSON.stringify(options, null, 2) + '\n')
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  if (process.argv[3] === '--spawn-options') {
    writeSpawnOptions(...process.argv.slice(4))
    process.exit(0)
  }

  const anchors=JSON.parse(fs.readFileSync(path.join(root,'survey/anchors.json')))
  const sites=[]
  for(const anchor of anchors) {
    const world=patch(anchor)
    for(const kind of anchor.feature==='plains'?['surface','cave']:['structure']) {
      const found=choose(anchor,kind,world)
      console.log(anchor.zone,anchor.feature,kind,found.length)
      sites.push(...found)
    }
  }
  for(const split of ['train','eval'])for(const kind of ['surface','cave','structure']){
    const found=sites.filter(s=>s.split===split&&s.kind===kind)
    if(!found.length)throw Error('No validated '+split+' '+kind)
  }
  for(const site of sites)site.id=[site.split,site.feature,site.kind,...site.xyz].join('_')
  fs.writeFileSync(path.join(root,'sites.json'),JSON.stringify(sites,null,2)+'\n')
}
