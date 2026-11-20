import { bowController, creeperPrimed } from './bow.mjs'
import { buildingStack } from './blocks.mjs'
import { bowObservation, shieldController, moveFacing } from './shield.mjs'
import mineflayer from 'mineflayer'
import nbt from 'prismarine-nbt'
import { Vec3 } from 'vec3'
import { intersectsPlayerCell } from '../../../src/environment/placement.ts'
import { foodController } from './eating.mjs'
import { EntityNames } from './names.mjs'
import readline from 'node:readline'
import { entities } from '../../../src/environment/http-observe.ts'

const [port, username] = process.argv.slice(2)
// The collector reads JSONL from stdout. Protocol library diagnostics belong in client.log.
console.log = console.info = console.error.bind(console)
const bot = mineflayer.createBot({ host: '127.0.0.1', port: Number(port), username,
  auth: 'offline', version: '1.20.4', respawn: false })
const clock = () => Number(process.hrtime.bigint()) / 1e6
const send = data => process.stdout.write(JSON.stringify(data) + '\n')
const dirs = { 东: [1,0], 西: [-1,0], 南: [0,1], 北: [0,-1] }
const faces = [new Vec3(0,1,0),new Vec3(0,-1,0),new Vec3(1,0,0),new Vec3(-1,0,0),new Vec3(0,0,1),new Vec3(0,0,-1)]
let current, running = false, ending = false, ticks = 0, limit, palette, hist, pendingPlace = false
let hurt = 0, kills = 0, lastHealth = 20, killTotal = 0
let dealtTenths = 0, lastDealtTenths = 0
let swordPriority, stagingHand=false
let actions, names, food, stones, shield, bow, killObjective='ik_husk'
const projectileHits = [], arrowDamage = [], pendingHits = new Map()
let arrowType
bot._client.on('registry_data', p=>{
  const types=p.codec.value['minecraft:damage_type']
  arrowType=nbt.simplify(types).value.find(t=>t.name==='minecraft:arrow').id
})
bot._client.on('damage_event', p=>{
  if(!running || !bow)return
  const e=bot.entities[p.entityId]
  if(!e || !entities(bot,Infinity,['hostile']).some(mob=>mob.id===e.id))return
  const ours=p.sourceCauseId===bot.entity.id+1 && p.sourceTypeId===arrowType
  if(ours)projectileHits.push({target_id:e.id,direct_id:p.sourceDirectId-1,damage_type_id:p.sourceTypeId})
  const keys=bot.registry.entitiesByName[e.name]?.metadataKeys
  const hpKey=keys?.indexOf('health')
  if(hpKey===undefined || hpKey<0 || !Number.isFinite(e.metadata[hpKey]))return
  const prev=pendingHits.get(e.id)
  // Health metadata can combine multiple hits. Credit only unambiguous player arrows.
  pendingHits.set(e.id,{before:e.metadata[hpKey],hpKey,ours:ours && (!prev || prev.ours)})
})
bot._client.on('entity_metadata', p=>{
  const hit=pendingHits.get(p.entityId)
  if(!hit)return
  const hp=p.metadata.find(m=>m.key===hit.hpKey)
  if(!hp)return
  pendingHits.delete(p.entityId)
  if(hit.ours && hit.before>hp.value)arrowDamage.push({target_id:p.entityId,hp:hit.before-Math.max(0,hp.value)})
})
bot.on('entityGone', e=>pendingHits.delete(e.id))
const placed = []
bot.on('blockPlaced', (_, block) => { if (running) placed.push(block.name) })
let healed = 0
bot.once('spawn', async () => {
  await bot.waitForChunksToLoad()
  send({kind:'ready', registry:bot.registry.blocksArray.map(b=>[b.id,b.name])})
})
bot.on('health', () => {
  if (running) hurt += Math.max(0,lastHealth-bot.health)
  if (running) healed += Math.max(0,bot.health-lastHealth)
  lastHealth=bot.health
})
bot._client.on('scoreboard_score', p=>{
  if(p.scoreName==='it_dealt' && p.itemName===username){
    if(running) dealtTenths += p.value - lastDealtTenths
    lastDealtTenths = p.value
  }
  if(p.scoreName===killObjective && p.itemName===username){
    if(running) kills+=Math.max(0,p.value-killTotal)
    killTotal=p.value
  }
})
function canMelee(entity){
  return Boolean(entity?.isValid && bot.entity.position.distanceTo(entity.position)<=3)
}
function bestSword(items) {
  for(const name of swordPriority){
    const sword=items.find(item=>item.name===name)
    if(sword)return sword
  }
  return null
}
function selectMeleeHand(){
  if(stagingHand)return false
  const sword=bestSword(bot.inventory.items()), first=bot.QUICK_BAR_START
  const slot=sword?.slot ?? bot.inventory.firstEmptyHotbarSlot()
  if(slot!=null && slot>=first && slot<first+9){
    bot.setQuickBarSlot(slot-first)
    return true
  }
  // A picked-up sword may be in the backpack. A full hotbar needs a free hand slot.
  const source=sword ? sword.slot : first
  const dest=sword ? first : bot.inventory.firstEmptySlotRange(bot.inventory.inventoryStart,first)
  if(dest!=null){
    stagingHand=true
    bot.moveSlotItem(source,dest).finally(()=>{stagingHand=false}).catch(err=>console.error(err))
  }
  return false
}
function observe(tick=false){
  const p=bot.entity.position, origin=p.floored(), layers=[]
  for(const dy of [-1,0,1]){
    const rows=[]
    for(let dz=-4;dz<=4;dz++){
      const row=[]
      for(let dx=-4;dx<=4;dx++){
        const b=bot.blockAt(origin.offset(dx,dy,dz),false)
        row.push(b ? palette[b.type] : '?')
      }
      rows.push(row.join(' '))
    }
    layers.push({dy,rows})
  }
  const point = ([x,y,z])=>({x,y,z})
  const mobs=entities(bot,32,['hostile']).map(e=>({...e,position:point(e.pos),can_melee:canMelee(bot.entities[e.id])}))
  mobs.sort((a,b)=>p.distanceTo(new Vec3(...a.pos))-p.distanceTo(new Vec3(...b.pos)) || a.id-b.id)
  if(shield){
    for(const mob of mobs){
      if(mob.name==='skeleton' || mob.name==='stray'){
        mob.archery=bowObservation(bot,bot.entities[mob.id])
      }
    }
    if(tick)shield.tick(mobs)
  }
  const targets=names.update(mobs)
  let bowState
  if(bow){
    for(const mob of mobs){
      const entity=bot.entities[mob.id]
      mob.health=entity.metadata[bot.registry.entitiesByName[mob.name].metadataKeys.indexOf('health')]
      if(mob.name==='creeper')mob.primed=creeperPrimed(bot,entity)
    }
    if(tick)bow.advance(ticks,mobs)
    bowState=bow.state(ticks)
    for(const mob of mobs){
      mob.can_shoot=Boolean(bowState.equipped && bowState.arrows && !bowState.drawing && mob.health>0 &&
        targets.get(mob.slot)===mob.id && bow.aim(bot.entities[mob.id]))
    }
  }
  let equipment
  if(swordPriority){
    const items=bot.inventory.items()
    equipment={best_sword:bestSword(items)?.name ?? null,has_shield:shield.state().equipped || items.some(i=>i.name==='shield'),
      has_bow:items.some(i=>i.name==='bow'),arrows:bowState.arrows}
  }
  return {observation:{...(equipment && {equipment}),...(bowState && {bow_state:bowState}),position:point(p.toArray()),local_map:{radius:4,origin:origin.toArray(),layers},nearby_entities:mobs,...(shield && {shield_state:shield.state()}),...(food && {food_state:food.state()})},targets}
}
function settle(now,dead=false){
  if(!current) return
  const a=current.action ?? '<nop>'
  hist=[...hist.slice(1),a]
  const hits=arrowDamage.splice(0)
  const rangedHp=hits.reduce((total,hit)=>total+hit.hp,0)
  send({kind:'settled',tick:current.tick,action:a,forced:current.action==null,
    start:current.start,end:now,latency:current.latency??null,dispatch:current.dispatch??'deadline_nop',target_id:current.targetId??null,...(swordPriority && current.meleeItem && {melee_item:current.meleeItem}),
    ...(bow && {bow_events:bow.drain(),projectile_hits:projectileHits.splice(0),arrow_damage:hits,melee_stat_hp:dealtTenths/10}),damage:hurt,monster_damage_hp:dealtTenths/10+rangedHp,healed,food_events:food?.drain() ?? [],placed:placed.splice(0),kills,dead,health:bot.health})
  hurt=0;dealtTenths=0;healed=0;kills=0;current=null
}
function finish(dead=false){
  if(!running) return
  const continuing=bow && !dead ? observe().observation : null
  running=false
  bow?.cancel()
  shield?.lower()
  food?.interrupt()
  settle(clock(),dead)
  bot.clearControlStates()
  if(bot.targetDigBlock) bot.stopDigging()
  send({kind:'end',dead,health:bot.health,ticks,history:hist,observation:dead?null:(continuing ?? observe().observation)})
}
function dispatch(a){
  if(a==='<nop>') return 'nop'
  if(a.startsWith('<向')){
    if(shield?.state().raised){moveFacing(bot,...dirs[a[2]]);return 'move'}
    const key={东:'right',西:'left',南:'back',北:'forward'}[a[2]]
    bot.setControlState(key,true); return 'move'
  }
  if(a.startsWith('<射')){
    const slot=Number(a.slice(2,-1)),id=current.targets.get(slot)
    current.targetId=id
    if(!current.mobs.some(m=>m.id===id && m.can_shoot) || !bot.entities[id]?.isValid)return 'bow_unavailable'
    if(bot.targetDigBlock)bot.stopDigging()
    shield?.lower()
    food?.interrupt()
    return bow.start(bot.entities[id],slot,current.tick)
  }
  if(a==='<举盾>'){
    const state=shield.state()
    if(!state.equipped || state.raised || state.cooldown)return 'shield_unavailable'
    if(bot.targetDigBlock)bot.stopDigging()
    food?.interrupt()
    bow?.cancel()
    return shield.raise(current.mobs)?'shield_raised':'shield_unavailable'
  }
  if(a==='<收盾>')return shield.lower()?'shield_lowered':'shield_down'
  if(a==='<吃>'){
    if(food.state().can_eat){bow?.cancel();shield?.lower()}
    return food.start()
  }
  if(a.startsWith('<攻击')){
    const id=current.targets.get(Number(a.slice(3,-1))), e=bot.entities[id]
    current.targetId=id
    if(!canMelee(e)) return 'target_unreachable'
    if(bot.targetDigBlock) bot.stopDigging()
    shield?.lower()
    food?.interrupt()
    bow?.cancel()
    if(swordPriority){
      if(!selectMeleeHand())return 'staging_melee_hand'
    }else bot.setQuickBarSlot(0)
    current.meleeItem=bot.heldItem?.name ?? 'empty_hand'
    bot.attack(e);return 'attack_sent'
  }
  const [,op,d,h]=/^<([挖放])([东西南北])([+-]\d)>$/.exec(a)
  const [dx,dz]=dirs[d]
  const pos=current.origin.offset(dx,Number(h),dz)
  const block=bot.blockAt(pos)
  if(op==='挖'){
    if(!block || block.boundingBox==='empty' || !bot.canDigBlock(block))return 'no_diggable_block'
    if(bot.targetDigBlock?.position.equals(pos))return 'continued_dig'
    if(bot.targetDigBlock)bot.stopDigging()
    shield?.lower()
    food?.interrupt()
    bow?.cancel()
    bot.setQuickBarSlot(0)
    bot.dig(block,'ignore').catch(()=>{})
    return 'dig_started'
  }
  if(!block || block.boundingBox!=='empty' || pendingPlace || intersectsPlayerCell(pos,bot.entity))return 'place_unavailable'
  const face=faces.find(f=>bot.blockAt(pos.minus(f))?.boundingBox==='block')
  const stack=buildingStack(bot.inventory.items(),stones)
  if(!face || !stack)return 'no_support_or_item'
  const first=bot.QUICK_BAR_START
  if(stack.slot < first || stack.slot >= first+9){
    pendingPlace=true
    bot.moveSlotItem(stack.slot,first+1).catch(()=>{}).finally(()=>{pendingPlace=false})
    return 'staging_block'
  }
  shield?.lower()
  food?.interrupt()
  if(bot.targetDigBlock)bot.stopDigging()
  bow?.cancel()
  bot.setQuickBarSlot(stack.slot-first);pendingPlace=true
  bot._placeBlockWithOptions(bot.blockAt(pos.minus(face)),face,{forceLook:'ignore',swingArm:'right'})
    .catch(()=>{}).finally(()=>{pendingPlace=false})
  return 'place_sent'
}
bot.on('death',()=>finish(true))
bot.on('physicsTick',()=>{
  if(!running)return
  const start=clock()
  if(ticks>=limit){finish();return}
  settle(start)
  bot.clearControlStates()
  const {observation,targets}=observe(true)
  current={tick:ticks++,start,origin:new Vec3(...observation.local_map.origin),targets,mobs:observation.nearby_entities}
  send({kind:'frame',tick:current.tick,start,read_ms:clock()-start,history:hist,observation})
})
readline.createInterface({input:process.stdin}).on('line',line=>{
  const m=JSON.parse(line)
  if(m.cmd==='config'){
    actions=m.actions
    swordPriority=m.swordPriority
    stones=new Set(m.stoneNames)
    if(actions.includes('<射01>'))bow=bowController(bot)
    if(actions.includes('<举盾>')){
      shield=shieldController(bot)
      killObjective='it_kills'
    }
    if(actions.includes('<吃>'))food=foodController(bot,m.foodPriority)
    names=new EntityNames()
    palette=m.palette
    limit=m.limit
    send({kind:'configured'})
    return
  }
  if(m.cmd==='start'){
    if(bot.health<=0)throw Error('dead before rollout')
    bot.look(0,0,true)
    hist=Array(10).fill('<nop>');hurt=0;kills=0;lastHealth=bot.health;running=true;return
  }
  if(m.cmd==='quit'){ending=true;bot.quit();return}
  if(!current || m.tick!==current.tick || clock()-current.start>=50)return
  if(!actions.includes(m.action))throw Error('unknown action')
  current.action=m.action
  current.dispatch=dispatch(m.action)
  current.latency=clock()-current.start
})
bot.on('kicked', reason=>console.error('kicked',reason))
bot.on('error', e=>console.error(e))
bot.on('end',()=>process.exit(ending?0:2))
process.stdin.on('end',()=>{ending=true;bot.quit()})

