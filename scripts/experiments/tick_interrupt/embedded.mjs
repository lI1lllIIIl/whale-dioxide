import net from 'node:net'
import readline from 'node:readline'
import { buildingStack } from './blocks.mjs'
import { bowObservation, shieldController, moveFacing } from './shield.mjs'
import { Vec3 } from 'vec3'
import { intersectsPlayerCell } from '../../../src/environment/placement.ts'
import { foodController } from './eating.mjs'
import { EntityNames } from './names.mjs'
import { entities } from '../../../src/environment/http-observe.ts'

export function tickController(bot) {
 const clock=()=>Number(process.hrtime.bigint())/1e6
const dirs = { 东: [1,0], 西: [-1,0], 南: [0,1], 北: [0,-1] }
const faces = [new Vec3(0,1,0),new Vec3(0,-1,0),new Vec3(1,0,0),new Vec3(-1,0,0),new Vec3(0,0,1),new Vec3(0,0,-1)]

 let creeperPrimed,ticks=0,current=null,hist,palette,actions,food,stones,shield,bow,names,pendingPlace=false
 let running=false,dispatched=0,pending=null,dist={},choices={},firstFrame,lastFailure=null,sock,version,dead=false
 let latencySum=0, missed=0
function canMelee(entity){
  return Boolean(entity?.isValid && bot.entity.position.distanceTo(entity.position)<=3)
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
  return {observation:{...(bowState && {bow_state:bowState}),position:point(p.toArray()),local_map:{radius:4,origin:origin.toArray(),layers},nearby_entities:mobs,...(shield && {shield_state:shield.state()}),...(food && {food_state:food.state()})},targets}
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
    bot.setQuickBarSlot(0);bot.attack(e);return 'attack_sent'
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

 function settle(){
  if(!current)return
  hist=[...hist.slice(1),current.action??'<nop>']
  if(!current.action)missed++
  current=null
 }
 function step(){
  if(!running)return
  settle()
  try{
   const start=clock()
   bot.clearControlStates()
   const {observation,targets}=observe(true)
   current={tick:ticks++,start,origin:new Vec3(...observation.local_map.origin),targets,mobs:observation.nearby_entities}
   if(pending===null){pending=current.tick;sock.write(JSON.stringify({tick:current.tick,observation,history:hist})+'\n')}
  }catch(e){lastFailure=String(e);running=false}
 }
 bot.on('physicsTick',step)
 bot.on('death',()=>{if(running){dead=true;running=false;settle()}})
 return {
 async start(seed){
  if(sock)throw Error('tick session already started')
  sock=net.createConnection({host:'127.0.0.1',port:19612})
  const lines=readline.createInterface({input:sock})
  const config=await new Promise((resolve,reject)=>{
   sock.once('error',reject);sock.once('connect',()=>sock.write(JSON.stringify({seed,registry:bot.registry.blocksArray.map(b=>[b.id,b.name])})+'\n'));lines.once('line',l=>resolve(JSON.parse(l)))
  })
  ;({actions,palette,version}=config);stones=new Set(config.stoneNames)
  if(actions.includes('<举盾>'))shield??=shieldController(bot)
  if(actions.includes('<吃>'))food??=foodController(bot,config.foodPriority)
  if(actions.includes('<射01>')){const api=await import('./bow.mjs');creeperPrimed=api.creeperPrimed;bow??=api.bowController(bot)}
  names=new EntityNames();hist=Array(10).fill('<nop>');ticks=0;dispatched=0;pending=null;dist={};choices={};lastFailure=null;dead=false;missed=0;latencySum=0;firstFrame=null
  sock.on('error',e=>{lastFailure=String(e)})
  sock.on('end',()=>{if(running)lastFailure='tick inference disconnected'})
  lines.on('line',line=>{
   try{
    const m=JSON.parse(line);pending=null
    if(!running || !current || m.tick!==current.tick || clock()-current.start>=50)return
    if(!actions.includes(m.action))throw Error('unknown tick action')
    current.action=m.action;const what=dispatch(m.action)
    if(!firstFrame)firstFrame={tick:m.tick,input_tokens:m.input_tokens,action:m.action,dispatch:what}
    latencySum+=clock()-current.start;dispatched++;dist[what]=(dist[what]??0)+1;choices[m.action]=(choices[m.action]??0)+1
   }catch(e){lastFailure=String(e);running=false}
  })
  await bot.look(0,0,true);running=true;return {version}
 },
 status(){return {ticks,dispatched,forced:missed,dispatch:dist,actions:choices,mean_latency_ms:dispatched?latencySum/dispatched:null,firstFrame,dead,error:lastFailure,version}},
 stop(){running=false;settle();bot.clearControlStates();if(bot.targetDigBlock)bot.stopDigging();bow?.cancel();shield?.lower();food?.interrupt();sock?.destroy();sock=null;return this.status()}
 }
}
