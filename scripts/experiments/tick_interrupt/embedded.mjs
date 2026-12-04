import { hazardState, floatInWater } from './hazard_state.mjs'
import net from 'node:net'
import { readTargetLootFrame } from './target_loot.mjs'
import { pendingSlotMove } from './inventory.mjs'
import readline from 'node:readline'
import { blockController, dirs } from './blocks.mjs'
import { bowObservation, mobHealth, shieldController, moveFacing } from './shield.mjs'
import { Vec3 } from 'vec3'
import { foodController } from './eating.mjs'
import { EntityNames } from './names.mjs'
import { HANDOFF, KillRequest, survivalFoodTracker, tracksTargetLoot, canMelee, handoffBlocked, interruptMobs, tickEquipment, tickMeleeHand, visibleHuntTargets, passesHuntSightCheck, HOSTILE_HEALTH_SCHEMA, meleeCooldownTracker } from './targets.mjs'

export function tickController(bot) {
 const clock=()=>Number(process.hrtime.bigint())/1e6

 let meleeHand,melee=null,creeperPrimed,ticks=0,physicsTicks=0,stepSubTick=0,decisionTicks=1,current=null,hist,palette,actions,food,stones,shield,bow,names,blocks
 let running=false,dispatched=0,pending=null,dist={},choices={},firstFrame,lastFailure=null,sock,version,dead=false
 let latencySum=0, missed=0, request=new KillRequest(), handoffAt=null, lastTargetKillTick=null, huntMeats=new Set()
 let strictHandoff=false
 let failedHunt=null, survivalFood=null, lootSnapshot=null, targetLootAtHandoff=null, tracksLoot=false
 let wallStuckCount=0, lastMovePos=null, wallSealAttempts=0, wallSealKey=null, wallSealCooldownUntil=0
 bot.on('playerCollect', (collector, item)=>{ if(running) survivalFood?.collect(collector, item) })
function handoffContext(sfObs = survivalFood?.observe(lootSnapshot?.())) {
  if (!survivalFood) return null
  const recentTargetKill = lastTargetKillTick !== null && physicsTicks - lastTargetKillTick <= 25
  return { request, survivalFoodObservation: sfObs, meats: huntMeats, recentTargetKill, strictHandoff }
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
  const mobs=interruptMobs(bot,actions.includes(HANDOFF) ? request.pending : null).map(e=>({...e,position:point(e.pos),can_melee:passesHuntSightCheck(e) && canMelee(bot,bot.entities[e.id])}))
  if(shield){
    for(const mob of mobs){
      if(mob.name==='skeleton' || mob.name==='stray' || mob.name==='bogged'){
        mob.archery=bowObservation(bot,bot.entities[mob.id])
      }
    }
    if(tick)shield.tick(mobs)
  }
  const targets=names.update(mobs)
  for (const mob of mobs) mob.slot_owner = targets.get(mob.slot) === mob.id
  let bowState
  if(bow){
    for(const mob of mobs){
      const entity=bot.entities[mob.id]
      mob.health=mobHealth(bot,entity)
      if(mob.name==='creeper')mob.primed=creeperPrimed(bot,entity)
    }
    if(tick)bow.advance(physicsTicks,mobs)
    bowState=bow.state(physicsTicks)
    for(const mob of mobs){
      mob.can_shoot=Boolean(passesHuntSightCheck(mob) && bowState.available && bowState.arrows && !bowState.drawing && mob.health>0 &&
        targets.get(mob.slot)===mob.id && bow.aim(bot.entities[mob.id]))
    }
  }
  const equipment = meleeHand && tickEquipment(bot,meleeHand,shield,bowState)
  const meleeState = melee?.observe(physicsTicks, equipment?.best_sword ?? bot.heldItem?.name ?? null)
  const loot=lootSnapshot?.()
  const sfObs = survivalFood ? survivalFood.observe(loot) : null
  return {observation:{...hazardState(bot),combat_observation_schema:HOSTILE_HEALTH_SCHEMA,...(sfObs && {survival_food:sfObs}),...(equipment && {equipment}),...(meleeState && {melee_state:meleeState}),requested_remaining:request.remaining,handoff_locked:handoffBlocked(bot,mobs,handoffContext(sfObs)),block_mask:blocks.mask(origin),...(bowState && {bow_state:bowState}),position:point(p.toArray()),local_map:{radius:4,origin:origin.toArray(),layers},nearby_entities:mobs,...(shield && {shield_state:shield.state()}),...(food && {food_state:food.state()})},targets}
}

// Wave-40: Cliff / lava chasm guard so native interrupt moves never walk straight off a >=3-block drop (fixes world-02 Y=-14 -> Y=-32 skeleton fall!).
function isHazardousCliffMove(origin, ddx, ddz){
  if(!origin || typeof bot.blockAt !== 'function') return false
  const foot=bot.blockAt(origin.offset(ddx,0,ddz))
  if(!foot) return false
  // Stepping into solid block (wall or 1-block step-up) is NOT a cliff drop.
  if(foot.boundingBox !== 'empty') return false
  const fName=String(foot.name || '')
  if(fName==='lava' || fName==='flowing_lava') return true
  // Check 1..3 blocks below destination: if ANY water or solid non-lava landing exists within drop<=2, it's safe.
  // If dy=-1,-2,-3 are all empty/air (or first landing is lava), stepping forward is a >=3-block cliff or lava plunge!
  for(const dy of [-1, -2, -3]){
    const below=bot.blockAt(origin.offset(ddx, dy, ddz))
    if(!below) return false
    const bName=String(below.name || '')
    if(bName==='lava' || bName==='flowing_lava') return true
    if(bName==='water' || bName==='flowing_water') return false
    if(below.boundingBox !== 'empty') return false
  }
  return true
}

function findSafeNonCliffDir(requestedDir){
  const origin=current?.origin
  const mePos=bot.entity?.position
  if(!origin || !mePos) return null
  const mobs=(current?.mobs ?? []).filter(m=>m && m.type==='hostile' && bot.entities[m.id]?.isValid!==false)
  const nearest=mobs.length ? mobs.reduce((a,b)=>{
    const da=bot.entities[a.id]?.position?.distanceTo(mePos) ?? (a.dist ?? 99)
    const db=bot.entities[b.id]?.position?.distanceTo(mePos) ?? (b.dist ?? 99)
    return db < da ? b : a
  }, mobs[0]) : null
  let best=null, bestScore=-Infinity
  for(const [dName,[ddx,ddz]] of Object.entries(dirs)){
    if(dName===requestedDir) continue
    if(isHazardousCliffMove(origin, ddx, ddz)) continue
    const foot=bot.blockAt(origin.offset(ddx,0,ddz))
    const head=bot.blockAt(origin.offset(ddx,1,ddz))
    const above=bot.blockAt(origin.offset(ddx,2,ddz))
    const flatOpen=(foot?.boundingBox==='empty' && head?.boundingBox==='empty')
    const stepUp=(foot?.boundingBox!=='empty' && head?.boundingBox==='empty' && above?.boundingBox==='empty')
    if(!flatOpen && !stepUp) continue
    let score=flatOpen ? 2 : 0
    if(nearest?.position){
      score += Math.hypot((mePos.x + ddx) - nearest.position.x, (mePos.z + ddz) - nearest.position.z)
    }
    if(score > bestScore){ bestScore=score; best={dir:dName, jump:stepUp} }
  }
  return best
}

function wallStuckDefense(requestedDir){
  const mePos=bot.entity?.position
  const mobs=current?.mobs ?? []
  if(!mePos || !mobs.length) return null
  const distOf=m=>{const e=bot.entities[m.id];return e?.position ? e.position.distanceTo(mePos) : (m.dist ?? m.distance ?? 99)}
  const hostiles=mobs.filter(m=>m && m.type==='hostile' && bot.entities[m.id]?.isValid!==false)
  if(!hostiles.length) return null
  const nearest=hostiles.reduce((a,b)=>distOf(b)<distOf(a)?b:a, hostiles[0])
  const rangedOrCreeper=hostiles.find(m=>m.name==='creeper' && distOf(m)<=5.5)
    ?? hostiles.find(m=>(m.name==='skeleton'||m.name==='stray'||m.name==='bogged'||m.name==='pillager'||m.name==='drowned') && distOf(m)<=16)

  // Priority 1: Raise shield facing creeper or ranged shooter instead of pushing into a wall!
  if(rangedOrCreeper && shield && shield.state().can_raise && !shield.state().raised){
    if(bot.targetDigBlock) bot.stopDigging()
    food?.interrupt(); bow?.cancel()
    return shield.raise(hostiles)
  }

  // Helper: find an open or 1-block-step-up cardinal escape away from nearest hostile (Wave-39F + Wave-40 cliff guard)
  const findEscapeDir=()=>{
    if(!current?.origin || !nearest.position) return null
    let bestFlat=null, bestFlatScore=-Infinity
    let bestStep=null, bestStepScore=-Infinity
    for(const [dName,[ddx,ddz]] of Object.entries(dirs)){
      if(dName===requestedDir) continue
      if(isHazardousCliffMove(current.origin, ddx, ddz)) continue
      const foot=bot.blockAt(current.origin.offset(ddx,0,ddz))
      const head=bot.blockAt(current.origin.offset(ddx,1,ddz))
      const above=bot.blockAt(current.origin.offset(ddx,2,ddz))
      const nx=mePos.x+ddx, nz=mePos.z+ddz
      const score=Math.hypot(nx - nearest.position.x, nz - nearest.position.z)
      if(foot?.boundingBox==='empty' && head?.boundingBox==='empty'){
        if(score>bestFlatScore){ bestFlatScore=score; bestFlat={dir:dName, jump:false} }
      } else if(foot?.boundingBox!=='empty' && head?.boundingBox==='empty' && above?.boundingBox==='empty'){
        if(score>bestStepScore){ bestStepScore=score; bestStep={dir:dName, jump:true} }
      }
    }
    return bestFlat ?? bestStep
  }
  const hasRealMeleeWeapon=(bot.inventory?.items?.() ?? []).some(it=>it && /(sword|_axe)$/.test(it.name || ''))
  const unarmedSurface=(mePos.y >= 52 && !hasRealMeleeWeapon)

  // Wave-39F: When unarmed on the surface (e.g. freshly respawned against a spear zombie), flee via open/step-up
  // redirect BEFORE bare-hand boxing in melee!
  if(unarmedSurface){
    const esc=findEscapeDir()
    if(esc){
      if(current) current.effectiveMoveDir=esc.dir
      if(shield?.state().raised){moveFacing(bot,...dirs[esc.dir]); if(esc.jump) bot.setControlState('jump',true); return 'wall_stuck_redirect'}
      const key={东:'right',西:'left',南:'back',北:'forward'}[esc.dir]
      bot.setControlState(key,true); bot.setControlState('sprint',true); if(esc.jump) bot.setControlState('jump',true)
      return 'wall_stuck_redirect'
    }
  }

  // Priority 2: Counter-attack any non-creeper hostile in melee reach (world-05/06/08 tunnel zombie!)
  const meleeTarget=hostiles.find(m=>m.name!=='creeper' && canMelee(bot,bot.entities[m.id]))
  if(meleeTarget){
    const ent=bot.entities[meleeTarget.id]
    if(bot.targetDigBlock) bot.stopDigging()
    shield?.lower(); food?.interrupt(); bow?.cancel()
    if(meleeHand && !meleeHand.select()) return 'staging_melee_hand'
    if(!meleeHand) bot.setQuickBarSlot(0)
    bot.attack(ent); melee?.reset(physicsTicks)
    return 'wall_stuck_melee'
  }

  // Priority 3: Underground (y<52) tunnel block-seal between bot and mob, strictly capped to 2 tries + 20-tick cooldown so failed placements fall through to Priority 4 redirect!
  if(mePos.y<52 && blocks && current?.origin && nearest.position && physicsTicks >= wallSealCooldownUntil){
    const d=distOf(nearest)
    if(d>=2.0 && d<=12.0 && Math.abs(nearest.position.y - mePos.y)<=2.5){
      const dx=nearest.position.x - mePos.x, dz=nearest.position.z - mePos.z
      const sealDir=Math.abs(dx)>=Math.abs(dz) ? (dx>0?'东':'西') : (dz>0?'南':'北')
      const sealKey=`${current.origin.x},${current.origin.y},${current.origin.z},${sealDir}`
      if(sealKey !== wallSealKey){ wallSealKey=sealKey; wallSealAttempts=0 }
      if(wallSealAttempts < 2){
        for(const h of ['+0','+1']){
          const act=`<放${sealDir}${h}>`
          if(actions.includes(act)){
            const res=blocks.dispatch(act,current.origin)
            if(res==='place_sent' || res==='staging_block'){
              wallSealAttempts++
              if(wallSealAttempts >= 2) wallSealCooldownUntil = physicsTicks + 20
              return 'wall_stuck_seal'
            }
          }
        }
      } else {
        wallSealCooldownUntil = physicsTicks + 20
      }
    }
  }

  // Priority 4: Redirect from blocked wall direction to an ACTUALLY OPEN (or 1-block step-up) cardinal direction away from nearest hostile!
  const escP4=findEscapeDir()
  if(escP4){
    if(current) current.effectiveMoveDir=escP4.dir
    if(shield?.state().raised){moveFacing(bot,...dirs[escP4.dir]); if(escP4.jump) bot.setControlState('jump',true); return 'wall_stuck_redirect'}
    const key={东:'right',西:'left',南:'back',北:'forward'}[escP4.dir]
    bot.setControlState(key,true); if(escP4.jump) bot.setControlState('jump',true); return 'wall_stuck_redirect'
  }
  return null
}

function dispatch(a){
  if(a===HANDOFF) return 'handoff'
  if(a==='<nop>') return 'nop'
  if(a.startsWith('<向')){
    if(current) current.effectiveMoveDir=null
    const curP=bot.entity?.position
    if(curP && lastMovePos){
      const moved=Math.hypot(curP.x - lastMovePos.x, curP.z - lastMovePos.z)
      wallStuckCount = moved < 0.25 ? wallStuckCount + 1 : 0
    }
    if(curP) lastMovePos={x:curP.x, z:curP.z}
    if(wallStuckCount >= 4){
      const override=wallStuckDefense(a[2])
      if(override) return override
    }
    const reqDir=a[2]
    if(current?.origin && dirs[reqDir] && isHazardousCliffMove(current.origin, dirs[reqDir][0], dirs[reqDir][1])){
      const safeAlt=findSafeNonCliffDir(reqDir)
      if(safeAlt){
        if(current) current.effectiveMoveDir=safeAlt.dir
        if(shield?.state().raised){moveFacing(bot,...dirs[safeAlt.dir]); if(safeAlt.jump) bot.setControlState('jump',true); return 'cliff_redirect'}
        const altKey={东:'right',西:'left',南:'back',北:'forward'}[safeAlt.dir]
        bot.setControlState(altKey,true); if(safeAlt.jump) bot.setControlState('jump',true); return 'cliff_redirect'
      }
      if(current) current.effectiveMoveDir=null
      // No safe walking direction around chasm: raise shield if possible instead of stepping off the cliff!
      const mobs=current?.mobs ?? []
      if(shield && shield.state().can_raise && !shield.state().raised && mobs.length){
        if(bot.targetDigBlock) bot.stopDigging()
        food?.interrupt(); bow?.cancel()
        shield.raise(mobs)
      }
      return 'cliff_blocked'
    }
    if(current) current.effectiveMoveDir=reqDir
    if(shield?.state().raised){moveFacing(bot,...dirs[reqDir]);return 'move'}
    const key={东:'right',西:'left',南:'back',北:'forward'}[reqDir]
    bot.setControlState(key,true); return 'move'
  }
  wallStuckCount=0
  if(a.startsWith('<射')){
    const slot=Number(a.slice(2,-1)),id=current.targets.get(slot)
    current.targetId=id
    if(!current.mobs.some(m=>m.id===id && m.can_shoot) || !bot.entities[id]?.isValid)return 'bow_unavailable'
    if(bot.targetDigBlock)bot.stopDigging()
    shield?.lower()
    food?.interrupt()
    return bow.start(bot.entities[id],slot,physicsTicks)
  }
  if(a==='<举盾>'){
    const state=shield.state()
    if(!state.can_raise)return 'shield_unavailable'
    if(bot.targetDigBlock)bot.stopDigging()
    food?.interrupt()
    bow?.cancel()
    return shield.raise(current.mobs)
  }
  if(a==='<收盾>')return shield.lower()?'shield_lowered':'shield_down'
  if(a==='<吃>'){
    if(food.state().can_eat){bow?.cancel();shield?.lower()}
    return food.start()
  }
  if(a.startsWith('<攻击')){
    const id=current.targets.get(Number(a.slice(3,-1))), e=bot.entities[id]
    current.targetId=id
    if(!canMelee(bot,e)) return 'target_unreachable'
    if(bot.targetDigBlock) bot.stopDigging()
    shield?.lower()
    food?.interrupt()
    bow?.cancel()
    if (meleeHand) {
      if (!meleeHand.select()) return 'staging_melee_hand'
    } else bot.setQuickBarSlot(0)
    bot.attack(e);melee?.reset(physicsTicks);return 'attack_sent'
  }
  return blocks.dispatch(a,current.origin)
}

 function settle(){
  if(!current)return
  hist=[...hist.slice(1),current.action??'<nop>']
  if(!current.action)missed++
  current=null
 }
 function step(){
  if(!running)return
  floatInWater(bot)
  try{
   const start=clock()
   if (current && stepSubTick + 1 < decisionTicks) {
     stepSubTick++
     physicsTicks++
     if (shield || bow) {
       const mobs = interruptMobs(bot,actions.includes(HANDOFF) ? request.pending : null)
         .map(e => ({...e, position:{x:e.pos[0],y:e.pos[1],z:e.pos[2]}}))
       if (shield) {
         for (const mob of mobs) {
           if (mob.name==='skeleton' || mob.name==='stray' || mob.name==='bogged') mob.archery=bowObservation(bot,bot.entities[mob.id])
         }
         shield.tick(mobs)
         if (shield.state().raised && current.effectiveMoveDir && dirs[current.effectiveMoveDir]) moveFacing(bot, ...dirs[current.effectiveMoveDir])
       }
       if (bow) bow.advance(physicsTicks, mobs)
     }
     return
   }
   if (current) physicsTicks++
   stepSubTick = 0
   settle()
   bot.clearControlStates()
  floatInWater(bot)
   let {observation,targets}=observe(true)
   if (!survivalFood && request.remaining && !failedHunt && actions.includes(HANDOFF)) {
     const lost=request.lostTarget(visibleHuntTargets(bot,request,observation.nearby_entities),start)
     if (lost) {
       failedHunt={reason:'target_lost',entity_id:lost.id,elapsed_ms:lost.elapsed,
         remaining:request.remaining,kills:request.kills,uncredited:request.uncreditedDeaths}
       request=new KillRequest()
       bow?.cancel()
       if(bot.targetDigBlock)bot.stopDigging()
       ;({observation,targets}=observe())
     }
   }
   if (failedHunt && !observation.handoff_locked) {
     handoffAt=Date.now()
     controller.stop()
     return
   }
   current={tick:ticks++,start,origin:new Vec3(...observation.local_map.origin),targets,mobs:observation.nearby_entities}
   if(pending===null){pending=current.tick;sock.write(JSON.stringify({tick:current.tick,physics_tick:physicsTicks,observation,history:hist})+'\n')}
  }catch(e){lastFailure=String(e);running=false}
 }
 bot.on('physicsTick',step)
 bot._client.on('damage_event', packet=>{if(running) request.damage(packet,bot.entity.id)})
 bot.on('entityDead',entity=>{if(running && request.died(entity.id)) lastTargetKillTick=physicsTicks})
 bot.on('entityGone',entity=>request.gone(entity.id))
 bot.on('death',()=>{if(running){dead=true;running=false;settle()}})
 const controller = {
 async start(seed, targetIds=[], lootTargetIds=targetIds){
  if(sock)throw Error('tick session already started')
  sock=net.createConnection({host:'127.0.0.1',port:19612})
  const lines=readline.createInterface({input:sock})
  const config=await new Promise((resolve,reject)=>{
   sock.once('error',reject);sock.once('connect',()=>sock.write(JSON.stringify({seed,registry:bot.registry.blocksArray.map(b=>[b.id,b.name])})+'\n'));lines.once('line',l=>resolve(JSON.parse(l)))
  })
  ;({actions,palette,version}=config);stones=new Set(config.stoneNames)
  decisionTicks=Math.max(1, Number(config.decisionTicks ?? 1))
  if (!Number.isInteger(decisionTicks) || decisionTicks < 1) throw Error('Invalid decisionTicks')
  const meat = targetIds.flatMap(id=>config.huntMeat?.[bot.entities[id]?.name] ?? [])
  huntMeats = new Set(meat)
  tracksLoot = tracksTargetLoot(config.protocol)
  strictHandoff = config.protocol === 'survival_food_v4'
  const objective = meat.length ? 'hunt_animal' : tracksLoot && targetIds.length ? 'kill_hostile' : 'survive'
  survivalFood = config.protocol === 'survival_food_v1' || tracksLoot
    ? survivalFoodTracker(bot, objective, meat, config.protocol) : null
  melee = (config.meleeState || config.protocol === 'survival_food_v4') ? meleeCooldownTracker(bot) : null
  request = new KillRequest(targetIds)
  failedHunt=null
  handoffAt = null
  lastTargetKillTick = null
  physicsTicks = 0
  stepSubTick = 0
  wallStuckCount = 0
  lastMovePos = null
  wallSealAttempts = 0
  wallSealKey = null
  wallSealCooldownUntil = 0
  targetLootAtHandoff = null
  lootSnapshot = null
  if (tracksLoot && process.env.AIMC_LOOT_LEDGER && lootTargetIds.length) {
    const ids=lootTargetIds.map(id=>bot.entities[id]?.uuid)
    try {
      if (ids.some(id=>!id)) throw Error('Cannot identify the registered loot target')
      lootSnapshot=()=>readTargetLootFrame(process.env.AIMC_LOOT_LEDGER,bot.username,ids)
      lootSnapshot()
    } catch(error) {
      this.stop()
      throw error
    }
  }
  if (!request.startTracking(visibleHuntTargets(bot,request),clock())) {
    if (!handoffBlocked(bot)) {
      this.stop()
      return {version, can_handoff:false, targets_not_visible:true}
    }
    failedHunt={reason:'target_not_visible_at_entry',remaining:request.remaining,kills:0,uncredited:0}
    request=new KillRequest()
  }
  const unsupported = request.assigned > 0 && !actions.includes(HANDOFF)
  if (unsupported && !handoffBlocked(bot)) {
    this.stop()
    return {version, can_handoff:false, targets_unsupported:true}
  }
  blocks=blockController(bot,actions,stones,()=>{shield?.lower();food?.interrupt();bow?.cancel()})
  if(actions.includes('<举盾>'))shield??=shieldController(bot)
  if(actions.includes('<吃>'))food??=foodController(bot,config.foodPriority)
  if(actions.includes('<射01>')){const api=await import('./bow.mjs');creeperPrimed=api.creeperPrimed;bow??=api.bowController(bot)}
  meleeHand=actions.includes(HANDOFF) && tickMeleeHand(bot,config.swordPriority)
  names=new EntityNames();hist=Array(10).fill('<nop>');ticks=0;dispatched=0;pending=null;dist={};choices={};lastFailure=null;dead=false;missed=0;latencySum=0;firstFrame=null
  sock.on('error',e=>{lastFailure=String(e)})
  sock.on('end',()=>{if(running)lastFailure='tick inference disconnected'})
  lines.on('line',line=>{
   try{
    const m=JSON.parse(line);pending=null
    if(!running || !current || m.tick!==current.tick || clock()-current.start>=50*decisionTicks)return
    if(!actions.includes(m.action))throw Error('unknown tick action')
    const loot = m.action === HANDOFF ? lootSnapshot?.()?.counts : null
    if (m.action === HANDOFF && handoffBlocked(bot, current.mobs, handoffContext())) return
    current.action=m.action;const what=dispatch(m.action)
    if(!firstFrame)firstFrame={tick:m.tick,input_tokens:m.input_tokens,action:m.action,dispatch:what}
    latencySum+=clock()-current.start;dispatched++;dist[what]=(dist[what]??0)+1;choices[m.action]=(choices[m.action]??0)+1
    if (what==='handoff') {
      targetLootAtHandoff=loot
      handoffAt=Date.now()
      this.stop()
    }
   }catch(e){lastFailure=String(e);running=false}
  })
  await bot.look(0,0,true);running=true;return {version, can_handoff:actions.includes(HANDOFF), ...(tracksLoot && {target_loot_available:Boolean(lootSnapshot)}), ...(unsupported && {targets_unsupported:true, defending:true})}
 },
 status(){return {ticks,dispatched,forced:missed,dispatch:dist,actions:choices,mean_latency_ms:dispatched?latencySum/dispatched:null,firstFrame,dead,error:lastFailure,version,handoff_at_ms:handoffAt,
   ...(tracksLoot && {target_loot_available:Boolean(lootSnapshot)}),...(targetLootAtHandoff && {target_loot_at_handoff:targetLootAtHandoff}),...(failedHunt && {failed_hunt:failedHunt}),requested_remaining:failedHunt?.remaining??request.remaining,
   target_kills:failedHunt?.kills??request.kills,uncredited_target_deaths:failedHunt?.uncredited??request.uncreditedDeaths}},
 stopIfSafe(){
  if (!handoffBlocked(bot, undefined, strictHandoff ? handoffContext() : null)) {
    handoffAt=Date.now()
    return this.stopAndWait()
  }
  return this.status()
 },
 async stopAndWait(){this.stop();await pendingSlotMove(bot);return this.status()},
 stop(){running=false;settle();bot.clearControlStates();if(bot.targetDigBlock)bot.stopDigging();bow?.cancel();shield?.lower();food?.interrupt();sock?.destroy();sock=null;return this.status()}
 }
 return controller
}
