import { hazardState, floatInWater } from './hazard_state.mjs'
import { bowController, creeperPrimed } from './bow.mjs'
import { blockController, dirs } from './blocks.mjs'
import { bowObservation, mobHealth, shieldController, moveFacing } from './shield.mjs'
import mineflayer from 'mineflayer'
import nbt from 'prismarine-nbt'
import { Vec3 } from 'vec3'
import { foodController } from './eating.mjs'
import { EntityNames } from './names.mjs'
import readline from 'node:readline'
import { readTargetLootFrame } from './target_loot.mjs'
import { HANDOFF, KillRequest, SafeHandoffWindow, survivalFoodTracker, tracksTargetLoot, canMelee, handoffBlocked, interruptMobs, damageFromHostile, tickEquipment, tickMeleeHand, visibleHuntTargets, passesHuntSightCheck, HOSTILE_HEALTH_SCHEMA, meleeCooldownTracker } from './targets.mjs'
import { entities } from '../../../src/environment/http-observe.ts'

const [port, username, startupMode] = process.argv.slice(2)
// The collector reads JSONL from stdout. Protocol library diagnostics belong in client.log.
console.log = console.info = console.error.bind(console)
const bot = mineflayer.createBot({ host: '127.0.0.1', port: Number(port), username,
  auth: 'offline', version: '1.20.4', respawn: false })
const clock = () => Number(process.hrtime.bigint()) / 1e6
const send = data => process.stdout.write(JSON.stringify(data) + '\n')
let current, running = false, ending = false, ticks = 0, physicsTicks = 0, stepSubTick = 0, decisionTicks = 1, limit, palette, hist, blocks
let hurt = 0, kills = 0, lastHealth = 20, killTotal = 0
let dealtTenths = 0, lastDealtTenths = 0
let syncTerminalStats = false, terminalStats = null
let meleeHand, melee = null, trackMelee = false, lastTargetKillTick = null, huntMeats = new Set()
let actions, names, food, stones, shield, bow, killObjective='ik_husk'
let requestedTypes = [], request = new KillRequest()
let handoff = null, hostileDamage = false, targetKills = 0
let strictHandoff=false
let handoffMinTick, safeWindow, survivalFood, ledgerFile, lootSnapshot, windowStarted = false, observedTicks = 0
bot.on('playerCollect', (collector, item) => { if (running) survivalFood?.collect(collector, item) })
const projectileHits = [], arrowDamage = [], pendingHits = new Map()
const damageTypes=new Map(), pendingDamageTypes=[], hurtEvents=[]
let arrowType
bot._client.on('registry_data', p=>{
  const types=p.codec.value['minecraft:damage_type']
  for (const t of nbt.simplify(types).value) damageTypes.set(t.id,t.name)
  arrowType=nbt.simplify(types).value.find(t=>t.name==='minecraft:arrow').id
})
bot._client.on('damage_event', p=>{
  if(!running)return
  if(p.entityId===bot.entity.id) pendingDamageTypes.push(damageTypes.get(p.sourceTypeId) ?? 'unknown')
  if ((handoff || safeWindow) && p.entityId === bot.entity.id && damageFromHostile(bot, p)) hostileDamage = true
  if (!handoff) request.damage(p, bot.entity.id)
  if(!bow || handoff)return
  const e=bot.entities[p.entityId]
  if(!e || (!request.pending.has(e.id) && !entities(bot,Infinity,['hostile']).some(mob=>mob.id===e.id)))return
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
bot.on('entityGone', e=>{
  pendingHits.delete(e.id)
  request.gone(e.id)
})
bot.on('entityDead', e=>{
  if (running && !handoff && request.died(e.id)) {
    targetKills++
    lastTargetKillTick = physicsTicks
  }
})
const placed = []
bot.on('blockPlaced', (_, block) => { if (running) placed.push(block.name) })
let healed = 0
bot.once('spawn', async () => {
  // Registration only creates the offline player save before the scenario reset.
  if (startupMode !== '--register-player') await bot.waitForChunksToLoad()
  send({kind:'ready', registry:bot.registry.blocksArray.map(b=>[b.id,b.name])})
})
bot.on('health', () => {
  if(running && bot.health<lastHealth) hurtEvents.push({types:[...new Set(pendingDamageTypes)],hp:lastHealth-bot.health,physics_tick:physicsTicks})
  pendingDamageTypes.length=0
  if (running && handoff) {
    if (hostileDamage) handoff.damage += Math.max(0, lastHealth - bot.health)
  } else if (running) {
    if (hostileDamage && bot.health < lastHealth) safeWindow?.reset()
    hurt += Math.max(0,lastHealth-bot.health)
    healed += Math.max(0,bot.health-lastHealth)
  }
  hostileDamage = false
  lastHealth=bot.health
})
bot._client.on('scoreboard_score', p=>{
  if(p.scoreName==='it_dealt' && p.itemName===username){
    if(running || terminalStats) dealtTenths += p.value - lastDealtTenths
    lastDealtTenths = p.value
  }
  if(p.scoreName===killObjective && p.itemName===username){
    if(running || terminalStats) kills+=Math.max(0,p.value-killTotal)
    killTotal=p.value
  }
  completeTerminalStats()
})
function handoffContext(sfObs = survivalFood?.observe(lootSnapshot?.())) {
  if (!survivalFood) return null
  const recentTargetKill = lastTargetKillTick !== null && physicsTicks - lastTargetKillTick <= 25
  return { request, survivalFoodObservation: sfObs, meats: huntMeats, recentTargetKill, strictHandoff }
}
function observe(tick=false, nearby=interruptMobs(bot,request.pending)){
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
  const mobs=nearby.map(e=>({...e,position:point(e.pos),can_melee:passesHuntSightCheck(e) && canMelee(bot,bot.entities[e.id])}))
  if(shield){
    for(const mob of mobs){
      if(mob.name==='skeleton' || mob.name==='stray'){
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
  return {observation:{...hazardState(bot),combat_observation_schema:HOSTILE_HEALTH_SCHEMA,...(sfObs && {survival_food:sfObs}),requested_remaining:request.remaining,handoff_locked:handoffBlocked(bot,mobs,handoffContext(sfObs)),block_mask:blocks.mask(origin),...(equipment && {equipment}),...(meleeState && {melee_state:meleeState}),...(bowState && {bow_state:bowState}),position:point(p.toArray()),local_map:{radius:4,origin:origin.toArray(),layers},nearby_entities:mobs,...(shield && {shield_state:shield.state()}),...(food && {food_state:food.state()})},targets}
}
function settle(now,dead=false,targetLostMs=null,health=bot.health){
  if(!current) return
  const a=current.action ?? '<nop>'
  hist=[...hist.slice(1),a]
  const hits=arrowDamage.splice(0)
  const rangedHp=hits.reduce((total,hit)=>total+hit.hp,0)
  send({kind:'settled',tick:current.tick,action:a,forced:current.action==null,
    ...(targetLostMs !== null && {target_lost_ms:targetLostMs}),
    start:current.start,end:now,latency:current.latency??null,dispatch:current.dispatch??'deadline_nop',target_id:current.targetId??null,...(meleeHand && current.meleeItem && {melee_item:current.meleeItem}),
    ...(bow && {bow_events:bow.drain(),projectile_hits:projectileHits.splice(0),arrow_damage:hits,melee_stat_hp:dealtTenths/10}),damage:hurt,hurt_events:hurtEvents.splice(0),monster_damage_hp:dealtTenths/10+rangedHp,healed,assigned_targets:request.assigned,target_kills:targetKills,food_events:food?.drain() ?? [],placed:placed.splice(0),kills,dead,health})
  hurt=0;dealtTenths=0;healed=0;kills=0;targetKills=0;current=null
}
function finish(dead=false, handoffTimeoutMs=null, targetLostMs=null, targetLootAtTimeout=null){
  if(!running) return
  const continuing=bow && !dead ? observe().observation : null
  const end = {dead, handoffTimeoutMs, targetLostMs, targetLootAtTimeout,
    observation: dead ? null : (continuing ?? observe().observation),
    at: clock(), health: bot.health}
  running=false
  bow?.cancel()
  shield?.lower()
  food?.interrupt()
  bot.clearControlStates()
  if(bot.targetDigBlock) bot.stopDigging()
  if (handoff) handoff.elapsed_ms = end.at - handoff.start
  if (syncTerminalStats) {
    terminalStats = {end, expected: null, timeout: null}
    send({kind: 'finishing'})
  } else {
    emitEnd(end)
  }
}
function emitEnd({dead, handoffTimeoutMs, targetLostMs, targetLootAtTimeout, observation, at, health}) {
  settle(at,dead,targetLostMs,health)
  send({kind:'end',dead,handoff,...(survivalFood && {observed_ticks:observedTicks}),...(targetLootAtTimeout && {target_loot_at_timeout:targetLootAtTimeout}),handoff_timeout_ms:handoffTimeoutMs,target_lost_ms:targetLostMs,uncredited_target_deaths:request.uncreditedDeaths,post_handoff_kills:kills,post_handoff_dealt_tenths:dealtTenths,health,ticks,history:hist,observation})
}
function completeTerminalStats() {
  const expected = terminalStats?.expected
  if (!expected || expected.kills !== killTotal || expected.dealtTenths !== lastDealtTenths) return
  const {end, timeout} = terminalStats
  terminalStats = null
  clearTimeout(timeout)
  emitEnd(end)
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
    if(meleeHand){
      if(!meleeHand.select())return 'staging_melee_hand'
    }else bot.setQuickBarSlot(0)
    current.meleeItem=bot.heldItem?.name ?? 'empty_hand'
    bot.attack(e);melee?.reset(physicsTicks);return 'attack_sent'
  }
  return blocks.dispatch(a,current.origin)
}
bot.on('death',()=>finish(true))
bot.on('physicsTick',()=>{
  if(!running)return
  floatInWater(bot)
  const start=clock()
  if (survivalFood) {
    if (windowStarted) observedTicks++
    windowStarted = true
    if (observedTicks >= limit) {
      const lootAtTimeout = handoff ? null : lootSnapshot?.()?.counts
      finish(false,null,null,lootAtTimeout)
      return
    }
  }
  if(handoff){
    physicsTicks++
    handoff.ticks++
    if(!survivalFood && start-handoff.start>=30000) finish()
    return
  }
  if(physicsTicks>=limit && !actions.includes(HANDOFF)){finish();return}
  const nearby=interruptMobs(bot,request.pending)
  if (!survivalFood && request.remaining) {
    const lost=request.lostTarget(visibleHuntTargets(bot,request,nearby),start)
    if (lost) { finish(false,null,lost.elapsed); return }
  }
  if (current && stepSubTick + 1 < decisionTicks) {
    stepSubTick++
    physicsTicks++
    if (shield || bow) {
      const mobs = nearby.map(e => ({...e, position:{x:e.pos[0],y:e.pos[1],z:e.pos[2]}}))
      if (shield) {
        for (const mob of mobs) {
          if (mob.name==='skeleton' || mob.name==='stray') mob.archery=bowObservation(bot,bot.entities[mob.id])
        }
        shield.tick(mobs)
        if (shield.state().raised && current.action?.startsWith('<向')) moveFacing(bot, ...dirs[current.action[2]])
      }
      if (bow) bow.advance(physicsTicks, mobs)
    }
    if (safeWindow) {
      const blocked = handoffBlocked(bot, nearby, handoffContext())
      const eligible = bot.health > 0 && ticks >= handoffMinTick && request.remaining === 0 && !blocked
      const elapsed = safeWindow.observe(start, eligible)
      if (elapsed >= 30000) { finish(false, elapsed); return }
    }
    return
  }
  if (current) physicsTicks++
  stepSubTick = 0
  settle(start)
  bot.clearControlStates()
  floatInWater(bot)
  const {observation,targets}=observe(true,nearby)
  if (safeWindow) {
    const eligible = bot.health > 0 && ticks >= handoffMinTick &&
      observation.requested_remaining === 0 && !observation.handoff_locked
    const elapsed = safeWindow.observe(start, eligible)
    if (elapsed >= 30000) { finish(false, elapsed); return }
  }
  current={tick:ticks++,start,origin:new Vec3(...observation.local_map.origin),targets,mobs:observation.nearby_entities}
  const requestedDistances = [...request.pending].map(id => {
    const entity = bot.entities[id]
    return {id, distance:entity?.isValid ? entity.position.distanceTo(bot.entity.position) : null}
  })
  send({kind:'frame',tick:current.tick,physics_tick:physicsTicks,start,read_ms:clock()-start,history:hist,observation,
    requested_distances:requestedDistances})
})
readline.createInterface({input:process.stdin}).on('line',line=>{
  const m=JSON.parse(line)
  if(m.cmd==='config'){
    actions=m.actions
    syncTerminalStats = m.syncTerminalStats === true
    decisionTicks=Math.max(1, Number(m.decisionTicks ?? 1))
    if (!Number.isInteger(decisionTicks) || decisionTicks < 1) throw Error('Invalid decisionTicks')
    handoffMinTick=m.handoffMinTick
    if (m.survivalFood) {
      survivalFood=survivalFoodTracker(bot, m.survivalFood.objective, m.survivalFood.meats, m.survivalFood.protocol)
      huntMeats=new Set(m.survivalFood.meats ?? [])
      if (tracksTargetLoot(m.survivalFood.protocol)) ledgerFile=m.survivalFood.ledgerFile
    }
    else if (actions.includes(HANDOFF) && handoffMinTick != null) safeWindow=new SafeHandoffWindow()
    strictHandoff = m.survivalFood?.protocol === 'survival_food_v4'
    trackMelee = Boolean(m.meleeState || m.survivalFood?.protocol === 'survival_food_v4')
    meleeHand=m.swordPriority && tickMeleeHand(bot,m.swordPriority)
    requestedTypes=m.requestedTypes ?? []
    stones=new Set(m.stoneNames)
    blocks=blockController(bot,actions,stones,()=>{shield?.lower();food?.interrupt();bow?.cancel()})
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
    physicsTicks=0;stepSubTick=0;lastTargetKillTick=null
    melee = trackMelee ? meleeCooldownTracker(bot) : null
    if (ledgerFile) {
      lootSnapshot=()=>readTargetLootFrame(ledgerFile, bot.username, m.lootTargetUuids)
      lootSnapshot()
    }
    const uuids = m.requestedUuids && new Set(m.requestedUuids)
    request = new KillRequest(entities(bot,32,requestedTypes)
      .filter(entity=>!uuids || uuids.has(bot.entities[entity.id].uuid)).map(entity=>entity.id))
    const missingThreat = m.requireThreat && !handoffBlocked(bot)
    if (missingThreat || request.assigned !== requestedTypes.length || !request.startTracking(visibleHuntTargets(bot,request),clock())) {
      send({kind:'end',entry_rejected:true,...(missingThreat && {entry_reason:'no_visible_threat_at_entry'}),dead:false,handoff:null,ticks:0,history:Array(10).fill('<nop>'),
        post_handoff_kills:0,post_handoff_dealt_tenths:0,uncredited_target_deaths:0,observation:observe().observation})
      return
    }
    hist=Array(10).fill('<nop>');hurt=0;kills=0;lastHealth=bot.health;running=true;return
  }
  if(m.cmd==='quit'){ending=true;bot.quit();return}
  if (m.cmd === 'terminal_stats' && terminalStats) {
    terminalStats.expected = {kills: m.kills, dealtTenths: m.dealtTenths}
    terminalStats.timeout = setTimeout(() => {
      send({kind: 'terminal_stats_timeout', kills: killTotal, dealtTenths: lastDealtTenths})
    }, 2000)
    completeTerminalStats()
    return
  }
  if(!running || !current || m.tick!==current.tick || clock()-current.start>=50*decisionTicks)return
  if(!actions.includes(m.action))throw Error('unknown action')
  const lootAtHandoff = m.action === HANDOFF ? lootSnapshot?.()?.counts : null
  if (m.action === HANDOFF && handoffBlocked(bot, current.mobs, handoffContext())) {
    current.dispatch='handoff_blocked'
    return
  }
  current.action=m.action
  current.latency=clock()-current.start
  if (m.action===HANDOFF) {
    current.dispatch='handoff'
    settle(clock())
    handoff={start:clock(),ticks:0,damage:0,unfinished:request.remaining,
             ...(lootAtHandoff && {target_loot_at_handoff:lootAtHandoff})}
    bot.clearControlStates()
  floatInWater(bot)
    if(bot.targetDigBlock) bot.stopDigging()
    bow?.cancel()
    shield?.lower()
    food?.interrupt()
  } else current.dispatch=dispatch(m.action)
})
bot.on('kicked', reason=>console.error('kicked',reason))
bot.on('error', e=>console.error(e))
bot.on('end',()=>process.exit(ending?0:2))
process.stdin.on('end',()=>{ending=true;bot.quit()})

