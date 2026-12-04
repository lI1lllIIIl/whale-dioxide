import assert from 'node:assert/strict'
import { test } from 'node:test'
import net from 'node:net'
import { EventEmitter } from 'node:events'
import { Duplex } from 'node:stream'
import { readTargetLoot, readTargetLootFrame } from '../scripts/experiments/tick_interrupt/target_loot.mjs'
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { tickController } from '../scripts/experiments/tick_interrupt/embedded.mjs'
import zlib from 'node:zlib'
import { Vec3 } from 'vec3'
import WorldSync from 'prismarine-world/src/worldsync.js'
import { canMelee, handoffBlocked, interruptMobs, KillRequest, meleeCooldownTracker, SafeHandoffWindow, survivalFoodTracker, visibleHuntTargets } from '../scripts/experiments/tick_interrupt/targets.mjs'
import { shieldController } from '../scripts/experiments/tick_interrupt/shield.mjs'
import { bowController } from '../scripts/experiments/tick_interrupt/bow.mjs'
import { pendingSlotMove } from '../scripts/experiments/tick_interrupt/inventory.mjs'
import { blockController } from '../scripts/experiments/tick_interrupt/blocks.mjs'
import nbt from 'prismarine-nbt'
import { resetPlayer, offlineUUID } from '../scripts/reset_interrupt_player.mjs'

test('food hunter observes real armor, matching ground meat and its own collection only', () => {
  const bot = {entity:{id:4, position:new Vec3(0.5,64,0.5)}, inventory:{slots:[]}, entities:{}}
  bot.inventory.slots[6] = {name:'iron_chestplate'}
  const item = {id:7, name:'item', type:'object', position:new Vec3(2.5,63,0.5),
                getDroppedItem:()=>({name:'porkchop', count:2})}
  bot.entities[7] = item
  const tracker = survivalFoodTracker(bot, 'hunt_animal', ['porkchop'])
  tracker.collect({id:9}, item)
  assert.deepEqual(tracker.observe(), {objective:'hunt_animal',armor:[null,'iron_chestplate',null,null],
    food_drops:[{name:'porkchop',dx:2,dy:-1,dz:0}],meat_picked:false})
  tracker.collect(bot.entity, item)
  assert.equal(tracker.observe().meat_picked, true)
})

test('loot state counts only assigned UUIDs and actual pickups by this player', t => {
  const dir=mkdtempSync(join(tmpdir(),'aimc-loot-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const file=join(dir,'target-loot-ledger.json')
  writeFileSync(file,JSON.stringify({schema:1,revision:23,item_sources:{inside:'a',elsewhere:'c'},targets:{
    a:{dead:true,killed_by:['A'],dropped:{mutton:2,white_wool:1},picked:{A:{mutton:1},B:{mutton:1}}},
    b:{dead:true,killed_by:[],dropped:{mutton:2},picked:{}},
    c:{dead:true,killed_by:['A'],dropped:{mutton:10},picked:{A:{mutton:10}}}}}))
  assert.deepEqual(readTargetLoot(file,'A',['a','a','b']),{revision:23,target_deaths:2,player_killed_targets:1,
    dropped_units:5,player_picked_units:1,dropped_by_item:{mutton:4,white_wool:1},player_picked_by_item:{mutton:1}})
  assert.throws(()=>readTargetLoot(file,'A',['unregistered']),/Unregistered/)
  const frame=readTargetLootFrame(file,'A',['a','b'])
  assert.equal(frame.owns('inside'),true)
  assert.equal(frame.owns('elsewhere'),false)
  assert.equal(frame.owns('ordinary'),false)
  assert.equal(frame.owns(undefined),null)
})

test('v2 observes every known current drop inside the 16-block sphere and retains only own meat pickup', () => {
  const bot={entity:{id:7,position:new Vec3(.5,64,.5)},inventory:{slots:[]},entities:{}}
  const drop=(id,name,x)=>({id,name:'item',position:new Vec3(x,64,.5),getDroppedItem:()=>({name,count:1})})
  const pork=drop(10,'porkchop',2.2)
  bot.entities[10]=pork
  for(let i=0;i<25;i++)bot.entities[30+i]=drop(30+i,'feather',3+i/10)
  bot.entities[60]=drop(60,'diamond',16.5)
  bot.entities[61]=drop(61,'coal',16.501)
  const hunter=survivalFoodTracker(bot,'hunt_animal',['porkchop'],'survival_food_v2')
  const survivor=survivalFoodTracker(bot,'survive',[],'survival_food_v2')
  const first=hunter.observe()
  assert.equal(first.item_drops.length,27)
  assert.deepEqual(first.item_drops,survivor.observe().item_drops)
  assert.deepEqual(first.item_drops.at(-1),{name:'diamond',dx:16,dy:0,dz:0,target_source:null})
  assert.equal(first.target_picked,null)
  pork.uuid='pig-drop'
  const proven=hunter.observe({owns:id=>id==='pig-drop',counts:{player_picked_by_item:{porkchop:1}}})
  assert.equal(proven.food_drops[0].target_source,true)
  assert.deepEqual(proven.target_picked,{porkchop:1})
  assert.deepEqual(first.food_drops,[first.item_drops[0]])
  pork.isValid=false
  delete bot.entities[60]
  assert.equal(hunter.observe().item_drops.length,25)
  assert.deepEqual(hunter.observe().food_drops,[])
  assert.equal(hunter.observe().meat_picked,false)
})

test('offline player reset survives a real NBT round trip and removes carried state', async () => {
  const parsed = { type:'compound',name:'',value:{
    UUID:{type:'intArray',value:[1,2,3,4]},
    ActiveEffects:{type:'list',value:{type:'compound',value:[{Id:{type:'byte',value:19}}]}},
  } }
  const initial = { health:4,food:8,saturation:0,inventory:{bow:1,arrow:4},
    position:{x:.5,y:100,z:.5},yaw:0,pitch:0,xp_level:0,selected_slot:0 }
  const data=zlib.gzipSync(nbt.writeUncompressed(resetPlayer(parsed,initial),'big'))
  const actual=nbt.simplify((await nbt.parse(data)).parsed)
  assert.equal(actual.Health,4); assert.equal(actual.foodLevel,8); assert.equal(actual.foodSaturationLevel,0)
  assert.equal(actual.XpLevel,0); assert.equal(actual.XpTotal,0); assert.equal(actual.SelectedItemSlot,0)
  assert.deepEqual(actual.Pos,[.5,100,.5]); assert.deepEqual(actual.UUID,[1,2,3,4])
  assert.deepEqual(actual.ActiveEffects,[])
  assert.deepEqual(actual.Inventory,[{Slot:0,id:'minecraft:bow',Count:1},{Slot:1,id:'minecraft:arrow',Count:4}])
  assert.match(offlineUUID('AIMCI00'),/^[0-9a-f-]{14}3[0-9a-f-]{21}$/)
  assert.notEqual(offlineUUID('AIMCI00'),offlineUUID('AIMCI01'))
})

test('block mask and dispatch agree on material, support, player overlap and in-flight placement', async () => {
  const origin = new Vec3(0, 0, 0)
  const floor = origin.offset(1,-1,0)
  let items = [], supported = true, canDig = true
  let finishPlace
  const bot = {
    entity: {position:new Vec3(.5,0,.5)},
    inventory: {items: () => items}, QUICK_BAR_START:36,
    blockAt(pos) {
      return {position:pos, boundingBox:supported && pos.equals(floor) ? 'block' : 'empty'}
    },
    canDigBlock: () => canDig,
    setQuickBarSlot() {},
    _placeBlockWithOptions: () => new Promise(resolve => {finishPlace=resolve}),
  }
  const names=['<向东>', '<挖东-1>', '<放东+0>', '<攻击01>']
  const c=blockController(bot,names,new Set(),()=>{})
  assert.equal(c.mask(origin),1)
  assert.equal(c.dispatch('<放东+0>',origin),'no_support_or_item')
  items=[{name:'dirt',slot:36}]
  assert.equal(c.mask(origin),3)
  bot.entity.position.x=.9
  assert.equal(c.mask(origin),1)
  assert.equal(c.dispatch('<放东+0>',origin),'place_unavailable')
  bot.entity.position.x=.5
  supported=false
  assert.equal(c.mask(origin),0)
  assert.equal(c.dispatch('<挖东-1>',origin),'no_diggable_block')
  assert.equal(c.dispatch('<放东+0>',origin),'no_support_or_item')
  supported=true
  canDig=false
  assert.equal(c.mask(origin),2)
  assert.equal(c.dispatch('<放东+0>',origin),'place_sent')
  assert.equal(c.mask(origin),0)
  assert.equal(c.dispatch('<放东+0>',origin),'place_unavailable')
  finishPlace()
  await new Promise(resolve=>setImmediate(resolve))
  assert.equal(c.mask(origin),2)
})

test('handoff uses live 3D range and block sight for each living hostile', () => {
  const player = { position:new Vec3(.5,0,.5), eyeHeight:1.62 }
  const zombie = { id:1, name:'zombie', type:'hostile', position:new Vec3(10.5,0,.5),
    height:1.95, metadata:[20] }
  let wall = false
  const world = { raycast:WorldSync.prototype.raycast,
    getBlock:pos=>({shapes:wall && Math.floor(pos.x)===5 ? [[0,0,0,1,1,1]] : []}) }
  const bot = { entity:player, entities:{1:zombie}, world,
    registry:{entitiesByName:{zombie:{metadataKeys:['health']}}} }
  assert.equal(handoffBlocked(bot),true)
  zombie.position.y=.01 // 3D distance rounds to 10.0 but exceeds ten blocks.
  assert.equal(handoffBlocked(bot),false)
  zombie.position.y=0
  wall=true
  assert.equal(handoffBlocked(bot),false)
  bot.entities[2]={...zombie,id:2,position:new Vec3(.5,0,3.5)}
  assert.equal(handoffBlocked(bot),true)
  bot.entities[2].metadata=[0]
  assert.equal(handoffBlocked(bot),false)
  bot.entities[2]={...bot.entities[2],name:'pig',type:'animal',metadata:[10]}
  assert.equal(handoffBlocked(bot),false)
})

test('V4 blocks the dangerous zombie and primed-creeper handoffs from the R16 receipts', () => {
  const player = { position:new Vec3(.5,0,.5), eyeHeight:1.62 }
  const world = { raycast:WorldSync.prototype.raycast,
    getBlock:pos=>({shapes:Math.floor(pos.x)===2 ? [[0,0,0,1,1,1]] : []}) }
  const registry = { entitiesByName:{
    zombie:{metadataKeys:['health']},
    creeper:{metadataKeys:['health','swell_dir','is_ignited']},
  }}
  const zombie = {id:1,name:'zombie',type:'hostile',position:new Vec3(10.9,0,.5),
    height:1.95,metadata:[20],velocity:new Vec3(-.1,0,0)}
  const bot = {entity:player,entities:{1:zombie},world,registry}
  const v4 = {strictHandoff:true}
  for (const distance of [10.1,10.3,10.4]) {
    zombie.position.x = .5 + distance
    assert.equal(handoffBlocked(bot, [], v4),true)
  }
  zombie.position.x = 17
  assert.equal(handoffBlocked(bot, [], v4),true)
  zombie.velocity.x = .1
  assert.equal(handoffBlocked(bot, [], v4),false)
  const creeper = {...zombie,name:'creeper',position:new Vec3(4.1,0,.5),metadata:[20,1,false]}
  bot.entities[1] = creeper
  assert.equal(handoffBlocked(bot, [], v4),true)
  creeper.position.x = 17
  assert.equal(handoffBlocked(bot, [], v4),true)
  creeper.metadata[0] = 0
  assert.equal(handoffBlocked(bot, [], v4),false)
})

test('a safe handoff window counts continuous wall time and restarts after danger or damage', () => {
  const window = new SafeHandoffWindow()
  assert.equal(window.observe(0,false),0)
  assert.equal(window.observe(40000,true),0)
  assert.equal(window.observe(69999,true),29999)
  assert.equal(window.observe(70000,false),0)
  assert.equal(window.observe(70050,true),0)
  window.reset()
  assert.equal(window.observe(100050,true),0)
  assert.equal(window.observe(130050,true),30000)
})

test('only a requested death with an observed final bot hit completes a kill', () => {
  const request = new KillRequest([11, 12, 13, 14])
  const hit = (id, source) => request.damage({entityId:id, sourceCauseId:source + 1}, 5)
  hit(11, 5)
  assert.equal(request.died(11), true)
  assert.equal(request.died(11), false)
  hit(12, 5)
  hit(12, 7)
  assert.equal(request.died(12), false)
  hit(13, 5)
  request.gone(13)
  assert.equal(request.uncreditedDeaths, 1)
  assert.equal(request.died(13), false)
  assert.equal(request.died(99), false)
  assert.equal(request.remaining, 3)
  assert.equal(request.kills, 1)
  assert.equal(request.uncreditedDeaths, 2)
  assert.deepEqual([...request.pending], [14])
})

test('only the exact remaining animal resets its loss deadline', () => {
  const hunt = new KillRequest([3, 8])
  assert.equal(hunt.startTracking(new Set([3, 9]), 0), false)
  assert.equal(hunt.startTracking(new Set([3, 8]), 10), true)
  hunt.damage({entityId:3,sourceCauseId:6},5)
  assert.equal(hunt.died(3), true)
  assert.equal(hunt.lostTarget(new Set([9]), 30009), null)
  assert.equal(hunt.lostTarget(new Set([8]), 30009), null)
  hunt.gone(8)
  assert.equal(hunt.lostTarget(new Set([9]), 60008), null)
  assert.deepEqual(hunt.lostTarget(new Set([9]), 60009), {id:8,elapsed:30000})
  assert.equal(new KillRequest().lostTarget(new Set(), 120000), null)
})

for (const protocol of ['survival_food_v2','survival_food_v3']) test(`embedded ${protocol} passes the shared current drops and explicit hostile goal to inference`, async t => {
  const config={version:2,protocol,actions:['<交回>','<射01>','<举盾>','<nop>'],
    palette:{},stoneNames:[],swordPriority:[],huntMeat:{sheep:['mutton']}}
  let first
  t.mock.method(net,'createConnection',()=>{
    const socket=new Duplex({read(){},write(data,_encoding,done){
      const frame=JSON.parse(data)
      if(frame.registry)this.push(JSON.stringify(config)+'\n')
      else first=frame
      done()
    }})
    queueMicrotask(()=>socket.emit('connect'))
    return socket
  })
  const mob={id:8,name:'zombie',type:'hostile',position:new Vec3(2,0,0),width:.6,height:1.95,isValid:true,metadata:[20]}
  const item={id:9,name:'item',position:new Vec3(3,1,0),getDroppedItem:()=>({name:'iron_ingot',count:1})}
  const bot=Object.assign(new EventEmitter(),{
    entity:{position:new Vec3(0,0,0),eyeHeight:1.62,metadata:[]},entities:{8:mob,9:item},_client:new EventEmitter(),
    registry:{blocksArray:[],entitiesByName:{zombie:{metadataKeys:['health']},player:{metadataKeys:['living_entity_flags']}}},
    inventory:{slots:Array(46).fill(null),items:()=>[]},QUICK_BAR_START:36,
    game:{minY:-64},oxygenLevel:20,
    world:{raycast:()=>null},blockAt:()=>null,look:async()=>{},clearControlStates(){},setControlState(){},
  })
  const controller=tickController(bot)
  await controller.start(1,[8],[])
  bot.emit('physicsTick')
  assert.equal(controller.status().error,null)
  assert.deepEqual(first.observation.survival_food,survivalFoodTracker(bot,'kill_hostile',[],protocol).observe())
  assert.equal(first.observation.handoff_locked,true)
  assert.equal(first.observation.combat_observation_schema,'hostile_health_v1')
  const observedMonster=first.observation.nearby_entities.find(m=>m.id===8)
  assert(observedMonster.requested)
  assert.equal(observedMonster.health,20)
  controller.stop()
})

test('native controller finishes a lost hunt only after the nearby threat clears', async t => {
  let now=0
  t.mock.method(process.hrtime,'bigint',()=>BigInt(now)*1000000n)
  const config={version:1,actions:['<交回>','<射01>','<举盾>','<nop>'],palette:{},stoneNames:[],swordPriority:[]}
  t.mock.method(net,'createConnection',()=>{
    const socket=new Duplex({read(){},write(data,_encoding,done){
      if(JSON.parse(data).registry) this.push(JSON.stringify(config)+'\n')
      done()
    }})
    queueMicrotask(()=>socket.emit('connect'))
    return socket
  })
  const chicken={id:7,name:'chicken',type:'animal',position:new Vec3(2,0,0),width:.4,height:.7,isValid:true,metadata:[4]}
  const bot=Object.assign(new EventEmitter(),{
    entity:{position:new Vec3(0,0,0),eyeHeight:1.62,metadata:[]},entities:{7:chicken},
    _client:new EventEmitter(),registry:{blocksArray:[],entitiesByName:{
      chicken:{metadataKeys:['health']},zombie:{metadataKeys:['health']},player:{metadataKeys:['living_entity_flags']}}},
    inventory:{slots:Array(46).fill(null),items:()=>[]},QUICK_BAR_START:36,
    game:{minY:-64},oxygenLevel:20,
    world:{raycast:()=>null},blockAt:()=>null,look:async()=>{},clearControlStates(){},setControlState(){},
  })
  const controller=tickController(bot)
  assert.equal((await controller.start(1,[7])).can_handoff,true)
  bot.emit('physicsTick')
  delete bot.entities[7]
  bot.entities[8]={...chicken,id:8,name:'zombie',type:'hostile'}
  now=30000
  bot.emit('physicsTick')
  let status=controller.status()
  assert.equal(status.error,null)
  assert.equal(status.failed_hunt.reason,'target_lost')
  assert.equal(status.requested_remaining,1)
  assert.equal(status.handoff_at_ms,null)
  delete bot.entities[8]
  now+=50
  bot.emit('physicsTick')
  status=controller.status()
  assert.equal(status.error,null)
  assert.ok(status.handoff_at_ms)
  assert.equal(status.failed_hunt.entity_id,7)
})

test('only an assigned animal stays in the observation behind a wall while its loss clock advances', () => {
  let wall = false
  const animal={id:7,type:'animal',name:'chicken',height:.7,isValid:true,metadata:[4],position:new Vec3(32,0,0)}
  const bot={entity:{position:new Vec3(0,0,0),eyeHeight:1.62},entities:{7:animal},
    registry:{entitiesByName:{chicken:{metadataKeys:['health']}}},
    world:{raycast:WorldSync.prototype.raycast,getBlock:p=>({shapes:wall && p.x===10 ? [[0,0,0,1,1,1]] : []})}}
  const request=new KillRequest([7])
  const other={...animal,id:8,position:new Vec3(5,0,0)}
  bot.entities[8]=other
  assert.deepEqual(interruptMobs(bot,request.pending).map(m=>[m.id,m.line_of_sight]), [[7,true]])
  assert.equal(request.startTracking(visibleHuntTargets(bot,request),0),true)
  wall=true
  const tracked=interruptMobs(bot,request.pending)
  assert.deepEqual(tracked.map(m=>[m.id,m.pos,m.requested,m.line_of_sight]), [[7,[32,0,0],true,false]])
  const sighted=visibleHuntTargets(bot,request,tracked)
  assert.equal(request.lostTarget(sighted,29999),null)
  assert.equal(request.lostTarget(sighted,30000).id,7)
  assert.equal(request.startTracking(visibleHuntTargets(bot,request),0),false)
  wall=false
  animal.position.x=32.01
  assert.deepEqual(interruptMobs(bot,request.pending),[])
  animal.position.x=6
  animal.metadata=[0]
  assert.deepEqual(interruptMobs(bot,request.pending),[])
})

test('an occluded assigned monster keeps its identity without resetting the visibility clock', () => {
  let wall = false
  const zombie = {id:7,type:'hostile',name:'zombie',height:1.95,width:.6,isValid:true,
    metadata:[20],position:new Vec3(2,0,0)}
  const bot = {entity:{position:new Vec3(0,0,0),eyeHeight:1.62},entities:{7:zombie},
    registry:{entitiesByName:{zombie:{metadataKeys:['health']}}},
    world:{raycast:WorldSync.prototype.raycast,
      getBlock:p=>({shapes:wall && p.x===1 ? [[0,0,0,1,1,1]] : []})}}
  const request = new KillRequest([7])
  assert.equal(request.startTracking(visibleHuntTargets(bot,request),0),true)
  assert.equal(canMelee(bot,zombie),true)
  wall = true
  const tracked = interruptMobs(bot,request.pending)
  assert.deepEqual(tracked.map(mob=>[mob.id,mob.requested,mob.line_of_sight]),[[7,true,false]])
  assert.equal(canMelee(bot,zombie),false)
  const visible = visibleHuntTargets(bot,request,tracked)
  assert.equal(visible.size,0)
  assert.deepEqual(request.lostTarget(visible,30000),{id:7,elapsed:30000})
})

test('melee checks live health, eye-to-hitbox reach and block shapes', () => {
  const player = {position:new Vec3(.5,0,.5), eyeHeight:1.62}
  const mob = {name:'pig', position:new Vec3(3.7,0,.5), isValid:true, height:.9, width:.9, metadata:[10]}
  let wall = false
  const bot = {entity:player, registry:{entitiesByName:{pig:{metadataKeys:['health']}}},
    world:{raycast:WorldSync.prototype.raycast,
      getBlock:p=>({shapes:wall && Math.floor(p.x)===2 ? [[0,0,0,1,1,1]] : []})}}
  assert.equal(canMelee(bot,mob),true)
  wall=true
  assert.equal(canMelee(bot,mob),false)
  wall=false
  mob.position.y=-1
  assert.equal(canMelee(bot,mob),false)
  mob.position.y=0
  mob.metadata=[0]
  assert.equal(canMelee(bot,mob),false)
})

test('a raised shield tracks a live visible drawing archer before the nearest hostile, ignoring livestock', () => {
  const animal={id:1,name:'pig',type:'animal'}, zombie={id:2,name:'zombie',type:'hostile'}
  const archer={id:3,name:'skeleton',type:'hostile',archery:{line_of_sight:true,drawing:true}}
  const mobs=[animal,zombie,archer], faced=[]
  const bot={entity:{yaw:0,pitch:0}, _client:{on(){}}, inventory:{slots:{45:{name:'shield'}}},
    setControlState(){}, activateItem(){}, lookAt(p){faced.push(p.x)},
    registry:{entitiesByName:Object.fromEntries(mobs.map(m=>[m.name,{metadataKeys:['health']}]))},
    entities:Object.fromEntries(mobs.map(m=>[m.id,{...m,height:1,isValid:true,metadata:[10],position:new Vec3(m.id,0,0)}]))}
  const shield=shieldController(bot)
  shield.raise(mobs)
  bot.entities[3].metadata=[0]
  shield.tick(mobs)
  shield.tick([animal])
  assert.deepEqual(faced,[3,2])
})

test('cancelling an in-flight shield or bow swap cannot activate it after handoff', async () => {
  const slots=Array(46).fill(null)
  for (const [slot,name] of [[10,'bow'],[11,'shield'],[12,'arrow'],[45,'torch']]) {
    slots[slot]={name,slot,count:1}
  }
  let complete, uses=0
  const bot={
    QUICK_BAR_START:36, entity:{metadata:[]}, _client:{on(){}},
    registry:{entitiesByName:{player:{metadataKeys:['living_entity_flags']}}},
    inventory:{slots, items:()=>slots.slice(9,45).filter(Boolean), firstEmptyHotbarSlot:()=>36},
    activateItem(){uses++},
    moveSlotItem(source,destination){
      return new Promise(resolve=>{complete=()=>{
        const old=slots[destination]
        slots[destination]={...slots[source],slot:destination}
        slots[source]=old && {...old,slot:source}
        resolve()
      }})
    },
  }
  const shield=shieldController(bot), bow=bowController(bot)
  assert.equal(shield.state().can_raise,true)
  assert.equal(shield.raise([]),'shield_equipping')
  assert.equal(bow.start({id:7},1,3),'bow_unavailable')
  assert.equal(shield.lower(),true)
  complete()
  await pendingSlotMove(bot)
  shield.tick([])
  assert.equal(slots[11].name,'torch')
  assert.equal(bow.start({id:7},1,4),'bow_equipping')
  bow.cancel()
  complete()
  await pendingSlotMove(bot)
  bow.advance(5,[{id:7,health:12}])
  assert.equal(bow.state(5).drawing,false)
  assert.equal(uses,0)
})

test('melee cooldown tracker reports elapsed ticks, weapon delay and hotbar resets', () => {
  const bot = { quickBarSlot: 0 }
  const melee = meleeCooldownTracker(bot)
  assert.deepEqual(melee.observe(0, 'stone_sword'), { ticks_since_attack: 20, cooldown_ticks: 12, ready: true })
  melee.reset(10)
  assert.deepEqual(melee.observe(14, 'stone_sword'), { ticks_since_attack: 4, cooldown_ticks: 12, ready: false })
  assert.deepEqual(melee.observe(22, 'stone_sword'), { ticks_since_attack: 12, cooldown_ticks: 12, ready: true })
  assert.deepEqual(melee.observe(15, null), { ticks_since_attack: 5, cooldown_ticks: 5, ready: true })
  bot.quickBarSlot = 1
  assert.deepEqual(melee.observe(25, 'stone_sword'), { ticks_since_attack: 0, cooldown_ticks: 12, ready: false })
})

test('handoffBlocked locks unfinished live assigned targets and uncollected hunted meat without deadlocking vanished mobs', () => {
  const player = { position: new Vec3(.5, 0, .5), eyeHeight: 1.62 }
  const pig = { id: 1, name: 'pig', type: 'animal', isValid: true, position: new Vec3(4, 0, .5), height: .9, metadata: [10] }
  const bot = {
    entity: player, entities: { 1: pig },
    world: { raycast: () => null },
    registry: { entitiesByName: { pig: { metadataKeys: ['health'] } } },
  }
  const request = new KillRequest([1])
  assert.equal(handoffBlocked(bot, []), false)
  assert.equal(handoffBlocked(bot, [], { request }), true)
  // Vanished entity (e.g. exploded creeper) must not deadlock handoff.
  delete bot.entities[1]
  assert.equal(handoffBlocked(bot, [], { request }), false)
  // Uncollected hunted meat on ground blocks handoff until picked.
  const emptyReq = new KillRequest([])
  const meats = new Set(['porkchop'])
  const dropObs = { objective: 'hunt_animal', meat_picked: false, target_picked: {}, food_drops: [{ name: 'porkchop', target_source: true }] }
  assert.equal(handoffBlocked(bot, [], { request: emptyReq, survivalFoodObservation: dropObs, meats, recentTargetKill: false }), true)
  const pickedObs = { ...dropObs, target_picked: { porkchop: 1 } }
  assert.equal(handoffBlocked(bot, [], { request: emptyReq, survivalFoodObservation: pickedObs, meats, recentTargetKill: false }), false)
})

test('embedded survival_food_v4 steps every 4 physics ticks, holds movement, and reports melee cooldown', async t => {
  const config = {
    version: 3, protocol: 'survival_food_v4', decisionTicks: 4, meleeState: true,
    actions: ['<向东>', ...Array.from({ length: 24 }, (_, i) => `<攻击${String(i + 1).padStart(2, '0')}>`), '<举盾>', '<射01>', '<交回>', '<nop>'],
    palette: {}, stoneNames: [], swordPriority: ['stone_sword'], huntMeat: { chicken: ['chicken'] },
  }
  const frames = []
  let socketRef
  t.mock.method(net, 'createConnection', () => {
    const socket = new Duplex({
      read() {},
      write(data, _encoding, done) {
        const msg = JSON.parse(data)
        if (msg.registry) this.push(JSON.stringify(config) + '\n')
        else frames.push(msg)
        done()
      },
    })
    socketRef = socket
    queueMicrotask(() => socket.emit('connect'))
    return socket
  })
  const chicken = { id: 8, name: 'chicken', type: 'animal', position: new Vec3(2, 0, 0), width: .4, height: .7, isValid: true, metadata: [4] }
  let clearCount = 0, attacks = 0
  const bot = Object.assign(new EventEmitter(), {
    entity: { position: new Vec3(0, 0, 0), eyeHeight: 1.62, metadata: [] },
    quickBarSlot: 0, heldItem: { name: 'stone_sword' },
    entities: { 8: chicken }, _client: new EventEmitter(),
    registry: { blocksArray: [], entitiesByName: { chicken: { metadataKeys: ['health'] }, player: { metadataKeys: ['living_entity_flags'] } } },
    inventory: { slots: Array(46).fill(null), items: () => [{ name: 'stone_sword', slot: 36 }], firstEmptyHotbarSlot: () => 37 },
    QUICK_BAR_START: 36,
    game: { minY: -64 }, oxygenLevel: 20,
    world: { raycast: () => null }, blockAt: () => null, look: async () => {},
    clearControlStates() { clearCount++ }, setControlState() {}, setQuickBarSlot() {},
    attack() { attacks++ },
  })
  const controller = tickController(bot)
  await controller.start(1, [8], [])
  // Tick 0 emits decision 0
  bot.emit('physicsTick')
  assert.equal(frames.length, 1)
  assert.equal(frames[0].physics_tick, 0)
  assert.equal(frames[0].observation.drop_map.rows.length, 9)
  assert.deepEqual(frames[0].observation.environment_state, { on_fire: false, oxygen: 20, in_water: false, in_lava: false })
  assert.equal(frames[0].observation.handoff_locked, true)
  assert.deepEqual(frames[0].observation.melee_state, { ticks_since_attack: 20, cooldown_ticks: 12, ready: true })
  // Reply with attack on decision 0 using the chicken's assigned slot
  const slot = String(frames[0].observation.nearby_entities[0].slot).padStart(2, '0')
  socketRef.push(JSON.stringify({ tick: 0, action: `<攻击${slot}>`, input_tokens: 10 }) + '\n')
  await new Promise(r => setImmediate(r))
  assert.equal(attacks, 1)
  // Sub-ticks 1, 2, 3 must NOT emit new frames or clear controls
  const clearsAfter0 = clearCount
  bot.emit('physicsTick')
  bot.emit('physicsTick')
  bot.emit('physicsTick')
  assert.equal(frames.length, 1)
  assert.equal(clearCount, clearsAfter0)
  // Physics tick 4 emits decision 1 with ticks_since_attack == 4
  bot.emit('physicsTick')
  assert.equal(frames.length, 2)
  assert.equal(frames[1].tick, 1)
  assert.equal(frames[1].physics_tick, 4)
  assert.deepEqual(frames[1].observation.melee_state, { ticks_since_attack: 4, cooldown_ticks: 12, ready: false })
  controller.stop()
})

test('Wave-40 P0-4D: native interrupt cliff guard redirects west cliff move to safe ground and blocks surrounded chasm', async (t) => {
  const config = {
    version: 3, protocol: 'survival_food_v4', decisionTicks: 4, meleeState: true,
    actions: ['<\u5411\u4e1c>', '<\u5411\u897f>', '<\u5411\u5357>', '<\u5411\u5317>', '<\u4e3e\u76fe>', '<\u5c0401>', '<\u4ea4\u56de>', '<nop>'],
    palette: {}, stoneNames: [], swordPriority: ['stone_sword'], huntMeat: {},
  }
  const runCase = async (surroundedByChasm) => {
    const frames = []
    let socketRef
    const mock = t.mock.method(net, 'createConnection', () => {
      const socket = new Duplex({
        read() {},
        write(data, _encoding, done) {
          const msg = JSON.parse(data)
          if (msg.registry) this.push(JSON.stringify(config) + '\n')
          else frames.push(msg)
          done()
        },
      })
      socketRef = socket
      queueMicrotask(() => socket.emit('connect'))
      return socket
    })
    const skeleton = { id: 12, name: 'skeleton', type: 'hostile', position: new Vec3(0, -14, -8), width: .6, height: 1.99, isValid: true, metadata: [20], equipment: [null, null] }
    const controls = []
    const bot = Object.assign(new EventEmitter(), {
      entity: { position: new Vec3(0.5, -14, 0.5), eyeHeight: 1.62, metadata: [] },
      quickBarSlot: 0, heldItem: { name: 'stone_sword' },
      entities: { 12: skeleton }, _client: new EventEmitter(),
      registry: { blocksArray: [], entitiesByName: { skeleton: { metadataKeys: ['health'] }, player: { metadataKeys: ['living_entity_flags'] } } },
      inventory: { slots: Array(46).fill(null), items: () => [{ name: 'stone_sword', slot: 36 }], firstEmptyHotbarSlot: () => 37 },
      QUICK_BAR_START: 36,
      game: { minY: -64 }, oxygenLevel: 20,
      world: { raycast: () => null },
      blockAt(p) {
        if (surroundedByChasm) {
          // Only center pillar (0, y<=-15, 0) is solid; all 4 cardinal neighbors drop >=3 blocks!
          if (p.x === 0 && p.z === 0 && p.y <= -15) return { name: 'stone', boundingBox: 'block', type: 1 }
          return { name: 'air', boundingBox: 'empty', type: 0 }
        }
        // West (-1, y, 0) is a deep open chasm (air down to dy=-3); East (+1, -15, 0) & South (0, -15, +1) have solid stone floor!
        if (p.x === -1 && p.z === 0 && p.y <= -13 && p.y >= -17) return { name: 'air', boundingBox: 'empty', type: 0 }
        if (p.y <= -15) return { name: 'stone', boundingBox: 'block', type: 1 }
        return { name: 'air', boundingBox: 'empty', type: 0 }
      },
      look: async () => {},
      clearControlStates() {},
      setControlState(k, v) { if (v) controls.push(k) },
      setQuickBarSlot() {},
      attack() {},
    })
    const controller = tickController(bot)
    await controller.start(1, [], [])
    bot.emit('physicsTick')
    assert.equal(frames.length, 1, `status=${JSON.stringify(controller.status())}`)
    socketRef.push(JSON.stringify({ tick: 0, action: '<\u5411\u897f>', input_tokens: 10 }) + '\n')
    await new Promise(r => setImmediate(r))
    const status = controller.status()
    controller.stop()
    mock.mock.restore()
    return { controls, status }
  }

  // Case 1: West is chasm, East/South safe -> redirects away from 'left' with cliff_redirect
  const r1 = await runCase(false)
  assert.ok(!r1.controls.includes('left'), `Must NOT step left into deep chasm! controls=${JSON.stringify(r1.controls)}`)
  assert.ok(r1.controls.includes('back') || r1.controls.includes('right'), `Expected cliff_redirect to safe ground, got ${JSON.stringify(r1.controls)}`)
  assert.equal(r1.status.dispatch.cliff_redirect, 1)

  // Case 2: Surrounded on all 4 sides by deep chasm -> cliff_blocked, zero cardinal move keys pressed!
  const r2 = await runCase(true)
  assert.equal(r2.status.dispatch.cliff_blocked, 1)
  for (const k of ['left', 'right', 'forward', 'back']) {
    assert.ok(!r2.controls.includes(k), `Surrounded by chasm must NOT press ${k}! controls=${JSON.stringify(r2.controls)}`)
  }
})
