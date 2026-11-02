import { test } from 'node:test'
import assert from 'node:assert/strict'
import { arrowSolution, trajectoryPoint, crossbowState, rangedVolley, type RangedPort, type RangedWeapon } from '../src/environment/ranged.ts'

function range(weapon: RangedWeapon) {
  let ticks=0, startTick=0, shots=0, charging=false, loaded=false, cancelled=false, released=false, health=20, ammo=8, visible=true
  let target: ReturnType<RangedPort['target']> = { id: 3, name: 'husk', position: { x: 10, y: 100, z: 0 }, attackable: true }
  let dead=()=>{}, hurt=()=>{}, advance=()=>{}
  const events: string[] = [], signal = new AbortController()
  const port: RangedPort = {
    target: ()=>target, player: ()=>({position:{x:0,y:100,z:0},health}), ticks: ()=>ticks,
    prepare: ()=>{if(!loaded && !ammo) throw new Error('no ammo')}, loaded: ()=>loaded,
    beginUse: ()=>{charging=true;startTick=ticks;events.push('begin')}, endUse: ()=>{
      if(weapon==='crossbow'&&charging&&ticks-startTick>=25)loaded=true
      charging=false;events.push('end')
    },
    cancelUse: ()=>{charging=false;cancelled=true;events.push('cancel')},
    aim: async()=>{ if(!visible) throw new Error('blocked');events.push('aim');return 4 },
    fire: ()=>{events.push('fire');shots++;ammo--;loaded=false;charging=false;hurt();if(shots===2){dead();target=null}},
    confirmed: ()=>true, stop: ()=>{}, listen: (d,h)=>{dead=d;hurt=h;return()=>{released=true}},
  }
  return { port, signal, events, state:()=>({ticks,shots,charging,cancelled,released}),
    run: (count=4)=>rangedVolley(port,weapon,count,16,6,signal.signal,()=>ticks*50,async()=>{
      ticks++;advance()
    }),
    tick:(f:()=>void)=>{advance=f}, lose:()=>{target=null}, low:()=>{health=6}, block:()=>{visible=false} }
}

test('air trajectory intercepts a moving target with discrete drag and gravity',()=>{
  const eye={x:0,y:101.52,z:0}, target={x:14,y:101,z:0}, velocity={x:0,y:0,z:.12}
  const solution=arrowSolution(eye,target,velocity,3)
  const last=solution.path.at(-1)!
  assert.ok(Math.abs(Math.hypot(...Object.values(solution.launch))-3)<1e-7)
  assert.ok(Math.abs(last.x-14)<1e-7);assert.ok(Math.abs(last.y-101)<1e-7)
  assert.ok(Math.abs(last.z-velocity.z*solution.flightTicks)<1e-7)
  let pos={...eye}, v={...solution.launch}
  for(let n=0;n<4;n++){pos={x:pos.x+v.x,y:pos.y+v.y,z:pos.z+v.z};v={x:v.x*.99,y:v.y*.99-.05,z:v.z*.99}}
  const predicted=trajectoryPoint(eye,solution.launch,4)
  assert.ok(Math.hypot(pos.x-predicted.x,pos.y-predicted.y,pos.z-predicted.z)<1e-9)
  assert.throws(()=>arrowSolution(eye,{x:14,y:101,z:0},{x:5,y:0,z:0},3),{code:'no_ballistic_solution'})
})
test('bow is drawn before firing; confirmed death stops subsequent shots',async()=>{
  const a=range('bow'), result=await a.run()
  assert.equal(result.shots_sent,2);assert.equal(result.death_confirmed,true)
  assert.ok(a.state().ticks>=44);assert.equal(a.state().released,true)
  assert.deepEqual(a.events.slice(0,3),['begin','aim','fire'])
})
test('crossbow charges, releases to load, confirms server state, then aims and fires',async()=>{
  const a=range('crossbow'),result=await a.run(1)
  assert.equal(result.death_confirmed,false);assert.equal(result.reason,'shot_budget')
  assert.deepEqual(a.events.slice(0,4),['begin','end','aim','fire']);assert.equal(a.state().cancelled,true)
})
test('cancellation and low health during drawing cannot fire an arrow',async()=>{
  const a=range('bow');a.tick(()=>a.signal.abort(new Error('cancel drawing')))
  await assert.rejects(a.run(),/cancel drawing/);assert.equal(a.state().shots,0);assert.equal(a.state().cancelled,true)
  const b=range('bow');b.tick(b.low)
  await assert.rejects(b.run(),{code:'combat_low_health'});assert.equal(b.state().shots,0)
})
test('lost or blocked targets are not killed and do not fire',async()=>{
  const a=range('bow');a.tick(a.lose)
  await assert.rejects(a.run(),{code:'target_lost'});assert.equal(a.state().shots,0)
  const b=range('bow');b.block()
  await assert.rejects(b.run(),/blocked/);assert.equal(b.state().shots,0);assert.equal(b.state().cancelled,true)
})
test('crossbow NBT distinguishes loaded arrows from unsupported rockets',()=>{
  const nbt={type:'compound',value:{Charged:{type:'byte',value:1},ChargedProjectiles:{type:'list',value:{type:'compound',value:[{id:{type:'string',value:'minecraft:arrow'}}]}}}}
  assert.deepEqual(crossbowState(nbt),{charged:true,projectiles:['minecraft:arrow']})
  nbt.value.ChargedProjectiles.value.value[0].id.value='minecraft:firework_rocket'
  assert.deepEqual(crossbowState(nbt).projectiles,['minecraft:firework_rocket'])
  assert.equal(crossbowState(null).charged,false)
})
test('ranged tool registration routes bounded parameters and rejects invalid shots',async()=>{
  const {callTool}=await import('../src/tools.ts');const {Scheduler}=await import('../src/runtime/scheduler.ts')
  const signal=new AbortController().signal;let calls=0
  const game={signal,observe:()=>({}),rangedAttack:async(...args:unknown[])=>{calls++;assert.deepEqual(args.slice(0,5),[3,'bow',2,16,6]);return{shots_sent:2}}} as unknown as import('../src/contracts.ts').GamePort
  const scheduler=new Scheduler(()=>{},()=>{},()=>{})
  const args={entity_id:3,weapon:'bow',max_shots:2,max_distance:16,min_health:6}
  assert.equal((await callTool(game,scheduler,'shoot','ranged_attack',args,100,signal)).status,'succeeded')
  assert.equal((await callTool(game,scheduler,'bad','ranged_attack',{...args,max_shots:0},100,signal)).error?.code,'invalid_arguments')
  assert.equal(calls,1)
})
