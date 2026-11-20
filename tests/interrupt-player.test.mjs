import assert from 'node:assert/strict'
import { test } from 'node:test'
import zlib from 'node:zlib'
import { Vec3 } from 'vec3'
import { blockController } from '../scripts/experiments/tick_interrupt/blocks.mjs'
import nbt from 'prismarine-nbt'
import { resetPlayer, offlineUUID } from '../scripts/reset_interrupt_player.mjs'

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
