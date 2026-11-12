import assert from 'node:assert/strict'
import { test } from 'node:test'
import zlib from 'node:zlib'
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
