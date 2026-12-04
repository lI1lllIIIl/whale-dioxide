'use strict'

const test = require('node:test')
const assert = require('node:assert/strict')
const { EventEmitter } = require('node:events')
const { Session, configure } = require('../src/session')

function makeTestSession () {
  configure({ config: {}, createReadiness: () => ({ guardsWorld: false, isReady: () => true }) })
  const s = new Session('tok', 'TestSuff', { name: 'TestSuff', id: '0000' }, {})
  s.worldReady = true
  return s
}

test('Wave-40 P0-2: ignoreSuffocationHurt skips in_wall suffocation ticks but still interrupts on entity damage', () => {
  const s = makeTestSession()
  s.busy = { name: 'dig', t: Date.now() }
  s.activeStopOn = ['hurt', 'death']
  s.ignoreSuffocationHurt = true
  let stoppedDig = 0
  s.bot = Object.assign(new EventEmitter(), {
    _client: { state: 'play' },
    stopDigging () { stoppedDig++ },
    deactivateItem () {},
    clearControlStates () {},
    pathfinder: { setGoal () {} },
  })

  // 1) Suffocation tick (in_wall) MUST NOT interrupt the rescue dig!
  s.interrupt('hurt', { source: 'in_wall' })
  assert.equal(s.interruptedBy, null)
  assert.equal(stoppedDig, 0)

  // 2) Unnamed non-entity environmental tick MUST NOT interrupt rescue dig!
  s.interrupt('hurt', null)
  assert.equal(s.interruptedBy, null)
  assert.equal(stoppedDig, 0)

  // 3) Real mob attack MUST STILL interrupt immediately!
  s.interrupt('hurt', { source: 'mob_attack', source_entity: { id: 99, name: 'zombie' } })
  assert.equal(s.interruptedBy, 'hurt')
  assert.equal(stoppedDig, 1)
})

test('Wave-40 P0-2: when ignoreSuffocationHurt is false, in_wall hurt still interrupts normally', () => {
  const s = makeTestSession()
  s.busy = { name: 'dig', t: Date.now() }
  s.activeStopOn = ['hurt', 'death']
  s.ignoreSuffocationHurt = false
  let stoppedDig = 0
  s.bot = Object.assign(new EventEmitter(), {
    _client: { state: 'play' },
    stopDigging () { stoppedDig++ },
    deactivateItem () {},
    clearControlStates () {},
    pathfinder: { setGoal () {} },
  })

  s.interrupt('hurt', { source: 'in_wall' })
  assert.equal(s.interruptedBy, 'hurt')
  assert.equal(stoppedDig, 1)
})
