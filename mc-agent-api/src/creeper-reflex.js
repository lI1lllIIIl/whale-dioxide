const { Vec3 } = require('vec3')

const BLAST_SHIELD_BLOCKS = [
  'cobblestone', 'cobbled_deepslate', 'dirt', 'stone', 'deepslate',
  'andesite', 'diorite', 'granite', 'tuff', 'netherrack', 'sandstone',
  'oak_planks', 'spruce_planks', 'birch_planks', 'jungle_planks',
  'acacia_planks', 'dark_oak_planks', 'mangrove_planks', 'cherry_planks', 'bamboo_planks'
]

const AIR_LIKE = new Set([
  'air', 'cave_air', 'void_air', 'short_grass', 'tall_grass', 'grass', 'snow', 'fern', 'dead_bush'
])

const NON_SUPPORT = new Set([
  ...AIR_LIKE, 'water', 'flowing_water', 'lava', 'flowing_lava'
])

function findBlastShieldItem (bot) {
  const items = typeof bot.inventory?.items === 'function' ? bot.inventory.items() : []
  for (const name of BLAST_SHIELD_BLOCKS) {
    const found = items.find(i => i && i.name === name)
    if (found) return found
  }
  return null
}

function findShieldState (bot) {
  const offhand = bot.inventory?.slots?.[45]
  const equippedOffhand = Boolean(offhand && offhand.name === 'shield')
  const items = typeof bot.inventory?.items === 'function' ? bot.inventory.items() : []
  const invItem = equippedOffhand ? offhand : (items.find(i => i && i.name === 'shield') || null)
  return { hasShield: Boolean(equippedOffhand || invItem), equippedOffhand, invItem }
}

function findCloseCreeper (bot, maxDist = 4.5, maxDy = 2.5) {
  const me = bot.entity
  if (!me || !me.position || !bot.entities) return null
  const p = me.position
  let best = null
  let bestDist = Infinity
  for (const id of Object.keys(bot.entities)) {
    const e = bot.entities[id]
    if (!e || e === me || e.isValid === false || !e.position) continue
    const name = String(e.name || e.displayName || '').toLowerCase()
    if (name !== 'creeper') continue
    const dy = Math.abs(e.position.y - p.y)
    if (dy > maxDy) continue
    const dx = e.position.x - p.x
    const dz = e.position.z - p.z
    const dist = Math.sqrt(dx * dx + (e.position.y - p.y) ** 2 + dz * dz)
    if (dist <= maxDist && dist < bestDist) {
      bestDist = dist
      best = { entity: e, dist }
    }
  }
  return best
}

function computeBlastShieldCandidates (botPos, creeperPos) {
  const bx = botPos.x
  const by = botPos.y
  const bz = botPos.z
  const cx = creeperPos.x
  const cz = creeperPos.z
  const bfx = Math.floor(bx)
  const bfy = Math.floor(by)
  const bfz = Math.floor(bz)
  const dx = cx - bx
  const dz = cz - bz
  const horiz = Math.hypot(dx, dz)
  const nx = horiz > 0.05 ? dx / horiz : 1.0
  const nz = horiz > 0.05 ? dz / horiz : 0.0

  const cols = []
  // Candidate 1: 1 block directly in front of player (closer to bot -> zero gap, blocks blast rays cleanly!)
  const closeX = Math.floor(bx + nx * 1.0)
  const closeZ = Math.floor(bz + nz * 1.0)
  if (closeX !== bfx || closeZ !== bfz) cols.push([closeX, closeZ])

  // Candidate 2: midpoint fallback
  const midX = Math.floor((bx + cx) / 2.0)
  const midZ = Math.floor((bz + cz) / 2.0)
  if ((midX !== bfx || midZ !== bfz) && !cols.some(([x, z]) => x === midX && z === midZ)) {
    cols.push([midX, midZ])
  }

  const out = []
  for (const [tx, tz] of cols) {
    for (const dy of [0, -1, 1]) {
      out.push(new Vec3(tx, bfy + dy, tz))
    }
  }
  return out
}

async function placeBlastShieldBlock (bot, creeper, blockItem) {
  if (!bot.blockAt || !bot.equip || !bot.placeBlock || !blockItem) return false
  const candidates = computeBlastShieldCandidates(bot.entity.position, creeper.position)
  for (const pos of candidates) {
    const target = bot.blockAt(pos)
    if (target && target.name && !AIR_LIKE.has(target.name)) continue
    const under = bot.blockAt(pos.offset(0, -1, 0))
    if (!under || !under.name || NON_SUPPORT.has(under.name)) continue
    try {
      await bot.equip(blockItem, 'hand')
      await bot.placeBlock(under, new Vec3(0, 1, 0))
      return true
    } catch {
      // Try next candidate if placement rejected or obstructed
    }
  }
  return false
}

/**
 * 50ms physicsTick L0 Creeper Blast-Shield & Shield Reflex.
 * Fires regardless of whether Python is inside mine_iron, craft, navigate, interrupt, or waiting on LLM generation.
 */
function installCreeperReflex (bot, opts = {}) {
  if (!bot || typeof bot.on !== 'function') return null
  if (process.env.MC_CREEPER_REFLEX === '0' && !opts.forceEnable) return null

  const triggerDist = Number.isFinite(opts.triggerDist) ? opts.triggerDist : 4.5
  const releaseDist = Number.isFinite(opts.releaseDist) ? opts.releaseDist : 6.0
  const maxHoldMs = Number.isFinite(opts.maxHoldMs) ? opts.maxHoldMs : 4500
  const cooldownMs = Number.isFinite(opts.cooldownMs) ? opts.cooldownMs : 1200
  const nowFn = typeof opts.now === 'function' ? opts.now : () => Date.now()

  let busy = false
  let lastTriggerAt = 0
  let holdingCreeper = null
  let holdStartedAt = 0
  let sprintTimer = null

  const releaseShield = () => {
    if (!holdingCreeper) return
    holdingCreeper = null
    holdStartedAt = 0
    try { bot.deactivateItem?.() } catch {}
  }

  const reset = () => {
    busy = false
    releaseShield()
    if (sprintTimer) {
      clearTimeout(sprintTimer)
      sprintTimer = null
    }
  }

  bot.on('death', reset)
  bot.on('respawn', reset)

  const handleCloseCreeper = async (creeper, dist) => {
    busy = true
    lastTriggerAt = nowFn()
    try {
      const shield = findShieldState(bot)
      const blockItem = findBlastShieldItem(bot)
      let placed = false

      // Tier 1 (battle-tested L0 rule): at point-blank (<2.5m) WITH shield, NEVER waste ticks swapping to dirt!
      if (blockItem && (!shield.hasShield || dist >= 2.5)) {
        placed = await placeBlastShieldBlock(bot, creeper, blockItem)
      }

      // Tier 2: Raise off-hand shield facing creeper whenever shield is owned
      if (shield.hasShield && creeper.isValid !== false && creeper.position) {
        if (!shield.equippedOffhand && shield.invItem && typeof bot.equip === 'function') {
          try { await bot.equip(shield.invItem, 'off-hand') } catch {}
        }
        try { await bot.lookAt?.(creeper.position.offset(0, 1.0, 0), true) } catch {}
        try {
          bot.activateItem?.(true)
          holdingCreeper = creeper
          holdStartedAt = nowFn()
        } catch {}
        if (!opts.quiet) console.log(`[creeper-reflex] trigger dist=${dist.toFixed(2)} placed=${placed} shield=true`)
        return
      }
      if (placed && !opts.quiet) console.log(`[creeper-reflex] trigger dist=${dist.toFixed(2)} placed=true shield=false`)

      // Tier 3: 0-block & 0-shield point-blank emergency knockback punch + sprint away
      if (!placed && creeper.isValid !== false && creeper.position && bot.entity?.position) {
        if (!opts.quiet) console.log(`[creeper-reflex] trigger dist=${dist.toFixed(2)} placed=false shield=false tier3=knockback_sprint`)
        if (dist <= 3.6 && typeof bot.attack === 'function') {
          try {
            await bot.lookAt?.(creeper.position.offset(0, 1.0, 0), true)
            bot.attack(creeper)
          } catch {}
        }
        const p = bot.entity.position
        const dx = p.x - creeper.position.x
        const dz = p.z - creeper.position.z
        const h = Math.hypot(dx, dz) || 1.0
        try {
          await bot.lookAt?.(new Vec3(p.x + (dx / h) * 6, p.y + 1.5, p.z + (dz / h) * 6), true)
          bot.setControlState?.('forward', true)
          bot.setControlState?.('sprint', true)
          bot.setControlState?.('jump', true)
          if (sprintTimer) clearTimeout(sprintTimer)
          sprintTimer = setTimeout(() => {
            sprintTimer = null
            try {
              bot.setControlState?.('forward', false)
              bot.setControlState?.('sprint', false)
              bot.setControlState?.('jump', false)
            } catch {}
          }, 450)
        } catch {}
      }
    } finally {
      busy = false
    }
  }

  bot.on('physicsTick', () => {
    if (!bot.entity || !bot.entity.position || !bot.entities || !bot.inventory) return
    if (bot.physicsEnabled === false || bot.game?.gameMode === 'spectator') return
    if (Number.isFinite(bot.health) && bot.health <= 0) {
      reset()
      return
    }

    const now = nowFn()
    // Maintain active shield lock until creeper explodes/vanishes or moves safely out of blast range
    if (holdingCreeper) {
      const c = holdingCreeper
      const cPos = c && c.isValid !== false ? c.position : null
      const d = cPos ? bot.entity.position.distanceTo(cPos) : Infinity
      if (!cPos || d > releaseDist || (now - holdStartedAt) > maxHoldMs) {
        releaseShield()
      } else {
        try { bot.lookAt?.(cPos.offset(0, 1.0, 0), true) } catch {}
        try { bot.activateItem?.(true) } catch {}
        return
      }
    }

    if (busy || (now - lastTriggerAt) < cooldownMs) return
    const hit = findCloseCreeper(bot, triggerDist, 2.5)
    if (!hit) return
    handleCloseCreeper(hit.entity, hit.dist).catch(() => { busy = false })
  })

  return { reset, isHoldingShield: () => Boolean(holdingCreeper) }
}

module.exports = {
  installCreeperReflex,
  findCloseCreeper,
  computeBlastShieldCandidates,
  placeBlastShieldBlock
}
