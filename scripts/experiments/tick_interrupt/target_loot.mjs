import { readFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'

function load(file, player, targetUuids) {
  const ledger = JSON.parse(readFileSync(file, 'utf8'))
  if (ledger.schema !== 1 || !targetUuids.length) throw Error('Missing target registration in loot ledger')
  let target_deaths=0, player_killed_targets=0
  const dropped_by_item={}, player_picked_by_item={}
  function add(counts, additions) {
    for (const [name,n] of Object.entries(additions)) counts[name]=(counts[name]??0)+n
  }
  for (const id of new Set(targetUuids)) {
    const target=ledger.targets[id]
    if (!target) throw Error('Unregistered loot target '+id)
    target_deaths+=Number(target.dead)
    player_killed_targets+=Number(target.killed_by.includes(player))
    add(dropped_by_item,target.dropped)
    add(player_picked_by_item,target.picked[player]??{})
  }
  const total=counts=>Object.values(counts).reduce((a,b)=>a+b,0)
  const counts = {revision:ledger.revision, target_deaths, player_killed_targets,
          dropped_units:total(dropped_by_item), player_picked_units:total(player_picked_by_item),
          dropped_by_item,player_picked_by_item}
  return {ledger,counts}
}

export function readTargetLoot(file, player, targetUuids) {
  return load(file,player,targetUuids).counts
}

export function readTargetLootFrame(file, player, targetUuids) {
  const {ledger,counts}=load(file,player,targetUuids)
  if (!ledger.item_sources) throw Error('Loot ledger has no dropped-entity provenance')
  const targets=new Set(targetUuids)
  return {counts, owns:uuid=>uuid ? targets.has(ledger.item_sources[uuid]) : null}
}

if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [file,player,...targetUuids]=process.argv.slice(2)
  process.stdout.write(JSON.stringify(readTargetLoot(file,player,targetUuids))+'\n')
}
