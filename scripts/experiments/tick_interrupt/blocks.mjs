export function buildingStack(items,stones){
  return items.find(i=>i.name==='dirt') ?? items.find(i=>stones.has(i.name)) ??
    items.find(i=>i.name.endsWith('_planks'))
}
