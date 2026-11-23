"""Mark this world's player-mined raw iron at loot generation and count it once on pickup."""
import json, zipfile
from pathlib import Path

def install(world, jar, tag, inherited_furnace=False):
    pack=world/'datapacks'/('aimc_iron_'+tag)
    pack.mkdir(parents=True,exist_ok=False)
    def put(rel,data):
        p=pack/rel;p.parent.mkdir(exist_ok=True,parents=True)
        p.write_text(data if isinstance(data,str) else json.dumps(data))
    put('pack.mcmeta',{'pack':{'description':'AIMC fresh iron accounting','min_format':[94,1],'max_format':[94,1]}})
    with zipfile.ZipFile(jar) as z:
        for ore in ['iron_ore','deepslate_iron_ore']:
            path=f'data/minecraft/loot_table/blocks/{ore}.json'
            loot=json.loads(z.read(path));entry=loot['pools'][0]['entries'][0]['children'][1]
            assert entry['name']=='minecraft:raw_iron'
            entry['functions'].append({'function':'minecraft:set_custom_data','tag':{'aimc_mined':tag},
                'conditions':[{'condition':'minecraft:entity_properties','entity':'this','predicate':{'type':'minecraft:player'}}]})
            put(path,loot)
    def func(name,lines):
        put(f'data/aimc/function/{name}.mcfunction','\n'.join(lines)+'\n')
    put('data/minecraft/tags/function/load.json',{'values':['aimc:setup']})
    put('data/minecraft/tags/function/tick.json',{'values':['aimc:tick']})
    func('setup',[f'scoreboard objectives add {s} dummy' for s in ['am_count','am_new','am_furn']]+['say AIMC_PACK_READY'])
    item='minecraft:raw_iron[minecraft:custom_data~{aimc_mined:"'+tag+'"}]'
    func('tick',['execute as @a unless score @s am_count matches 0.. run function aimc:first',
                 'execute as @a run function aimc:account'])
    func('first',['scoreboard players set @s am_count 0','scoreboard players set @s am_furn '+str(int(inherited_furnace)),
        'execute if items entity @s inventory.* minecraft:furnace run scoreboard players set @s am_furn 1',
        'execute if items entity @s hotbar.* minecraft:furnace run scoreboard players set @s am_furn 1'])
    func('account',[f'execute store result score @s am_new run clear @s {item} 0',
        'execute if score @s am_new matches 1.. run function aimc:pickup',
        'execute if score @s am_furn matches 0 if items entity @s container.* minecraft:furnace run function aimc:furnace'])
    func('furnace',['scoreboard players set @s am_furn 1','say AIMC_NEW_FURNACE'])
    slots=[*(f'hotbar.{n}' for n in range(9)),*(f'inventory.{n}' for n in range(27)),'weapon.offhand']
    put('data/aimc/item_modifier/unmark.json',{'function':'minecraft:set_components','components':{'!minecraft:custom_data':{}}})
    func('pickup',['scoreboard players operation @s am_count += @s am_new',
        *[f'execute if items entity @s {slot} {item} run item modify entity @s {slot} aimc:unmark' for slot in slots],
        'execute store result storage aimc:progress total int 1 run scoreboard players get @s am_count',
        'function aimc:notify with storage aimc:progress'])
    func('notify',['$say AIMC_NEW_RAW_IRON $(total)'])
