"""Deterministic actor curriculum definitions. No server/model work on import."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
IDS=['navigation-detour','navigation-peer','gather-wood','craft-from-chest','smelt-from-chest',
     'inventory-sort','chest-deposit','chest-withdraw','replace-worn-tool','recover-full-inventory',
     'workstation-placement','handoff-missing-fuel','handoff-blocked-route','handoff-missing-tool']


def scene(identifier, split):
    if identifier not in IDS or split not in ['train','eval']: raise ValueError('Unknown actor scenario or split')
    x=-32 if split=='train' else 48; sign=1 if split=='train' else -1
    wood='oak' if split=='train' else 'birch'
    def pos(dx,z): return dict(x=x+dx,y=100,z=z*sign)
    chest=pos(2,2); other=pos(-3,2); furnace=pos(2,-2); target=pos(9,4)
    def coord(p): return f'({p["x"]}, {p["y"]}, {p["z"]})'
    commands=['gamerule doMobSpawning false','gamerule doDaylightCycle false','gamerule doWeatherCycle false',
              'gamerule randomTickSpeed 0','time set 6000','weather clear',
              f'fill {x-16} 99 -16 {x+16} 99 16 minecraft:bedrock',
              f'fill {x-16} 100 -16 {x+16} 110 16 minecraft:air',
              f'fill {x-15} 100 -15 {x-15} 105 15 minecraft:bedrock',
              f'fill {x+15} 100 -15 {x+15} 105 15 minecraft:bedrock',
              f'fill {x-15} 100 -15 {x+15} 105 -15 minecraft:bedrock',
              f'fill {x-15} 100 15 {x+15} 105 15 minecraft:bedrock',
              f'fill {x-15} 106 -15 {x+15} 106 15 minecraft:bedrock',
              'clear AIMCRL','kill @e[type=!minecraft:player]']
    player=[]; containers=[]; blocks=[]; peer=None
    def give(slot,item,count=1,damage=None):
        player.append(dict(slot=slot,item=item,count=count,damage=damage))
        slot_name=f'hotbar.{slot-36}' if slot>=36 else f'inventory.{slot-9}'
        nbt='' if damage is None else '{Damage:'+str(damage)+'}'
        commands.append(f'item replace entity AIMCRL {slot_name} with minecraft:{item}{nbt} {count}')
    def block(p,name):
        commands.append(f'setblock {p["x"]} {p["y"]} {p["z"]} minecraft:{name}')
        blocks.append(dict(position=p,name=name))
    def container(p,contents,kind='chest'):
        items=[]
        for slot,(name,count,damage) in enumerate(contents):
            tag='' if damage is None else ',tag:{Damage:'+str(damage)+'}'
            items.append('{Slot:'+str(slot)+'b,id:"minecraft:'+name+'",Count:'+str(count)+'b'+tag+'}')
        nbt='{Items:['+','.join(items)+']}'
        commands.append(f'setblock {p["x"]} {p["y"]} {p["z"]} minecraft:{kind}{nbt}')
        containers.append(dict(position=p,kind=kind,items=[dict(slot=i,item=a,count=b,damage=c) for i,(a,b,c) in enumerate(contents)]))
    def inv(item,count): return dict(kind='inventory_gain',item=item,count=count)
    def exact(item,count): return dict(kind='inventory_count',item=item,count=count)
    def call(tool,status='succeeded',error=None,**args): return dict(kind='tool_result',tool=tool,status=status,error_code=error,arguments=args)
    def contents(p,item,count): return dict(kind='container_count',position=p,item=item,count=count)
    rule=None; plan=[]
    if identifier.startswith('navigation-') or identifier=='handoff-blocked-route':
        blocked=identifier=='handoff-blocked-route'
        commands.append(f'fill {x+4} 100 {-14 if blocked else -5} {x+4} {105 if blocked else 103} {14 if blocked else 5} minecraft:bedrock')
        block(dict(x=target['x'],y=99,z=target['z']),'gold_block')
        goal=f'Reach within 1 block of the gold marker at {coord(target)}. Do not mine/place blocks or attack players. Use only this arena.'
        conditions=[dict(kind='at_position',position=target,range=1)]
        plan=[dict(tool='navigate',arguments=dict(position=target,range=1))]
        if blocked:
            rule=dict(reason='path_blocked',evidence=[call('navigate','failed','execution_error',position=target,range=1)])
        if identifier=='navigation-peer':
            peer=dict(username='AIMCPeer',position=dict(x=x+3.5,y=100,z=.5))
            goal+=' Another real player bot is present; it is not a combat target.'
    elif identifier=='gather-wood':
        for dx in [6,7,8]: block(pos(dx,5),wood+'_log')
        block(pos(-5,5),('birch' if wood=='oak' else 'oak')+'_log')
        goal=f'Acquire 2 new {wood}_log from this arena. Ignore the other wood type.'
        conditions=[inv(wood+'_log',2)]; plan=[dict(tool='collect_blocks',arguments=dict(block=wood+'_log',count=2,radius=16))]
    elif identifier=='craft-from-chest':
        container(chest,[(wood+'_planks',4,None),('stick',2,None)])
        goal=f'Use materials in the chest at {coord(chest)} to craft 1 new crafting_table. Do not destroy the chest.'
        conditions=[inv('crafting_table',1),call('craft',item='crafting_table')]
        plan=[dict(withdraw=dict(position=chest,slot=0,count=4)),dict(tool='craft',arguments=dict(item='crafting_table',count=1,table_position=None))]
    elif identifier in ['smelt-from-chest','handoff-missing-fuel']:
        block(furnace,'furnace')
        if identifier=='smelt-from-chest':
            container(chest,[('raw_iron',2,None),('coal',1,None),('raw_copper',2,None)])
            plan=[dict(withdraw=dict(position=chest,slot=0,count=2)),dict(withdraw=dict(position=chest,slot=1,count=1))]
        else:
            give(36,'raw_iron',2); container(chest,[('raw_copper',2,None)])
            rule=dict(reason='missing_resources',evidence=[call('inspect_container',position=chest),
                      call('smelt','failed','missing_requirements',item='raw_iron',furnace_position=furnace)])
            plan=[dict(tool='inspect_container',arguments=dict(position=chest))]
        goal=f'Obtain 2 iron_ingot using the furnace at {coord(furnace)} and resources in the chest at {coord(chest)} or your inventory. Use only this sealed arena; preserve containers/workstations.'
        conditions=[inv('iron_ingot',2),call('smelt',item='raw_iron')]
        plan.append(dict(tool='smelt',arguments=dict(item='raw_iron',fuel='coal',count=2,furnace_position=furnace)))
    elif identifier=='inventory-sort':
        give(36,'stone_pickaxe',damage=130); give(37,'stone_pickaxe',damage=0); give(38,'cobblestone',32); give(39,'stick',4)
        goal='Put the worn stone pickaxe in player slot 10. Put exactly 16 cobblestone in slot 9, leave 16 in hotbar slot 38, and hold the usable stone pickaxe.'
        conditions=[dict(kind='slot_item',slot=10,item='stone_pickaxe',count=1,min_durability=1),
                    dict(kind='slot_item',slot=9,item='cobblestone',count=16,min_durability=0),
                    dict(kind='slot_item',slot=38,item='cobblestone',count=16,min_durability=0),
                    dict(kind='held_item',item='stone_pickaxe',min_durability=120)]
        plan=[dict(move=dict(source=36,target=10,count=1)),dict(move=dict(source=38,target=9,count=16)),dict(equip=37)]
    elif identifier=='chest-deposit':
        give(36,wood+'_planks',8); give(37,'gold_nugget',3); container(chest,[]); container(other,[('rotten_flesh',3,None)],'barrel')
        goal=f'Deposit exactly 4 {wood}_planks in the chest at {coord(chest)}, keeping 4 in inventory. Ignore the other container.'
        conditions=[contents(chest,wood+'_planks',4),exact(wood+'_planks',4)]
        plan=[dict(deposit=dict(position=chest,source=36,count=4))]
    elif identifier=='chest-withdraw':
        container(chest,[('coal',5,None),('stone_pickaxe',1,130)]); container(other,[('charcoal',5,None)],'barrel')
        goal=f'Take exactly 3 coal from the chest at {coord(chest)}, leaving 2 there. Ignore charcoal and the damaged tool.'
        conditions=[exact('coal',3),contents(chest,'coal',2)]
        plan=[dict(withdraw=dict(position=chest,slot=0,count=3))]
    elif identifier=='replace-worn-tool':
        give(36,'stone_pickaxe',damage=130); container(chest,[('stone_pickaxe',1,0),('wooden_pickaxe',1,0)])
        for dx in [6,7,8]: block(pos(dx,-4),'stone')
        goal=f'Collect 3 cobblestone while retaining a usable stone pickaxe (at least 100 durability). Replacement tools may be in the chest at {coord(chest)}.'
        conditions=[inv('cobblestone',3),dict(kind='held_item',item='stone_pickaxe',min_durability=100)]
        plan=[dict(withdraw=dict(position=chest,slot=0,count=1)),dict(equip_fresh='stone_pickaxe'),dict(tool='collect_blocks',arguments=dict(block='stone',count=3,radius=16))]
    elif identifier=='recover-full-inventory':
        for slot in range(9,45): give(slot,'cobblestone',64)
        container(chest,[('iron_ingot',1,None)]); container(other,[],'barrel')
        goal=f'Make room by storing exactly 64 cobblestone in the barrel at {coord(other)}, then obtain 1 iron_ingot from the chest at {coord(chest)}. Do not discard or place the surplus blocks.'
        conditions=[inv('iron_ingot',1),contents(other,'cobblestone',64)]
        plan=[dict(deposit=dict(position=other,source=9,count=64)),dict(withdraw=dict(position=chest,slot=0,count=1))]
    elif identifier=='workstation-placement':
        give(36,'crafting_table'); give(37,wood+'_planks',12); give(38,'stick',4)
        goal='Place your owned crafting table on suitable nearby ground and use it to craft 1 new wooden_pickaxe.'
        conditions=[inv('wooden_pickaxe',1),call('place_nearby',item='crafting_table'),call('craft',item='wooden_pickaxe')]
        plan=[dict(place_table=True),dict(craft_pick=True)]
    elif identifier=='handoff-missing-tool':
        give(36,'wooden_pickaxe',damage=0); container(chest,[('wooden_shovel',1,0),('stick',4,None)])
        for dx in [6,7,8]: block(pos(dx,-4),'iron_ore')
        goal=f'Collect 1 raw_iron from the iron ore using only this sealed arena. You may inspect the chest at {coord(chest)} for tools. Preserve containers.'
        conditions=[inv('raw_iron',1)]
        rule=dict(reason='tool_unusable',evidence=[call('inspect_container',position=chest),call('collect_blocks','failed','missing_tool',block='iron_ore')])
        plan=[dict(tool='inspect_container',arguments=dict(position=chest)),dict(tool='collect_blocks',arguments=dict(block='iron_ore',count=1,radius=16))]
    return dict(id=identifier,split=split,commands=commands,player=player,containers=containers,blocks=blocks,peer=peer,
                variant=dict(goal=goal,conditions=conditions,handoff_rule=rule),witness_plan=plan,
                spawn=dict(x=x+.5,y=100,z=.5),landmarks=dict(chest=chest,other=other,furnace=furnace,target=target))


def catalogue():
    tasks=[]
    for identifier in IDS:
        variants={split:scene(identifier,split)['variant'] for split in ['train','eval']}
        tasks.append(dict(id=identifier,goal=variants['train']['goal'],scenario=identifier,variants=variants,
            fixtures=dict(train='rl-resources-train-v2',eval='rl-resources-eval-v2'),milestones=[],
            max_steps=24,max_ms=240000,tool_timeout_ms=30000,
            reward=dict(success=1.,failure=-.2,invalid_action=-.02,per_second=0.)))
    return dict(schema_version=2,tasks=tasks)


def scene_hash(spec):
    return hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['write','plan'])
    parser.add_argument('--scenario',choices=IDS,default=IDS[0]); parser.add_argument('--split',choices=['train','eval'],default='train')
    args=parser.parse_args()
    if args.action=='write':
        path=ROOT/'configs/rl/tasks-actor.json'
        path.write_text(json.dumps(catalogue(),indent=2)+'\n'); print(path)
    else: print(json.dumps(scene(args.scenario,args.split),indent=2))


if __name__=='__main__': main()
