"""Three on-policy updates, with paired pre/post games on each terrain."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import time

import torch
from scripts.server_control import server_lock
from training.interrupt_metrics import atomic_json
from training.interrupt_worker import ScenarioRuntime
from .run import start_world, episode, ROOT, PORT, FOOD_COST, MONSTER_DAMAGE_REWARD, KILL_REWARD, WEIGHTS, FAST_KILL_TICKS, FAST_KILL_MAX
from .policy import ACTIONS, TickPolicy, update
from .audit import audit

STAGES=('flat','steps','overworld')
TRAIN_TICKS=600
EVAL_TICKS=600
# Distinct approaches for training and paired evaluation.
LAYOUTS=(((2,0),(-4,2)), ((0,2),(3,-3)), ((-2,0),(1,5)),
         ((0,-2),(-3,4)), ((-1,2),(4,0)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def loaded(rt,x,z):
    for _ in range(60):
        if 'AIMC_CHUNK_OK' in rt.barrier([f'execute if loaded {x} 64 {z} run say AIMC_CHUNK_OK']):
            return
        time.sleep(.2)
    raise RuntimeError(f'Chunk at {x} {z} did not load')


def surface(rt,x,z):
    # Read the server heightmap and require two free cells over dry solid ground.
    marker='tick_surface'
    sample=(f'execute positioned {x+.5} 0 {z+.5} positioned over motion_blocking_no_leaves '
            'if block ~ ~ ~ minecraft:air if block ~ ~1 ~ minecraft:air '
            'unless block ~ ~-1 ~ minecraft:water unless block ~ ~-1 ~ minecraft:lava '
            'unless block ~ ~-1 ~ minecraft:air run summon minecraft:marker ~ ~ ~ '
            '{Tags:["tick_surface"]}')
    log=rt.barrier([sample,f'data get entity @e[tag={marker},limit=1] Pos',f'kill @e[tag={marker}]'])
    match=re.search(r'entity data: \[[-+.\d]+d, ([-+.\d]+)d, [-+.\d]+d\]',log)
    return int(float(match[1])) if match else None


def build_scenes(rt,stage):
    x=z=0;y=100
    if stage=='overworld':
        log=rt.barrier(['locate biome minecraft:plains'])
        m=re.search(r'is at \[(-?\d+), [^,]+, (-?\d+)\]',log)
        if not m:raise RuntimeError('Could not locate plains: '+log)
        bx,bz=map(int,m.groups())
        # Prefer uneven ground among valid generated patches.
        sites=[]
        offsets={(dx,dz) for layout in LAYOUTS for dx,dz in layout}|{(0,0)}
        for i,j in ((0,0),(12,7),(-12,-6)):
            cx,cz=bx+i,bz+j
            rt.barrier([f'forceload add {cx-16} {cz-16} {cx+16} {cz+16}'])
            for dx,dz in ((-16,-16),(16,16)):loaded(rt,cx+dx,cz+dz)
            heights={(a,b):surface(rt,cx+a,cz+b) for a,b in sorted(offsets)}
            if all(v is not None for v in heights.values()):
                sites.append((max(heights.values())-min(heights.values()),cx,cz,heights))
        if not sites:raise RuntimeError('No dry generated surface for the fixture')
        _,x,z,heights=max(sites,key=lambda item:item[0])
        y=heights[0,0]
        rt.barrier([f'setworldspawn {x} {y} {z}'])
    else:
        heights={offset:100 for layout in LAYOUTS for offset in layout}
        rt.barrier(['fill -14 100 -14 14 106 14 air',
                    'fill -12 100 -12 12 102 -12 stone','fill -12 100 12 12 102 12 stone',
                    'fill -12 100 -12 -12 102 12 stone','fill 12 100 -12 12 102 12 stone'])
        if stage=='steps':
            rt.barrier(['fill -6 100 3 -2 101 7 stone','fill -7 100 2 -2 100 2 cobblestone',
                        'fill 2 100 -5 6 100 -3 grass_block','fill 4 101 -5 6 101 -3 dirt',
                        'fill -5 98 -5 -3 99 -3 air'])
            heights[-4,2]=101
            heights[-3,4]=102
            heights[3,-3]=101
    # Restore the same local block state before each episode, including paired evals.
    # Store the saved volume underground, outside the observed and reachable area.
    low,high=y-7,y+12
    xa,xb,za,zb=x-15,x+15,z-15,z+15
    backup=-55 if stage=='overworld' else 0
    snapshot=f'clone {xa} {low} {za} {xb} {high} {zb} {xa} {backup} {za} replace force'
    if 'cloned' not in rt.barrier([snapshot]).lower(): raise RuntimeError('World snapshot failed')
    reset=[f'clone {xa} {backup} {za} {xb} {backup+high-low} {zb} {xa} {low} {za} replace force']
    scenes=[]
    for layout in LAYOUTS:
        mobs=[f'{x+dx+.5} {heights[dx,dz]} {z+dz+.5}' for dx,dz in layout]
        scenes.append(dict(player=f'{x+.5} {y} {z+.5}',mobs=mobs,reset=reset))
    return scenes


def collect(rt,policy,path,index,horizon,version,scene,seed,*,evaluation=False):
    # Remove earlier encounter participants before a new client starts tracking entities.
    rt.barrier(['kill @e[type=!minecraft:player]'])
    for _ in range(15):
        if 'AIMC_OLD_MOB' not in rt.barrier(['execute if entity @e[tag=tickmob] run say AIMC_OLD_MOB']):
            break
        time.sleep(.15)
    else:raise RuntimeError('Previous encounter mob still present')
    return episode(rt,policy,path,index,horizon,version,scene=scene,seed=seed,evaluation=evaluation)


def run(out):
    out.mkdir(exist_ok=False)
    torch.manual_seed(19122);torch.set_num_threads(1)
    policy=TickPolicy()
    optimizer=torch.optim.AdamW(list(policy.learned().values()),lr=1e-5,weight_decay=0)
    for width in (320,384,448,512,576):policy.warm(width)
    result=dict(status='running',attack_mask='can_melee',gpu=torch.cuda.get_device_name(),actions=ACTIONS,base=f'fresh-{len(ACTIONS)}-token',
                train_tick_cap=TRAIN_TICKS,eval_tick_cap=EVAL_TICKS,rounds=[],
                reward_weights=dict(monster_damage_hp=MONSTER_DAMAGE_REWARD,kill=KILL_REWARD,food=-FOOD_COST,
                                    fast_kill_max=FAST_KILL_MAX,fast_kill_ticks=FAST_KILL_TICKS,
                                    self_damage_hp=WEIGHTS["health_loss"],death=WEIGHTS["death"],healing_hp=0.0))
    atomic_json(out/'result.json',result)
    for v,stage in enumerate(STAGES,1):
        folder=out/f'round-{v}-{stage}';folder.mkdir()
        rt=ScenarioRuntime(folder,time.monotonic()+1200,0,PORT,0,None)
        r=dict(stage=stage,version_in=v-1,version_out=v,episodes={})
        result['rounds'].append(r)
        try:
            start_world(rt,natural=stage=='overworld')
            scenes=build_scenes(rt,stage)
            for scene in scenes:
                scene['mob_types']=['husk','skeleton']
            atomic_json(folder/'scenes.json',scenes)
            def play(group,j,version):
                evaluation=group!='train'
                layout=j+3 if evaluation else j
                seed=42000+100*v+layout
                idx=100*v+{'before':0,'train':10,'after':20}[group]+j
                data,stats=collect(rt,policy,folder/f'{group}-{j}',idx,EVAL_TICKS if evaluation else TRAIN_TICKS,
                                   version,scenes[layout],seed,evaluation=evaluation)
                r['episodes'].setdefault(group,[]).append(stats)
                atomic_json(out/'result.json',result)
                return data
            for j in range(2): play('before',j,v-1)
            training=[play('train',j,v-1) for j in range(3)]
            r['update']=update(policy,training,folder,optimizer=optimizer,version=v)
            r['checkpoint_sha256']=digest(folder/'checkpoint.pt')
            atomic_json(out/'result.json',result)
            for j in range(2):play('after',j,v)
            r['audit']={g:audit(sorted(folder.glob(g+'-*/trajectory.jsonl'))) for g in ('before','train','after')}
        except BaseException as exc:
            result.update(status='failed',error=repr(exc))
            raise
        finally:
            rt.close();r['cleanup_errors']=rt.cleanup_errors;atomic_json(out/'result.json',result)
        if rt.cleanup_errors:raise RuntimeError(rt.cleanup_errors)
    result['status']='finished';atomic_json(out/'result.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);args=p.parse_args()
    with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{PORT}.lock'):
        with socket.socket() as probe:probe.bind(('127.0.0.1',PORT))
        run(args.out.resolve())
