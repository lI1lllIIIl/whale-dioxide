"""Bounded real Minecraft sampling -> PPO -> reloaded-policy sampling on one GPU."""
import argparse
import asyncio
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import time

import torch
from harness.local_map import character, STONE
from harness.assistance import FOOD
from harness.hybrid_skills import MELEE_SWORDS
from scripts.minecraft_assets import server_command
from scripts.server_control import server_lock
from training.interrupt_worker import ScenarioRuntime
from training.interrupt_eval import WEIGHTS
from training.interrupt_metrics import atomic_json
from .policy import ACTIONS, ROOT, TickPolicy, update

PORT=25682
START_SWORDS=tuple(s for s in MELEE_SWORDS if s in ('wooden_sword','stone_sword','iron_sword'))


def start_world(rt, natural=False, *, structures=False, template=None):
    rt.server.mkdir()
    if template is not None:
        shutil.copytree(template, rt.server/'world')
    consent=ROOT/'servers/aimc-1.20.4/eula.txt'
    assert 'eula=true' in consent.read_text().splitlines()
    shutil.copyfile(consent,rt.server/'eula.txt')
    (rt.server/'server.properties').write_text(f"""server-ip=127.0.0.1
server-port={rt.game_port}
online-mode=false
level-type={'minecraft:normal' if natural else 'minecraft:flat'}
level-seed=19122
gamemode=survival
difficulty=normal
max-players=1
spawn-protection=0
view-distance=4
simulation-distance=4
generate-structures={str(structures).lower()}
""")
    rt.java=rt.start(server_command(ROOT,rt.server,version='1.20.4'),'minecraft-console.log',
        cwd=rt.server,stdin=subprocess.PIPE,text=True)
    rt.ready(lambda:'Done (' in (rt.directory/'minecraft-console.log').read_text(),rt.java)
    rt.barrier(['gamerule doMobSpawning false','gamerule doDaylightCycle false','time set midnight',
                'gamerule naturalRegeneration false','gamerule spawnRadius 0','forceload add -16 -16 16 16',
                *([] if natural else ['fill -14 97 -14 14 99 14 minecraft:stone','setworldspawn 0 100 0']),
                'scoreboard objectives add ik_husk minecraft.killed:minecraft.husk',
                'scoreboard objectives add it_kills minecraft.custom:minecraft.mob_kills',
                'scoreboard objectives add it_dealt minecraft.custom:minecraft.damage_dealt',
                'scoreboard objectives setdisplay list it_dealt',
                'scoreboard objectives setdisplay sidebar ik_husk'])


FOOD_COST = 0.05
MONSTER_DAMAGE_REWARD = 0.05
KILL_REWARD = 1.0
FAST_KILL_MAX = 0.5
FAST_KILL_TICKS = 1200


def score_tick(message, timed_kills=False):
    consumed=sum(event['kind']=='consumed' for event in message.get('food_events', ()))
    components=dict(damage=WEIGHTS['health_loss']*message['damage'], death=WEIGHTS['death']*message['dead'],
                monster_damage=MONSTER_DAMAGE_REWARD*message['monster_damage_hp'],
                kill=KILL_REWARD*message['kills'], food=-FOOD_COST*consumed)
    if timed_kills:
        elapsed_ticks=message['tick']+1
        components['fast_kill']=message['kills']*FAST_KILL_MAX*max(0.,1-elapsed_ticks/FAST_KILL_TICKS)
    return components


def prepare_food_player(rt, player, spawn, node_cmd, logfile, *, bow=False):
    # The existing offline reset command owns AIMCIxx player files in private run worlds.
    with subprocess.Popen(node_cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=logfile,text=True) as bootstrap:
        assert json.loads(bootstrap.stdout.readline())['kind']=='ready'
        bootstrap.communicate('{"cmd":"quit"}\n',timeout=10)
        assert bootstrap.returncode==0
    asyncio.run(rt.wait_offline())
    initial=dict(health=12,food=12,saturation=0,xp_level=0,selected_slot=0,yaw=180,pitch=0,
                 position=dict(zip('xyz',map(float,spawn.split()))),
                 inventory=dict(iron_sword=1,cobblestone=64,cooked_beef=3,bread=3,
                                dirt=16,andesite=16,oak_planks=16))
    if bow:
        initial['inventory'].update(bow=1, arrow=32)
    subprocess.run([str(ROOT/'.runtime/node/bin/node'),str(ROOT/'scripts/reset_interrupt_player.mjs'),
                    str(rt.server),player],input=json.dumps(initial),text=True,capture_output=True,check=True)
    rt.barrier(['gamerule naturalRegeneration true'])


def percent(values,q):
    return sorted(values)[math.ceil(len(values)*q)-1] if values else None


def episode(rt,policy,folder,idx,limit,version,scene=None,seed=None,*,evaluation=False):
    actions=policy.actions
    shield_rules='<举盾>' in actions
    kill_objective='it_kills' if shield_rules else 'ik_husk'
    food_enabled='<吃>' in actions
    loadout=(scene or {}).get('loadout')
    player=f'AIMCI{idx%100:02d}' if food_enabled else f'TickP{idx:02d}'
    rt.require_offline()
    if scene is None:
        rt.barrier(['kill @e[type=!minecraft:player]','fill -14 100 -14 14 105 14 minecraft:air',
                'fill -12 99 -12 12 99 12 minecraft:stone',
                'fill -12 100 -12 12 102 -12 minecraft:stone','fill -12 100 12 12 102 12 minecraft:stone',
                'fill -12 100 -12 -12 102 12 minecraft:stone','fill 12 100 -12 12 102 12 minecraft:stone'])
    else:
        rt.barrier(scene['reset'])
    folder.mkdir()
    logfile=(folder/'client.log').open('w')
    node_cmd=[str(ROOT/'.runtime/node/bin/node'),str(Path(__file__).with_name('client.mjs')),str(rt.game_port),player]
    spawn='0.5 100 0.5' if scene is None else scene['player']
    if food_enabled:
        prepare_food_player(rt,player,spawn,node_cmd,logfile,bow=loadout is None and '<射01>' in actions)
    node=subprocess.Popen(node_cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=logfile,text=True,bufsize=1)
    def read():
        line=node.stdout.readline()
        if not line:raise RuntimeError('Client exited: '+(folder/'client.log').read_text()[-900:])
        return json.loads(line)
    def send(**msg):
        node.stdin.write(json.dumps(msg,ensure_ascii=False)+'\n');node.stdin.flush()
    steps=[]; pending={}; starts=[]; elapsed=[]; history=['<nop>']*10; rng=None if evaluation else random.Random(19122+idx if seed is None else seed)
    try:
        init=read();assert init['kind']=='ready'
        send(cmd='config',palette={i:character(n) for i,n in init['registry']},actions=actions,foodPriority=FOOD,stoneNames=sorted(STONE),swordPriority=list(MELEE_SWORDS) if loadout is not None else None,limit=limit)
        assert read()['kind']=='configured'
        # Equip the avatar before releasing the encounter mobs.
        mobs=['0.5 100 4.5'] if scene is None else scene['mobs']
        types=(scene or {}).get('mob_types',['husk']*len(mobs))
        summon=[]
        for mob,pos in zip(types,mobs,strict=True):
            bow=',HandItems:[{id:"minecraft:bow",Count:1b},{}]' if mob in ('skeleton','stray') else ''
            summon.append(f'summon minecraft:{mob} {pos} {{NoAI:1b,PersistenceRequired:1b,IsBaby:0b,Tags:["tickmob"]{bow}}}')
        gear=[]
        main='iron_sword'
        offhand='minecraft:shield'
        if loadout is not None:
            swords=loadout['swords']
            main=swords[0] if swords else 'air'
            offhand='shield' if loadout['shield'] else 'air'
            for i,sword in enumerate(swords[1:]):
                gear.append(f'item replace entity {player} inventory.{i} with {sword}')
            if loadout['bow']:gear.append(f'item replace entity {player} hotbar.7 with bow')
            if loadout['arrows']:gear.append(f"item replace entity {player} inventory.2 with arrow {loadout['arrows']}")
        rt.barrier([f'tp {player} {spawn} 180 0',f'item replace entity {player} hotbar.0 with {main}',*gear,
                    f'item replace entity {player} hotbar.1 with cobblestone 64',
                    *[f'item replace entity {player} armor.{slot} with iron_{armor}' for slot,armor in
                      [('head','helmet'),('chest','chestplate'),('legs','leggings'),('feet','boots')]],
                    *([f'item replace entity {player} weapon.offhand with {offhand}',
                       f'scoreboard objectives setdisplay sidebar {kill_objective}'] if shield_rules else []),
                    f'scoreboard players set {player} {kill_objective} 0', f'scoreboard players set {player} it_dealt 0',
                    *summon])
        send(cmd='start')
        rt.admin('execute as @e[tag=tickmob] run data merge entity @s {NoAI:0b}')
        with (folder/'trajectory.jsonl').open('w',buffering=65536) as trace:
            while True:
                msg=read();kind=msg['kind']
                if kind=='frame':
                    i=msg['tick'];assert i==len(steps) and msg['history']==history
                    ids,slots=policy.encode(msg['observation'],history)
                    p=None
                    if time.monotonic()*1000-msg['start']<45:
                        p=policy.decide(ids,slots,rng)
                        send(cmd='action',tick=i,action=actions[p['a']])
                    pending[i]=dict(**msg,ids=ids,slots=slots,prediction=p,version=version)
                elif kind=='settled':
                    row=pending.pop(msg['tick']);p=row['prediction']
                    if not msg['forced']:assert p and msg['action']==actions[p['a']]
                    history=[*history[1:],msg['action']]
                    starts.append(msg['start'])
                    if msg['latency'] is not None:elapsed.append(msg['latency'])
                    components=score_tick(msg,timed_kills=shield_rules)
                    row.update(**{k:v for k,v in msg.items() if k!='kind'},reward=sum(components.values()),reward_components=components,
                               a=actions.index(msg['action']),lp=None if msg['forced'] else p['lp'],v=None if p is None else p['v'])
                    trace.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
                    steps.append(row)
                elif kind=='end':
                    assert len(steps)==msg['ticks'] and not pending and msg['history']==history
                    final=msg;break
                else:raise RuntimeError(msg)
        send(cmd='quit');node.wait(timeout=8)
        assert node.returncode==0
        check=rt.barrier([f'scoreboard players get {player} {kill_objective}',f'scoreboard players get {player} it_dealt'])
        match=re.search(rf'{player} has (\d+) \[{kill_objective}\]',check)
        assert match and int(match[1])==sum(s['kills'] for s in steps),check
        dealt=re.search(rf'{player} has (\d+) \[it_dealt\]',check)
        assert dealt and int(dealt[1])==sum(round(10*s.get('melee_stat_hp',s['monster_damage_hp'])) for s in steps),check
    finally:
        if node.poll() is None:node.terminate();node.wait(timeout=8)
        node.stdout.close();node.stdin.close();logfile.close()
    for s in steps:
        if s['v'] is None:s['v']=policy.decide(s['ids'],s['slots'],rng)['v']
    # The time limit is a collector cut in a continuing fight.
    bootstrap=0. if final['dead'] else policy.decide(*policy.encode(final['observation'],history),rng)['v']
    intervals=[b-a for a,b in zip(starts,starts[1:])]
    wall=(starts[-1]-starts[0])/1000
    spans=[sum(not s['forced'] for s in steps[i:i+100]) for i in range(0,len(steps)-99,100)]
    report=dict(version=version,action_selection='argmax' if evaluation else 'sample_t1',ticks=len(steps),seconds=wall,frame_hz=(len(steps)-1)/wall,
                dispatched=len(elapsed),forced=len(steps)-len(elapsed),p50_ms=statistics.median(elapsed) if elapsed else None,
                p95_ms=percent(elapsed,.95),p99_ms=percent(elapsed,.99),max_ms=max(elapsed,default=None),
                callbacks_under_5ms=sum(v<5 for v in intervals),callbacks_over_75ms=sum(v>75 for v in intervals),
                worst_100_ticks=min(spans,default=None),damage=sum(s['damage'] for s in steps),
                kills=sum(s['kills'] for s in steps),dead=final['dead'],reward=sum(s['reward'] for s in steps),
                bootstrap=bootstrap,seen_hostiles=sum(bool(s['observation']['nearby_entities']) for s in steps))
    report.update(monster_damage_hp=sum(s['monster_damage_hp'] for s in steps),food_cost=sum(s['reward_components']['food'] for s in steps),
                  consumed=sum(e['kind']=='consumed' for s in steps for e in s['food_events']),
                  healing_hp=sum(s['healed'] for s in steps))
    if '<射01>' in actions:
        report.update(arrow_hits=sum(len(s['projectile_hits']) for s in steps),
                      arrow_damage_hp=sum(hit['hp'] for s in steps for hit in s['arrow_damage']),
                      arrow_releases=sum(e['kind']=='released' for s in steps for e in s['bow_events']))
    if shield_rules:
        report.update(fast_kill_reward=sum(s['reward_components']['fast_kill'] for s in steps),
                      kill_ticks=[s['tick']+1 for s in steps for _ in range(s['kills'])],
                      shield_ticks=sum(s['observation']['shield_state']['raised'] for s in steps))
    atomic_json(folder/'summary.json',report)
    atomic_json(folder/'boundary.json',final)
    print(folder.name,report,flush=True)
    return (steps,bootstrap),report


def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);out=p.parse_args().out.resolve()
    out.mkdir(exist_ok=False)
    torch.manual_seed(19122);torch.set_num_threads(1)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('run deadline')))
    signal.alarm(1500)
    report=dict(status='running',gpu=torch.cuda.get_device_name(),episodes=[])
    with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{PORT}.lock'):
        with socket.socket() as probe:probe.bind(('127.0.0.1',PORT))
        rt=ScenarioRuntime(out,time.monotonic()+1500,0,PORT,0,None)
        try:
            policy=TickPolicy();print('policy loaded',flush=True)
            for w in (320,384,448,512,576):policy.warm(w)
            print('policy warm',flush=True)
            start_world(rt)
            training=[]
            for idx in range(2):
                data,r=episode(rt,policy,out/f'train-{idx}',idx,160,0);training.append(data);report['episodes'].append(r)
                atomic_json(out/'result.json',report)
            report['update']=update(policy,training,out)
            atomic_json(out/'result.json',report)
            del policy; gc.collect();torch.cuda.empty_cache()
            policy=TickPolicy()
            ck=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
            assert ck['version']==1 and ck['actions']==ACTIONS and policy.first==ck['first_action_id']
            params=policy.learned();assert params.keys()==ck['params'].keys()
            with torch.no_grad():
                for n,p in params.items():p.copy_(ck['params'][n])
            del ck
            report['reloaded_sha256']=hashlib.sha256((out/'checkpoint.pt').read_bytes()).hexdigest()
            for w in (320,384,448,512,576):policy.warm(w)
            total=0
            for idx in range(2,14):
                _,r=episode(rt,policy,out/f'post-{idx-2}',idx,min(1200,2400-total),1,evaluation=True)
                total+=r['ticks'];report['episodes'].append(r);atomic_json(out/'result.json',report)
                if total>=2400:break
            report['status']='finished';report['post_ticks']=total
        finally:
            rt.close();report['cleanup_errors']=rt.cleanup_errors;atomic_json(out/'result.json',report)
            signal.alarm(0)


if __name__=='__main__':main()

