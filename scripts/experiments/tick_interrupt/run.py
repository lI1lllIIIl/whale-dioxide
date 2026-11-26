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
import uuid

import torch
from harness.local_map import character, STONE
from harness.assistance import FOOD
from harness.hybrid_skills import HUNT_MEAT, MELEE_SWORDS
from scripts.minecraft_assets import server_command
from scripts.server_control import server_lock
from training.interrupt_worker import ScenarioRuntime
from training.interrupt_eval import WEIGHTS
from training.interrupt_metrics import atomic_json
from .handoff_reward import DEFAULT_HANDOFF_REWARD, HandoffRewards
from .survival_food import FIXED_PROTOCOLS, LOOT_PROTOCOLS, PROTOCOL_V4, protocol_decision_ticks
from .policy import ACTIONS, HANDOFF_ACTION, ROOT, TickPolicy, update

PORT=25682
START_SWORDS=tuple(s for s in MELEE_SWORDS if s in ('wooden_sword','stone_sword','iron_sword'))


class RetryableEncounterError(RuntimeError):
    """The current game failed before its receipt could be committed."""


def start_world(rt, natural=False, *, structures=False, template=None, loot_ledger=False):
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
    command=server_command(ROOT,rt.server,version='1.20.4')
    if loot_ledger:
        from .loot_agent import observe_loot
        command=observe_loot(command,ROOT,rt.server,receipt=rt.directory/'loot-agent.json')
    rt.java=rt.start(command,'minecraft-console.log',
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
HANDOFF_DAMAGE_WEIGHT = -0.20
HANDOFF_UNFINISHED_PENALTY = -1.0


def score_tick(message, timed_kills=False, *, reward_combat=True):
    consumed=sum(event['kind']=='consumed' for event in message.get('food_events', ()))
    components=dict(damage=WEIGHTS['health_loss']*message['damage'], death=WEIGHTS['death']*message['dead'],
                monster_damage=MONSTER_DAMAGE_REWARD*message['monster_damage_hp'],
                kill=KILL_REWARD*message['kills'], food=-FOOD_COST*consumed)
    if message.get('assigned_targets'):
        components['kill'] = KILL_REWARD * message['target_kills']
    if message.get('target_lost_ms') is not None:
        components['target_lost'] = HANDOFF_UNFINISHED_PENALTY
    if timed_kills:
        elapsed_ticks=message['tick']+1
        scored_kills = message['target_kills'] if message.get('assigned_targets') else message['kills']
        components['fast_kill']=scored_kills*FAST_KILL_MAX*max(0.,1-elapsed_ticks/FAST_KILL_TICKS)
    if not reward_combat:
        for component in ('monster_damage','kill','fast_kill'):
            if component in components:
                components[component] = 0.
    return components


def prepare_food_player(rt, player, spawn, node_cmd, logfile, *, bow=False):
    # The existing offline reset command owns AIMCIxx player files in private run worlds.
    with subprocess.Popen([*node_cmd,'--register-player'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=logfile,text=True) as bootstrap:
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


def episode(rt,policy,folder,idx,limit,version,scene=None,seed=None,*,evaluation=False,return_rollout=True):
    actions=policy.actions
    shield_rules='<举盾>' in actions
    kill_objective='it_kills' if shield_rules else 'ik_husk'
    food_enabled='<吃>' in actions
    continuing = HANDOFF_ACTION in actions
    payout_rule = ((scene or {}).get('handoff_reward') or DEFAULT_HANDOFF_REWARD) if continuing else None
    fixed_window = (scene or {}).get('protocol') in FIXED_PROTOCOLS
    track_loot = (scene or {}).get('protocol') in LOOT_PROTOCOLS
    decision_ticks = (scene or {}).get('decision_ticks', protocol_decision_ticks((scene or {}).get('protocol')))
    sync_terminal_stats = (scene or {}).get('protocol') == PROTOCOL_V4
    melee_state = sync_terminal_stats or bool((scene or {}).get('melee_state'))
    settlement=None
    escape = (scene or {}).get('objective') == 'escape'
    loadout=(scene or {}).get('loadout')
    handoff_min_tick = 0 if evaluation else (scene or {}).get('handoff_min_tick', 0)
    rewards = (HandoffRewards(handoff_min_tick if payout_rule['clock'] == 'completion' else None)
               if payout_rule and not fixed_window else None)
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
        if not line:raise RetryableEncounterError('Client exited: '+(folder/'client.log').read_text()[-900:])
        return json.loads(line)
    def send(**msg):
        node.stdin.write(json.dumps(msg,ensure_ascii=False)+'\n');node.stdin.flush()
    def read_terminal_scores():
        check=rt.barrier([f'scoreboard players get {player} {kill_objective}',
                          f'scoreboard players get {player} it_dealt'])
        return check, re.search(rf'{player} has (\d+) \[{kill_objective}\]',check), re.search(rf'{player} has (\d+) \[it_dealt\]',check)

    count=0; pending={}; starts=[]; elapsed=[]; history=['<nop>']*10; rng=None if evaluation else random.Random(19122+idx if seed is None else seed)
    try:
        init=read();assert init['kind']=='ready'
        send(cmd='config',palette={i:character(n) for i,n in init['registry']},actions=actions,foodPriority=FOOD,stoneNames=sorted(STONE),swordPriority=list(MELEE_SWORDS) if loadout is not None else None,limit=limit,
             decisionTicks=decision_ticks, meleeState=melee_state, syncTerminalStats=sync_terminal_stats,
             requestedTypes=(scene or {}).get('requested_types', []), handoffMinTick=handoff_min_tick if continuing else None,
             **({'survivalFood': dict(protocol=scene['protocol'], objective=scene['objective'], meats=[item for a in scene['requested_types']
                  for item in HUNT_MEAT.get(a, ())], **({'ledgerFile':str((rt.server/'target-loot-ledger.json').resolve())}
                  if track_loot else {}))} if fixed_window else {}))
        assert read()['kind']=='configured'
        # Equip the avatar before releasing the encounter mobs.
        mobs=['0.5 100 4.5'] if scene is None else scene['mobs']
        types=(scene or {}).get('mob_types',['husk']*len(mobs))
        summon=[]
        requested = list((scene or {}).get('requested_types', []))
        target_uuids = []
        loot_types = list(scene['loot_target_types']) if track_loot else []
        loot_uuids = []
        spawn_health=(scene or {}).get('spawn_health')
        health_tag='' if spawn_health is None else f',Health:{spawn_health}f'
        for mob,pos in zip(types,mobs,strict=True):
            bow=',HandItems:[{id:"minecraft:bow",Count:1b},{}]' if mob in ('skeleton','stray') else ''
            identity = ''
            tags = '"tickmob"'
            if mob in requested or mob in loot_types:
                uid = uuid.uuid4()
                words = [int.from_bytes(uid.bytes[i:i+4], 'big', signed=True) for i in range(0,16,4)]
                identity = ',UUID:[I;' + ','.join(map(str, words)) + ']'
                if mob in requested:
                    requested.remove(mob)
                    target_uuids.append(str(uid))
                if mob in loot_types:
                    loot_types.remove(mob)
                    loot_uuids.append(str(uid))
                    tags += ',"aimc_loot_target"'
            summon.append(f'summon minecraft:{mob} {pos} {{NoAI:1b,PersistenceRequired:1b,IsBaby:0b,Tags:[{tags}]{bow}{health_tag}{identity}}}')
        if requested or loot_types:
            raise ValueError(f'Requested types absent from encounter: {requested + loot_types}')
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
                    *[f'item replace entity {player} armor.{slot} with ' +
                      ('iron_' + armor if not fixed_window or loadout['armored'] else 'air') for slot,armor in
                      [('head','helmet'),('chest','chestplate'),('legs','leggings'),('feet','boots')]],
                    *([f'item replace entity {player} weapon.offhand with {offhand}',
                       f'scoreboard objectives setdisplay sidebar {kill_objective}'] if shield_rules else []),
                    f'scoreboard players set {player} {kill_objective} 0', f'scoreboard players set {player} it_dealt 0',
                    *summon])
        send(cmd='start', requestedUuids=target_uuids, **({'lootTargetUuids':loot_uuids} if track_loot else {}),
             requireThreat=escape or (fixed_window and any(t not in HUNT_MEAT for t in types)))
        rt.admin('execute as @e[tag=tickmob] run data merge entity @s {NoAI:0b}')
        trajectory = folder/'trajectory.jsonl'
        with trajectory.open('w',buffering=65536) as trace:
            def write_step(row):
                trace.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
                if continuing and (row['tick'] + 1) % limit == 0:
                    trace.flush()

            while True:
                msg=read();kind=msg['kind']
                if kind=='frame':
                    i=msg['tick'];assert i==count and msg['history']==history
                    if i < handoff_min_tick:
                        msg['observation']['handoff_locked'] = True
                    ids,slots=policy.encode(msg['observation'],history)
                    features=rewards.critic_features(i,payout_rule['half_life_ticks'],len(target_uuids)) if rewards else None
                    p=None
                    if time.monotonic()*1000-msg['start']<50*decision_ticks-5:
                        p=policy.decide(ids,slots,rng,features)
                        send(cmd='action',tick=i,action=actions[p['a']])
                    if i == 0 and scene and 'sft_occlusion_wall' in scene:
                        coords = ' '.join(map(str, scene['sft_occlusion_wall']))
                        rt.admin(f'fill {coords} minecraft:stone replace minecraft:air')
                    pending[i]=dict(**msg,ids=ids,slots=slots,prediction=p,version=version)
                    if features is not None:
                        pending[i]['critic_features']=features
                elif kind=='settled':
                    row=pending.pop(msg['tick']);p=row['prediction']
                    if not msg['forced']:assert p and msg['action']==actions[p['a']]
                    history=[*history[1:],msg['action']]
                    starts.append(msg['start'])
                    if msg['latency'] is not None:elapsed.append(msg['latency'])
                    components={} if fixed_window else score_tick(msg,timed_kills=shield_rules,reward_combat=not escape)
                    row.update(**{k:v for k,v in msg.items() if k!='kind'},reward=sum(components.values()),reward_components=components,
                               a=actions.index(msg['action']),lp=None if msg['forced'] else p['lp'],v=None if p is None else p['v'])
                    count += 1
                    if continuing:
                        row['segment'] = row['tick'] // limit
                    if rewards:
                        rewards.record(row)
                    # The handoff row still needs its 30 s outcome and terminal penalties.
                    if row['action'] != HANDOFF_ACTION:
                        write_step(row)
                elif kind=='finishing' and sync_terminal_stats:
                    terminal_check, kills, dealt = read_terminal_scores()
                    if kills is None or dealt is None:
                        raise RetryableEncounterError(f'Missing terminal scoreboard totals: {terminal_check}')
                    send(cmd='terminal_stats', kills=int(kills[1]), dealtTenths=int(dealt[1]))
                elif kind=='terminal_stats_timeout' and sync_terminal_stats:
                    raise RetryableEncounterError(f'Terminal scoreboard did not reach server totals: {msg}; {terminal_check}')
                elif kind=='end':
                    assert count==msg['ticks'] and not pending and msg['history']==history
                    final=msg
                    if final.get('entry_rejected'):
                        assert count == 0
                        break
                    handoff = final.get('handoff')
                    if handoff is not None and not fixed_window:
                        assert row['action'] == HANDOFF_ACTION
                        components = row['reward_components']
                        components.update(handoff_damage=HANDOFF_DAMAGE_WEIGHT * handoff['damage'],
                                          unfinished_targets=HANDOFF_UNFINISHED_PENALTY * bool(handoff['unfinished']),
                                          death_after_handoff=WEIGHTS['death'] * final['dead'])
                        row.update(reward=sum(components.values()), handoff=handoff)
                    if rewards:
                        settlement = rewards.settle(row, final, start_tick=rewards.start_tick(row['assigned_targets']),
                            half_life_ticks=payout_rule['half_life_ticks'], safe_bonus=payout_rule['safe_bonus'])
                    if handoff is not None:
                        write_step(row)
                    break
                else:raise RuntimeError(msg)
        send(cmd='quit');node.wait(timeout=8)
        assert node.returncode==0
        check, match, dealt = read_terminal_scores()
    finally:
        if node.poll() is None:node.terminate();node.wait(timeout=8)
        node.stdout.close();node.stdin.close();logfile.close()
    timeout_ms=final.get('handoff_timeout_ms')
    lost_ms=final.get('target_lost_ms')
    rejected=final.get('entry_rejected',False)
    terminal=fixed_window or rejected or final['dead'] or final.get('handoff') is not None or timeout_ms is not None or lost_ms is not None
    if continuing:
        assert terminal
    bootstrap=0. if terminal else policy.decide(*policy.encode(final['observation'],history),rng)['v']
    intervals=[b-a for a,b in zip(starts,starts[1:])]
    wall=(row['end']-starts[0])/1000 if count else 0.
    report=dict(version=version,action_selection='argmax' if evaluation else 'sample_t1',ticks=count,seconds=wall,frame_hz=(count-1)/wall if wall else 0.,
                dispatched=len(elapsed),forced=count-len(elapsed),p50_ms=statistics.median(elapsed) if elapsed else None,
                p95_ms=percent(elapsed,.95),p99_ms=percent(elapsed,.99),max_ms=max(elapsed,default=None),
                callbacks_under_5ms=sum(v<5 for v in intervals),callbacks_over_75ms=sum(v>75 for v in intervals),
                worst_100_ticks=None,damage=0,kills=0,dead=final['dead'],reward=0.,bootstrap=bootstrap,
                seen_hostiles=0,monster_damage_hp=0.,food_cost=0.,consumed=0,healing_hp=0.,
                handoff=final.get('handoff'),target_kills=0,assigned_targets=row['assigned_targets'] if count else 0,
                uncredited_target_deaths=final['uncredited_target_deaths'],post_handoff_kills=final['post_handoff_kills'])
    if '<射01>' in actions:
        report.update(arrow_hits=0,arrow_damage_hp=0.,arrow_releases=0)
    if shield_rules:
        report.update(fast_kill_reward=0.,kill_ticks=[],shield_ticks=0)
    if continuing:
        report.update(segment_ticks=limit, segments=row['segment']+1 if count else 0)
        report.update(handoff_timeout_ms=timeout_ms, target_lost_ms=lost_ms, termination_reason=(
            final.get('entry_reason','target_not_visible_at_entry') if rejected else 'target_lost' if lost_ms is not None else 'safe_handoff_timeout' if timeout_ms is not None
            else 'death' if final['dead'] else 'voluntary_handoff'))
    if track_loot:
        report['loot_target_uuids'] = loot_uuids
    if fixed_window and not rejected:
        report['observed_ticks'] = final['observed_ticks']
        if decision_ticks != 1:
            report['decision_ticks'] = decision_ticks
        if 'target_loot_at_timeout' in final:
            report['target_loot_at_timeout'] = final['target_loot_at_timeout']
        assert final['dead'] or final['observed_ticks'] == limit
        report['termination_reason'] = 'death' if final['dead'] else 'window_elapsed'
    if settlement is not None:
        report['handoff_settlement'] = settlement
        report['target_completion_tick'] = (rewards.last_kill_tick if rewards.kills and
                                            rewards.kills == row['assigned_targets'] else None)
    steps = [] if return_rollout else None
    melee_tenths = dispatched_in_span = records = 0
    with trajectory.open() as trace:
        for line in trace:
            s = json.loads(line)
            assert s['tick'] == records
            records += 1
            if return_rollout:
                if s['v'] is None:
                    s['v'] = policy.decide(s['ids'],s['slots'],rng,s.get('critic_features'))['v']
                steps.append(s)
            for key in ('damage','kills','reward','target_kills','monster_damage_hp'):
                report[key] += s[key]
            report['seen_hostiles'] += bool(s['observation']['nearby_entities'])
            report['food_cost'] += s['reward_components'].get('food',0)
            report['consumed'] += sum(e['kind']=='consumed' for e in s['food_events'])
            report['healing_hp'] += s['healed']
            melee_tenths += round(10*s.get('melee_stat_hp',s['monster_damage_hp']))
            dispatched_in_span += not s['forced']
            if records % 100 == 0:
                worst = report['worst_100_ticks']
                report['worst_100_ticks'] = dispatched_in_span if worst is None else min(worst, dispatched_in_span)
                dispatched_in_span = 0
            if '<射01>' in actions:
                report['arrow_hits'] += len(s['projectile_hits'])
                report['arrow_damage_hp'] += sum(hit['hp'] for hit in s['arrow_damage'])
                report['arrow_releases'] += sum(e['kind']=='released' for e in s['bow_events'])
            if shield_rules:
                report['fast_kill_reward'] += s['reward_components'].get('fast_kill',0)
                report['kill_ticks'].extend([records] * s['kills'])
                report['shield_ticks'] += s['observation']['shield_state']['raised']
    assert records == count
    expected_kills = report['kills'] + final['post_handoff_kills']
    expected_dealt = melee_tenths + final['post_handoff_dealt_tenths']
    kills_match = match is not None and int(match[1]) == expected_kills
    dealt_matches = dealt is not None and int(dealt[1]) == expected_dealt
    if sync_terminal_stats and not (kills_match and dealt_matches):
        raise RetryableEncounterError(
            f'Terminal scoreboard mismatch (client kills={expected_kills}, damage_tenths={expected_dealt}): {check}')
    assert kills_match and dealt_matches, check
    atomic_json(folder/'boundary.json',final)
    if not fixed_window or rejected:
        atomic_json(folder/'summary.json',report)
        print(folder.name,report,flush=True)
    return ((steps,bootstrap) if return_rollout else None),report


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

