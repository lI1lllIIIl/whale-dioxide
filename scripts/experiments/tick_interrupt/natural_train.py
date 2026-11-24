"""Continue the tick policy in isolated copies of surveyed vanilla Overworld terrain."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import shutil
import tempfile
import time

import torch
from scripts.server_control import server_lock
from training.interrupt_metrics import atomic_json
from training.interrupt_worker import ScenarioRuntime
from .curriculum import digest, loaded
from .flat_long import HORIZON, SINGLE_TYPES, mixed_scene, restore_policy
from .policy import ROOT, update
from .run import PORT, START_SWORDS, episode, start_world

KINDS = ('surface','cave','structure')
ROUNDS = 6
BATCH = 16
EVAL_ROUNDS = (0,2,4,6)


def read(path):
    return json.loads(path.read_text())


def schedule(sites, creeper_bow=False, *, random_encounters=False):
    pools = {}
    for split in ('train','eval'):
        for k,kind in enumerate(KINDS):
            pool = [s for s in sites if s['kind']==kind and s['split']==split]
            rng = random.Random(9173+k)
            rng.shuffle(pool)
            if kind=='structure':
                mines=[s for s in pool if s['feature']=='mineshaft']
                villages=[s for s in pool if s['feature']=='village_plains']
                pool=[s for pair in zip(mines,villages,strict=True) for s in pair]
            pools[split,kind]=pool
    plan={}
    for split,count in [('eval',9),('train',ROUNDS*BATCH)]:
        cases=[]
        for n in range(count):
            j,k=divmod(n,3)
            kind=KINDS[k]
            pool=pools[split,kind]
            site=pool[j%len(pool)]
            if split=='eval':
                case=((0,5,6),(1,4,7),(3,6,5))[k][j]
                mix_round=k
            else:
                case=j%16
                mix_round=(j//16+k)%3
            scene=mixed_scene(site,case,mix_round)
            if creeper_bow and split=='eval' and j==2:
                # Six unchanged encounters plus one creeper pair per held-out terrain.
                scene['mob_types']=[scene['mob_types'][0],'creeper']
            if creeper_bow and split=='train':
                roster=(*SINGLE_TYPES,'creeper')
                # Rotate species independently in each terrain, keeping the single/pair layout.
                primary=(j + k*((len(roster)+2)//3))%len(roster)
                types=[roster[primary]]
                if len(scene['mobs'])==2:
                    other=(primary+1+(j//len(roster))%(len(roster)-1))%len(roster)
                    types.append(roster[other])
                scene['mob_types']=types
            cases.append(dict(kind=kind,site=site['id'],feature=site['feature'],player=site['player'],
                              mobs=scene['mobs'],mob_types=scene['mob_types'],
                              seed=(97000 if split=='eval' else 98000)+n))
        if random_encounters:
            # Shuffle individual spawn slots so each terrain sees the whole species pool.
            roster=(*SINGLE_TYPES,'creeper')
            for k,kind in enumerate(KINDS):
                group=[case for case in cases if case['kind']==kind]
                count=sum(len(case['mobs']) for case in group)
                rng=random.Random((81500 if split=='train' else 81600)+k)
                deck=list(roster)*(count//len(roster))+rng.sample(roster,count%len(roster))
                rng.shuffle(deck)
                for case in group:
                    case['mob_types']=[deck.pop() for _ in case['mobs']]
                gear_rng=random.Random((92400 if split=='train' else 92500)+k)
                # Five independent equipment flags. Each terrain's 32 training games
                # cover every subset once, in an order independent of the monsters.
                masks=list(range(32))
                gear_rng.shuffle(masks)
                for case,mask in zip(group,masks):
                    bow=bool(mask & 8)
                    case['loadout']=dict(swords=[s for i,s in enumerate(START_SWORDS) if mask & (1<<i)],
                                         shield=bool(mask & 16),bow=bow,
                                         arrows=gear_rng.randint(0,64) if bow else 0)
        plan[split]=cases
    assert not {c['site'] for c in plan['eval']} & {c['site'] for c in plan['train']}
    return plan


def summarize(rows):
    groups={}
    for kind in KINDS:
        es=[e for e in rows if e['kind']==kind]
        if not es:
            continue
        n=len(es)
        groups[kind]=dict(episodes=n,spawned=sum(len(e['mob_types']) for e in es),
                          kills=sum(e['kills'] for e in es),deaths=sum(e['dead'] for e in es),
                          survived=sum(not e['dead'] for e in es),reward_mean=sum(e['reward'] for e in es)/n,
                          kills_by_type=dict(sum((Counter(e['kills_by_type']) for e in es),Counter())),
                          ticks=sum(e['ticks'] for e in es),forced=sum(e['forced'] for e in es))
        if 'arrow_hits' in es[0]:
            groups[kind].update(arrow_hits=sum(e['arrow_hits'] for e in es),
                                arrows_used=sum(e['arrows_used'] for e in es),
                                arrow_damage_hp=sum(e['arrow_damage_hp'] for e in es),
                                spawned_by_type=dict(Counter(t for e in es for t in e['mob_types'])))
    return groups


def play(out, policy, case, name, index, version):
    folder=out/name
    folder.mkdir(exist_ok=True)
    receipt=folder/'receipt.json'
    if receipt.exists():
        prior=read(receipt)
        assert all(prior[k]==v for k,v in case.items()) and prior['version']==version
        return prior
    attempt=folder/f'attempt-{len(list(folder.glob("attempt-*")))+1}'
    attempt.mkdir()
    rt=ScenarioRuntime(attempt,time.monotonic()+600,0,PORT,0,None)
    # A pristine private copy resets player edits and natural block updates everywhere.
    # The source world, server logs, vanilla stats and tick traces remain in the study.
    with tempfile.TemporaryDirectory(prefix='live-world-',dir=out) as work:
        rt.server=Path(work)/'server'
        try:
            start_world(rt,natural=True,structures=True,template=out/'survey/server/world')
            x,y,z=map(math.floor,map(float,case['player'].split()))
            rt.barrier([f'forceload add {x-16} {z-16} {x+16} {z+16}',f'setworldspawn {x} {y} {z}'])
            loaded(rt,x,z)
            scene=dict(case,reset=[])
            steps,stats=episode(rt,policy,attempt/'game',index,HORIZON,version,scene=scene,seed=case['seed'],
                                evaluation=name.startswith('eval-'))
            opening=steps[0][0]['observation']
            delta=math.dist([opening['position'][a] for a in 'xyz'],list(map(float,case['player'].split())))
            if delta>1.5:
                raise RuntimeError(f'Observed spawn missed surveyed site by {delta} blocks')
        finally:
            rt.close()
        if rt.cleanup_errors:
            raise RuntimeError(rt.cleanup_errors)
        users={u['name']:u['uuid'] for u in read(rt.server/'usercache.json')}
        statfile=rt.server/'world/stats'/(users[f'AIMCI{index%100:02d}']+'.json')
        shutil.copyfile(statfile,attempt/'vanilla-stats.json')
        shutil.copyfile(rt.server/'server.properties',attempt/'server.properties')
        vanilla=read(statfile)['stats']
        if 'arrow_hits' in stats:
            stats['arrows_used']=vanilla.get('minecraft:used',{}).get('minecraft:bow',0)
        assert vanilla.get('minecraft:custom',{}).get('minecraft:mob_kills',0)==stats['kills']
    result=dict(**case,**stats,name=name,trace=str((attempt/'game/trajectory.jsonl').relative_to(out)),
                opening_offset=delta,opening_hostiles=[m['name'] for m in opening['nearby_entities']],
                kills_by_type={k.removeprefix('minecraft:'):v for k,v in vanilla.get('minecraft:killed',{}).items()})
    atomic_json(receipt,result)
    return result


def rollout_for_update(out,policy,row):
    rng=random.Random(0)
    steps=[]
    with (out/row['trace']).open() as trace:
        for line in trace:
            s=json.loads(line)
            if s['v'] is None:
                s['v']=policy.decide(s['ids'],s['slots'],rng)['v']
            steps.append({k:s[k] for k in ('ids','slots','a','lp','v','reward','forced')})
    assert len(steps)==row['ticks']
    return steps,row['bootstrap']


def run(out,parent,creeper_bow=False,random_encounters=False):
    plan=schedule(read(out/'sites.json'),creeper_bow,random_encounters=random_encounters)
    torch.manual_seed(19122)
    torch.set_num_threads(1)
    result_path=out/'result.json'
    if result_path.exists():
        report=read(result_path)
        assert report['parent_sha256']==digest(parent) and read(out/'plan.json')==plan
        if report['status']=='finished':
            return
    else:
        atomic_json(out/'plan.json',plan)
        report=dict(status='running',parent=str(parent),parent_sha256=digest(parent),
                    seed=19122,world_type='minecraft:normal',generate_structures=True,
                    rounds=ROUNDS,training_episodes_per_round=BATCH,horizon=HORIZON,
                    eval_rounds=list(EVAL_ROUNDS),attack_mask='can_melee',episodes={},updates={},eval={})
    saved=torch.load(parent,map_location='cpu',weights_only=True)
    base_version=saved['version']
    latest=max((int(k) for k in report['updates']),default=0)
    if latest:
        ck=out/f'round-{latest}/checkpoint.pt'
        assert digest(ck)==report['updates'][str(latest)]['sha256']
        saved=torch.load(ck,map_location='cpu',weights_only=True)
    policy,optimizer=restore_policy(saved,shield=True,bow=creeper_bow or random_encounters)
    report.update(actions=policy.actions,gpu=torch.cuda.get_device_name(),status='running')
    report.pop('error',None)
    atomic_json(result_path,report)
    for w in (320,384,448,512,576):
        policy.warm(w)

    def group(label,cases,version):
        rows=[]
        for idx,case in enumerate(cases):
            name=f'{label}-{idx:02d}'
            row=play(out,policy,case,name,idx,version)
            rows.append(row)
            report['episodes'][name]=row
            if label.startswith('eval-'):
                report['eval'][label]=dict(version=version,complete=len(rows)==len(cases),by_terrain=summarize(rows))
                atomic_json(out/'eval-metrics.json',report['eval'])
            atomic_json(result_path,report)
        return rows

    try:
        for k in range(latest,ROUNDS+1):
            if k in EVAL_ROUNDS:
                label=f'eval-{k}'
                if not report['eval'].get(label,{}).get('complete'):
                    group(label,plan['eval'],base_version+k)
            if k==ROUNDS:
                break
            rows=group(f'train-{k+1}',plan['train'][k*BATCH:(k+1)*BATCH],base_version+k)
            dest=out/f'round-{k+1}'
            dest.mkdir(exist_ok=True)
            metrics_file=dest/'update.json'
            if not metrics_file.exists():
                rollout=[rollout_for_update(out,policy,row) for row in rows]
                metrics=update(policy,rollout,dest,optimizer=optimizer,version=base_version+k+1)
                metrics.update(sha256=digest(dest/'checkpoint.pt'),train_by_terrain=summarize(rows))
                atomic_json(metrics_file,metrics)
                del rollout
            else:
                metrics=read(metrics_file)
                ck=dest/'checkpoint.pt'
                assert digest(ck)==metrics['sha256']
                policy,optimizer=restore_policy(torch.load(ck,map_location='cpu',weights_only=True),shield=True)
            report['updates'][str(k+1)]=metrics
            atomic_json(result_path,report)
        report['status']='finished'
    except BaseException as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        atomic_json(result_path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('parent',type=Path)
    parser.add_argument('--creeper-bow',action='store_true',help='Add creepers and enable one-token targeted full-draw shots')
    parser.add_argument('--random-encounters',action='store_true',help='Randomize monster and player equipment combinations independently')
    args=parser.parse_args()
    with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{PORT}.lock'):
        run(args.out.resolve(),args.parent.resolve(),args.creeper_bow,args.random_encounters)
