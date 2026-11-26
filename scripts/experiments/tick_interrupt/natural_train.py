"""Continue the tick policy in isolated copies of surveyed vanilla Overworld terrain."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Lock
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import time

import torch
from scripts.server_control import server_lock
from training.interrupt_metrics import atomic_json
from training.interrupt_worker import ScenarioRuntime
from .curriculum import digest, loaded
from .critic_calibration import calibrate
from .flat_long import HORIZON, SINGLE_TYPES, mixed_scene, restore_policy
from .handoff_reward import DEFAULT_HANDOFF_REWARD, observed_safe_handoff, successful_handoff
from .policy import COLLECTION_WIDTHS, HANDOFF_ACTION, ROOT, update
from .run import PORT, START_SWORDS, RetryableEncounterError, episode, start_world
from .survival_food import FIXED_PROTOCOLS, LOOT_PROTOCOLS, PROTOCOL_V4, finalize_window

KINDS = ('surface','cave','structure')
ROUNDS = 6
BATCH = 16
EVAL_ROUNDS = (0,2,4,6)
HANDOFF_SEGMENT_TICKS = 600


def read(path):
    return json.loads(path.read_text())


def terrain_pools(sites):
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
    return pools


def schedule(sites, creeper_bow=False, *, random_encounters=False):
    pools = terrain_pools(sites)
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


def handoff_schedule():
    # Match locally sampled combat and hunting against fixed, unseen spawn layouts.
    def cases(split, animals):
        result = []
        rng = random.Random(9234 if split == 'train' else 9243)
        for i, animal in enumerate(animals):
            swords = [s for s in START_SWORDS if rng.randrange(2)]
            bow = bool(rng.randrange(2))
            loadout = dict(swords=swords, shield=bool(rng.randrange(2)), bow=bow,
                           arrows=rng.randrange(65) if bow else 0)
            base = dict(kind='flat', site=f'{split}-{i}', feature='training_arena',
                        player='0.5 -60 0.5', seed=(12100 if split == 'train' else 12200)+i,
                        horizon=HANDOFF_SEGMENT_TICKS, loadout=loadout)
            # Vanilla flat-world ground is y=-61. Spawn on the continuous floor.
            a = ['0.5 -60 3.5', '-2.5 -60 0.5', '2.5 -60 0.5', '0.5 -60 -2.5'][(i+(split=='eval'))%4]
            b = ['-4.5 -60 -1.5','4.5 -60 1.5','0.5 -60 -4.5','-1.5 -60 4.5'][(i+(split=='eval'))%4]
            if i%4 == 0:
                result.append(dict(**base, mobs=[a], mob_types=['zombie'], requested_types=[]))
            elif i%4 == 1:
                result.append(dict(**base, mobs=[a], mob_types=[animal], requested_types=[animal]))
            elif i%4 == 2:
                result.append(dict(**base, mobs=[a,b], mob_types=[animal,'husk'], requested_types=[animal]))
            else:
                result.append(dict(**base, mobs=[a], mob_types=['skeleton'], requested_types=['skeleton']))
        return result
    return dict(train=cases('train', ('cow','cow','sheep','sheep','pig','pig','chicken','chicken')),
                eval=cases('eval', ('sheep','chicken','pig','cow')))


def handoff_curriculum_plan(*, easy_hunts=False):
    plan = handoff_schedule()
    # Collect longer combat trajectories while retaining unrestricted handoff trials.
    for i, case in enumerate(plan['train']):
        case['seed'] += 1000
        case['handoff_min_tick'] = (120, 160, 240, 0, 0, 120, 180, 240)[i]
        if i in (1, 5):
            case['mobs'] = ['0.5 -60 1.5']
            case['loadout']['swords'] = ['iron_sword']
        if easy_hunts and i in (1, 2, 5, 6):
            animal = case['requested_types'][0]
            case.update(feature='easy_hunt', mobs=['0.5 -60 1.5'], mob_types=[animal],
                        spawn_health=2, handoff_min_tick=0)
            case['loadout']['swords'] = ['iron_sword']
    return plan


def handoff_practice_plan(rounds):
    ordinary = handoff_curriculum_plan(easy_hunts=True)
    def hunt(split, index, rng):
        animal = ('cow', 'sheep', 'pig', 'chicken')[index % 4]
        dx, dz = rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
        distance = rng.choice([1, 1.5, 2])
        return dict(kind='flat', site=f'{split}-hunt-{index}', feature='easy_hunt',
                    player='0.5 -60 0.5', horizon=HANDOFF_SEGMENT_TICKS,
                    seed=(310000 if split == 'train' else 510000) + index,
                    mobs=[f'{0.5+dx*distance} -60 {0.5+dz*distance}'],
                    mob_types=[animal], requested_types=[animal], spawn_health=2,
                    handoff_min_tick=0, loadout=dict(swords=['iron_sword'],
                    shield=bool(rng.randrange(2)), bow=False, arrows=0))
    train_rng = random.Random(31711)
    eval_rng = random.Random(51513)
    train = []
    combat = handoff_schedule()['train']
    for r in range(rounds):
        cases = [hunt('train', r*6+i, train_rng) for i in range(6)]
        for j, source in enumerate((combat[(r%2)*4], combat[2 if r%2 else 3])):
            cases.append(dict(source, site=f'train-combat-{r}-{j}', seed=410000+r*2+j))
        train_rng.shuffle(cases)
        train.extend(cases)
    return dict(train=train, eval=ordinary['eval']+[hunt('eval', i, eval_rng) for i in range(8)])


def natural_handoff_plan(source, parent, sites):
    previous = read(source/'result.json')
    old_plan = read(source/'plan.json')
    last = max(map(int, previous['updates']))
    if digest(parent) != previous['updates'][str(last)]['sha256']:
        raise ValueError('The supplied checkpoint must match the last completed source round')
    batch = previous['training_episodes_per_round']
    remaining = old_plan['train'][last*batch:]
    pools = terrain_pools(sites)
    visited = Counter()

    def place(case, split, kind):
        pool = pools[split,kind]
        site = pool[visited[split,kind] % len(pool)]
        visited[split,kind] += 1
        n = len(case['mob_types'])
        assert len(site['mobs']) >= n
        return dict(case, kind=kind, site=site['id'], feature=site['feature'],
                    encounter=case['feature'], player=site['player'], mobs=site['mobs'][:n])

    train = []
    counts = Counter()
    for case in remaining:
        role = ('defense' if not case['requested_types'] else
                'hunt' if case['feature']=='easy_hunt' else 'combat')
        kind = KINDS[(counts[role] + int(role == 'combat')) % len(KINDS)]
        train.append(place(case, 'train', kind))
        counts[role] += 1
    # The same four tasks on held-out sites in each terrain.
    evaluation = [place(case, 'eval', kind) for case in old_plan['eval'][:4] for kind in KINDS]
    assert len(train) == (previous['rounds']-last)*batch and train
    assert not {c['site'] for c in train} & {c['site'] for c in evaluation}
    return dict(train=train, eval=evaluation), last, batch


def summarize(rows):
    groups={}
    for kind in dict.fromkeys(row['kind'] for row in rows):
        es=[e for e in rows if e['kind']==kind]
        entry_failures = {'target_not_visible_at_entry', 'no_visible_threat_at_entry'}
        rejected=sum(e.get('termination_reason') in entry_failures for e in es)
        es=[e for e in es if e.get('termination_reason') not in entry_failures]
        if not es:
            groups[kind]=dict(episodes=0,entry_rejections=rejected)
            continue
        n=len(es)
        groups[kind]=dict(episodes=n,entry_rejections=rejected,spawned=sum(len(e['mob_types']) for e in es),
                          kills=sum(e['kills'] for e in es),deaths=sum(e['dead'] for e in es),
                          survived=sum(not e['dead'] for e in es),reward_mean=sum(e['reward'] for e in es)/n,
                          kills_by_type=dict(sum((Counter(e['kills_by_type']) for e in es),Counter())),
                          ticks=sum(e['ticks'] for e in es),forced=sum(e['forced'] for e in es))
        if 'arrow_hits' in es[0]:
            groups[kind].update(arrow_hits=sum(e['arrow_hits'] for e in es),
                                arrows_used=sum(e['arrows_used'] for e in es),
                                arrow_damage_hp=sum(e['arrow_damage_hp'] for e in es),
                                spawned_by_type=dict(Counter(t for e in es for t in e['mob_types'])))
        if 'requested_types' in es[0] and es[0].get('assigned_targets') is not None:
            assigned = [e for e in es if e['assigned_targets']]
            defense = [e for e in es if not e['assigned_targets']]
            for prefix, cases in [('target', assigned), ('defense', defense)]:
                successes = sum(successful_handoff(e['handoff'], e['dead'], e['assigned_targets'],
                                                   e['target_kills']) for e in cases)
                groups[kind].update({f'{prefix}_episodes': len(cases),
                                     f'{prefix}_safe_completions': successes,
                                     f'{prefix}_safe_completion_rate': successes/len(cases) if cases else None})
        if es[0].get('assigned_targets') is not None:
            handoffs = [e['handoff'] for e in es if e['handoff'] is not None]
            groups[kind].update(assigned_targets=sum(e['assigned_targets'] for e in es),
                                safe_handoff_timeouts=sum(e.get('handoff_timeout_ms') is not None for e in es),
                                target_lost_failures=sum(e.get('termination_reason') == 'target_lost' for e in es),
                                target_kills=sum(e['target_kills'] for e in es),
                                handoffs=len(handoffs),
                                safe_handoffs=sum(observed_safe_handoff(e['handoff'], e['dead']) for e in es),
                                handoff_hostile_damage_hp=sum(h['damage'] for h in handoffs))
        if 'target_completion_tick' in es[0]:
            assigned = [e for e in es if e['assigned_targets']]
            completed = [e for e in assigned if e['target_completion_tick'] is not None]
            early = sum(e['handoff'] is not None and e['target_kills'] < e['assigned_targets'] for e in assigned)
            prompt = sum(e['handoff'] is not None and 0 <= e['ticks'] - 1 - e['target_completion_tick'] <= 100
                         for e in completed)
            groups[kind].update(target_episodes=len(assigned), early_handoffs=early,
                                early_handoff_rate=early/len(assigned) if assigned else None,
                                completed_target_episodes=len(completed), handoffs_within_100_ticks=prompt,
                                handoff_within_100_ticks_rate=prompt/len(completed) if completed else None)
    return groups


def play(out, policy, case, name, index, version, port=PORT):
    continuing = HANDOFF_ACTION in policy.actions
    length = case.get('segment_ticks', case.get('horizon', HANDOFF_SEGMENT_TICKS if continuing else HORIZON))
    folder=out/name
    folder.mkdir(exist_ok=True)
    receipt=folder/'receipt.json'
    if receipt.exists():
        prior=read(receipt)
        if continuing and prior.get('segment_ticks') != length:
            raise ValueError(f'{receipt} used the old terminal horizon; use a fresh run directory')
        assert all(prior[k]==v for k,v in case.items()) and prior['version']==version
        return prior
    attempt=folder/f'attempt-{len(list(folder.glob("attempt-*")))+1}'
    attempt.mkdir()
    rt=ScenarioRuntime(attempt,math.inf if continuing else time.monotonic()+600,0,port,0,None)
    # A pristine private copy resets player edits and natural block updates everywhere.
    # The source world, server logs, vanilla stats and tick traces remain in the study.
    with tempfile.TemporaryDirectory(prefix='live-world-',dir=out) as work:
        rt.server=Path(work)/'server'
        try:
            natural = case['kind'] != 'flat'
            start_world(rt,natural=natural,structures=natural,template=out/'survey/server/world' if natural else None,
                        **({'loot_ledger':True} if case.get('protocol') in LOOT_PROTOCOLS else {}))
            x,y,z=map(math.floor,map(float,case['player'].split()))
            rt.barrier([f'forceload add {x-16} {z-16} {x+16} {z+16}',f'setworldspawn {x} {y} {z}'])
            loaded(rt,x,z)
            scene=dict(case,reset=[])
            _,stats=episode(rt,policy,attempt/'game',index,length,version,scene=scene,seed=case['seed'],
                                evaluation=case.get('greedy_collection', name.startswith('eval-')),return_rollout=False)
            # Client logout has persisted player stats; this private world will be discarded.
            rt.discard_private_world = bool(case.get('discard_private_world'))
            with (attempt/'game/trajectory.jsonl').open() as trace:
                opening = (json.loads(next(trace)) if stats['ticks'] else read(attempt/'game/boundary.json'))['observation']
            delta=math.dist([opening['position'][a] for a in 'xyz'],list(map(float,case['player'].split())))
            if delta>1.5:
                raise RuntimeError(f'Observed spawn missed surveyed site by {delta} blocks')
        finally:
            rt.close()
        if rt.cleanup_errors:
            if (case.get('protocol') == PROTOCOL_V4 and rt.world_save_timed_out
                    and len(rt.cleanup_errors) == 1 and rt.java.poll() is not None):
                raise RetryableEncounterError('Minecraft shutdown timed out while saving the private world')
            raise RuntimeError(rt.cleanup_errors)
        users={u['name']:u['uuid'] for u in read(rt.server/'usercache.json')}
        statfile=rt.server/'world/stats'/(users[f'AIMCI{index%100:02d}']+'.json')
        shutil.copyfile(statfile,attempt/'vanilla-stats.json')
        shutil.copyfile(rt.server/'server.properties',attempt/'server.properties')
        vanilla=read(statfile)['stats']
        if case.get('protocol') in LOOT_PROTOCOLS:
            ledger_file=attempt/'target-loot-ledger.json'
            shutil.copyfile(rt.server/ledger_file.name,ledger_file)
            stats['target_loot_final']=json.loads(subprocess.check_output([
                str(ROOT/'.runtime/node/bin/node'),str(Path(__file__).with_name('target_loot.mjs')),
                str(ledger_file),f'AIMCI{index%100:02d}',*stats['loot_target_uuids']]))
        if case.get('protocol') in FIXED_PROTOCOLS and stats['ticks']:
            finalize_window(attempt/'game', stats, case, vanilla, opening)
            print(name, stats, flush=True)
        if 'arrow_hits' in stats:
            stats['arrows_used']=vanilla.get('minecraft:used',{}).get('minecraft:bow',0)
        assert vanilla.get('minecraft:custom',{}).get('minecraft:mob_kills',0)==stats['kills']+stats.get('post_handoff_kills',0)
    result=dict(case,**stats,name=name,trace=str((attempt/'game/trajectory.jsonl').relative_to(out)),
                opening_offset=delta,opening_hostiles=[m['name'] for m in opening['nearby_entities']],
                kills_by_type={k.removeprefix('minecraft:'):v for k,v in vanilla.get('minecraft:killed',{}).items()})
    atomic_json(receipt,result)
    return result


def rollout_for_update(out,policy,row,*,target_loot_approach=False):
    from .action_scope import allows_label,stored_scope
    from .policy import mask_words
    from .training_reward import TargetLootApproach, stored_variant, verify_reward_trace
    variant = getattr(policy, 'reward_variant', None)
    if stored_variant(row) != variant:
        raise ValueError('PPO receipt has a different reward version')
    scope=getattr(policy,'action_scope',None)
    if stored_scope(row)!=scope:
        raise ValueError('PPO trace came from another action scope')
    rng=random.Random(0)
    steps=[]
    shaping = None
    if target_loot_approach and row['objective'] == 'hunt_animal':
        shaping = TargetLootApproach(row['requested_types'])
    with (out/row['trace']).open() as trace:
        for line in trace:
            s=json.loads(line)
            if variant or row.get('objective_hostile_reward'):
                verify_reward_trace(row, s, len(steps), variant)
            if scope is not None:
                obs=s['observation']
                ids,expected=policy.encode(obs,s['history'])
                if s['ids']!=ids or mask_words(s['slots'])!=expected:
                    raise ValueError('PPO replay block mask differs from the scope used for this observation')
                if not allows_label(s['action'],obs,scope):
                    raise ValueError('PPO trace records an action outside its signed scope')
            if s['v'] is None:
                s['v']=policy.decide(s['ids'],s['slots'],rng,s.get('critic_features'))['v']
            if shaping is not None:
                shaping.credit_previous_action(s['observation'], steps)
            steps.append({k:s[k] for k in ('ids','slots','a','lp','v','reward','forced','critic_features') if k in s})
    assert len(steps)==row['ticks']
    return steps,row['bootstrap']


def collect_cases(out, policy, cases, label, version, worlds):
    # Each CUDA graph reuses mutable input and output buffers across decisions.
    decide_lock = Lock()
    class RolloutPolicy:
        actions = policy.actions
        encode = policy.encode
        def decide(self, *args):
            with decide_lock:
                return policy.decide(*args)

    sampler = RolloutPolicy() if worlds > 1 else policy

    def collect(idx):
        case = cases[idx]
        name = f'{label}-{idx:02d}'
        delay = 2
        while True:
            try:
                return play(out,sampler,case,name,idx,version,PORT+idx%worlds)
            except RetryableEncounterError as error:
                if case.get('protocol') != PROTOCOL_V4:
                    raise
                print(f'Retry {name} in {delay}s: {error}', flush=True)
                time.sleep(delay)
                delay = min(30, delay * 2)

    with ThreadPoolExecutor(max_workers=worlds) as pool:
        for start in range(0,len(cases),worlds):
            wave = range(start,min(start+worlds,len(cases)))
            receipts = pool.map(collect,wave) if worlds > 1 else map(collect,wave)
            yield from receipts


def run(out,parent,creeper_bow=False,random_encounters=False,*,handoff=False,handoff_curriculum=False,handoff_reward=None,easy_hunts=False,practice_rounds=0,worlds=1,natural_handoff_from=None,handoff_plan=None,eval_worlds=None,lora_layers=None):
    handoff = handoff or handoff_curriculum
    offset = 0
    if handoff_plan is not None:
        handoff = True
        plan = read(handoff_plan)
        batch = plan['batch_size']
        rounds, remainder = divmod(len(plan['train']), batch)
        if not rounds or remainder:
            raise ValueError('Interrupt PPO requires complete training rounds')
        if any(c.get('greedy_collection', False) for c in plan['train']):
            raise ValueError('Interrupt PPO needs sampled training trajectories')
        evaluations = [0, rounds] if plan.get('evaluate_parent') else [rounds]
    elif natural_handoff_from is not None:
        handoff = True
        plan, offset, batch = natural_handoff_plan(natural_handoff_from, parent, read(out/'sites.json'))
        rounds = len(plan['train']) // batch
        evaluations = [rounds]
    elif practice_rounds:
        handoff = True
        rounds, batch = practice_rounds, 8
        evaluations = sorted({*range(4, rounds+1, 4), rounds})
        plan = handoff_practice_plan(rounds)
    elif handoff_curriculum:
        rounds, batch, evaluations = 2, 4, (2,)
        plan = handoff_curriculum_plan(easy_hunts=easy_hunts)
    elif handoff:
        rounds, batch, evaluations = 2, 4, (0, 1, 2)
        plan = handoff_schedule()
    else:
        rounds, batch, evaluations = ROUNDS, BATCH, EVAL_ROUNDS
        plan = schedule(read(out/'sites.json'),creeper_bow,random_encounters=random_encounters)
    if handoff:
        for cases in (plan['train'], plan['eval']):
            for case in cases:
                case['handoff_reward'] = handoff_reward or case.get('handoff_reward', DEFAULT_HANDOFF_REWARD)
                if 'horizon' in case:
                    case['segment_ticks'] = case.pop('horizon')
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
        flat = all(c['kind']=='flat' for c in plan['train'])
        report=dict(status='running',parent=str(parent),parent_sha256=digest(parent),
                    seed=19122,world_type='minecraft:flat' if flat else 'minecraft:normal',generate_structures=not flat,
                    rounds=rounds,training_episodes_per_round=batch,
                    eval_rounds=list(evaluations),attack_mask='can_melee',episodes={},updates={},eval={})
        if natural_handoff_from is not None:
            report.update(source_run=str(natural_handoff_from), source_round=offset)
        if handoff:
            report['segment_ticks'] = HANDOFF_SEGMENT_TICKS
        else:
            report['horizon'] = HORIZON
    saved=torch.load(parent,map_location='cpu',weights_only=True)
    base_version=saved['version']
    depth = saved.get('lora_layers', 1) if lora_layers is None else lora_layers
    if result_path.exists() and report.get('lora_layers', 1) != depth:
        raise ValueError('LoRA layer count differs from the existing run')
    latest=max((int(k) for k in report['updates']),default=0)
    if latest:
        ck=out/f'round-{latest}/checkpoint.pt'
        assert digest(ck)==report['updates'][str(latest)]['sha256']
        saved=torch.load(ck,map_location='cpu',weights_only=True)
    policy,optimizer=restore_policy(saved,shield=True,bow=creeper_bow or random_encounters,handoff=handoff,lora_layers=depth)
    report.update(lora_layers=depth,actions=policy.actions,gpu=torch.cuda.get_device_name(),status='running')
    report.pop('error',None)
    atomic_json(result_path,report)
    warm_widths = COLLECTION_WIDTHS
    for w in warm_widths:
        policy.warm(w)
    if handoff and 2 <= latest < rounds and not saved.get('contextual_value',False):
        metrics = calibrate(policy, out, report, latest)
        metrics['source_sha256'] = report['updates'][str(latest)]['sha256']
        atomic_json(out/f'critic-calibration-before-round-{latest+1}.json',metrics)
        print('critic calibration',metrics,flush=True)

    def group(label,cases,version):
        rows=[]
        concurrency = eval_worlds if label.startswith('eval-') and eval_worlds is not None else worlds
        for row in collect_cases(out, policy, cases, label, version, concurrency):
            rows.append(row)
            report['episodes'][row['name']]=row
            if label.startswith('eval-'):
                metrics=dict(version=version,complete=len(rows)==len(cases),by_terrain=summarize(rows))
                if practice_rounds:
                    metrics['original_four']=summarize(rows[:4])
                    metrics['heldout_hunts']=summarize(rows[4:])
                report['eval'][label]=metrics
                atomic_json(out/'eval-metrics.json',report['eval'])
            atomic_json(result_path,report)
        return rows

    try:
        for k in range(latest,rounds+1):
            if k in evaluations:
                label=f'eval-{k}'
                if not report['eval'].get(label,{}).get('complete'):
                    group(label,plan['eval'],base_version+k)
            if k==rounds:
                break
            rows=group(f'train-{k+1}',plan['train'][k*batch:(k+1)*batch],base_version+k)
            dest=out/f'round-{k+1}'
            dest.mkdir(exist_ok=True)
            metrics_file=dest/'update.json'
            if not metrics_file.exists():
                rollout=[rollout_for_update(out,policy,row) for row in rows if row['ticks']]
                if rollout:
                    metrics=update(policy,rollout,dest,optimizer=optimizer,version=base_version+k+1,episode_balanced=True)
                else:
                    target=dest/'checkpoint.pt'
                    policy.save_checkpoint(target,optimizer,base_version+k+1)
                    metrics=dict(samples=0,steps=0,losses=[],checkpoint=str(target),skipped='no_accepted_encounters')
                metrics.update(sha256=digest(dest/'checkpoint.pt'),train_by_terrain=summarize(rows))
                atomic_json(metrics_file,metrics)
                del rollout
            else:
                metrics=read(metrics_file)
                ck=dest/'checkpoint.pt'
                assert digest(ck)==metrics['sha256']
                policy,optimizer=restore_policy(torch.load(ck,map_location='cpu',weights_only=True),
                    shield=True,bow=creeper_bow or random_encounters,handoff=handoff,lora_layers=depth)
                for w in warm_widths:
                    policy.warm(w)
            report['updates'][str(k+1)]=metrics
            atomic_json(result_path,report)
        report['status']='finished'
    except BaseException as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        atomic_json(result_path,report)


def evaluate_natural_parent(out, parent, source, port):
    plan, source_round, _ = natural_handoff_plan(source, parent, read(out/'sites.json'))
    torch.set_num_threads(1)
    saved = torch.load(parent, map_location='cpu', weights_only=True)
    policy, _ = restore_policy(saved)
    for width in COLLECTION_WIDTHS:
        policy.warm(width)
    rows = []
    for i, case in enumerate(plan['eval']):
        rows.append(play(out, policy, case, f'eval-parent-{i:02d}', i, saved['version'], port))
        atomic_json(out/'eval-parent-metrics.json',
                    dict(source_round=source_round, version=saved['version'], episodes=len(rows),
                         complete=len(rows)==len(plan['eval']), by_terrain=summarize(rows)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('parent',type=Path)
    parser.add_argument('--creeper-bow',action='store_true',help='Add creepers and enable one-token targeted full-draw shots')
    parser.add_argument('--handoff-curriculum',action='store_true',help='Collect longer combat trajectories before enabling handoff in selected training episodes')
    parser.add_argument('--practice-rounds',type=int,default=0,help='Rounds of eight varied hunting and combat encounters')
    parser.add_argument('--eval-worlds',type=int,choices=range(1,5),help='Concurrent worlds during evaluation')
    parser.add_argument('--lora-layers',type=int,help='Train down projections in this many final decoder layers')
    parser.add_argument('--worlds',type=int,choices=range(1,5),default=1)
    parser.add_argument('--handoff-plan',type=Path,help='Run on-policy handoff PPO from a prepared natural-world train/eval plan')
    parser.add_argument('--natural-handoff-from',type=Path,help='Move the unplayed source rounds onto surveyed terrain')
    parser.add_argument('--eval-natural-parent',action='store_true',help='Evaluate the transfer checkpoint on the same held-out cases')
    parser.add_argument('--easy-hunts',action='store_true',help='Use four close, low-health animal encounters in the handoff curriculum')
    parser.add_argument('--handoff',action='store_true',help='Continue with local handoff/combat/hunting training')
    parser.add_argument('--random-encounters',action='store_true',help='Randomize monster and player equipment combinations independently')
    parser.add_argument('--handoff-half-life-ticks',type=int, help='Defer all positive rewards to handoff and decay by this half-life')
    parser.add_argument('--handoff-clock',choices=('completion','entry'),default=DEFAULT_HANDOFF_REWARD['clock'])
    parser.add_argument('--safe-handoff-bonus',type=float,default=DEFAULT_HANDOFF_REWARD['safe_bonus'])
    args=parser.parse_args()
    if args.practice_rounds < 0:
        parser.error('--practice-rounds must be nonnegative')
    if args.easy_hunts or args.practice_rounds:
        args.handoff_curriculum = True
    if args.natural_handoff_from:
        args.handoff = True
    if args.eval_natural_parent and not args.natural_handoff_from:
        parser.error('--eval-natural-parent requires --natural-handoff-from')
    payout_rule = None
    if args.handoff_half_life_ticks is not None:
        if args.handoff_half_life_ticks <= 0 or not (args.handoff or args.handoff_curriculum):
            parser.error('Handoff reward requires a handoff run and a positive half-life')
        payout_rule = dict(clock=args.handoff_clock, half_life_ticks=args.handoff_half_life_ticks,
                           safe_bonus=args.safe_handoff_bonus)
    if args.handoff or args.handoff_curriculum:
        args.out.mkdir(exist_ok=True)
    with ExitStack() as locks:
        if args.eval_natural_parent:
            port = PORT + 1
            locks.enter_context(server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{port}.lock'))
            evaluate_natural_parent(args.out.resolve(), args.parent.resolve(), args.natural_handoff_from.resolve(), port)
            raise SystemExit(0)
        for port in range(PORT, PORT+max(args.worlds, args.eval_worlds or 1)):
            locks.enter_context(server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{port}.lock'))
        run(args.out.resolve(),args.parent.resolve(),args.creeper_bow,args.random_encounters,handoff=args.handoff,
            handoff_curriculum=args.handoff_curriculum,handoff_reward=payout_rule,easy_hunts=args.easy_hunts,practice_rounds=args.practice_rounds,worlds=args.worlds,natural_handoff_from=args.natural_handoff_from,handoff_plan=args.handoff_plan,eval_worlds=args.eval_worlds,lora_layers=args.lora_layers)
