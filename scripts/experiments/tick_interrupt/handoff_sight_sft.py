"""SFT for the Interrupt observation that retains assigned animals behind cover."""
import argparse
from collections import Counter, defaultdict
import gc
import json
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer
from types import SimpleNamespace

from training.interrupt_metrics import atomic_json
from .curriculum import digest
from .flat_long import restore_policy
from .handoff_pairs import collect, fit_examples, new_examples, trace_frames
from .handoff_sft import replay_combat_checks
from .natural_train import read
from .policy import HANDOFF_ACTION, HANDOFF_ACTIONS, MODEL, TickPolicy


def prepare_archive(out, previous):
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.add_tokens(HANDOFF_ACTIONS, special_tokens=True)
    encoder = SimpleNamespace(tok=tokenizer, actions=HANDOFF_ACTIONS,
                              first=tokenizer.convert_tokens_to_ids(HANDOFF_ACTIONS[0]))
    episodes = defaultdict(dict)
    for line in (previous/'examples.jsonl').open():
        old = json.loads(line)
        episodes[old['source'], old['episode']][old['tick']] = old
    rows = []
    for (source, episode), selected in episodes.items():
        directory = previous.parent/source
        receipt = read(directory/episode/'receipt.json')
        for frame in trace_frames(directory, receipt):
            old = selected.get(frame['tick'])
            if not old:
                continue
            obs = frame['observation']
            animals = [mob for mob in obs['nearby_entities'] if mob['type'] == 'animal' and mob.get('requested')]
            if old['group'] == 'hidden_pending' and not obs['nearby_entities']:
                # This old trajectory did not record the occluded animal's position.
                continue
            if animals and source != previous.name:
                # Older collectors used different sight rules.
                continue
            for mob in animals:
                mob['line_of_sight'] = True
            ids, slots = TickPolicy.encode(encoder, obs, frame['history'])
            if not animals:
                assert ids == old['ids'] and slots == old['slots']
            positive = old['group'] in ('cleared', 'replay_safe')
            rows.append(dict(source=source, episode=episode, tick=frame['tick'], site=receipt['site'], pair=None,
                             group='replay_safe' if positive else 'replay_pending', original=frame['action'],
                             remaining=obs['requested_remaining'], ids=ids, slots=slots))
    with (out/'archive.jsonl').open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    print('re-encoded archive:', dict(Counter(r['group'] for r in rows)), flush=True)


def sight_cases(natural):
    sites = read(natural/'sites.json')
    original_eval = {c['site'] for c in read(natural/'plan.json')['eval']}
    cases, used = [], set()
    for group, species in enumerate(('chicken', 'pig', 'sheep', 'chicken')):
        for kind in ('surface','cave','structure'):
            holdout = group == 3
            wall = group in (0, 2) or (holdout and kind != 'cave')
            pool = [s for s in sites if s['kind'] == kind and s['split'] == ('eval' if holdout else 'train')
                    and s['id'] not in original_eval | used]
            for site in pool:
                player = tuple(map(float,site['player'].split()))
                for spawn in site['mobs']:
                    target = tuple(map(float,spawn.split()))
                    if not wall or max(abs(player[j]-target[j]) for j in (0,2)) >= 2:
                        break
                else:
                    continue
                break
            else:
                raise ValueError(f'No surveyed {kind} site for group {group}')
            used.add(site['id'])
            pair = len(cases)//2
            case = dict(kind=kind, feature=site['feature'], site=site['id'], player=site['player'],
                        mobs=[spawn], mob_types=[species], requested_types=[species],
                        seed=6122100+pair, pair=pair, split='holdout' if holdout else 'train',
                        loadout=dict(swords=['iron_sword'],bow=True,arrows=16,shield=False),
                        segment_ticks=600, greedy_collection=True)
            if wall:
                # A wall one block thick between spawn cells. The two cases use the same wall.
                a = [math.floor(x) for x in player]; b = [math.floor(x) for x in target]
                axis = 0 if abs(a[0]-b[0]) >= abs(a[2]-b[2]) else 2
                cross = 2-axis
                lo,hi = list(a),list(a)
                lo[axis] = hi[axis] = (a[axis]+b[axis])//2
                lo[cross] = min(a[cross],b[cross])-2
                hi[cross] = max(a[cross],b[cross])+2
                lo[1],hi[1] = min(a[1],b[1])-1,max(a[1],b[1])+3
                case['sft_occlusion_wall'] = lo+hi
            cases += [case,dict(case,spawn_health=1)]
    return cases


def dataset_for_case(out, receipt):
    rows = new_examples(out, receipt, tracked_only=True)
    return [dict(r, split=receipt['split'], controlled='sft_occlusion_wall' in receipt) for r in rows]


@torch.no_grad()
def score(policy, rows):
    handoff = policy.actions.index(HANDOFF_ACTION)
    ranks, probs = [], []
    for r in rows:
        policy.decide(r['ids'],r['slots'])
        lp = policy.graphs[policy.width(len(r['ids']))][-2]
        ranks.append(1+int((lp>lp[handoff]).sum()))
        probs.append(float(lp[handoff].exp()))
    def stats(indices):
        return dict(frames=len(indices), handoff_top1=sum(ranks[i]==1 for i in indices),
                    mean_handoff_probability=sum(probs[i] for i in indices)/len(indices))
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['group']].append(i)
    return dict(by_group={g:stats(ix) for g,ix in groups.items()},
                examples=[dict(site=r['site'], episode=r['episode'],tick=r['tick'],group=r['group'],
                               controlled=r['controlled'],rank=rank,probability=p)
                          for r,rank,p in zip(rows,ranks,probs,strict=True)])


def train_and_compare(out, previous, natural):
    plan = read(out/'plan.json')
    parent = previous/'checkpoint.pt'
    assert digest(parent) == plan['parent_sha256']
    train_rows, heldout_receipts = [], []
    for i,case in enumerate(plan['train']):
        receipt = read(out/f'train-{i:02}'/'receipt.json')
        assert all(receipt[k] == v for k,v in case.items())
        if case['split'] == 'holdout':
            heldout_receipts.append(receipt)
        else:
            train_rows.extend(dataset_for_case(out,receipt))
    test_sites = {r['site'] for r in heldout_receipts}
    archive = [json.loads(l) for l in (out/'archive.jsonl').read_text().splitlines()]
    archive = [r for r in archive if r['site'] not in test_sites]
    assert not test_sites.intersection(r['site'] for r in train_rows)
    if not (out/'fit.json').exists():
        saved=torch.load(parent, map_location='cpu',weights_only=True)
        policy,_=restore_policy(saved)
        fit_examples(out,parent,saved,policy,train_rows,archive,read(previous/'fit.json')['penalty'],
                     len(plan['train'])-len(heldout_receipts))
        del saved,policy,_
        gc.collect()
        torch.cuda.empty_cache()
    info=read(out/'fit.json')
    assert info['sha256']==digest(out/'checkpoint.pt') and info['parent_sha256']==digest(parent)
    test_rows=[r for receipt in heldout_receipts for r in dataset_for_case(out,receipt)]
    result=dict(heldout_sites=sorted(test_sites),heldout_episodes=len(heldout_receipts))
    for key,path in [('before',parent),('after',out/'checkpoint.pt')]:
        policy,_=restore_policy(torch.load(path,map_location='cpu',weights_only=True))
        result[key]=score(policy,test_rows)
        result[key]['legacy_replay']=replay_combat_checks(policy,natural)
        del policy,_
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(out/'comparison.json',result)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('out','previous','natural'):
        ap.add_argument(arg,type=Path)
    args=ap.parse_args()
    out,previous,natural=(p.resolve() for p in (args.out,args.previous,args.natural))
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    if not (out/'archive.jsonl').exists():
        prepare_archive(out,previous)
    if not (out/'collection.json').exists() or read(out/'collection.json')['completed']<24:
        collect(out,previous,natural,sight_cases(natural))
    train_and_compare(out,previous,natural)


if __name__ == '__main__':
    main()
