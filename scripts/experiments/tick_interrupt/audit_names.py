"""Verify entity-name lifetimes, attack masks and target bindings from real tick traces."""
from collections import Counter
import argparse
import math
import json
from pathlib import Path

from training.interrupt_metrics import atomic_json


def check(paths,actions,melee_only=False):
    frames=collisions=close_collisions=attacks=peak=0
    exposed=Counter();chosen=Counter();duration=0.;dead=kills=forced=0;damage=0.;latencies=[]
    for path in paths:
        prev={};start=end=None
        for line in path.open():
            s=json.loads(line);mobs=s['observation']['nearby_entities'];frames+=1
            if start is None:start=s['start']
            end=s['end']
            now={m['id']:m['slot'] for m in mobs}
            counts=Counter(prev[i] for i in now.keys() & prev.keys())
            for mob in mobs:
                i=mob['id'];slot=mob['slot'];assert 1<=slot<=24
                if i in prev:assert prev[i]==slot,(path,s['tick'])
                else:
                    assert counts[slot]==min(counts[n] for n in range(1,25))
                    counts[slot]+=1
            nearest={}
            position=s['observation']['position']
            for m in sorted(mobs,key=lambda m:(math.dist(m['pos'],[position[a] for a in 'xyz']),m['id'])):
                nearest.setdefault(m['slot'],m['id'])
            valid={m['slot'] for m in mobs if nearest[m['slot']]==m['id'] and (not melee_only or m['can_melee'])}
            combat=s['slots'][0] if isinstance(s['slots'],list) else s['slots']
            assert sum(1<<(n-1) for n in valid)==(combat & ((1<<24)-1))
            prev=now;peak=max(peak,len(now));collisions+=len(now)>len(nearest)
            near=Counter(m['slot'] for m in mobs if math.dist(m['pos'],[position[a] for a in 'xyz'])<=3)
            close_collisions+=any(v>1 for v in near.values())
            exposed.update(nearest.keys())
            prediction=s['prediction']
            if prediction and actions[prediction['a']].startswith('<攻击'):
                assert int(actions[prediction['a']][3:-1]) in valid
            if s['action'].startswith('<攻击'):
                n=int(s['action'][3:-1])
                assert s['target_id']==nearest[n],(path,s['tick'])
                chosen[n]+=1;attacks+=1
            dead+=s['dead'];kills+=s['kills'];damage+=s['damage'];forced+=s['forced']
            if not s['forced']:latencies.append(s['latency'])
        duration+=(end-start)/1000
    return dict(frames=frames,peak_mobs=peak,collision_frames=collisions,near_collision_frames=close_collisions,
                slots_exposed=sorted(exposed),slots_selected=sorted(chosen),checked_attacks=attacks,
                deaths=dead,kills=kills,damage=damage,forced_nop=forced,seconds=duration,
                dispatch_hz=(frames-forced)/duration,p95_ms=sorted(latencies)[math.ceil(.95*len(latencies))-1])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);out=p.parse_args().out
    manifest=json.loads((out/'result.json').read_text());assert manifest['status']=='finished'
    melee_only = manifest.get('attack_mask') == 'can_melee'
    leaf_paths = sorted(out.glob('*/trajectory.jsonl'))
    if leaf_paths:
        details = {}
        for group in sorted({path.parent.name.rsplit('-',1)[0] for path in leaf_paths}):
            group_paths = [path for path in leaf_paths if path.parent.name.rsplit('-',1)[0] == group]
            details[group] = check(group_paths, manifest['actions'], melee_only)
    else:
        leaf_paths = sorted(out.glob('round-*/*/trajectory.jsonl'))
        details = {}
        for d in sorted(out.glob('round-*')):
            details[d.name] = {g:check(sorted(d.glob(f'{g}-*/trajectory.jsonl')),manifest['actions'],melee_only)
                               for g in ('before','train','after')}
    details['overall'] = check(leaf_paths, manifest['actions'], melee_only)
    atomic_json(out/'names-audit.json',details)
    print(json.dumps(details['overall'],ensure_ascii=False))
