"""Supervise handoff and proven melee hits from settled Interrupt training episodes."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts.server_control import server_lock
from training.interrupt_metrics import atomic_json
from .curriculum import digest
from .flat_long import restore_policy
from .handoff_aux import spaced
from .handoff_reward import successful_handoff
from .natural_train import read, collect_cases, summarize
from .policy import ATTACK, NOP, HANDOFF_ACTION, HANDOFF_LOCK_BIT, ROOT
from .run import PORT


def visible_requested(observation):
    # Earlier collectors emitted requested=True only for targets in sight.
    return [m for m in observation['nearby_entities'] if m.get('requested') and m.get('line_of_sight', True)]


def labels(e, frames):
    last = frames[-1]
    handoff = e.get('handoff')
    success = (handoff and handoff.get('elapsed_ms', 0) >= 30000 and
               successful_handoff(handoff, e['dead'], e['assigned_targets'], e['target_kills']) and
               last['action'] == HANDOFF_ACTION and not last['forced'])
    unlocked = lambda s: not s['observation']['handoff_locked'] and not (s['slots'][0] & HANDOFF_LOCK_BIT)
    pending = [s for s in frames if s['observation']['requested_remaining'] and unlocked(s)]
    if not success:
        return [], spaced(pending, 8)
    assert unlocked(last) and last['observation']['requested_remaining'] == 0
    rows = [(last, 'observed_handoff')]
    anchor = last['observation']['position']
    suffix = []
    for s in reversed(frames[:-1]):
        obs = s['observation']
        if (not unlocked(s) or obs['requested_remaining'] or s['damage'] or
                any(m['type'] == 'hostile' for m in obs['nearby_entities']) or
                any(m['type'] == 'hostile' for m in last['observation']['nearby_entities']) or
                math.dist([obs['position'][k] for k in 'xyz'], [anchor[k] for k in 'xyz']) > .5):
            break
        if not s['forced']:
            suffix.append(s)
    rows.extend((s,'relabeled_handoff') for s in spaced(suffix[::-1], 6))
    hits = [s for s in frames if not s['forced'] and s['dispatch']=='attack_sent' and
            s.get('melee_stat_hp',0)>0 and any(m['id']==s['target_id'] and m['can_melee'] and
            (m.get('requested') if e['assigned_targets'] else m['type']=='hostile')
            for m in s['observation']['nearby_entities'])]
    rows.extend((s,'melee_hit') for s in spaced(hits, 6))
    # These states only prove that a task remains. Never imitate an arbitrary digging token.
    hit_ticks = {s['tick'] for s in hits}
    rows.extend((s,'pending') for s in spaced([s for s in pending if s['tick'] not in hit_ticks], 6))
    return rows, []


def dataset(sources, out, policy, include_negatives):
    examples = []
    for source in sources:
        for receipt in sorted(source.glob('train-*/receipt.json')):
            e = read(receipt)
            round_id = int(e['name'].split('-')[1])
            split = 'validation' if round_id == 4 else 'train'
            with (source/e['trace']).open() as stream:
                frames = [json.loads(line) for line in stream]
            rows, failed = labels(e,frames)
            if failed:
                if round_id == 4:
                    rows = [(s,'pending') for s in failed]
                    split = 'failed_probe'
                elif include_negatives:
                    # A previously failed episode can supervise the exclusion only.
                    rows = [(s,'pending') for s in failed]
                    split = 'validation' if round_id == 3 else 'train'
            for s,label in rows:
                token = HANDOFF_ACTION if label.endswith('handoff') else s['action'] if label=='melee_hit' else None
                examples.append(dict(source=source.name,episode=e['name'],tick=s['tick'],split=split,label=label,
                                     target=token,original=s['action'],ids=s['ids'],slots=s['slots']))
                if include_negatives and failed and label=='pending':
                    obs=s['observation']
                    visible=visible_requested(obs)
                    if len(visible)==1 and visible[0]['type']=='animal':
                        # One counterfactual observation: the assigned animal just left sight.
                        # The real remaining count and ten-action history stay intact.
                        if 'line_of_sight' in visible[0]:
                            mobs = [dict(m, line_of_sight=False, can_melee=False, can_shoot=False)
                                    if m is visible[0] else m for m in obs['nearby_entities']]
                        else:
                            mobs = [m for m in obs['nearby_entities'] if m is not visible[0]]
                        hidden=dict(obs,nearby_entities=mobs)
                        ids,slots=policy.encode(hidden,s['history'])
                        examples.append(dict(examples[-1],split='hidden_probe' if split=='failed_probe' else split,
                                             augmentation='requested_animal_out_of_sight',ids=ids,slots=slots))
    with (out/'examples.jsonl').open('w') as f:
        for item in examples:
            f.write(json.dumps(item,ensure_ascii=False)+'\n')
    return examples


def metrics(logits, group, target, handoff):
    probs=logits.softmax(1)[:,handoff]
    result={}
    for name,mask in group.items():
        if mask.any():
            z=logits[mask]
            result[name]=dict(frames=int(mask.sum()),handoff_top1=int((z.argmax(1)==handoff).sum()),
                              mean_handoff_p=float(probs[mask].mean()))
            if name=='hit':
                result[name]['demonstrated_top1']=int((z.argmax(1)==target[mask]).sum())
    return result


def fit(parent, sources, out, include_negatives=False):
    ck=torch.load(parent,map_location='cpu',weights_only=True)
    policy,_=restore_policy(ck)
    examples=dataset(sources,out,policy,include_negatives)
    x=[]; original=[]
    with torch.no_grad():
        for s in examples:
            lp,h=policy(*policy.inputs(s['ids'],s['slots']),return_hidden=True)
            original.append(lp.cpu()); x.append(h.cpu())
    x=torch.stack(x).double(); original=torch.stack(original).double()
    handoff=policy.actions.index(HANDOFF_ACTION)
    targets=torch.tensor([policy.actions.index(s['target']) if s['target'] else -1 for s in examples])
    positive=targets==handoff
    pending=targets<0
    hit=~(pending|positive)
    splits={k:torch.tensor([s['split']==k for s in examples]) for k in sorted({s['split'] for s in examples})}
    def report(logits):
        return {k:metrics(logits,dict(handoff=positive&m, pending=pending&m, hit=hit&m), targets, handoff)
                for k,m in splits.items()}
    scale=x[splits['train']].norm(dim=1).median()
    x=x/scale
    # Share the melee correction over all 24 aliases so supervision cannot favor a particular ID.
    basis=torch.zeros((2,len(policy.actions)),dtype=x.dtype)
    basis[0,handoff]=1
    basis[1,ATTACK:NOP]=1
    train=splits['train']
    counts=Counter((s['source'],s['episode'],s['target']==HANDOFF_ACTION,s['label']=='pending')
                   for s in examples if s['split']=='train')
    weights=torch.zeros(len(examples),dtype=x.dtype)
    for i,s in enumerate(examples):
        if train[i]:
            weights[i]=1/counts[s['source'],s['episode'],bool(positive[i]),bool(pending[i])]
    for mask,mass in [(positive,.5),(pending,.25),(hit,.25)]:
        weights[mask]*=mass/weights[mask].sum()
    def losses(z):
        logp=z.log_softmax(1)
        loss=-logp.gather(1,targets.clamp_min(0)[:,None]).flatten()
        loss[pending]=-logp[pending,:handoff].logsumexp(1)
        return loss
    candidates=[]
    for reg in (.01,.001,.0001,.00001):
        delta=torch.zeros((2,x.shape[1]),dtype=x.dtype,requires_grad=True)
        opt=torch.optim.LBFGS([delta],max_iter=120,line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad()
            z=original+(x@delta.T)@basis
            loss=(losses(z)*weights).sum()+reg*delta.square().sum()/2
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            z=original+(x@delta.T)@basis
            m=report(z)['validation']
            score=min(m['handoff']['handoff_top1']/m['handoff']['frames'],
                      1-m['pending']['handoff_top1']/m['pending']['frames'],
                      m['hit']['demonstrated_top1']/m['hit']['frames'])
            candidates.append((score,-float(losses(z)[splits['validation']].mean()),reg,delta.detach().clone()))
    _,_,reg,delta=max(candidates,key=lambda c:c[:2])
    with torch.no_grad():
        final=report(original+(x@delta.T)@basis)
        ck['params']['head'].add_((basis.T@delta/scale).float())
    idx=ck['optimizer']['param_groups'][0]['params'][list(policy.learned()).index('head')]
    for key in ('exp_avg','exp_avg_sq'):
        moments=ck['optimizer']['state'][idx][key]
        moments[handoff].zero_(); moments[ATTACK:NOP].zero_()
    ck['version']+=1
    tmp=out/'checkpoint.tmp';torch.save(ck,tmp);tmp.replace(out/'checkpoint.pt')
    atomic_json(out/'fit.json',dict(parent=str(parent),parent_sha256=digest(parent),sha256=digest(out/'checkpoint.pt'),
                version=ck['version'],examples_sha256=digest(out/'examples.jsonl'),regularization=reg,
                baseline=report(original),sft=final,rows=dict(Counter(s['label'] for s in examples)),
                candidates=[dict(penalty=c[2],score=c[0],validation_loss=-c[1]) for c in candidates]))


@torch.no_grad()
def replay_combat_checks(policy, source):
    """Score genuine held-out states after freezing the checkpoint; never fit on these."""
    result={}
    cache={}
    handoff=policy.actions.index(HANDOFF_ACTION)
    for name,e in sorted(read(source/'result.json')['episodes'].items()):
        if not name.startswith('eval-4-') or not e['assigned_targets']:
            continue
        groups={'remaining_out_of_sight':[], 'remaining_out_of_melee':[], 'cave_chicken_complete':[]}
        with (source/e['trace']).open() as f:
            for line in f:
                s=json.loads(line)
                o=s['observation']
                if s['slots'][0] & HANDOFF_LOCK_BIT:
                    continue
                requested=visible_requested(o)
                if o['requested_remaining']:
                    if not requested:
                        groups['remaining_out_of_sight'].append(s)
                    elif not any(m['can_melee'] for m in requested):
                        groups['remaining_out_of_melee'].append(s)
                elif e['kind']=='cave' and e['requested_types']==['chicken']:
                    groups['cave_chicken_complete'].append(s)
        for group,frames in groups.items():
            selected=frames if group=='cave_chicken_complete' else spaced(frames,12)
            for s in selected:
                key=(tuple(s['ids']),tuple(s['slots']))
                if key not in cache:
                    policy.decide(s['ids'],s['slots'])
                    lp=policy.graphs[policy.width(len(s['ids']))][-2]
                    cache[key]=(float(lp[handoff].exp()),int((lp>lp[handoff]).sum())+1)
                prob,rank=cache[key]
                scores=result.setdefault(group,dict(frames=0,top1=0,prob_sum=0.,ranks=Counter()))
                scores['frames']+=1
                scores['top1']+=rank==1
                scores['prob_sum']+=prob
                scores['ranks'][rank]+=1
    for scores in result.values():
        scores['mean_handoff_p']=scores.pop('prob_sum')/scores['frames']
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path);ap.add_argument('natural',type=Path);ap.add_argument('flat',type=Path)
    ap.add_argument('--eval',action='store_true')
    ap.add_argument('--negative-examples',action='store_true')
    args=ap.parse_args(); out=args.out.resolve();out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    parent=args.natural.resolve()/'round-4/checkpoint.pt'
    if not args.eval:
        fit(parent,[args.flat,args.natural],out,include_negatives=args.negative_examples)
        return
    info=read(out/'fit.json')
    assert digest(parent)==info['parent_sha256'] and digest(out/'checkpoint.pt')==info['sha256']
    cases=read(args.natural/'plan.json')['eval']
    atomic_json(out/'plan.json',dict(eval=cases))
    if not (out/'survey').exists(): (out/'survey').symlink_to((args.natural/'survey').resolve())
    with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{PORT}.lock'):
        policy,_=restore_policy(torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True))
        for width in (320,384,448,512,576,640,704,768):policy.warm(width)
        atomic_json(out/'heldout-replay.json',replay_combat_checks(policy,args.natural))
        rows=[]
        for row in collect_cases(out,policy,cases,'eval',info['version'],1):
            rows.append(row)
            atomic_json(out/'eval-metrics.json',dict(episodes=len(rows),complete=len(rows)==len(cases),by_terrain=summarize(rows)))


if __name__=='__main__':
    main()
