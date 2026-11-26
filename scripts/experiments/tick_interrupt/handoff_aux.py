"""Fit only the handoff output row on training trajectories, then evaluate in real worlds."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from scripts.server_control import server_lock
from training.interrupt_metrics import atomic_json
from .curriculum import digest
from .flat_long import restore_policy
from .handoff_reward import successful_handoff
from .natural_train import collect_cases, read, summarize
from .policy import HANDOFF_ACTION, ROOT
from .run import PORT


def spaced(frames, count=8):
    if len(frames) <= count:
        return frames
    return [frames[i*(len(frames)-1)//(count-1)] for i in range(count)]


def labeled_frames(row, frames):
    live = [s for s in frames if not s['forced'] and not s['observation'].get('handoff_locked')]
    negative = [s for s in live if s['observation']['requested_remaining'] > 0]
    terminal = frames[-1]
    obs = terminal['observation']
    decided_return = (row['handoff'] is not None and terminal['action'] == HANDOFF_ACTION
                      and not terminal['forced'] and not obs.get('handoff_locked'))
    if decided_return and not obs['requested_remaining']:
        if successful_handoff(row['handoff'], row['dead'], row['assigned_targets'], row['target_kills']):
            # Old frames did not measure block sight to nearby hostiles at handoff.
            if 'handoff_locked' in obs or not any(
                    m['type'] == 'hostile' and m['dist'] <= 10 and m.get('health') != 0
                    for m in obs['nearby_entities']):
                yield 1, terminal
        else:
            negative.append(terminal)
    for step in spaced(negative):
        yield 0, step


@torch.no_grad()
def training_features(policy, source, rounds):
    handoff = policy.actions.index(HANDOFF_ACTION)
    report = read(source/'result.json')
    examples = []
    counts = {}
    for round_number in range(1, rounds+1):
        for i in range(report['training_episodes_per_round']):
            name = f'train-{round_number}-{i:02d}'
            row = report['episodes'][name]
            with (source/row['trace']).open() as stream:
                frames = [json.loads(line) for line in stream]
            counts[name] = [0, 0]
            for label, step in labeled_frames(row, frames):
                lp, hidden = policy(*policy.inputs(step['ids'], step['slots']), return_hidden=True)
                other = torch.cat((lp[:handoff], lp[handoff+1:]))
                # Log odds relative to all other actions, and margin for greedy decoding.
                odds = lp[handoff] - other.logsumexp(0)
                margin = lp[handoff] - other.max()
                examples.append((hidden.cpu(), float(odds), float(margin), label, round_number))
                counts[name][label] += 1
    hidden, odds, margin, label, groups = zip(*examples)
    return (torch.stack(hidden).double(), torch.tensor(odds).double(), torch.tensor(margin).double(),
            torch.tensor(label).double(), torch.tensor(groups)), counts


def fit_row(x, odds, y, penalty, *, weights=None):
    delta = torch.zeros(x.shape[1], dtype=x.dtype, requires_grad=True)
    if weights is None:
        weights = .5*torch.where(y.bool(), 1/y.sum(), 1/(1-y).sum())
    opt = torch.optim.LBFGS([delta], max_iter=180, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-8, tolerance_change=1e-11)
    def closure():
        opt.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(odds + x@delta, y, reduction='none')*weights).sum()
        loss = loss + .5*penalty*delta.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return delta.detach()


def rates(margin, y):
    pred = margin > 0
    return dict(positive=int(y.sum()), negative=int((1-y).sum()),
                sensitivity=float(pred[y.bool()].double().mean()),
                specificity=float((~pred[~y.bool()]).double().mean()))


def fit(source, parent, out, rounds):
    ck = torch.load(parent, map_location='cpu', weights_only=True)
    policy, _ = restore_policy(ck)
    data, counts = training_features(policy, source, rounds)
    x, odds, margin, y, groups = data
    scale = x.norm(dim=1).median()
    x = x / scale
    # Choose regularization using whole training rounds held out from the fit.
    validation = groups > rounds - max(1, rounds//4)
    candidates = []
    for penalty in (.01, .001, .0001, .00001):
        delta = fit_row(x[~validation], odds[~validation], y[~validation], penalty)
        scores = rates(margin[validation]+x[validation]@delta, y[validation])
        loss = F.binary_cross_entropy_with_logits(odds[validation]+x[validation]@delta, y[validation])
        candidates.append(dict(penalty=penalty, validation_loss=float(loss), **scores))
    best = max(candidates, key=lambda c: (min(c['sensitivity'], c['specificity']), -c['validation_loss']))
    delta = fit_row(x, odds, y, best['penalty'])
    handoff = ck['actions'].index(HANDOFF_ACTION)
    ck['params']['head'][handoff].add_((delta/scale).float())
    # Subsequent PPO should not carry old moment estimates for the refitted row.
    head_id = ck['optimizer']['param_groups'][0]['params'][list(policy.learned()).index('head')]
    state = ck['optimizer']['state'][head_id]
    for key in ('exp_avg', 'exp_avg_sq'):
        state[key][handoff].zero_()
    ck['version'] += 1
    target = out/'checkpoint.pt'
    tmp = out/'checkpoint.tmp'
    torch.save(ck, tmp)
    tmp.replace(target)
    atomic_json(out/'fit.json', dict(parent=str(parent), parent_sha256=digest(parent), sha256=digest(target),
                version=ck['version'], examples_by_episode=counts, candidates=candidates,
                heldout_baseline=rates(margin[validation], y[validation]), selected=best,
                validation_rounds=groups[validation].unique().tolist(), changed_row=handoff))


def confirm_plan(plan):
    rng = random.Random(712940)
    out = []
    for i in range(20):
        case = dict(plan[4+i%8])
        animal = ('pig', 'cow', 'chicken', 'sheep')[i%4]
        dx, dz = rng.choice([(-1,0),(1,0),(0,1),(0,-1)])
        dist = rng.choice([1.25,1.75,2.25])
        case.update(site=f'confirm-{i}', seed=712940+i,
                    mobs=[f'{0.5+dx*dist} -60 {0.5+dz*dist}'], mob_types=[animal], requested_types=[animal])
        if i >= 16:
            other = ('sheep', 'pig', 'cow', 'chicken')[i%4]
            case.update(feature='two_target_hunt', mobs=[*case['mobs'],f'{0.5-dz} -60 {0.5+dx}'],
                        mob_types=[animal,other], requested_types=[animal,other])
        elif i >= 8:
            case.pop('spawn_health')
            case['feature']='full_health_hunt'
        out.append(case)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--round', type=int, required=True)
    parser.add_argument('--worlds', type=int, choices=range(1,5), default=1)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    parent = source/f'round-{args.round}/checkpoint.pt'
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with ExitStack() as locks:
        for port in range(PORT, PORT+args.worlds):
            locks.enter_context(server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{port}.lock'))
        if not (out/'fit.json').exists():
            fit(source, parent, out, args.round)
        info = read(out/'fit.json')
        target = out/'checkpoint.pt'
        assert digest(parent)==info['parent_sha256'] and digest(target)==info['sha256']
        policy,_ = restore_policy(torch.load(target, map_location='cpu', weights_only=True))
        for width in (320,384,448,512,576,640,704,768):
            policy.warm(width)
        cases = read(source/'plan.json')['eval']
        suites = dict(matched=cases, confirm=confirm_plan(cases))
        atomic_json(out/'plan.json', suites)
        report = {}
        for name, suite in suites.items():
            rows = []
            for row in collect_cases(out, policy, suite, 'eval-'+name, info['version'], args.worlds):
                rows.append(row)
                report[name]=dict(complete=len(rows)==len(suite), all=summarize(rows),
                                  by_feature={f:summarize([r for r in rows if r['feature']==f])
                                              for f in sorted({r['feature'] for r in rows})})
                atomic_json(out/'eval-metrics.json', report)


if __name__ == '__main__':
    main()
