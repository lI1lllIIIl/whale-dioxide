"""Collect real training pairs and fit the Interrupt handoff action on archived observations."""
import argparse
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from scripts.server_control import server_lock
from training.interrupt_metrics import atomic_json
from .curriculum import digest
from .flat_long import restore_policy
from .handoff_aux import fit_row, spaced
from .handoff_sft import labels, replay_combat_checks, visible_requested
from .handoff_reward import DEFAULT_HANDOFF_REWARD, successful_handoff
from .natural_train import collect_cases, read, terrain_pools
from .policy import HANDOFF_ACTION, HANDOFF_LOCK_BIT, ROOT
from .run import PORT


def cases_for_pairs(natural):
    pools = terrain_pools(read(natural / 'sites.json'))
    result = []
    for group, target in enumerate(('chicken', 'skeleton', 'pig', 'chicken')):
        for kind in ('surface', 'cave', 'structure'):
            site = pools['train', kind][group]
            index = len(result) // 2
            case = dict(kind=kind, feature=site['feature'], site=site['id'], player=site['player'],
                        mobs=site['mobs'][:1], mob_types=[target], requested_types=[target],
                        loadout=dict(swords=['iron_sword'], bow=True, arrows=16, shield=False),
                        seed=6112100+index, segment_ticks=600, greedy_collection=True,
                        pair=index, handoff_reward=DEFAULT_HANDOFF_REWARD)
            result.extend([case, dict(case, spawn_health=1)])
    heldout_sites = {c['site'] for c in read(natural / 'plan.json')['eval']}
    assert len(result) == 24 and not any(c['site'] in heldout_sites for c in result)
    return result


def collect(out, previous, natural, cases=None):
    if cases is None:
        cases = cases_for_pairs(natural)
    plan = dict(train=cases, parent_sha256=digest(previous/'checkpoint.pt'))
    if (out/'plan.json').exists():
        assert read(out/'plan.json') == plan
    atomic_json(out/'plan.json', plan)
    if not (out/'survey').exists():
        (out/'survey').symlink_to((natural/'survey').resolve(), target_is_directory=True)
    saved = torch.load(previous/'checkpoint.pt', map_location='cpu', weights_only=True)
    assert plan['parent_sha256'] == read(previous/'fit.json')['sha256']
    with ExitStack() as locks:
        for port in (PORT, PORT+1):
            locks.enter_context(server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{port}.lock'))
        policy, _ = restore_policy(saved)
        for width in (320, 384, 448, 512, 576, 640, 704, 768):
            policy.warm(width)
        for i, row in enumerate(collect_cases(out, policy, cases, 'train', saved['version'], 2), 1):
            atomic_json(out/'collection.json', dict(completed=i, planned=len(cases), latest=row['name']))
            print(row['name'], row['site'], row['requested_types'], row['target_kills'], row['termination_reason'], flush=True)


def trace_frames(directory, receipt):
    with (directory / receipt['trace']).open() as stream:
        return [json.loads(line) for line in stream]


def row_for(directory, receipt, frame, group):
    return dict(source=directory.name, episode=receipt['name'], site=receipt['site'],
                pair=receipt.get('pair'), tick=frame['tick'], group=group,
                remaining=frame['observation']['requested_remaining'],
                original=frame['action'], ids=frame['ids'], slots=frame['slots'])


def new_examples(out, receipt, *, tracked_only=False):
    if receipt['ticks'] == 0:
        return []
    frames = trace_frames(out, receipt)
    safe, _ = labels(receipt, frames)
    rows = [row_for(out, receipt, frame, 'cleared') for frame, label in safe
            if label.endswith('handoff') and not any(m.get('requested') for m in frame['observation']['nearby_entities'])]
    unseen, first_unseen, visible = [], [], []
    seen_alive = previous_visible = False
    for frame in frames:
        obs = frame['observation']
        targets = visible_requested(obs)
        is_visible = any(m['health'] > 0 for m in targets)
        if (obs['requested_remaining'] and not obs['handoff_locked'] and
                not (frame['slots'][0] & HANDOFF_LOCK_BIT) and not frame['forced']):
            if is_visible:
                visible.append(frame)
            elif not targets and seen_alive and not receipt['uncredited_target_deaths']:
                if tracked_only and not any(m['type'] == 'animal' and m.get('requested') and
                                            m.get('line_of_sight') is False and m['health'] > 0
                                            for m in obs['nearby_entities']):
                    previous_visible = is_visible
                    continue
                unseen.append(frame)
                if previous_visible:
                    first_unseen.append(frame)
        seen_alive |= is_visible
        previous_visible = is_visible
    chosen = {f['tick']:f for f in spaced(unseen, 6) + spaced(first_unseen, 4)}
    rows.extend(row_for(out, receipt, f, 'hidden_pending') for f in chosen.values())
    rows.extend(row_for(out, receipt, f, 'visible_pending') for f in spaced(visible, 5))
    return rows


def archived_examples(previous):
    receipts = {}
    with (previous/'examples.jsonl').open() as stream:
        for line in stream:
            item = json.loads(line)
            if item['split'] != 'train' or item.get('augmentation'):
                continue
            source, episode = item['source'], item['episode']
            key = (source, episode)
            if key not in receipts:
                receipts[key] = read(previous.parent/source/episode/'receipt.json')
            group = 'replay_safe' if item['label'].endswith('handoff') else 'replay_pending'
            # A proven hit also establishes that the handoff should not interrupt this attack.
            # Defense hits can precede a safe handoff with no outstanding kill request.
            if group == 'replay_pending' and not receipts[key]['assigned_targets']:
                continue
            if item['slots'][0] & HANDOFF_LOCK_BIT:
                continue
            yield dict(source=source, episode=episode, site=receipts[key]['site'], pair=None,
                       tick=item['tick'], group=group, original=item['original'],
                       ids=item['ids'], slots=item['slots'])


def balanced_weights(rows):
    # A long disappearance must not outweigh a one-frame premature handoff.
    masses = {'hidden_pending': .35, 'cleared': .35, 'visible_pending': .10,
              'replay_safe': .15, 'replay_pending': .05}
    pairs = defaultdict(set)
    counts = Counter()
    for r in rows:
        key = (r['source'], r['episode']) if r['pair'] is None else r['pair']
        pairs[r['group']].add(key)
        counts[r['group'], key] += 1
    if not pairs['hidden_pending'] or not pairs['cleared']:
        raise ValueError('No genuine new examples for one side of the handoff comparison')
    weights = []
    for r in rows:
        group = r['group']
        key = (r['source'], r['episode']) if r['pair'] is None else r['pair']
        weights.append(masses[group] / len(pairs[group]) / counts[group, key])
    weights = torch.tensor(weights, dtype=torch.float64)
    return weights / weights.sum()


def binary_metrics(rows, odds, margins):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['group']].append(i)
    return {g:dict(frames=len(ix), handoff_top1=int((margins[ix] > 0).sum()),
                   mean_handoff_probability=float(odds[ix].sigmoid().mean()))
            for g, ix in groups.items()}


def train(out, previous):
    receipts = [read(out/f'train-{i:02}'/'receipt.json') for i in range(24)]
    plan = read(out/'plan.json')
    assert all(all(r[k] == v for k, v in case.items()) for r, case in zip(receipts, plan['train'], strict=True))
    fresh = [r for receipt in receipts for r in new_examples(out, receipt)]
    parent = previous/'checkpoint.pt'
    assert digest(parent) == plan['parent_sha256']
    saved = torch.load(parent, map_location='cpu', weights_only=True)
    policy, _ = restore_policy(saved)
    fit_examples(out, parent, saved, policy, fresh, list(archived_examples(previous)),
                 read(previous/'fit.json')['regularization'], len(receipts))


def fit_examples(out, parent, saved, policy, fresh, archived, penalty, case_count):
    rows = fresh + archived
    handoff = policy.actions.index(HANDOFF_ACTION)
    hidden, odds, margins = [], [], []
    with torch.no_grad():
        for r in rows:
            logp, state = policy(*policy.inputs(r['ids'], r['slots']), return_hidden=True)
            other = torch.cat((logp[:handoff], logp[handoff+1:]))
            hidden.append(state.cpu())
            odds.append(float(logp[handoff] - other.logsumexp(0)))
            margins.append(float(logp[handoff] - other.max()))
    x = torch.stack(hidden).double()
    odds = torch.tensor(odds, dtype=x.dtype)
    margins = torch.tensor(margins, dtype=x.dtype)
    y = torch.tensor([r['group'] in ('replay_safe','cleared') for r in rows], dtype=x.dtype)
    weights = balanced_weights(rows)
    scale = x.norm(dim=1).median()
    x /= scale
    delta = fit_row(x, odds, y, penalty, weights=weights)
    saved['params']['head'][handoff].add_((delta/scale).float())
    params = saved['optimizer']['param_groups'][0]['params']
    moments = saved['optimizer']['state'][params[list(policy.learned()).index('head')]]
    for key in ('exp_avg', 'exp_avg_sq'):
        moments[key][handoff].zero_()
    saved['version'] += 1
    by_site = defaultdict(Counter)
    for r in fresh:
        by_site[r['site']][r['group']] += 1
    with (out/'examples.jsonl').open('w') as stream:
        for r, weight in zip(rows, weights.tolist()):
            stream.write(json.dumps(dict(r, weight=weight),ensure_ascii=False)+'\n')
    tmp = out/'checkpoint.tmp'
    torch.save(saved, tmp)
    tmp.replace(out/'checkpoint.pt')
    atomic_json(out/'fit.json', dict(parent=str(parent), parent_sha256=digest(parent), version=saved['version'],
        sha256=digest(out/'checkpoint.pt'), examples_sha256=digest(out/'examples.jsonl'), penalty=penalty,
        changed_action=HANDOFF_ACTION, cases=case_count, new_examples_by_site=dict(by_site),
        matched_sites=sum(bool(v['hidden_pending'] and v['cleared']) for v in by_site.values()),
        original=binary_metrics(rows, odds, margins), fitted=binary_metrics(rows, odds+x@delta, margins+x@delta)))


@torch.no_grad()
def replay(out, previous, natural):
    import gc
    # Freeze both weights before opening any official evaluation trajectories.
    info = read(out/'fit.json')
    assert digest(out/'checkpoint.pt') == info['sha256'] and digest(previous/'checkpoint.pt') == info['parent_sha256']
    episodes = [read(previous/f'eval-{i:02}'/'receipt.json') for i in range(12)]
    assert not ({r['site'] for r in episodes} & {r['site'] for r in read(out/'plan.json')['train']})
    decisions = []
    for receipt in episodes:
        if not receipt['handoff']:
            continue
        safe = successful_handoff(receipt['handoff'], receipt['dead'], receipt['assigned_targets'], receipt['target_kills'])
        state = trace_frames(previous, receipt)[-1]
        assert state['action'] == HANDOFF_ACTION and not state['forced']
        row = row_for(previous, receipt, state, 'safe' if safe else 'premature')
        decisions.append(row)
    # Change only the remaining count on archived, empty-view chicken observations.
    # These diagnostic edits never enter fitting or the metrics for factual replay.
    probes = []
    old_cave = read(natural/'eval-4-04'/'receipt.json')
    for directory, receipt in [(natural, old_cave)] + [(previous, r) for r in episodes if r['requested_types'] == ['chicken']]:
        usable = [f for f in trace_frames(directory, receipt) if not f['forced'] and
                  not f['observation']['handoff_locked'] and not f['observation']['nearby_entities'] and
                  f['observation']['requested_remaining'] == (0 if directory == natural else 1)]
        for f in spaced(usable, 4):
            probes.append((directory.name,receipt['name'],f))
    result = {}
    for tag, directory in [('v2',previous), ('v3',out)]:
        policy,_ = restore_policy(torch.load(directory/'checkpoint.pt', map_location='cpu', weights_only=True))
        historical = replay_combat_checks(policy, natural)
        for d in decisions:
            prediction = policy.decide(d['ids'], d['slots'])
            lp = policy.graphs[policy.width(len(d['ids']))][-2]
            handoff = policy.actions.index(HANDOFF_ACTION)
            d[tag] = dict(action=policy.actions[prediction['a']], rank=int((lp>lp[handoff]).sum())+1,
                          probability=float(lp[handoff].exp()))
        count_tests = []
        for source, episode, f in probes:
            o = f['observation']
            assert policy.encode(o, f['history']) == (f['ids'], f['slots'])
            entry = dict(source=source, episode=episode, tick=f['tick'], factual_remaining=o['requested_remaining'])
            for remaining in (0, 1):
                ids, slots = policy.encode(dict(o, requested_remaining=remaining), f['history'])
                pred = policy.decide(ids, slots)
                lp = policy.graphs[policy.width(len(ids))][-2]
                entry[str(remaining)] = dict(action=policy.actions[pred['a']], probability=float(lp[handoff].exp()))
            count_tests.append(entry)
        historical['count_only_diagnostic'] = count_tests
        result[tag] = historical
        del policy
        gc.collect()
        torch.cuda.empty_cache()
    result['previous_actual_handoffs'] = [{k:v for k,v in d.items() if k not in ('ids','slots')} for d in decisions]
    atomic_json(out/'heldout-replay.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('natural', type=Path)
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    out, previous, natural = args.out.resolve(), args.previous.resolve(), args.natural.resolve()
    if args.fit:
        if not (out/'fit.json').exists():
            train(out, previous)
        replay(out, previous, natural)
    else:
        collect(out, previous, natural)


if __name__ == '__main__':
    main()
