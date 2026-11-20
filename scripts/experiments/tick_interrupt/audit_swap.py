"""Replay the same two reachable mobs before and after exchanging their action names."""
import argparse
import copy
import json
import statistics
from pathlib import Path

import torch

from training.interrupt_metrics import atomic_json
from .policy import ATTACK, REV, TickPolicy
from .curriculum import digest


def sample_encounters(policy, directory, prefix):
    samples = []
    for path in sorted(directory.glob(f'{prefix}-*/trajectory.jsonl')):
        with path.open() as trace:
            eligible = []
            for line in trace:
                row = json.loads(line)
                mobs = row['observation']['nearby_entities']
                if len(mobs) == 2 and all(m['can_melee'] for m in mobs):
                    eligible.append(row)
        count = min(24, len(eligible))
        for i in range(count):
            row = eligible[round(i * (len(eligible) - 1) / max(1, count - 1))]
            obs = copy.deepcopy(row['observation'])
            first, second = obs['nearby_entities']
            a, b = first['slot'], second['slot']
            assert a != b
            first['slot'], second['slot'] = b, a
            token_a, token_b = f'<攻击{a:02d}>', f'<攻击{b:02d}>'
            swap = {token_a: token_b, token_b: token_a}
            ids, mask = policy.encode(obs, [swap.get(t, t) for t in row['history']])
            assert mask == row['slots']
            samples.append((path.parent.name, row['ids'], ids, mask, a, b))
    return samples


@torch.no_grad()
def measure(policy, samples):
    differences, mass_changes = [], []
    flips = 0
    for _, original, swapped, mask, a, b in samples:
        choices = []
        masses = []
        for ids, first, second in ((original,a,b), (swapped,b,a)):
            logp, _ = policy(*policy.inputs(ids,mask))
            pair = logp[[ATTACK+first-1, ATTACK+second-1]]
            choices.append(pair.softmax(0)[0].item())
            masses.append(pair.exp().sum().item())
        differences.append(abs(choices[0]-choices[1]))
        mass_changes.append(abs(masses[0]-masses[1]))
        flips += (choices[0]-.5)*(choices[1]-.5) < 0
    return dict(frames=len(samples), episodes=len({s[0] for s in samples}),
                mean_absolute_target_probability_change=statistics.mean(differences),
                median_absolute_target_probability_change=statistics.median(differences),
                mean_absolute_attack_mass_change=statistics.mean(mass_changes),
                preferred_target_flips=flips,
                target_probability_changes_over_10pp=sum(v>.1 for v in differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('parent', type=Path)
    args = parser.parse_args()
    torch.manual_seed(19122)
    torch.set_num_threads(1)
    policy = TickPolicy()
    root = args.study
    groups = {name: sample_encounters(policy, root / name, 'before')
              for name in ('frozen-base', 'frozen-round3')}
    mixed = root/'mixed'
    for phase in ('before','after'):
        groups[f'mixed-{phase}'] = sample_encounters(policy,mixed,phase)
    results = {}
    paths = [None, args.parent, *(mixed/f'round-{i}/checkpoint.pt' for i in range(1,4))]
    for label, path in zip(('base','old-round3','mixed-round1','mixed-round2','mixed-round3'), paths):
        if path:
            saved = torch.load(path,map_location='cpu',weights_only=True)
            assert saved['actions'] == policy.actions and saved['revision'] == REV
            with torch.no_grad():
                for name, param in policy.learned().items():
                    param.copy_(saved['params'][name])
        results[label] = dict(sha256=digest(path) if path else None,
                              groups={k:measure(policy,v) for k,v in groups.items() if v})
        print(label, results[label]['groups'], flush=True)
    atomic_json(root/'target-swap.json', results)


if __name__ == '__main__':
    main()
