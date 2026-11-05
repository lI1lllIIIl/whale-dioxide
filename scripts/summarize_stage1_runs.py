#!/usr/bin/env python3
"""Summarize stage-one runs from their completed artifacts only.

Reads manifest.json, group-*/result.json and group-*/episode-*.json; never
starts the game or loads a model. Generated stage-one scenarios are annotated
with the outcome/difficulty the generator assigned to their scenario seed.
"""
import argparse
import collections
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    groups = [json.loads(path.read_text()) for path in sorted(directory.glob('group-*/result.json'))]
    episodes = [json.loads(path.read_text()) for path in sorted(directory.glob('group-*/episode-*.json'))]
    return manifest, groups, episodes


def annotate(episode):
    """Attach generator-assigned outcome/difficulty when the scenario was generated."""
    family, seed = episode.get('family'), episode.get('scenario_seed')
    if not family or seed is None:
        return episode
    try:
        from stage1.generator import generate
        spec = generate(family, episode['split'], seed)
        episode['outcome'] = spec['outcome']
        episode['difficulty'] = spec['difficulty']
    except Exception as error:  # keep the summary usable on partial or legacy runs
        episode['outcome'] = episode['difficulty'] = 'unknown'
        episode['scenario_error'] = repr(error)
    return episode


def aggregate(episodes, key):
    table = collections.OrderedDict()
    for episode in episodes:
        row = table.setdefault(episode[key], {'n': 0, 'success': 0, 'rewards': [], 'reasons': collections.Counter()})
        row['n'] += 1
        row['success'] += bool(episode.get('success'))
        row['rewards'].append(episode['reward'])
        row['reasons'][episode.get('reason', '?')] += 1
    return table


def line(label, row):
    mean = sum(row['rewards']) / row['n']
    return (f"  {label:34} n={row['n']:<3} success={row['success']}/{row['n']} "
            f"mean={mean:6.3f} reasons={dict(row['reasons'])}")


def describe(manifest, groups, episodes):
    print(f"run: {manifest.get('kind')} / {manifest.get('status')}  ({manifest.get('mode')})")
    config = manifest['config']
    print(f"config: split={config['split']} tasks={len(config['task_ids'])} "
          f"groups={config['max_groups']} size={config['group_size']} seed={config['seed']} "
          f"parallel={bool(config.get('parallel_rollouts'))}")
    if manifest.get('policy', {}).get('evaluated_adapter'):
        print(f"adapter: {manifest['policy']['evaluated_adapter']['path']} "
              f"(v{manifest['policy']['evaluated_adapter']['policy_version']})")
    for index, group in enumerate(groups):
        update = (group.get('updates') or [{}])[0]
        text = (f"group {index}: {group['task_id']} rewards={[round(r, 3) for r in group['rewards']]} "
                f"successes={group['successes']}")
        if group.get('optimizer_steps'):
            text += f" v={group.get('policy_version_after')} grad={update.get('gradient_norm'):.3f}"
        print(text)
    episodes = [annotate(episode) for episode in episodes]
    print(f"episodes: {len(episodes)}")
    for name, key in [('family', 'family'), ('outcome', 'outcome'), ('difficulty', 'difficulty')]:
        print(f"by {name}:")
        for label, row in aggregate(episodes, key).items():
            print(line(label, row))
    return episodes


def compare(before, after):
    print('=' * 78)
    print(f"{'slice':34} {'before':>20} {'after':>20} {'delta':>8}")
    for key in ['family', 'outcome', 'difficulty']:
        table_b, table_a = aggregate(before, key), aggregate(after, key)
        for label in table_b:
            b, a = table_b[label], table_a.get(label)
            if a is None:
                continue
            print(f"{label:34} {b['success']}/{b['n']} mean={sum(b['rewards'])/b['n']:5.2f} "
                  f"{a['success']}/{a['n']} mean={sum(a['rewards'])/a['n']:5.2f} "
                  f"{a['success']/a['n'] - b['success']/b['n']:>+8.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='+', type=Path)
    parser.add_argument('--compare', action='store_true', help='pair the last two runs')
    parser.add_argument('--episodes', action='store_true', help='print one line per episode')
    args = parser.parse_args()
    loaded = []
    for directory in args.run:
        print('=' * 78)
        print(directory)
        manifest, groups, episodes = load(directory)
        loaded.append(describe(manifest, groups, episodes))
        if args.episodes:
            for episode in loaded[-1]:
                print(f"  {episode['task_id']:22} {episode.get('family') or '-':12} "
                      f"seed={episode.get('scenario_seed')} {episode.get('outcome') or '-':9} "
                      f"{episode.get('difficulty') or '-':9} steps={len(episode.get('steps', [])):<3} "
                      f"reward={episode['reward']:6.2f} success={episode.get('success')} "
                      f"reason={episode.get('reason')}")
    if args.compare and len(loaded) == 2:
        compare(*loaded)


if __name__ == '__main__':
    main()
