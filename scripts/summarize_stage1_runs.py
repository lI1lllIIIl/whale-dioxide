#!/usr/bin/env python3
"""Summarize one or more stage-one runs without touching the game or the model.

Reads only completed artifacts: manifest.json, group-*/result.json and
group-*/episode-*.json. No configuration is validated and nothing is written.
"""
import argparse
import collections
import json
from pathlib import Path


def load(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    groups = [json.loads(path.read_text()) for path in sorted(directory.glob('group-*/result.json'))]
    episodes = [json.loads(path.read_text()) for path in sorted(directory.glob('group-*/episode-*.json'))]
    return manifest, groups, episodes


def per_task(episodes):
    table = collections.OrderedDict()
    for episode in episodes:
        row = table.setdefault(episode['task_id'], {'n': 0, 'success': 0, 'rewards': [], 'reasons': collections.Counter()})
        row['n'] += 1
        row['success'] += bool(episode.get('success'))
        row['rewards'].append(episode['reward'])
        row['reasons'][episode.get('reason', '?')] += 1
    return table


def describe(manifest, groups, episodes):
    print(f"run: {manifest.get('kind')} / {manifest.get('status')}")
    print(f"config: split={manifest['config']['split']} tasks={manifest['config']['task_ids']} "
          f"groups={manifest['config']['max_groups']} size={manifest['config']['group_size']} "
          f"seed={manifest['config']['seed']} parallel={bool(manifest['config'].get('parallel_rollouts'))}")
    if manifest.get('policy', {}).get('evaluated_adapter'):
        print(f"adapter: {manifest['policy']['evaluated_adapter']['path']}")
    for index, group in enumerate(groups):
        update = (group.get('updates') or [{}])[0]
        line = (f"group {index}: {group['task_id']} rewards={[round(r, 3) for r in group['rewards']]} "
                f"successes={group['successes']} steps={group.get('optimizer_steps')} v={group.get('policy_version_after')}")
        if update:
            line += f" grad={update.get('gradient_norm'):.4f} clip={update.get('clip_fraction')}"
        print(line)
    rows = per_task(episodes)
    print(f"episodes: {len(episodes)}")
    for task, row in rows.items():
        mean = sum(row['rewards']) / row['n']
        print(f"  {task}: n={row['n']} success={row['success']}/{row['n']} mean_reward={mean:.3f} "
              f"reasons={dict(row['reasons'])}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='+', type=Path)
    parser.add_argument('--compare', action='store_true', help='print the last two runs side by side')
    args = parser.parse_args()
    rows = {}
    for directory in args.run:
        print('=' * 72)
        print(directory)
        rows[str(directory)] = describe(*load(directory))
    if args.compare and len(args.run) == 2:
        before, after = (rows[str(directory)] for directory in args.run)
        print('=' * 72)
        print(f"{'task':28} {'before':>18} {'after':>18} {'delta success':>14}")
        for task in before:
            b, a = before[task], after.get(task)
            if a is None:
                continue
            print(f"{task:28} {b['success']}/{b['n']} mean={sum(b['rewards'])/b['n']:6.3f} "
                  f"{a['success']}/{a['n']} mean={sum(a['rewards'])/a['n']:6.3f} "
                  f"{a['success']/a['n'] - b['success']/b['n']:>+13.2f}")


if __name__ == '__main__':
    main()
