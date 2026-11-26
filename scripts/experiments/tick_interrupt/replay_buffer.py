"""Resumable on-disk replay helpers: stratified SIL success pool and critic sliding window."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from .training_reward import TargetLootApproach


def _read(path):
    return json.loads(Path(path).read_text())


def load_trace_rollout(out, row, *, target_loot_approach=False):
    """Read minimal trajectory fields from disk without running policy inference."""
    steps = []
    shaping = None
    if target_loot_approach and row['objective'] == 'hunt_animal':
        shaping = TargetLootApproach(row['requested_types'])
    with (Path(out) / row['trace']).open() as stream:
        for line in stream:
            s = json.loads(line)
            item = {k: s[k] for k in ('ids', 'slots', 'a', 'lp', 'v', 'reward', 'forced', 'critic_features') if k in s}
            if item.get('v') is None:
                item['v'] = 0.0
            if shaping is not None:
                shaping.credit_previous_action(s['observation'], steps)
            steps.append(item)
    return steps, row.get('bootstrap', 0.0)


def is_sil_success(row):
    """Identify verified successful outcomes per objective for self-imitation."""
    if not row.get('ticks') or row.get('dead'):
        return False
    outcome = row.get('survival_food_outcome') or {}
    obj = row.get('objective')
    if obj == 'hunt_animal':
        return bool(outcome.get('food_success'))
    if obj == 'kill_hostile':
        return bool(outcome.get('assigned_hostile_success')) and bool(outcome.get('survived'))
    if obj == 'survive':
        return bool(outcome.get('survived'))
    return False


def _round_receipts(out, round_id):
    return [_read(path) for path in sorted(Path(out).glob(f'train-{round_id}-*/receipt.json'))]


def load_critic_window(out, current_round, window, *, target_loot_approach=False):
    """Load past training episodes within the sliding window [current_round - window + 1, current_round - 1]."""
    if window <= 1 or current_round <= 1:
        return []
    first = max(1, current_round - window + 1)
    rollouts = []
    for r in range(first, current_round):
        for row in _round_receipts(out, r):
            if row.get('ticks'):
                rollouts.append(load_trace_rollout(out, row, target_loot_approach=target_loot_approach))
    return rollouts


def build_sil_samples(out, current_round, *, max_per_objective=8, max_survive=4,
                      max_frames_per_objective=64, seed=19122):
    """Build an objective-balanced SIL sample list from recent verified successes up to current_round."""
    caps = {'hunt_animal': max_per_objective, 'kill_hostile': max_per_objective, 'survive': max_survive}
    chosen = defaultdict(list)
    for r in range(current_round, 0, -1):
        if all(len(chosen[obj]) >= cap for obj, cap in caps.items()):
            break
        for row in reversed(_round_receipts(out, r)):
            obj = row.get('objective')
            if obj not in caps or len(chosen[obj]) >= caps[obj]:
                continue
            if is_sil_success(row):
                chosen[obj].append(row)
    rng = random.Random(seed + current_round)
    samples = []
    summary = Counter()
    for obj, rows in sorted(chosen.items()):
        obj_frames = []
        for row in rows:
            steps, _ = load_trace_rollout(out, row)
            eligible = [s for s in steps if not s.get('forced')]
            if not eligible:
                continue
            per_step_w = 1.0 / len(eligible)
            for s in eligible:
                obj_frames.append(dict(
                    ids=s['ids'], slots=s['slots'], a=s['a'],
                    **({'critic_features': s['critic_features']} if 'critic_features' in s else {}),
                    objective=obj, weight=per_step_w,
                ))
        if not obj_frames:
            continue
        if len(obj_frames) > max_frames_per_objective:
            obj_frames = rng.sample(obj_frames, max_frames_per_objective)
        total_w = sum(item['weight'] for item in obj_frames)
        # Normalize each active objective stratum to equal total weight 1.0.
        for item in obj_frames:
            item['weight'] /= total_w
        samples.extend(obj_frames)
        summary[f'{obj}_episodes'] = len(rows)
        summary[f'{obj}_frames'] = len(obj_frames)
    return samples, dict(summary)
