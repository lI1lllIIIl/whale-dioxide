"""Initialize the two added critic inputs from completed training episodes."""
import json
from math import sqrt

import torch

from .handoff_reward import HandoffRewards


@torch.no_grad()
def calibrate(policy, out, report, last_round):
    # Reserve the newest complete round for checking this fit. Official eval is untouched.
    batches = {'fit': [], 'check': []}
    for round_id in range(1, last_round + 1):
        for i in range(report['training_episodes_per_round']):
            name = f'train-{round_id}-{i:02d}'
            episode = report['episodes'][name]
            reward = episode['handoff_reward']
            with (out / episode['trace']).open() as stream:
                steps = [json.loads(line) for line in stream]
            future = episode['bootstrap']
            for step in reversed(steps):
                future += step['reward']
                step['observed_return'] = future
            # Equal weight per episode. Uniformly cover the takeover, including its end.
            selected = [j for j, step in enumerate(steps) if not step['forced']]
            if not selected:
                continue
            if len(selected) > 32:
                selected = [selected[j*(len(selected)-1)//31] for j in range(32)]
            weight = 1 / sqrt(len(selected))
            selected = set(selected)
            ledger = HandoffRewards(episode.get('handoff_min_tick', 0) if reward['clock'] == 'completion' else None)
            samples = batches['check' if round_id == last_round else 'fit']
            for j, step in enumerate(steps):
                if j in selected:
                    context = ledger.critic_features(step['tick'], reward['half_life_ticks'], step['assigned_targets'])
                    base = policy.decide(step['ids'], step['slots'])['v']
                    samples.append((weight, context, step['observed_return'] - base))
                ledger.accrued += sum(step['accrued_combat_rewards'].values())
                ledger.observe_kills(step['tick'], step['target_kills'])

    def tensors(samples):
        w, x, residual = zip(*samples)
        return tuple(torch.tensor(values, dtype=torch.float64) for values in (w,x,residual))

    if not batches['fit'] or not batches['check']:
        return dict(applied=False,reason='no_calibration_frames',fit_frames=len(batches['fit']),
                    check_frames=len(batches['check']))
    w, x, residual = tensors(batches['fit'])
    coefficients = torch.linalg.lstsq(w[:,None]*x, w*residual, driver='gelsd').solution
    w, x, residual = tensors(batches['check'])
    def rmse(error):
        return float(((w*error).square().sum() / w.square().sum()).sqrt())
    before, after = rmse(residual), rmse(residual - x @ coefficients)
    if after < before:
        policy.value.weight[0,-2:].copy_(coefficients)
    return dict(fit_rounds=list(range(1,last_round)), check_round=last_round,
                fit_frames=len(batches['fit']), check_frames=len(batches['check']),
                baseline_rmse=before, fitted_rmse=after, applied=after<before,
                fitted_weights=coefficients.tolist(), features=['time_decay','discounted_accrued_reward'])
