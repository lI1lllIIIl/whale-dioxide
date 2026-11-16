"""Shared on-policy updates, with trajectory GRPO or tool-decision PPO advantages."""
import math
import random
import time
from .config import read_algorithm
from .environment import InfrastructureError
from .objective import group_advantages, generalized_advantages, token_loss, clipped_value_loss, completion_statistics, PPO_CREDIT_VERSION
from .rollout import validate_group


def trainable_parameters(policy):
    parameters = [p for p in policy.model.parameters() if p.requires_grad]
    head = getattr(policy, 'value_head', None)
    if head is not None:
        parameters += [p for p in head.parameters() if p.requires_grad]
    return parameters


def ppo_targets(episode, settings):
    if episode.get('role') == 'survival-thinking' and (
            episode.get('reward_mode') != 'external_thinking_decisions' or
            episode.get('external_reward_status') != 'scored'):
        raise ValueError('Thinking PPO requires complete external scores for the retained segment')
    rewards, values = [], []
    for step in episode['steps']:
        sample = step['sample']
        old = sample.get('old_value')
        if 'old_values' in sample or type(old) not in (int, float) or not math.isfinite(old):
            raise ValueError('PPO requires one finite decision-level old_value; recollect legacy token-value rollouts')
        reward = step['transition']['reward']
        if not math.isfinite(reward): raise ValueError('Nonfinite transition reward')
        rewards.append(reward)
        values.append(old)
    if not math.isclose(sum(rewards), episode['reward'], abs_tol=1e-8, rel_tol=1e-8):
        raise ValueError('Episode reward does not match transition rewards')
    terminal = episode.get('terminal_for_learning')
    if terminal is None:
        # Legacy full episodes: environment budgets belong to the finite-horizon
        # task, not an external collector truncation.
        terminal = bool(episode.get('terminated') or episode.get('reason') in ['wall_budget', 'step_budget'])
    if terminal:
        if episode.get('bootstrap_value', 0.0) != 0.0:
            raise ValueError('Terminal episode cannot bootstrap')
        bootstrap = 0.0
    else:
        bootstrap = episode.get('bootstrap_value')
        if not isinstance(bootstrap, (int, float)) or not math.isfinite(bootstrap):
            raise ValueError('Collector truncation requires an explicit finite bootstrap value')
    advantages, returns = generalized_advantages(rewards, values, settings['gamma'], settings['gae_lambda'], bootstrap)
    return {'advantages': advantages, 'returns': returns, 'old_values': values}


def update_group(policy, optimizer, episodes, settings, deadline=None, algorithm=None, seed=0):
    algorithm = read_algorithm(algorithm, len(episodes))
    if any(episode['split'] != 'train' for episode in episodes):
        raise ValueError('Evaluation fixtures cannot update the model')
    validate_group(episodes, len(episodes), algorithm=algorithm['name'])
    if any(episode['policy_version'] != policy.version for episode in episodes):
        raise ValueError('Off-policy rollout group')
    if not policy.trainable: raise ValueError('Policy was loaded as frozen')
    epochs = settings['epochs_per_group']
    if type(epochs) is not int or not 1 <= epochs <= 8: raise ValueError('Invalid update epoch count')
    chunk_tokens = settings.get('completion_chunk_tokens', 128)
    if type(chunk_tokens) is not int or chunk_tokens < 1:
        raise ValueError('completion_chunk_tokens must be a positive integer')
    targets = None
    if algorithm['name'] == 'grpo':
        advantages = group_advantages([episode['reward'] for episode in episodes])
        if not any(advantages):
            return {'algorithm': 'grpo', 'optimizer_steps': 0, 'reason': 'zero_group_variance', 'advantages': advantages}
    else:
        if getattr(policy, 'value_head', None) is None:
            raise ValueError('PPO requires a trainable value head')
        targets = [ppo_targets(episode, algorithm) for episode in episodes]
        flat = [a for target in targets for a in target['advantages']]
        mean = sum(flat)/len(flat)
        std = math.sqrt(sum((a-mean)**2 for a in flat)/len(flat))
        if algorithm['normalize_advantages']:
            for target in targets:
                target['advantages'] = [(a-mean)/(std+1e-8) for a in target['advantages']]
        advantages = [sum(target['advantages'])/len(target['advantages']) for target in targets]
    import torch
    parameters = trainable_parameters(policy)
    if not parameters: raise ValueError('No trainable parameters')
    policy.model.train()
    head = getattr(policy, 'value_head', None)
    if head is not None: head.train()
    updates = []
    rng = random.Random(seed)
    applied = 0
    step_in_progress = False
    def check_budget():
        if deadline is not None and time.monotonic() >= deadline:
            raise InfrastructureError('Run budget exhausted during optimizer update')
    try:
        for epoch in range(epochs):
            order = list(range(len(episodes)))
            # Full-batch legacy GRPO keeps the historical accumulation order.
            if algorithm['minibatch_episodes'] < len(episodes): rng.shuffle(order)
            for offset in range(0, len(order), algorithm['minibatch_episodes']):
                check_budget()
                indices = order[offset:offset+algorithm['minibatch_episodes']]
                optimizer.zero_grad(set_to_none=True)
                actor_total = critic_total = approx_kl = ref_kl = clip_fraction = 0.0
                for index in indices:
                    episode = episodes[index]
                    count = sum(len(step['sample']['completion_ids']) for step in episode['steps'])
                    for decision_index, step in enumerate(episode['steps']):
                        check_budget()
                        sample = step['sample']; n = len(sample['completion_ids'])
                        advantage = advantages[index] if targets is None else targets[index]['advantages'][decision_index]
                        # Score long reasoning completions in bounded logit chunks.
                        # Each chunk still recomputes its complete causal prefix,
                        # so this changes peak memory rather than the objective.
                        for start in range(0, n, chunk_tokens):
                            end = min(n, start+chunk_tokens)
                            chunk = sample['completion_ids'][start:end]
                            prompt = sample['prompt_ids'] + sample['completion_ids'][:start]
                            new, values = completion_statistics(policy.model, prompt, chunk,
                                head if targets is not None and start == 0 else None)
                            old = torch.tensor(sample['old_logprobs'][start:end], device=new.device)
                            ref = sample.get('reference_logprobs')
                            reference = None if ref is None else torch.tensor(ref[start:end], device=new.device)
                            actor = token_loss(new, old, advantage, settings['clip_range'], reference, settings['kl_beta'])
                            if targets is None:
                                weight = 1/(len(indices)*count)
                                actor_loss = actor.sum()*weight
                                critic_loss = new.new_zeros(())
                            else:
                                weight = 1/(len(indices)*len(episode['steps']))
                                actor_loss = actor.sum()*(weight/n)
                                critic_loss = new.new_zeros(())
                                if start == 0:
                                    if values is None or values.ndim != 0:
                                        raise ValueError('PPO critic must predict one value before the tool decision')
                                    target = targets[index]
                                    critic_loss = clipped_value_loss(values.reshape(1),
                                        torch.tensor([target['old_values'][decision_index]], device=values.device),
                                        torch.tensor([target['returns'][decision_index]], device=values.device),
                                        algorithm['value_clip_range']).mean()*weight
                            loss = actor_loss + (algorithm['value_coefficient']*critic_loss if targets is not None else 0)
                            if not torch.isfinite(loss): raise ValueError('Nonfinite RL loss')
                            loss.backward()
                            actor_total += float(actor_loss.detach())
                            critic_total += float(critic_loss.detach())
                            # PPO decisions, rather than verbose completions, have equal weight.
                            metric_weight = weight if targets is None else weight/n
                            with torch.no_grad():
                                logratio = new.detach()-old
                                approx_kl += float((logratio.exp()-1-logratio).sum())*metric_weight
                                clip_fraction += float(((logratio.exp()-1).abs() > settings['clip_range']).float().sum())*metric_weight
                                if reference is not None:
                                    delta = reference-new.detach()
                                    ref_kl += float((delta.exp()-1-delta).sum())*metric_weight
                check_budget()
                if not all(math.isfinite(v) for v in [actor_total, critic_total, approx_kl, ref_kl, clip_fraction]):
                    raise ValueError('Nonfinite optimizer statistics')
                norm = torch.nn.utils.clip_grad_norm_(parameters, settings['max_grad_norm'], error_if_nonfinite=True)
                step_in_progress = True
                optimizer.step()
                step_in_progress = False
                applied += 1; policy.version += 1
                optimizer.zero_grad(set_to_none=True)
                updates.append({'epoch': epoch, 'episodes': indices, 'actor_loss': actor_total,
                    'value_loss': critic_total, 'approx_kl': approx_kl, 'reference_kl': ref_kl if settings['kl_beta'] else None,
                    'clip_fraction': clip_fraction, 'gradient_norm': float(norm)})
        result = {'algorithm': algorithm['name'], 'credit_assignment': PPO_CREDIT_VERSION if targets is not None else 'episode-grpo-v1',
                  'optimizer_steps': applied, 'advantages': advantages, 'updates': updates}
        if targets is not None:
            returns = [r for target in targets for r in target['returns']]
            old_values = [v for target in targets for v in target['old_values']]
            mean_return = sum(returns)/len(returns)
            variance = sum((r-mean_return)**2 for r in returns)/len(returns)
            errors = [r-v for r, v in zip(returns, old_values)]; mean_error = sum(errors)/len(errors)
            result['old_value_explained_variance'] = None if variance <= 1e-12 else 1-sum((e-mean_error)**2 for e in errors)/(len(errors)*variance)
        return result
    except BaseException as error:
        optimizer.zero_grad(set_to_none=True)
        error.applied_optimizer_steps = applied
        error.update_state_uncertain = step_in_progress
        raise
    finally:
        policy.model.eval()
        if head is not None: head.eval()
