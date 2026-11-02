"""Bounded, synchronous on-policy trajectory-group GRPO for LoRA only."""
import json
import time
from .objective import group_advantages, token_loss, completion_logprobs
from .rollout import collect_episode, validate_group
from .environment import InfrastructureError


def update_group(policy, optimizer, episodes, settings, deadline=None):
    import torch
    if settings['epochs_per_group'] != 1: raise ValueError('This version supports one optimizer update per fresh group')
    if any(episode['split'] != 'train' for episode in episodes): raise ValueError('Evaluation fixtures cannot update the model')
    validate_group(episodes, len(episodes))
    if any(episode['policy_version'] != policy.version for episode in episodes):
        raise ValueError('Off-policy rollout group')
    advantages = group_advantages([episode['reward'] for episode in episodes])
    if not any(advantages):
        return {'optimizer_steps': 0, 'reason': 'zero_group_variance', 'advantages': advantages}
    if not policy.trainable:
        raise ValueError('Policy was loaded as frozen')
    parameters = [p for p in policy.model.parameters() if p.requires_grad]
    if not parameters: raise ValueError('No trainable adapter parameters')
    policy.model.train()  # Enables gradient checkpointing; all dropout was explicitly disabled.
    losses = []
    try:
        for _ in range(settings['epochs_per_group']):
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for episode, advantage in zip(episodes, advantages):
                count = sum(len(step['sample']['completion_ids']) for step in episode['steps'])
                for step in episode['steps']:
                    if deadline is not None and time.monotonic() >= deadline: raise InfrastructureError('Run budget exhausted during gradient accumulation')
                    sample = step['sample']
                    new = completion_logprobs(policy.model, sample['prompt_ids'], sample['completion_ids'])
                    old = torch.tensor(sample['old_logprobs'], device=new.device)
                    ref = sample['reference_logprobs']
                    reference = None if ref is None else torch.tensor(ref, device=new.device)
                    # Equal weight per trajectory, then mean over its assistant
                    # tokens. Accumulate all segments before exactly one step.
                    loss = token_loss(new, old, advantage, settings['clip_range'], reference,
                                      settings['kl_beta']).sum() / (len(episodes) * count)
                    if not torch.isfinite(loss): raise ValueError('Nonfinite GRPO loss')
                    loss.backward(); total_loss += float(loss.detach())
            if deadline is not None and time.monotonic() >= deadline: raise InfrastructureError('Run budget exhausted before optimizer step')
            norm = torch.nn.utils.clip_grad_norm_(parameters, settings['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            losses.append({'loss': total_loss, 'gradient_norm': float(norm)})
        policy.version += 1
        return {'optimizer_steps': len(losses), 'advantages': advantages, 'epochs': losses}
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    finally:
        policy.model.eval()


def run(config, policy, environment, directory, train=False):
    optimizer = None
    if train:
        if config['split'] != 'train': raise ValueError('Evaluation fixtures cannot update the model')
        import torch
        optimizer = torch.optim.AdamW((p for p in policy.model.parameters() if p.requires_grad),
                                      lr=config['optimizer']['learning_rate'])
    started = time.monotonic(); deadline = started + config['max_run_seconds']
    groups = []
    for index in range(config['max_groups']):
        task_id = config['task_ids'][index % len(config['task_ids'])]
        group_dir = directory / f'group-{index:04d}'; group_dir.mkdir(exist_ok=False)
        episodes = []
        try:
            for member in range(config['group_size']):
                def progress(partial):
                    path = group_dir / f'partial-episode-{member:03d}.json'
                    temporary = path.with_suffix('.tmp')
                    temporary.write_text(json.dumps(partial, ensure_ascii=False) + '\n')
                    temporary.replace(path)
                    if partial['steps']:
                        transition = partial['steps'][-1]['transition']
                        tool = transition.get('tool_result') or {}
                        print(json.dumps({'task_id': task_id, 'episode': member, 'step': len(partial['steps']),
                            'tool': tool.get('tool'), 'status': tool.get('status'), 'reward': partial['reward'],
                            'reason': transition['reason']}), flush=True)
                episode = collect_episode(environment, policy, task_id, config['split'],
                    config['seed'] + index * 100000 + member * 1000, deadline,
                    reference=bool(config['optimizer']['kl_beta']), on_progress=progress)
                episodes.append(episode)
                (group_dir / f'episode-{member:03d}.json').write_text(json.dumps(episode, ensure_ascii=False) + '\n')
            validate_group(episodes, config['group_size'])
            if time.monotonic() >= deadline: raise InfrastructureError('Run budget exhausted before optimizer update')
            update = update_group(policy, optimizer, episodes, config['optimizer'], deadline) if train else {'optimizer_steps': 0, 'reason': 'collection_only'}
            result = {'task_id': task_id, 'policy_version_after': policy.version,
                      'rewards': [episode['reward'] for episode in episodes],
                      'successes': sum(episode['success'] for episode in episodes), **update}
            result['handoffs'] = sum(episode['reason'] == 'handoff_requested' for episode in episodes)
            result['accepted_handoffs'] = sum(episode.get('handoff_accepted', False) for episode in episodes)
            (group_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            if train and result['optimizer_steps']:
                checkpoint = group_dir / 'adapter'; policy.save(checkpoint)
                import torch
                torch.save(optimizer.state_dict(), group_dir / 'optimizer.pt')
                (group_dir / 'checkpoint.json').write_text(json.dumps({'base': policy.metadata,
                    'policy_version': policy.version, 'config': config,
                    'interface_sha256': episodes[0]['interface_sha256']}, indent=2) + '\n')
            groups.append(result)
            print(json.dumps({'group': index, **result}), flush=True)
        except BaseException as error:
            (group_dir / 'invalid-group.json').write_text(json.dumps({'error': str(error), 'completed_episodes': len(episodes),
                'eligible_for_update': False}, indent=2) + '\n')
            raise
    return {'groups': groups, 'wall_seconds': time.monotonic()-started,
            'optimizer_steps': sum(group['optimizer_steps'] for group in groups)}
