"""Bounded synchronous sampling and interchangeable on-policy RL updates."""
import json
import time
from .algorithms import update_group, trainable_parameters
from .checkpoint import save_checkpoint, restore_checkpoint
from .rollout import collect_episode, validate_group
from .environment import InfrastructureError


def rollout_adapter(train, index, directory, adapter_dir=None):
    """Return the adapter a parallel worker must load, or None for the base policy.

    Training groups chain from the previous group's saved checkpoint. Collection
    (evaluation) groups never chain: the policy under test is the adapter passed
    on the command line, which must reach every worker because the coordinator's
    in-memory policy is not shared with the spawned processes.
    """
    if not train:
        return str(adapter_dir) if adapter_dir is not None else None
    return str(directory / f'group-{index-1:04d}' / 'adapter') if index > 0 else None


def run(config, policy, environment, directory, train=False, resume=None, adapter_dir=None):
    optimizer = None
    if train:
        if config['split'] != 'train': raise ValueError('Evaluation fixtures cannot update the model')
        import torch
        optimizer = torch.optim.AdamW(trainable_parameters(policy),
                                      lr=config['optimizer']['learning_rate'])
    start_group = 0
    if resume is not None:
        if not train: raise ValueError('Resume is training-only')
        from .interface import interface_manifest
        contract = interface_manifest(policy.config, environment.spec['tools'])
        start_group = restore_checkpoint(resume, policy, optimizer, config, contract['sha256'])
    started = time.monotonic(); deadline = started + config['max_run_seconds']
    groups = []
    for index in range(start_group, config['max_groups']):
        task_id = config['task_ids'][index % len(config['task_ids'])]
        group_dir = directory / f'group-{index:04d}'; group_dir.mkdir(exist_ok=False)
        episodes = []
        try:
            if config.get('parallel_rollouts'):
                if resume is not None:
                    raise ValueError('Parallel rollouts do not support resume')
                from .parallel import collect_group
                adapter = rollout_adapter(train, index, directory, adapter_dir)
                episodes = collect_group(config, policy, group_dir, index, task_id, deadline, adapter)
                for member, episode in enumerate(episodes):
                    (group_dir / f'episode-{member:03d}.json').write_text(json.dumps(episode, ensure_ascii=False) + '\n')
            else:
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
                        reference=bool(config['optimizer']['kl_beta']), on_progress=progress,
                        **({'scenario_seed': config['seed']+index} if task_id.startswith('stage1-') else {}))
                    episodes.append(episode)
                    (group_dir / f'episode-{member:03d}.json').write_text(json.dumps(episode, ensure_ascii=False) + '\n')
            validate_group(episodes, config['group_size'], algorithm=config.get('algorithm', {}).get('name', 'grpo'))
            if time.monotonic() >= deadline: raise InfrastructureError('Run budget exhausted before optimizer update')
            update = update_group(policy, optimizer, episodes, config['optimizer'], deadline, config.get('algorithm'), seed=config['seed']+index) if train else {'optimizer_steps': 0, 'reason': 'collection_only'}
            result = {'task_id': task_id, 'policy_version_after': policy.version,
                      'rewards': [episode['reward'] for episode in episodes],
                      'successes': sum(episode['success'] for episode in episodes), **update}
            result['handoffs'] = sum(episode['reason'] == 'handoff_requested' for episode in episodes)
            result['accepted_handoffs'] = sum(episode.get('handoff_accepted', False) for episode in episodes)
            result['thinking_requests'] = sum(episode['reason'] == 'thinking_requested' for episode in episodes)
            result['accepted_thinking'] = sum(episode.get('thinking_accepted', False) for episode in episodes)
            if task_id.startswith('stage1-'): result['instance_id'] = episodes[0]['instance_id']
            (group_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            if train:
                save_checkpoint(group_dir, policy, optimizer, config, episodes[0]['interface_sha256'], index+1)
                # Parallel workers share the device with this coordinator. Release the
                # update's cached activations so the next group's workers can load.
                torch.cuda.empty_cache()
            groups.append(result)
            print(json.dumps({'group': index, **result}), flush=True)
        except BaseException as error:
            (group_dir / 'invalid-group.json').write_text(json.dumps({'error': str(error), 'completed_episodes': len(episodes),
                'eligible_for_update': False, 'applied_optimizer_steps': getattr(error, 'applied_optimizer_steps', 0),
                'update_state_uncertain': getattr(error, 'update_state_uncertain', False),
                'policy_version_after': policy.version}, indent=2) + '\n')
            raise
    return {'groups': groups, 'wall_seconds': time.monotonic()-started,
            'optimizer_steps': sum(group['optimizer_steps'] for group in groups), 'policy_version_final': policy.version, 'start_group': start_group}
