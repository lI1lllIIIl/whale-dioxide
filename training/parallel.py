"""Collect one GRPO group's rollouts concurrently on isolated server instances.

Each rollout owns its own loopback Minecraft server, world copy, controller lock
and game worker (AIMC_INSTANCE 1..N); the coordinating process keeps instance 0
for its own worker and performs the single group update after all rollouts end.
Workers hold a frozen copy of the current policy, so their old log-probabilities
belong to the same policy version the coordinator updates.
"""
import json
import os
from pathlib import Path
import time
from multiprocessing import get_context

from .config import local_path
from .environment import InfrastructureError


def _rollout(payload):
    os.environ['AIMC_INSTANCE'] = str(payload['instance'])
    from .policy import HFPolicy
    from .environment import MinecraftEnv
    from .rollout import collect_episode

    output = Path(payload['output'])
    output.parent.mkdir(parents=True, exist_ok=True)
    policy = None
    environment = None
    try:
        policy = HFPolicy(payload['policy'], payload['policy_seed'], trainable=False, adapter_dir=payload['adapter'])
        game_dir = output.parent / 'game'
        game_dir.mkdir(exist_ok=True)
        # The game worker must connect to this rollout's own server port.
        config_path = output.parent / 'environment.json'
        settings = json.loads(Path(payload['environment']).read_text())
        settings['server']['port'] = 25565 + payload['instance']
        config_path.write_text(json.dumps(settings, indent=2) + '\n')
        environment = MinecraftEnv(str(config_path), payload['tasks'], game_dir)

        def progress(partial):
            temporary = output.parent / 'partial.tmp'
            temporary.write_text(json.dumps(partial, ensure_ascii=False) + '\n')
            temporary.replace(output.parent / 'partial.json')
            if partial['steps']:
                transition = partial['steps'][-1]['transition']
                tool = transition.get('tool_result') or {}
                print(json.dumps({'task_id': payload['task_id'], 'episode': payload['member'], 'step': len(partial['steps']),
                                  'tool': tool.get('tool'), 'status': tool.get('status'),
                                  'reward': partial['reward'], 'reason': transition['reason']}), flush=True)

        deadline = time.monotonic() + payload['budget_seconds']
        episode = collect_episode(environment, policy, payload['task_id'], payload['split'], payload['seed'], deadline,
                                  reference=payload['reference'], on_progress=progress,
                                  scenario_seed=payload['scenario_seed'])
        output.write_text(json.dumps(episode, ensure_ascii=False) + '\n')
    finally:
        if environment is not None:
            try: environment.close()
            except Exception: pass
        del policy


def collect_group(config, policy, group_dir, index, task_id, deadline, adapter_dir):
    """Return the group's episodes, sampled in parallel; raise if any rollout failed."""
    members = config['group_size']
    if members > 4:
        raise ValueError('Parallel rollouts support at most four instances')
    group_dir = Path(group_dir)
    budget = deadline - time.monotonic()
    if budget <= 0:
        raise InfrastructureError('Run budget exhausted before sampling')
    context = get_context('spawn')
    processes = []
    for member in range(members):
        directory = group_dir / f'parallel-{member:03d}'
        directory.mkdir(parents=True, exist_ok=False)
        payload = {
            'instance': member + 1, 'member': member,
            'environment': str(local_path(config['environment'])), 'tasks': str(local_path(config['tasks'])),
            'policy': config['policy'], 'adapter': adapter_dir,
            'policy_seed': config['seed'] + index * 100000 + member * 1000,
            'task_id': task_id, 'split': config['split'],
            'seed': config['seed'] + index * 100000 + member * 1000,
            'scenario_seed': config['seed'] + index,
            'reference': bool(config['optimizer']['kl_beta']),
            'budget_seconds': budget,
            'output': str(directory / 'episode.json'),
        }
        process = context.Process(target=_rollout, args=(payload,), name=f'aimc-rollout-{member}')
        process.start()
        processes.append((process, directory))
    failures = []
    for process, directory in processes:
        process.join(timeout=max(1.0, deadline - time.monotonic()))
        if process.is_alive():
            process.terminate(); process.join(timeout=10)
            if process.is_alive(): process.kill(); process.join(timeout=5)
            failures.append(f'rollout {process.name} exceeded the run budget')
        elif process.exitcode != 0:
            failures.append(f'rollout {process.name} failed with exit code {process.exitcode}')
    if failures:
        raise InfrastructureError('; '.join(failures))
    episodes = []
    for member, (process, directory) in enumerate(processes):
        path = directory / 'episode.json'
        if not path.is_file():
            raise InfrastructureError(f'rollout {member} produced no episode')
        episodes.append(json.loads(path.read_text()))
    return episodes
