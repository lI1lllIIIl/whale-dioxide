"""Prepare or train Task PPO from complete frozen-survival rollout records."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from harness.game_progress import ADVANCEMENT_ALIASES, is_game_advancement
from .algorithms import ppo_targets, trainable_parameters, update_group
from .checkpoint import digest, save_checkpoint
from .config import local_path, read_policy
from .objective import PPO_CREDIT_VERSION
from .policy import HFPolicy
from .program_task_rewards import CONTINUATION_VERSION, score_world
from .rollout import validate_group

ROLLOUT_VERSION = 'frozen-task-ppo-rollout-v1'
COMPLETE_WORLD_REASONS = frozenset(('kill_dragon', 'world_time_budget', 'world_turn_budget'))
TASK_REWARDS = dict(
    task_success_reward=1., model_error_penalty=.05, successful_tool_reward=.005, task_death_penalty=.05,
    successful_tool_scope=['recover_drops', 'navigate', 'collect_blocks', 'dig_block', 'craft',
        'place_block', 'place_nearby', 'equip', 'use_item', 'interact', 'transfer_container_item',
        'smelt', 'attack_entity', 'ranged_attack', 'ranged_attack_at'],
    model_error_codes=['duplicate_call_id', 'invalid_arguments', 'invalid_model_output',
        'invalid_task_conditions', 'multiple_calls', 'same_mode', 'unknown_block', 'unknown_tool', 'use_window_api'],
)


def checkpoint_identity(directory):
    directory = local_path(str(directory))
    manifest = directory/'checkpoint.json'
    record = json.loads(manifest.read_text())
    config = record['config']
    if record['schema_version'] != 2 or record['credit_assignment'] != PPO_CREDIT_VERSION or config['role'] != 'survival-task':
        raise ValueError('Use a complete decision-PPO Task checkpoint')
    artifacts = record['artifacts_sha256']
    for name in ('adapter/adapter_model.safetensors', 'adapter/value_head.pt'):
        if digest(directory/name) != artifacts[name]:
            raise ValueError('Task checkpoint artifact differs: '+name)
    policy = read_policy(config['policy'])
    identity = dict(checkpoint_sha256=digest(manifest), policy_version=record['policy_version'],
        actor_sha256=artifacts['adapter/adapter_model.safetensors'], critic_sha256=artifacts['adapter/value_head.pt'],
        **{name: policy[name] for name in ('model', 'revision', 'quantization')})
    return identity, record


def verify_policy(policy, identity):
    metadata = policy.metadata
    adapter = metadata.get('evaluated_adapter') or metadata.get('resumed_adapter') or {}
    if (policy.version != identity['policy_version'] or adapter.get('sha256') != identity['actor_sha256']
            or any(metadata[name] != identity[name] for name in ('model', 'revision', 'quantization'))):
        raise ValueError('The loaded Task actor does not match the replay checkpoint')


def death_ledger(events, lines, username):
    """Preserve the program experiment's uniquely matched death-message attribution."""
    causes = {'drowned': 'task', 'was slain by Zombie': 'interrupt', 'was speared by Zombie': 'interrupt',
              'was blown up by Creeper': 'interrupt', 'was shot by Skeleton': 'interrupt'}
    results = []
    lines = [line.rstrip() for line in lines]
    for event in events:
        if event['kind'] != 'death' or event['component'] != 'base':
            continue
        second = datetime.fromtimestamp(event['occurred_at_unix_ms']/1000, timezone.utc).strftime('%H:%M:%S')
        matched = [(cause, line) for line in lines if line.startswith('['+second+']')
                   for cause in causes if line.endswith(username+' '+cause)]
        cause, source = matched[0] if len(matched) == 1 else (None, None)
        results.append(dict(death=event['death'], cause=cause, source=source,
            responsibility=causes.get(cause, 'unknown'), logical_task_id=event.get('logical_task_id')))
    return results


def advancement_ids(progress):
    if (progress['advancements_ready'] is not True
            or not isinstance(progress['completed_advancements'], list)):
        raise ValueError('World and Task-end advancement snapshots must be ready for continuation targets')
    return set(progress['completed_advancements'])


def prepare_world(record, identity):
    if record.get('version') != ROLLOUT_VERSION:
        raise ValueError('Rollout lacks replay evidence. Record a new world with --record-task-ppo.')
    if record['behavior'] != identity:
        raise ValueError('Recorded behavior belongs to a different Task checkpoint')
    if record['reason'] not in COMPLETE_WORLD_REASONS:
        raise ValueError('Rollout did not reach a complete world boundary: '+record['reason'])
    final_advancements = advancement_ids(record['final_progress'])
    by_task = defaultdict(list)
    capture_start = record['capture_start_turn']
    for step in record['steps']:
        if step['harness_turn'] < capture_start:
            raise ValueError('PPO steps cannot precede the behavior collection boundary')
        by_task[step['logical_task_id']].append(step)
    episodes = []
    for task in record['tasks']:
        steps = by_task.pop(task['task_id'], [])
        if not steps:
            continue
        if task['assigned_by_turn'] < capture_start:
            task = dict(task, initial_observation=steps[0]['observation_before'])
        kind = task['end_kind']
        world_end = kind in ('world_completed', 'world_truncated')
        if kind == 'world_truncated' and task['end_reason'] != record['reason']:
            raise ValueError('Task truncation is not the recorded world end')
        episode = dict(role='survival-task', task_id=task['task_id'], logical_task_id=task['task_id'],
            world_id=record['world_id'], fixture_id=record['world_id'], fixture_sha256=record['world_id'],
            split='train', policy_version=identity['policy_version'], interface_sha256=record['interface_sha256'],
            initial_observation=task['initial_observation'], final_observation=task['final_observation'],
            logical_task=task, steps=[dict(step, transition={}) for step in steps],
            terminal_for_learning=True, terminated=True, truncated=False, bootstrap_value=0.,
            success=task['condition_assessment']['state'] == 'satisfied', reason=task['end_reason'])
        if 'start' in record:
            episode['start'] = record['start']
        episodes.append(episode)
        baseline = final_advancements if world_end else advancement_ids(task['end_progress'])
        episode['continuation'] = dict(version=CONTINUATION_VERSION, at_world_end=world_end,
            advancement_ids=sorted(a for a in final_advancements-baseline if is_game_advancement(a)))
    if by_task:
        raise ValueError('Accepted Task decisions have no logical Task record')
    episodes, milestones = score_world(episodes, record['progress_events'], record['deaths'],
                                       TASK_REWARDS, record['progress_rewards'])
    aliases = {name: identifier for identifier, name in ADVANCEMENT_ALIASES.items()}
    owned_advancements = defaultdict(set)
    for milestone in milestones:
        progress = milestone['progress']
        identifier = progress.get('advancement') or aliases.get(progress['id'], progress['id'])
        owned_advancements[milestone['task_id']].add(identifier)
    for episode in episodes:
        continuation = episode['continuation']
        ids = set(continuation['advancement_ids']) - owned_advancements[episode['task_id']]
        continuation.update(advancement_ids=sorted(ids), reward=len(ids))
    return episodes


def replay(paths, identity):
    episodes, worlds = [], set()
    for path in paths:
        record = json.loads(Path(path).read_text())
        batch = prepare_world(record, identity)
        if record['world_id'] in worlds:
            raise ValueError('Repeated world in Task PPO input')
        worlds.add(record['world_id'])
        episodes.extend(batch)
    if not episodes:
        raise ValueError('No accepted Task decisions in complete world recordings')
    if len({episode['interface_sha256'] for episode in episodes}) != 1:
        raise ValueError('Task PPO replay mixed rollout interfaces')
    for episode in episodes:
        for step in episode['steps']:
            sample = step['sample']
            if sample.get('backend') == 'vllm' and not sample.get('behavior_logprobs'):
                raise ValueError('vLLM replay requires recorded behavior log probabilities')
            if sample['policy_version'] != identity['policy_version'] or sample['scoring_pending'] is not True:
                raise ValueError('Expected original deferred Task sample from the replay checkpoint')
    return episodes


def score(episodes, policy):
    for episode in episodes:
        for step in episode['steps']:
            policy.score_sample(step['sample'])
    validate_group(episodes, len(episodes), algorithm='ppo')


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'train'))
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('rollouts', nargs='+', type=Path)
    args = parser.parse_args()
    directory = local_path(args.checkpoint)
    identity, checkpoint = checkpoint_identity(directory)
    episodes = replay(args.rollouts, identity)
    args.output.mkdir(exist_ok=False)
    config = checkpoint['config']
    algorithm = dict(config['algorithm'], gamma=1., gae_lambda=.95)
    config.update(algorithm=algorithm, reward_source='training/program_task_rewards.py', task_training_rewards=TASK_REWARDS,
                  task_continuation=CONTINUATION_VERSION)
    metrics = [dict(world_id=e['world_id'], start=e.get('start'), task_id=e['task_id'], decisions=len(e['steps']), reason=e['reason'],
        local_reward=e['reward'], local_outcome=e['program_outcome'], continuation=e['continuation']) for e in episodes]
    write(args.output/'reward-summary.json', dict(behavior=identity, algorithm=algorithm, tasks=metrics))
    write(args.output/'episodes.json', episodes)
    if args.command == 'prepare':
        return

    import torch
    if digest(directory/'optimizer.pt') != checkpoint['artifacts_sha256']['optimizer.pt']:
        raise ValueError('Task checkpoint optimizer differs')
    policy = HFPolicy(config['policy'], config['seed'], trainable=True, with_value_head=True, enable_thinking=True)
    policy.load_training_adapter(directory/'adapter')
    verify_policy(policy, identity)
    optimizer = torch.optim.AdamW(trainable_parameters(policy), lr=config['optimizer']['learning_rate'])
    optimizer.load_state_dict(torch.load(directory/'optimizer.pt', map_location='cpu', weights_only=True))
    score(episodes, policy)
    write(args.output/'episodes.json', episodes)
    write(args.output/'ppo-targets.json', [dict(world_id=e['world_id'], task_id=e['task_id'],
          **ppo_targets(e, algorithm)) for e in episodes])
    update = update_group(policy, optimizer, episodes, config['optimizer'],
        time.monotonic()+config['max_run_seconds'], algorithm, seed=config['seed'])
    write(args.output/'result.json', update)
    save_checkpoint(args.output, policy, optimizer, config, episodes[0]['interface_sha256'], checkpoint['next_group']+1)


if __name__ == '__main__':
    main()
