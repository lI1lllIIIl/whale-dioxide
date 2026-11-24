"""Dependency-free validation. No model or environment is created here."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def object_keys(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(f'{label}: expected exactly {keys}')


def bounded(value, minimum, maximum, label, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum or (integer and not isinstance(value, int)):
        raise ValueError(f'{label}: invalid number')


def local_path(value):
    import os
    if not isinstance(value, str) or not value:
        raise ValueError('Expected a local path')
    candidate = Path(os.path.normpath(str(ROOT / value)))
    path = candidate.resolve()
    if not (path.is_relative_to(ROOT) or candidate.is_relative_to(ROOT)):
        raise ValueError('Configuration paths must stay within the workspace')
    return path


def read_config(path):
    data = json.loads(Path(path).read_text())
    keys = 'schema_version environment tasks task_ids seed max_groups group_size max_run_seconds split policy optimizer'
    # Resolved v1 configurations may contain the explicit legacy algorithm defaults.
    optional = (' algorithm' if 'algorithm' in data else '') + (' parallel_rollouts' if 'parallel_rollouts' in data else '')
    optional += (' role task_policy task_adapter' if any(key in data for key in ['role', 'task_policy', 'task_adapter']) else '')
    object_keys(data, keys + optional, 'training')
    if 'parallel_rollouts' in data and type(data['parallel_rollouts']) is not bool:
        raise ValueError('parallel_rollouts must be a boolean')
    if any(key in data for key in ['role', 'task_policy', 'task_adapter']) and not all(key in data for key in ['role', 'task_policy', 'task_adapter']):
        raise ValueError('Thinking training requires role, task_policy and task_adapter')
    if 'role' in data and data['role'] != 'thinking':
        raise ValueError('Only role=thinking is supported')
    if data.get('role') == 'thinking':
        if data.get('parallel_rollouts'):
            raise ValueError('Thinking training does not support parallel rollouts')
    if type(data['schema_version']) is not int or data['schema_version'] not in [1, 2] or data['split'] not in ['train', 'eval']:
        raise ValueError('Invalid training schema or split')
    if data['schema_version'] == 2 and 'algorithm' not in data:
        raise ValueError('Schema v2 requires algorithm')
    # The group minimum is enforced by read_algorithm, which allows a single
    # episode only for evaluation (no within-group advantage to compute).
    group_minimum = 1
    for key, low, high in [('seed', 0, 2**31-1), ('max_groups', 1, 10000), ('group_size', group_minimum, 32), ('max_run_seconds', 1, 86400)]:
        bounded(data[key], low, high, key, True)
    for key in ['environment', 'tasks']:
        if not local_path(data[key]).is_file(): raise ValueError('Missing ' + key)
    tasks = json.loads(local_path(data['tasks']).read_text())
    if tasks.get('schema_version') not in [1, 2] or not isinstance(tasks.get('tasks'), list): raise ValueError('Invalid task catalogue')
    known = {task['id'] for task in tasks['tasks']}
    if not isinstance(data['task_ids'], list) or not data['task_ids'] or len(set(data['task_ids'])) != len(data['task_ids']) or any(task not in known for task in data['task_ids']):
        raise ValueError('Invalid selected task IDs')
    env = json.loads(local_path(data['environment']).read_text())
    if env['server']['host'] != '127.0.0.1' or not 25565 <= env['server']['port'] <= 25569 or env['server']['username'] != 'AIMCRL':
        raise ValueError('RL controller only owns the isolated loopback server and AIMCRL player')
    data['policy'] = read_policy(data['policy'])
    if data.get('role') == 'thinking':
        data['task_policy'] = read_policy(data['task_policy'])
    o = data['optimizer']
    object_keys(o, 'learning_rate clip_range kl_beta epochs_per_group max_grad_norm'+
                (' completion_chunk_tokens' if 'completion_chunk_tokens' in o else ''), 'optimizer')
    if 'completion_chunk_tokens' in o:
        bounded(o['completion_chunk_tokens'], 1, 2048, 'completion_chunk_tokens', True)
    for key, low, high in [('learning_rate', 1e-8, 1e-3), ('clip_range', .01, .5), ('kl_beta', 0, 1), ('max_grad_norm', .01, 10)]:
        bounded(o[key], low, high, key)
    bounded(o['epochs_per_group'], 1, 8 if data['schema_version'] == 2 else 1, 'epochs_per_group', True)
    data['algorithm'] = read_algorithm(data.get('algorithm'), data['group_size'], data['split'])
    if data['schema_version'] == 1 and data['algorithm']['name'] != 'grpo':
        raise ValueError('Use schema v2 for PPO')
    return data


def read_algorithm(value, group_size, split='train'):
    if value is None:
        return {'name': 'grpo', 'minibatch_episodes': group_size}
    if not isinstance(value, dict) or value.get('name') not in ['grpo', 'ppo']:
        raise ValueError('Expected grpo or ppo algorithm')
    decision_batches = value['name'] == 'ppo' and 'minibatch_decisions' in value
    keys = 'name' + (' minibatch_decisions microbatch_decisions' if decision_batches else ' minibatch_episodes')
    if value['name'] == 'ppo':
        keys += ' gamma gae_lambda value_coefficient value_clip_range normalize_advantages'
    object_keys(value, keys, 'algorithm')
    if decision_batches:
        for key in ('minibatch_decisions', 'microbatch_decisions'):
            bounded(value[key], 1, math.inf, key, True)
    else:
        bounded(value['minibatch_episodes'], 1, group_size, 'minibatch_episodes', True)
    if value['name'] == 'ppo':
        for key in ['gamma', 'gae_lambda']:
            bounded(value[key], 0, 1, key)
        bounded(value['value_coefficient'], .001, 10, 'value_coefficient')
        bounded(value['value_clip_range'], .001, 10, 'value_clip_range')
        if type(value['normalize_advantages']) is not bool:
            raise ValueError('normalize_advantages must be boolean')
    elif group_size < 2 and split != 'eval':
        raise ValueError('GRPO requires at least two episodes per group')
    return dict(value)


def read_policy(value):
    p = json.loads(local_path(value).read_text()) if isinstance(value, str) else dict(value)
    object_keys(p, 'model revision model_dir family max_context_tokens max_new_tokens history_turns quantization lora_r lora_alpha temperature top_p top_k' +
                (' offload_frozen_mlp' if 'offload_frozen_mlp' in p else ''), 'policy')
    if 'offload_frozen_mlp' in p and type(p['offload_frozen_mlp']) is not bool:
        raise ValueError('offload_frozen_mlp must be a boolean')
    if p.get('offload_frozen_mlp') and p['quantization'] != 'none':
        raise ValueError('Frozen MLP offload requires unquantized linear weights')
    if (p['model'], p['family']) not in [('Qwen/Qwen3.5-0.8B', 'qwen35'),
                                       ('Qwen/Qwen3.5-2B', 'qwen35'),
                                       ('Qwen/Qwen3.5-4B', 'qwen35'),
                                       ('Qwen/Qwen3.5-9B', 'qwen35'),
                                       ('Qwen/Qwen3-4B-Instruct-2507', 'qwen3')]:
        raise ValueError('Unsupported model/family')
    import re
    if not isinstance(p['revision'], str) or not re.fullmatch('[0-9a-f]{40}', p['revision']): raise ValueError('Pin a full model revision')
    local_path(p['model_dir'])
    for key, low, high in [('max_context_tokens', 1024, 131072), ('max_new_tokens', 16, 2048), ('history_turns', 1, 12), ('lora_r', 1, 64), ('lora_alpha', 1, 128)]:
        bounded(p[key], low, high, key, True)
    if p['max_new_tokens'] >= p['max_context_tokens'] or p['quantization'] not in ['nf4', 'none']:
        raise ValueError('Invalid context or quantization setting')
    # The behavior policy and optimized likelihood must be the same distribution.
    if (p['temperature'], p['top_p'], p['top_k']) != (1.0, 1.0, 0):
        raise ValueError('On-policy trainer requires temperature=1, top_p=1, top_k=0')
    return p
