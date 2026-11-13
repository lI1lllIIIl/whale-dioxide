"""GRPO collection where only Thinking is optimized and Task is frozen."""
import copy
import json
import time
from harness.context import ContextMemory
from .algorithms import trainable_parameters, update_group
from .checkpoint import save_checkpoint, restore_checkpoint
from .environment import InfrastructureError
from .interface import sample_decision as sample_task
from .rollout import transport_failure, validate_group
from .thinking_interface import sample_decision as sample_thinking, interface_manifest

INVALID_THINKING_REWARD = -1.0


def frozen_task_episode(env, policy, goal, initial, seed, deadline):
    observation = initial['observation']; tools = initial['tools']
    history, steps, reward = [], [], 0.0
    memory = ContextMemory()
    while True:
        if time.monotonic() >= deadline:
            raise InfrastructureError('Overall run budget exhausted during frozen Task rollout')
        decision = sample_task(policy, goal, observation, tools, seed+len(steps), history=history,
                               memory=memory, max_time=max(1, deadline-time.monotonic()))
        messages, sample = decision['messages'], decision['sample']
        calls = sample['message'].get('tool_calls', [])
        if not sample.get('eos_reached', True) and not calls:
            transition = env.reject('Generation limit reached before a complete function call or final response')
            feedback = [{'role': 'user', 'content': 'Emit one complete function call; no action was executed.'}]
        elif sample['parse_error']:
            transition = env.reject('Native tool syntax could not be parsed: '+sample['parse_error'])
            feedback = [{'role': 'user', 'content': json.dumps({'tool_error': sample['parse_error']})}]
        elif len(calls) > 1:
            transition = env.reject('Multiple calls rejected; issue one new function call per turn')
            feedback = [{'role': 'tool', 'tool_call_id': call['id'],
                         'content': json.dumps({'error': 'multiple_calls', 'executed': False})} for call in calls]
        elif not calls:
            transition = env.finish(); feedback = []
        else:
            call = calls[0]
            try:
                arguments = json.loads(call['function']['arguments'])
                if not isinstance(arguments, dict): raise ValueError('arguments must be an object')
            except (ValueError, TypeError):
                transition = env.reject('Function arguments must be a JSON object', call['id'])
            else:
                transition = env.step(call['function']['name'], arguments, call['id'])
            feedback = [{'role': 'tool', 'tool_call_id': call['id'],
                         'content': json.dumps(transition['tool_result'])}]
        steps.append({'messages': messages, 'sample': sample, 'transition': transition})
        reward += transition['reward']
        if transport_failure(transition):
            raise InfrastructureError('Game transport failed during frozen Task rollout')
        arguments = None
        if len(calls) == 1:
            try: arguments = json.loads(calls[0]['function']['arguments'])
            except (ValueError, TypeError): pass
        memory.record(transition.get('tool_result'), arguments)
        history.append([messages[-1], sample['message'], *feedback])
        history = history[-policy.config['history_turns']:]
        observation = transition['observation']
        if transition['terminated'] or transition['truncated']:
            return {'goal': goal, 'policy_version': policy.version, 'steps': steps, 'reward': reward,
                    'success': transition['success'], 'reason': transition['reason'],
                    'terminated': transition['terminated'], 'truncated': transition['truncated'],
                    'thinking_accepted': transition.get('thinking_accepted', False),
                    'final_observation': observation}


def thinking_contract(sample):
    calls = sample['message'].get('tool_calls', [])
    if not sample.get('eos_reached', True) and not calls: return None, 'generation_limit'
    if sample.get('parse_error'): return None, 'parse_error'
    if len(calls) != 1: return None, 'expected_one_switch'
    call = calls[0]
    if call.get('function', {}).get('name') != 'switch_mode': return None, 'expected_switch_mode'
    try: arguments = json.loads(call['function']['arguments'])
    except (ValueError, TypeError): return None, 'invalid_arguments'
    if not isinstance(arguments, dict) or set(arguments) != {'mode', 'payload'} or arguments['mode'] != 'task' or not isinstance(arguments['payload'], str) or not arguments['payload'].strip() or len(arguments['payload']) > 8192:
        return None, 'invalid_task_contract'
    return arguments['payload'], None


def collect_episode(env, thinking, task, task_id, split, seed, task_seed, deadline, reference=False, scenario_seed=None):
    initial = env.reset(task_id, split, **({'scenario_seed': scenario_seed} if scenario_seed is not None else {}))
    decision = sample_thinking(thinking, initial['task']['goal'], initial['observation'], seed,
                               reference=reference, max_time=max(1, deadline-time.monotonic()))
    contract, error = thinking_contract(decision['sample'])
    if error:
        terminal = env.finish()
        task_episode = {'goal': None, 'policy_version': task.version, 'steps': [], 'reward': terminal['reward'],
                        'success': False, 'reason': error, 'terminated': True, 'truncated': False,
                        'thinking_accepted': False, 'final_observation': terminal['observation']}
        tool_result = {'call_id': None, 'tool': 'switch_mode', 'status': 'failed',
                       'error': {'code': error, 'message': 'Thinking did not produce one valid task contract'}}
    else:
        task_episode = frozen_task_episode(env, task, contract, initial, task_seed, deadline)
        tool_result = {'call_id': decision['sample']['message']['tool_calls'][0]['id'], 'tool': 'switch_mode',
                       'status': 'succeeded', 'data': {'from': 'thinking', 'to': 'task', 'payload': contract}}
    reward = INVALID_THINKING_REWARD if error else task_episode['reward']
    components = ({'thinking_invalid': reward, 'frozen_task_return': 0.0} if error else
                  {'thinking_invalid': 0.0, 'frozen_task_return': reward})
    transition = {'reward': reward, 'total_reward': reward, 'components': components,
                  'observation': task_episode['final_observation'], 'terminated': True, 'truncated': False,
                  'reason': task_episode['reason'], 'success': task_episode['success'], 'tool_result': tool_result}
    episode = {'role': 'thinking', **{key: initial[key] for key in ['episode_id', 'fixture_id', 'fixture_sha256', 'split']},
               'task_id': task_id, 'seed': seed, 'policy_version': thinking.version,
               'initial_observation': copy.deepcopy(initial['observation']),
               'steps': [{'messages': decision['messages'], 'sample': decision['sample'], 'transition': transition}],
               'reward': reward, 'success': task_episode['success'], 'terminated': True, 'truncated': False,
               'reason': task_episode['reason'], 'terminal_for_learning': True, 'bootstrap_value': 0.0,
               'interface_sha256': decision['interface']['sha256'], 'thinking_contract': contract,
               'thinking_error': error, 'frozen_task_episode': task_episode,
               'frozen_task_policy_version': task.version}
    if 'scenario_sha256' in initial: episode['scenario_sha256'] = initial['scenario_sha256']
    for key in ['instance_id', 'scenario_seed', 'family']:
        if key in initial: episode[key] = initial[key]
    return episode


def run(config, thinking, task, environment, directory, resume=None):
    import torch
    if not thinking.enable_thinking or task.enable_thinking:
        raise ValueError('Thinking mode must be enabled only for the trainable Thinking policy')
    if not thinking.trainable or task.trainable or any(p.requires_grad for p in task.model.parameters()):
        raise ValueError('Thinking must be trainable and frozen Task must have no gradients')
    if config['algorithm']['name'] == 'ppo' and thinking.value_head is None:
        raise ValueError('Thinking PPO requires its own trainable value head')
    optimizer = torch.optim.AdamW(trainable_parameters(thinking), lr=config['optimizer']['learning_rate'])
    contract = interface_manifest(thinking.config)
    start_group = 0
    if resume is not None:
        start_group = restore_checkpoint(resume, thinking, optimizer, config, contract['sha256'])
    started = time.monotonic(); deadline = started + config['max_run_seconds']; groups = []
    for index in range(start_group, config['max_groups']):
        task_id = config['task_ids'][index % len(config['task_ids'])]
        group_dir = directory/f'group-{index:04d}'; group_dir.mkdir(exist_ok=False)
        episodes = []
        try:
            for member in range(config['group_size']):
                episode = collect_episode(environment, thinking, task, task_id, config['split'],
                    config['seed']+index*100000+member*1000,
                    config['seed']+index*100000+900000, deadline,
                    reference=bool(config['optimizer']['kl_beta']),
                    scenario_seed=config['seed']+index if task_id.startswith('stage1-') else None)
                episodes.append(episode)
                (group_dir/f'episode-{member:03d}.json').write_text(json.dumps(episode, ensure_ascii=False)+'\n')
                print(json.dumps({'task_id': task_id, 'episode': member, 'thinking_error': episode['thinking_error'],
                                  'task_reason': episode['reason'], 'reward': episode['reward']}), flush=True)
            validate_group(episodes, config['group_size'], algorithm=config['algorithm']['name'])
            if time.monotonic() >= deadline: raise InfrastructureError('Run budget exhausted before optimizer update')
            update = update_group(thinking, optimizer, episodes, config['optimizer'], deadline,
                                  config['algorithm'], seed=config['seed']+index)
            result = {'task_id': task_id, 'policy_version_after': thinking.version,
                      'rewards': [episode['reward'] for episode in episodes],
                      'valid_contracts': sum(episode['thinking_error'] is None for episode in episodes),
                      'task_successes': sum(episode['success'] for episode in episodes), **update}
            if task_id.startswith('stage1-'): result['instance_id'] = episodes[0]['instance_id']
            (group_dir/'result.json').write_text(json.dumps(result, indent=2)+'\n')
            save_checkpoint(group_dir, thinking, optimizer, config, contract['sha256'], index+1)
            torch.cuda.empty_cache(); groups.append(result)
            print(json.dumps({'group': index, **result}), flush=True)
        except BaseException as error:
            (group_dir/'invalid-group.json').write_text(json.dumps({'error': str(error),
                'completed_episodes': len(episodes), 'eligible_for_update': False,
                'applied_optimizer_steps': getattr(error, 'applied_optimizer_steps', 0),
                'update_state_uncertain': getattr(error, 'update_state_uncertain', False),
                'policy_version_after': thinking.version}, indent=2)+'\n')
            raise
    return {'groups': groups, 'wall_seconds': time.monotonic()-started,
            'optimizer_steps': sum(group['optimizer_steps'] for group in groups),
            'policy_version_final': thinking.version, 'start_group': start_group,
            'frozen_task_policy_version': task.version}
