"""Multi-turn collection with exact, independently tokenized policy contexts."""
import copy
import json
import math
import time
from .environment import InfrastructureError
from .interface import INSTRUCTIONS, interface_manifest, sample_decision
from harness.context import ContextMemory


def transport_failure(transition):
    if transition['reason'] != 'environment_terminated': return False
    state = transition['observation']
    cause = (transition.get('environment_error') or {}).get('code')
    tool = (transition.get('tool_result') or {}).get('error', {}).get('code')
    if cause in ['death', 'damage'] or (state and state['health'] <= 0): return False
    # The scheduler deliberately disconnects after an uncertain/timed-out skill.
    # These are observable policy failures; external transport loss is invalid data.
    if cause == 'disconnected' and tool in ['timeout', 'episode_budget', 'effect_unconfirmed']: return False
    return True


def collect_episode(env, policy, task_id, split, seed, deadline, reference=False, on_progress=None, scenario_seed=None):
    initial = env.reset(task_id, split, **({'scenario_seed':scenario_seed} if scenario_seed is not None else {}))
    task = initial['task']; observation = initial['observation']
    tools = initial['tools']
    episode = {'role': 'task', **{key: initial[key] for key in ['episode_id', 'fixture_id', 'fixture_sha256', 'split']},
               'task_id': task_id, 'seed': seed, 'policy_version': policy.version,
               'initial_observation': copy.deepcopy(observation), 'steps': [], 'reward': 0.0,
               'interface_sha256': interface_manifest(policy.config, tools)['sha256']}
    if 'scenario_sha256' in initial: episode['scenario_sha256'] = initial['scenario_sha256']
    for key in ['instance_id', 'scenario_seed', 'family']:
        if key in initial: episode[key] = initial[key]
    history = []
    memory = ContextMemory()
    if on_progress: on_progress(episode)
    while True:
        if time.monotonic() >= deadline:
            raise InfrastructureError('Overall run budget exhausted; partial group must not train')
        decision = sample_decision(policy, task['goal'], observation, tools, seed+len(episode['steps']),
                                   history=history, reference=reference, memory=memory,
                                   max_time=max(1, deadline-time.monotonic()))
        messages = decision['messages']; sample = decision['sample']; current = messages[-1]
        calls = sample['message'].get('tool_calls', [])
        transition = None
        if not sample.get('eos_reached', True) and not calls:
            transition = env.reject('Generation limit reached before a complete function call or final response')
            feedback = [{'role': 'user', 'content': 'Your response was cut off. Emit one complete function call concisely; no action was executed.'}]
        elif sample['parse_error']:
            transition = env.reject('Native tool syntax could not be parsed: ' + sample['parse_error'])
            feedback = [{'role': 'user', 'content': json.dumps({'tool_error': sample['parse_error'], 'hint': 'Use one complete native function call.'})}]
        elif len(calls) > 1:
            transition = env.reject('Multiple calls rejected; issue one new function call per turn')
            feedback = [{'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps({'error': 'multiple_calls', 'executed': False})} for call in calls]
        elif not calls:
            transition = env.finish(); feedback = []
        else:
            call = calls[0]
            try: arguments = json.loads(call['function']['arguments'])
            except (ValueError, TypeError):
                transition = env.reject('Function arguments must be JSON', call['id'])
            else: transition = env.step(call['function']['name'], arguments, call['id'])
            feedback = [{'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(transition['tool_result'])}]
        # Network/server setup errors are not policy failures. The worker reports
        # these causes through the environment's abort reason.
        episode['steps'].append({'messages': messages, 'sample': sample, 'transition': transition})
        episode['reward'] += transition['reward']
        if on_progress: on_progress(episode)
        if transport_failure(transition):
            raise InfrastructureError('Game transport failed during rollout')
        arguments = None
        if len(calls) == 1:
            try: arguments = json.loads(calls[0]['function']['arguments'])
            except (ValueError, TypeError): pass
        memory.record(transition.get('tool_result'), arguments)
        history.append([current, sample['message'], *feedback])
        history = history[-policy.config['history_turns']:]
        observation = transition['observation']
        if transition['terminated'] or transition['truncated']:
            episode.update({'success': transition['success'], 'terminated': transition['terminated'],
                            'truncated': transition['truncated'], 'reason': transition['reason'],
                            'final_observation': observation})
            terminal = bool(transition['terminated'] or transition['reason'] in ['wall_budget', 'step_budget'])
            episode['terminal_for_learning'] = terminal
            episode['bootstrap_value'] = 0.0 if terminal else None
            if transition.get('handoff') is not None: episode['handoff'] = transition['handoff']
            episode['handoff_accepted'] = transition.get('handoff_accepted', False)
            episode['thinking_accepted'] = transition.get('thinking_accepted', False)
            if transition.get('mode_switch') is not None: episode['mode_switch'] = transition['mode_switch']
            return episode


def validate_group(episodes, group_size, *, algorithm='grpo'):
    """Validate on-policy data; only paired collection requires identical resets.

    GRPO retains its matched-scene contract. PPO can batch independently sampled
    tasks and states. Dedicated Interrupt fixtures keep their live-reset checks
    for either algorithm; this does not change that experiment's protocol.
    """
    if algorithm not in ('grpo', 'ppo'):
        raise ValueError('Unknown rollout validation algorithm')
    if not episodes or len(episodes) != group_size:
        raise ValueError('Incomplete group cannot train')
    roles = {episode.get('role', 'task') for episode in episodes}
    if len(roles) != 1:
        raise ValueError('Group mixed policy roles')
    if algorithm == 'ppo' and any(not isinstance(episode.get('interface_sha256'), str) or
                                  not episode['interface_sha256'] for episode in episodes):
        raise ValueError('PPO batch requires a policy interface identity')
    if any('interface_sha256' in episode for episode in episodes) and len({episode.get('interface_sha256') for episode in episodes}) != 1:
        raise ValueError('Group mixed policy interfaces')
    paired = algorithm == 'grpo' or roles == {'interrupt'}
    keys = ['split', 'policy_version']
    if paired:
        keys += ['task_id', 'fixture_sha256', 'fixture_id']
    for key in keys:
        if len({episode[key] for episode in episodes}) != 1:
            raise ValueError('Group mixed ' + key)
    for key in ['frozen_task_policy_version', 'frozen_thinking_policy_version', 'frozen_interrupt_policy_version']:
        if any(key in episode for episode in episodes) and len({episode.get(key) for episode in episodes}) != 1:
            raise ValueError('Group mixed ' + key)
    if paired and any('scenario_sha256' in episode for episode in episodes) and len({episode.get('scenario_sha256') for episode in episodes}) != 1:
        raise ValueError('Group mixed scenario setup')
    for episode in episodes:
        if not isinstance(episode.get('initial_observation'), dict):
            raise ValueError('Missing initial observation')
        # These fields are shared by the legacy worker and Agent HTTP API.
        # Do not manufacture legacy cache/version fields in HTTP observations.
        if any(key not in episode['initial_observation'] for key in
               ['dimension', 'position', 'health', 'food', 'inventory', 'time_of_day']):
            raise ValueError('Incomplete initial observation')
        if algorithm == 'ppo':
            if any(not isinstance(episode.get(key), str) or not episode[key]
                   for key in ['task_id', 'fixture_id', 'fixture_sha256']):
                raise ValueError('PPO rollout requires task and fixture provenance')
    def initial(episode):
        if episode.get('role') == 'interrupt':
            # Observed before mobs are released; usernames and entity network
            # IDs vary across isolated servers. The full private scene hash is
            # separately required to match, including all spawn positions.
            return {key: episode['initial_observation'][key] for key in
                    ['dimension', 'position', 'yaw', 'pitch', 'health', 'food',
                     'saturation', 'xp_level', 'xp_progress', 'inventory',
                     'inventory_items', 'equipment', 'held', 'effects', 'time_of_day']}
        observation = episode['initial_observation']
        # Compare the physical fields actually supplied by either backend,
        # including HTTP equipment/durability, without requiring a legacy cache.
        return {key: observation[key] for key in [
            'version', 'dimension', 'position', 'health', 'food', 'inventory', 'time_of_day', 'known_blocks',
            'inventory_slots', 'hotbar_slots', 'held_slot', 'cursor_item', 'nearby_entities',
            'inventory_items', 'equipment', 'empty_slots', 'held_item', 'held', 'offhand',
            'yaw', 'pitch', 'saturation', 'xp_level', 'xp_progress', 'effects',
        ] if key in observation}
    # observed_at fields are timestamps, not a part of the physical initial state.
    generated = paired and episodes[0]['task_id'].startswith('stage1-')
    if any(episode.get('role') == 'interrupt' for episode in episodes):
        if any(episode.get('role') != 'interrupt' or not episode.get('scenario_sha256')
               or episode.get('initial_state_verified') is not True for episode in episodes):
            raise ValueError('Interrupt group requires verified live resets and identical private scenes')
    def stable(value):
        if isinstance(value, dict): return {key: stable(item) for key, item in value.items() if key != 'observed_at' and not (key == 'id' and (value.get('username') or generated and value.get('category')))}
        if isinstance(value, list): return [stable(item) for item in value]
        return value
    if paired and any(stable(initial(episode)) != stable(initial(episodes[0])) for episode in episodes):
        raise ValueError('Group live initial states differ')
    for episode in episodes:
        if not math.isfinite(episode['reward']): raise ValueError('Nonfinite episode reward')
        if not episode.get('steps') or not (episode.get('terminated') or episode.get('truncated')):
            raise ValueError('Unfinished rollout')
        for step in episode['steps']:
            sample = step['sample']; n = len(sample['completion_ids'])
            if sample.get('scoring_pending') or sample.get('old_logprobs') is None:
                raise ValueError('Unscored completion cannot enter training')
            if sample['policy_version'] != episode['policy_version'] or not n or len(sample['old_logprobs']) != n or sample['completion_mask'] != [1]*n:
                raise ValueError('Invalid completion likelihoods or policy version')
            if not sample['prompt_ids'] or any(type(token) is not int or token < 0 for token in sample['prompt_ids'] + sample['completion_ids']):
                raise ValueError('Invalid token IDs')
            if any(not math.isfinite(value) for value in sample['old_logprobs']):
                raise ValueError('Nonfinite old likelihoods')
            if 'old_values' in sample:
                raise ValueError('Legacy token-level value buffer; recollect with decision-level values')
            if 'old_value' in sample and (type(sample['old_value']) not in (int, float) or not math.isfinite(sample['old_value'])):
                raise ValueError('Invalid decision-level value prediction')
            reference = sample.get('reference_logprobs')
            if reference is not None and (len(reference) != n or any(not math.isfinite(value) for value in reference)):
                raise ValueError('Invalid reference likelihoods')
