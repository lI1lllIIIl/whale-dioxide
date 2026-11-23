"""Frozen reward-model I/O and role accounting; no model or PPO integration.

Environment progress is evidence and a pool limit. It is never added again to
the model's allocations. Missing external scores are an error, not zero reward.
"""
import copy
import math
import re

from harness.game_progress import ADVANCEMENT_ALIASES, ADVANCEMENT_REWARD, is_game_advancement, reward_settings as progress_reward_settings


REWARD_VERSION = 'thinking-boundary-rewards-v3'
REASONING_TOKEN_COST = .00001
DEFAULT_CONFIG = dict(reasoning_token_cost=REASONING_TOKEN_COST, allocated_budget_per_minute=.01, unused_budget_per_minute=.01,
                      process_pool_fraction=.5, invalid_decision_penalty=.1)
END_KINDS = {'returned', 'budget_exhausted', 'death', 'world_completed', 'model_finished', 'world_truncated', 'infrastructure_failure'}
ZERO_COST_END_KINDS = {'world_truncated', 'infrastructure_failure'}


def _fields(value, required, name, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value) <= set(required) | set(optional):
        raise ValueError('Invalid fields in ' + name)


def _number(value, name, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or positive and value == 0:
        raise ValueError('Invalid ' + name)
    return value


def _id(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Invalid ' + name)
    return value


def scorer_identity(value):
    """Validate trusted client configuration, never service/model declarations.

    Legacy offline scorer fixtures retain their checkpoint identity. API
    providers have no invented local checkpoint hash; an unknown remote model
    version is recorded explicitly as null.
    """
    base = ('id', 'frozen', 'checkpoint_sha256')
    if isinstance(value, dict) and set(value) == set(base):
        _id(value['id'], 'reward model ID')
        if value['frozen'] is not True or not isinstance(value['checkpoint_sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', value['checkpoint_sha256']):
            raise ValueError('Pin an explicitly frozen reward model checkpoint')
    else:
        fields = ('id', 'frozen', 'kind', 'provider', 'model', 'model_version', 'protocol',
                  'prompt_sha256', 'parameters', 'token_counting', 'endpoint')
        _fields(value, fields, 'configured reward model', ('checkpoint_sha256',))
        for key in ('id', 'provider', 'model', 'protocol', 'endpoint'):
            _id(value[key], 'reward model ' + key)
        if value['frozen'] is not True or value['kind'] not in ('api', 'local_service'):
            raise ValueError('An explicitly frozen API or local-service scorer is required')
        if value['model_version'] is not None: _id(value['model_version'], 'reward model version')
        if not isinstance(value['prompt_sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', value['prompt_sha256']):
            raise ValueError('Reward prompt hash is required')
        if not isinstance(value['parameters'], dict) or not isinstance(value['token_counting'], dict):
            raise ValueError('Reward parameters and token counting identity are required')
        if value['kind'] == 'local_service':
            if not isinstance(value.get('checkpoint_sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', value['checkpoint_sha256']):
                raise ValueError('A local-service checkpoint SHA-256 is required')
        elif 'checkpoint_sha256' in value:
            raise ValueError('API provenance cannot claim a local checkpoint SHA-256')
    return copy.deepcopy(value)


def task_decision(task):
    """Credit may originate in an Interrupt; only direct assignments buy time."""
    return task.get('assigned_by_decision_id') or task.get('origin_thinking_decision_id')


def settings(config=None):
    config = {} if config is None else config
    _fields(config, (), 'reward settings', DEFAULT_CONFIG)
    result = {**DEFAULT_CONFIG, **config}
    for name, value in result.items():
        _number(value, name)
    if result['process_pool_fraction'] > .5:
        raise ValueError('Process pool cannot exceed half the smallest positive milestone')
    return result


def budget_cost(task, world_budget_seconds, config=None):
    """Use accepted limits and the existing optimization-paused game clock."""
    config = settings(config)
    horizon = _number(world_budget_seconds, 'world budget', positive=True)
    budget = _number(task['max_seconds'], 'accepted task budget', positive=True)
    elapsed = _number(task['elapsed_game_seconds'], 'elapsed task time')
    end_kind = task['end_kind']
    if end_kind not in END_KINDS:
        raise ValueError('Task must have an explicit supported end kind')
    if type(task.get('normal_return')) is not bool:
        raise ValueError('Task must record whether its return was normal and voluntary')
    unused = max(budget - elapsed, 0) if end_kind == 'returned' and task.get('normal_return') is True else 0.
    waived = end_kind in ZERO_COST_END_KINDS
    allocated_cost = 0. if waived else config['allocated_budget_per_minute'] * budget / 60
    unused_cost = 0. if waived else config['unused_budget_per_minute'] * unused / 60
    return dict(accepted_budget_seconds=budget, elapsed_game_seconds=elapsed,
                unused_budget_seconds=unused, world_budget_seconds=horizon,
                allocated_budget_cost=allocated_cost, unused_budget_cost=unused_cost,
                total_cost=allocated_cost + unused_cost, waived=waived,
                config=copy.deepcopy(config))



def earned_milestone_pools(states, rewards):
    """Only newly attained, boundary-confirmed milestones open a positive pool."""
    advancement_ids = {name: identifier for identifier, name in ADVANCEMENT_ALIASES.items()}
    initial=states[0] if states and isinstance(states[0],dict) else {}
    baseline=initial.get('completed_milestones')
    initial_adv=initial.get('completed_advancements') if initial.get('advancements_ready') is True else None
    available={}
    for name,amount in rewards.items():
        advancement = name if is_game_advancement(name) else advancement_ids.get(name)
        # Absence must itself be known. Missing historical facts are never zero.
        if not isinstance(baseline,list) or advancement and not isinstance(initial_adv,list):continue
        if name in baseline or advancement and advancement in initial_adv:continue
        for state in states[1:]:
            completed=state.get('completed_milestones')
            actual=state.get('completed_advancements') if state.get('advancements_ready') is True else None
            if (isinstance(completed,list) and name in completed or
                    advancement and isinstance(actual,list) and advancement in actual):
                available[name]=amount;break
    return available

def reasoning_token_count(sample):
    """Count sampled tokens inside the pinned Qwen3.5 native thinking prefix.

    Use stored token IDs so rescoring an existing rollout needs no model or
    re-tokenization. The template's single newline before </think> is free.
    """
    # Qwen3.5 tokenizer: <think>, newline; </think>; end-of-text and end-of-turn.
    if sample.get('prompt_ids', [])[-2:] != [248068, 198]:
        return 0
    ids = sample['completion_ids']
    for index, token in enumerate(ids):
        if token == 248069:
            return index - int(index > 0 and ids[index - 1] == 198)
        if token in (248044, 248046):
            return index
    return len(ids)


def decision_accounting(tasks, raw_progress_events, world_budget_seconds, thinking_decisions, config):
    if not isinstance(thinking_decisions, list) or not thinking_decisions:
        raise ValueError('Thinking scoring requires every retained accepted decision')
    owners = set()
    decisions = []
    for decision in thinking_decisions:
        identifier = _id(decision['decision_id'], 'Thinking decision ID')
        if identifier in owners or decision.get('accepted') is not True:
            raise ValueError('Duplicate or unaccepted Thinking decision')
        if not isinstance(decision.get('invalid_reasons'), list):
            raise ValueError('Thinking decision must retain program validation results')
        owners.add(identifier)
        row = {key: copy.deepcopy(decision.get(key)) for key in
               ('decision_id', 'accepted', 'invalid_reasons', 'issued_task_id', 'assignment_id')}
        row['reasoning_tokens'] = reasoning_token_count(decision.get('sample', {}))
        decisions.append(row)
    costs, task_ids, assignments = [], set(), set()
    for task in tasks:
        if task['task_id'] in task_ids or task['assignment_id'] in assignments:
            raise ValueError('Duplicate task or Thinking assignment ID')
        task_ids.add(task['task_id']); assignments.add(task['assignment_id'])
        owner = task_decision(task)
        if owner is not None and owner not in owners:
            raise ValueError('Task assignment has no retained original Thinking decision')
        if task.get('assigned_by_decision_id'):
            decision = next(d for d in decisions if d['decision_id'] == owner)
            if (task.get('assigned_by_mode') != 'thinking' or decision['issued_task_id'] != task['task_id']
                    or decision['assignment_id'] != task['assignment_id']):
                raise ValueError('Task budget requires its original direct Thinking assignment')
        costs.append(dict(task_id=task['task_id'], assignment_id=task['assignment_id'], decision_id=owner,
            direct=bool(task.get('assigned_by_decision_id')), cost=budget_cost(task, world_budget_seconds, config)))
    deaths, seen = [], set()
    for event in raw_progress_events:
        if event.get('kind') != 'death' or event.get('component') != 'base': continue
        # GameProgress assigns a world-unique monotonically increasing death ID.
        identifier = event.get('death')
        if type(identifier) is not int or identifier < 1:
            raise ValueError('Base death requires a recorded death ID')
        if identifier in seen: continue
        seen.add(identifier)
        owner = event['thinking_decision_id']
        if owner is None:continue # Explicit predecision death, established by the collector.
        if owner not in owners:
            raise ValueError('Death owner has no retained Thinking decision')
        deaths.append(dict(death=identifier, decision_id=owner, penalty=.05))
    return decisions, costs, deaths


def reward_input(episode_id, tasks, raw_progress_events, world_budget_seconds,
                 *, progress_rewards, states, thinking_decisions, config=None, scorer=None, goal=None):
    """Program accounting plus the state-only model view. No contribution protocol."""
    _id(episode_id, 'episode ID')
    config = settings(config)
    _number(world_budget_seconds, 'world budget', positive=True)
    progress_rewards = progress_reward_settings(progress_rewards)
    decisions, costs, deaths = decision_accounting(tasks, raw_progress_events, world_budget_seconds, thinking_decisions, config)
    if not isinstance(states, list) or len(states) != len(decisions)+1:
        raise ValueError('N decisions require N+1 boundary states')
    milestones = {**progress_rewards['milestone_rewards'], 'ender_pearl': progress_rewards['pearl_reward']}
    for state in states:
        for identifier in state.get('completed_advancements') or []:
            if is_game_advancement(identifier):
                milestones[ADVANCEMENT_ALIASES.get(identifier, identifier)] = ADVANCEMENT_REWARD
    return dict(schema_version=REWARD_VERSION, episode_id=episode_id, goal=copy.deepcopy(goal),
        states=copy.deepcopy(states), intervals=[dict(index=i, before=i, after=i+1) for i in range(len(decisions))],
        thinking_decisions=decisions, task_costs=costs, deaths=deaths,
        milestone_rewards=milestones, available_milestones=earned_milestone_pools(states,milestones),
        process_pool=config['process_pool_fraction']*ADVANCEMENT_REWARD,
        config=config, scorer=scorer_identity(scorer) if scorer is not None else None)


def decision_costs(request, decision):
    owner = decision['decision_id']
    assigned = [task for task in request['task_costs'] if task['decision_id'] == owner]
    deaths = [event for event in request['deaths'] if event['decision_id'] == owner]
    tokens = decision.get('reasoning_tokens', 0)  # Archived requests predate token accounting.
    return dict(reasoning_tokens=tokens, reasoning_cost=tokens * request['config'].get('reasoning_token_cost', 0.),
                task_ids=[task['task_id'] for task in assigned],
                assignment_ids=[task['assignment_id'] for task in assigned],
                budget_costs=[task['cost'] for task in assigned if task['direct']],
                invalid_decision_penalty=request['config']['invalid_decision_penalty'] if decision['invalid_reasons'] else 0.,
                death_penalty=sum(event['penalty'] for event in deaths), deaths=copy.deepcopy(deaths))


def net_reward(outcome, costs):
    return (outcome - sum(item['total_cost'] for item in costs['budget_costs'])
            - costs['invalid_decision_penalty'] - costs['death_penalty'] - costs['reasoning_cost'])


def account_scores(request, scores):
    """Map exactly one nonnegative interval allocation to each accepted decision."""
    if not isinstance(request, dict) or request.get('schema_version') != REWARD_VERSION:
        raise ValueError('Unsupported reward input version')
    if request['scorer'] is None: raise ValueError('No external frozen reward model is configured')
    _fields(scores, ('schema_version', 'episode_id', 'model', 'allocations'), 'reward model output')
    if scores['schema_version'] != REWARD_VERSION or scores['episode_id'] != request['episode_id']:
        raise ValueError('Reward model output belongs to another episode or interface')
    if scorer_identity(scores['model']) != request['scorer']:
        raise ValueError('Reward model differs from the pinned scorer')
    if request['available_milestones'] != earned_milestone_pools(request['states'],request['milestone_rewards']):
        raise ValueError('Milestone pools differ from boundary-confirmed new achievements')
    decisions = request['thinking_decisions']
    allocations = scores['allocations']
    if not isinstance(allocations, list) or len(allocations) != len(decisions):
        raise ValueError('Every retained decision requires an explicit external score')
    seen, totals, process_total, results = set(), {}, 0., []
    for allocation in allocations:
        _fields(allocation, ('interval_index', 'milestones', 'process'), 'reward allocation')
        index = allocation['interval_index']
        if type(index) is not int or not 0 <= index < len(decisions) or index in seen:
            raise ValueError('Unknown or duplicate interval index')
        seen.add(index)
        if not isinstance(allocation['milestones'], list): raise ValueError('Milestones must be a list')
        milestone_score, allocated = 0., set()
        for item in allocation['milestones']:
            _fields(item, ('id', 'score'), 'milestone allocation')
            identifier = item['id']
            if not isinstance(identifier, str) or identifier not in request['available_milestones'] or identifier in allocated:
                raise ValueError('Unknown or duplicate milestone ID')
            allocated.add(identifier)
            amount = _number(item['score'], 'milestone allocation')
            totals[identifier] = totals.get(identifier, 0.)+amount
            if totals[identifier] > request['available_milestones'][identifier]:
                raise ValueError('Milestone allocation exceeds its shared pool')
            milestone_score += amount
        process = _number(allocation['process'], 'process allocation')
        process_total += process
        decision = decisions[index]
        costs = decision_costs(request, decision)
        value = milestone_score+process
        results.append(dict(decision_id=decision['decision_id'], interval_index=index, **costs,
            outcome_score=value, thinking_reward=net_reward(value, costs),
            model_allocation=dict(milestones=milestone_score, process=process)))
    if process_total > request['process_pool']: raise ValueError('Episode process allocations exceed the shared pool')
    return dict(schema_version=REWARD_VERSION, episode_id=request['episode_id'], scoring_status='scored',
        model=copy.deepcopy(scores['model']), config=copy.deepcopy(request['config']),
        process_pool=request['process_pool'], process_allocated=process_total,
        external_allocations=copy.deepcopy(allocations), role_rewards=sorted(results, key=lambda item:item['interval_index']),
        training_integration='not_connected')
