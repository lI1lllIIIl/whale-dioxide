"""Frozen reward-model I/O and role accounting; no model or PPO integration.

Environment progress is evidence and a pool limit. It is never added again to
the model's allocations. Missing external scores are an error, not zero reward.
"""
import copy
import math
import re

from harness.game_progress import reward_settings as progress_reward_settings


REWARD_VERSION = 'task-role-rewards-v2'
DEFAULT_CONFIG = dict(allocated_budget_per_minute=.01, unused_budget_per_minute=.01,
                      process_pool_fraction=.5, invalid_decision_penalty=.1)
END_KINDS = {'returned', 'budget_exhausted', 'death', 'world_completed', 'world_truncated', 'infrastructure_failure'}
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


def reward_input(episode_id, tasks, raw_progress_events, process_evidence, world_budget_seconds,
                 *, progress_rewards, config=None, scorer=None, thinking_decisions=None, goal=None, coordinates=None):
    """Build a reviewable whole-episode request for a future frozen scorer.

    process_evidence must come from recorded environment facts. Stable
    contribution_id identifies the same contribution across repeated views or
    transfers; the scorer chooses its semantic value, including zero.
    """
    _id(episode_id, 'episode ID')
    config = settings(config)
    if scorer is not None:
        scorer = scorer_identity(scorer)
    _number(world_budget_seconds, 'world budget', positive=True)
    progress_rewards = progress_reward_settings(progress_rewards)
    milestone_rewards = {**progress_rewards['milestone_rewards'], 'ender_pearl': progress_rewards['pearl_reward']}
    if not isinstance(milestone_rewards, dict) or not milestone_rewards:
        raise ValueError('A configured milestone reward table is required')
    for identifier, amount in milestone_rewards.items():
        _id(identifier, 'milestone ID')
        _number(amount, 'milestone reward', positive=True)
    if not isinstance(tasks, list) or (not tasks and thinking_decisions is None):
        raise ValueError('At least one ended task record is required')
    decisions = None
    if thinking_decisions is not None:
        if not isinstance(thinking_decisions, list) or not thinking_decisions:
            raise ValueError('Thinking scoring requires every retained accepted decision')
        decisions = {}
        for decision in thinking_decisions:
            identifier = _id(decision['decision_id'], 'Thinking decision ID')
            if identifier in decisions or decision.get('accepted') is not True:
                raise ValueError('Duplicate or unaccepted Thinking decision')
            if not isinstance(decision.get('invalid_reasons'), list):
                raise ValueError('Thinking decision must retain program validation results')
            decisions[identifier] = decision
    task_ids, assignment_ids = set(), set()
    for task in tasks:
        _id(task['task_id'], 'task ID')
        _id(task['assignment_id'], 'Thinking assignment ID')
        if task['task_id'] in task_ids or task['assignment_id'] in assignment_ids:
            raise ValueError('Duplicate task or Thinking assignment ID')
        task_ids.add(task['task_id']); assignment_ids.add(task['assignment_id'])
        budget_cost(task, world_budget_seconds, config)
        if decisions is not None and task_decision(task) is not None and task_decision(task) not in decisions:
            raise ValueError('Task assignment has no retained original Thinking decision')
        if decisions is not None and task.get('assigned_by_decision_id'):
            decision = decisions[task['assigned_by_decision_id']]
            if (task.get('assigned_by_mode') != 'thinking' or
                    decision.get('issued_task_id') != task['task_id'] or
                    decision.get('assignment_id') != task['assignment_id']):
                raise ValueError('Task budget requires its original direct Thinking assignment')
    if not isinstance(raw_progress_events, list) or not isinstance(process_evidence, list):
        raise ValueError('Progress and process evidence must be lists')
    milestones = {}
    for event in raw_progress_events:
        if not isinstance(event, dict):
            raise ValueError('Progress event must be an object')
        if event.get('kind') != 'milestone':
            continue  # Death/loss evidence stays raw; it is not a positive pool.
        identifier = event.get('id')
        if not isinstance(identifier, str) or identifier not in milestone_rewards or identifier in milestones:
            raise ValueError('Unknown or duplicate milestone evidence ID')
        amount = _number(event.get('weight'), 'observed milestone reward', positive=True)
        if amount != milestone_rewards[identifier]:
            raise ValueError('Observed milestone reward differs from configured reward')
        milestones[identifier] = amount
    evidence_ids = set()
    for evidence in process_evidence:
        _fields(evidence, ('evidence_id', 'contribution_id', 'task_id', 'source', 'fact'), 'process evidence', ('decision_id',))
        identifier = _id(evidence['evidence_id'], 'evidence ID')
        _id(evidence['contribution_id'], 'contribution ID')
        task_id = evidence['task_id']
        standalone = task_id is None and decisions is not None and evidence.get('decision_id') in decisions
        if identifier in evidence_ids or not (task_id in task_ids or standalone):
            raise ValueError('Duplicate evidence ID or unknown task ID')
        evidence_ids.add(identifier)
        if evidence['source'] not in ('observation', 'tool_result', 'progress_event'):
            raise ValueError('Process evidence must refer to an environment source')
        if not isinstance(evidence['fact'], dict) or not evidence['fact']:
            raise ValueError('Process evidence requires a recorded fact')
        owner = (decisions[evidence['decision_id']] if standalone else
                 next(task for task in tasks if task['task_id'] == task_id))
        if evidence not in owner.get('environment_evidence', []):
            raise ValueError('Evidence must match the task environment record')
    return dict(**({'coordinates':copy.deepcopy(coordinates)} if coordinates is not None else {}),
                schema_version=REWARD_VERSION, episode_id=episode_id,
                goal=copy.deepcopy(goal),
                thinking_decisions=copy.deepcopy(thinking_decisions),
                tasks=copy.deepcopy(tasks), raw_progress_events=copy.deepcopy(raw_progress_events),
                process_evidence=copy.deepcopy(process_evidence), milestone_rewards=milestone_rewards,
                progress_rewards=progress_rewards,
                available_milestones=milestones,
                process_pool=config['process_pool_fraction'] * min(progress_rewards['milestone_rewards'].values()),
                world_budget_seconds=world_budget_seconds, config=config, scorer=copy.deepcopy(scorer),
                scoring_status='pending')


def account_scores(request, scores):
    """Validate explicit external allocations, then expose separate role rewards.

    Each task must have an allocation even when the scorer assigns zero. A
    contribution can receive process credit only once across the episode, and
    cannot also appear among milestone contributions. The model must declare
    those references; semantic attribution remains the frozen scorer's job.
    """
    if not isinstance(request, dict) or request.get('schema_version') != REWARD_VERSION:
        raise ValueError('Unsupported reward input version')
    # Revalidate even requests loaded from disk; cached pool limits are not authoritative.
    canonical = reward_input(request['episode_id'], request['tasks'], request['raw_progress_events'],
        request['process_evidence'], request['world_budget_seconds'], config=request['config'],
        progress_rewards=request['progress_rewards'], scorer=request['scorer'],
        thinking_decisions=request.get('thinking_decisions'), goal=request.get('goal'), coordinates=request.get('coordinates'))
    if canonical != request:
        raise ValueError('Reward input has changed or contains untrusted derived fields')
    if request['scorer'] is None:
        raise ValueError('No external frozen reward model is configured; scores cannot be applied')
    _fields(scores, ('schema_version', 'episode_id', 'model', 'allocations'), 'reward model output')
    if scores['schema_version'] != REWARD_VERSION or scores['episode_id'] != request['episode_id']:
        raise ValueError('Reward model output belongs to another episode or interface')
    scorer_identity(scores['model'])
    if scores['model'] != request['scorer']:
        raise ValueError('Reward model differs from the pinned scorer')
    tasks = {task['task_id']: task for task in request['tasks']}
    decisions = request['thinking_decisions']
    decision_mode = decisions is not None
    owners = {d['decision_id']: d for d in decisions} if decision_mode else tasks
    owner_key = 'decision_id' if decision_mode else 'task_id'
    def evidence_owner(item):
        return (task_decision(tasks[item['task_id']]) if item['task_id'] is not None
                else item['decision_id']) if decision_mode else item['task_id']
    evidence = {item['evidence_id']: item for item in request['process_evidence']}
    allocations = scores['allocations']
    if not isinstance(allocations, list) or len(allocations) != len(owners):
        raise ValueError('Every retained decision/task requires an explicit external score')
    milestone_contributions = {item['contribution_id'] for item in request['process_evidence']
        if item['source'] == 'progress_event' and item['fact'].get('kind') == 'milestone'
        and item['fact'].get('id') in request['available_milestones']}
    seen, milestone_totals, process_used, milestone_used, results = set(), {}, set(), milestone_contributions, []
    allocated_contributions = set()
    process_total = 0.
    for allocation in allocations:
        _fields(allocation, (owner_key, 'milestones', 'process'), 'reward allocation')
        owner_id = allocation[owner_key]
        if not isinstance(owner_id, str) or owner_id not in owners or owner_id in seen:
            raise ValueError('Unknown or duplicate decision/task score')
        seen.add(owner_id)
        if not isinstance(allocation['milestones'], list) or not isinstance(allocation['process'], list):
            raise ValueError('Milestone and process allocations must be lists')
        milestone_score, process_score = 0., 0.
        allocated_milestones = set()
        for item in allocation['milestones']:
            _fields(item, ('id', 'score', 'evidence_ids'), 'milestone allocation')
            identifier = item['id']
            if not isinstance(identifier, str) or identifier not in request['available_milestones'] or identifier in allocated_milestones:
                raise ValueError('Unknown or duplicate task milestone ID')
            allocated_milestones.add(identifier)
            amount = _number(item['score'], 'milestone allocation')
            milestone_totals[identifier] = milestone_totals.get(identifier, 0.) + amount
            if milestone_totals[identifier] > request['available_milestones'][identifier]:
                raise ValueError('Milestone allocation exceeds its observed pool')
            refs = item['evidence_ids']
            if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in evidence for ref in refs):
                raise ValueError('Milestone allocation requires recorded evidence IDs')
            if len(set(refs)) != len(refs):
                raise ValueError('Duplicate milestone evidence reference')
            if any(evidence_owner(evidence[ref]) != owner_id for ref in refs):
                raise ValueError('Milestone evidence belongs to another decision/task')
            contributions = [evidence[ref]['contribution_id'] for ref in refs]
            if len(set(contributions)) != len(contributions) or amount > 0 and allocated_contributions.intersection(contributions):
                raise ValueError('Repeated contribution cannot receive milestone credit again')
            if amount > 0:
                allocated_contributions.update(contributions)
                milestone_used.update(contributions)
            milestone_score += amount
        for item in allocation['process']:
            _fields(item, ('evidence_id', 'score'), 'process allocation')
            identifier = item['evidence_id']
            if not isinstance(identifier, str) or identifier not in evidence or evidence_owner(evidence[identifier]) != owner_id:
                raise ValueError('Unknown process evidence ID or decision/task mapping')
            contribution = evidence[identifier]['contribution_id']
            amount = _number(item['score'], 'process allocation')
            if amount > 0 and contribution in process_used:
                raise ValueError('Repeated contribution cannot receive process credit again')
            if amount > 0: process_used.add(contribution)
            process_total += amount; process_score += amount
        value = milestone_score + process_score
        if decision_mode:
            assigned = [task for task in tasks.values() if task_decision(task) == owner_id]
            costs = [budget_cost(task, request['world_budget_seconds'], request['config']) for task in assigned
                     if task.get('assigned_by_decision_id') == owner_id]
            penalty = request['config']['invalid_decision_penalty'] if owners[owner_id]['invalid_reasons'] else 0.
            results.append(dict(decision_id=owner_id, task_ids=[task['task_id'] for task in assigned],
                assignment_ids=[task['assignment_id'] for task in assigned], outcome_score=value,
                thinking_reward=value-sum(cost['total_cost'] for cost in costs)-penalty,
                model_allocation=dict(milestones=milestone_score, process=process_score),
                budget_costs=costs, invalid_decision_penalty=penalty))
        else:
            cost = budget_cost(tasks[owner_id], request['world_budget_seconds'], request['config'])
            results.append(dict(task_id=owner_id, assignment_id=tasks[owner_id]['assignment_id'],
                outcome_score=value, task_terminal_reward=value, thinking_reward=value - cost['total_cost'],
                model_allocation=dict(milestones=milestone_score, process=process_score), budget_cost=cost))
    if process_total > request['process_pool']:
        raise ValueError('Episode process allocations exceed the shared pool')
    if process_used & milestone_used:
        raise ValueError('Milestone contributions cannot also receive process credit')
    return dict(schema_version=REWARD_VERSION, episode_id=request['episode_id'], scoring_status='scored',
                model=copy.deepcopy(scores['model']), config=copy.deepcopy(request['config']),
                process_pool=request['process_pool'], process_allocated=process_total,
                raw_progress_events=copy.deepcopy(request['raw_progress_events']),
                external_allocations=copy.deepcopy(allocations), role_rewards=results,
                training_integration='not_connected')
