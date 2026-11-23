"""Thinking segment selection and frozen external scoring.

The retained prefix is the reward unit, including pure Thinking tails when no
Task was affected. Excluded collection tails never enter the scorer or PPO.
"""
import copy

from harness.runner import Mode
from harness.game_progress import ADVANCEMENT_MODE, ADVANCEMENT_REWARD, is_game_advancement
from training.task_rewards import account_scores, decision_accounting, decision_costs, net_reward, reward_input, scorer_identity, settings
from training.reward_evidence import episode_states, recorded_progress


THINKING_SEGMENT_VERSION = 'thinking-task-prefix-v1'


class NoTrainablePrefix(ValueError):
    pass


def require_scorer(scorer):
    """Require async score(request) and a trusted frozen scorer identity."""
    if scorer is None:
        raise ValueError('No frozen Thinking reward scorer is connected; configure Step 3 before training')
    identity = scorer_identity(getattr(scorer, 'identity', None))
    if not callable(getattr(scorer, 'score', None)):
        raise ValueError('Thinking scorer needs score(request)')
    return identity


def configured_scorer(config):
    """Preflight before policy loading/world creation; no remote request here."""
    if config['role'] == 'survival-thinking' and config.get('thinking_reward_source') != ADVANCEMENT_MODE:
        from training.reward_scorer import FrozenRewardScorer
        return FrozenRewardScorer(config.get('thinking_reward_model'))
    return None


def score_behavior_samples(collector):
    """Fill original behavior statistics after play, with every role frozen."""
    if collector.behavior_versions != {m.value: p.version for m, p in collector.policies.items()}:
        raise ValueError('Thinking collection behavior versions changed before scoring')
    for step in collector.thinking_steps:
        if step.get('accepted') and step['sample'].get('scoring_pending'):
            collector.policies[Mode.THINKING].score_sample(step['sample'])


def retained_episode(collector, *, collection_reason):
    prefix = collector.valid_prefix
    if prefix is None:
        raise NoTrainablePrefix('No trainable Thinking data: no eligible accepted decisions before collection stopped')
    original = {step['decision_id']: step for step in collector.thinking_steps if step.get('accepted')}
    steps = copy.deepcopy(prefix['steps'])
    for index, step in enumerate(steps):
        # Prefix snapshots precede deferred scoring; use the same original
        # tokens and their now-complete, unchanged behavior statistics.
        step['sample'] = copy.deepcopy(original[step['decision_id']]['sample'])
        step['environment_transition'] = copy.deepcopy(step['transition'])
        step.pop('_reward_before', None)
        step['transition'].update(reward=None, components={},
            terminated=index == len(steps)-1, truncated=False)
    retained_ids = {step['decision_id'] for step in steps}
    episode = dict(role='survival-thinking', episode_id=collector.world_episode_id,
        task_id=collector.goal, fixture_id=collector.world_id, fixture_sha256=collector.world_id,
        split='train', policy_version=collector.behavior_versions['thinking'],
        interface_sha256=collector.interface_sha256, coordinates=copy.deepcopy(collector.fragment['coordinates']), steps=steps, reward=None,
        initial_observation=copy.deepcopy(steps[0]['observation_before']),
        final_observation=copy.deepcopy(prefix['final_observation']),
        final_boundary_progress=copy.deepcopy(prefix.get('final_boundary_progress')),
        logical_tasks=copy.deepcopy(prefix['logical_tasks']),
        raw_progress_events=copy.deepcopy(prefix['raw_progress_events']),
        decision_evidence=copy.deepcopy(prefix['decision_evidence']),
        reward_mode='external_thinking_decisions', external_reward_status='pending',
        terminated=True, truncated=False, terminal_for_learning=True, bootstrap_value=0.,
        success=steps[-1]['environment_transition'].get('success', False),
        reason=prefix.get('reason', 'retained_task_prefix'), game_seconds=prefix['game_seconds'],
        selection=dict(version=THINKING_SEGMENT_VERSION, collection_reason=collection_reason,
            final_task_id=prefix['final_task_id'], retained_decision_ids=[s['decision_id'] for s in steps],
            excluded_decision_ids=[s['decision_id'] for s in collector.thinking_steps
                                   if s['decision_id'] not in retained_ids]))
    episode.update({'frozen_'+name+'_policy_version': version
                    for name, version in collector.behavior_versions.items() if name != 'thinking'})
    return episode


def scoring_request(episode, config, scorer):
    identity = require_scorer(scorer)
    return reward_input(episode['episode_id'], episode['logical_tasks'], episode['raw_progress_events'],
        config['episode_seconds'], progress_rewards=config['progress_rewards'], states=episode_states(episode),
        config=config['task_reward_accounting'], scorer=identity, thinking_decisions=episode['steps'], goal=episode['task_id'])


def apply_advancement_rewards(episode, config):
    """Pay each first observed game advancement to its retained Thinking interval."""
    states = [recorded_progress(step) for step in episode['steps']] + [episode['final_boundary_progress']]
    completed = []
    for index, state in enumerate(states):
        if not state or state.get('advancements_ready') is not True or not isinstance(state.get('completed_advancements'), list):
            raise ValueError(f'Missing native advancement history at Thinking boundary {index}')
        completed.append({item for item in state['completed_advancements'] if is_game_advancement(item)})
    cost_config = settings(config.get('task_reward_accounting'))
    decisions, tasks, deaths = decision_accounting(episode['logical_tasks'], episode['raw_progress_events'],
        config['episode_seconds'], episode['steps'], cost_config)
    request = dict(task_costs=tasks, deaths=deaths, config=cost_config)
    seen = completed[0].copy()
    rows = []
    for index, (step, after) in enumerate(zip(episode['steps'], completed[1:])):
        earned = sorted(after - seen)
        seen.update(earned)
        costs = decision_costs(request, decisions[index])
        progress = len(earned) * ADVANCEMENT_REWARD
        reward = net_reward(progress, costs)
        step['transition'].update(reward=reward, components=dict(advancements=progress, reasoning_cost=costs['reasoning_cost'],
            budget_cost=sum(item['total_cost'] for item in costs['budget_costs']),
            invalid_decision_penalty=costs['invalid_decision_penalty'], death_penalty=costs['death_penalty']))
        rows.append(dict(interval_index=index, decision_id=step['decision_id'], earned_advancements=earned,
            outcome_score=progress, thinking_reward=reward, **costs))
    episode.update(reward_mode=ADVANCEMENT_MODE, reward_status='scored', external_reward_status='not_used',
        reward=sum(row['thinking_reward'] for row in rows),
        reward_accounting=dict(source=ADVANCEMENT_MODE, advancement_reward=ADVANCEMENT_REWARD, config=cost_config, role_rewards=rows))
    return episode


async def score_retained_episode(episode, config, scorer, directory, write):
    if config.get('thinking_reward_source') == ADVANCEMENT_MODE:
        apply_advancement_rewards(episode, config)
    else:
        request = scoring_request(episode, config, scorer)
        write(directory/'reward-input.json', request)
        try:
            scores = await scorer.score(copy.deepcopy(request))
        except BaseException as error:
            write(directory/'reward-error.json', dict(error=str(error), error_kind=getattr(error, 'code', 'external_scorer_error')))
            raise
        finally:
            if getattr(scorer, 'last_audit', None) is not None:
                write(directory/'reward-scorer-audit.json', scorer.last_audit)
        write(directory/'reward-output.json', scores)
        apply_scores(episode, request, scores)
    write(directory/'reward-accounting.json', episode['reward_accounting'])


def apply_scores(episode, request, scores):
    """No fallback, implicit zeros, environment-reward addition, or sample drops."""
    if episode.get('external_reward_status') != 'pending':
        raise ValueError('Thinking rewards can only be applied once')
    if (request['episode_id'] != episode['episode_id'] or
            [d['decision_id'] for d in request['thinking_decisions']] !=
            [s['decision_id'] for s in episode['steps']]):
        raise ValueError('Thinking score request does not match the retained decisions')
    accounting = account_scores(request, scores)
    by_id = {item['decision_id']: item for item in accounting['role_rewards']}
    for step in episode['steps']:
        reward = by_id[step['decision_id']]
        step['transition'].update(reward=reward['thinking_reward'], components=dict(
            external_outcome=reward['outcome_score'], reasoning_cost=reward['reasoning_cost'],
            budget_cost=sum(item['total_cost'] for item in reward['budget_costs']),
            invalid_decision_penalty=reward['invalid_decision_penalty'], death_penalty=reward['death_penalty']))
    episode.update(reward=sum(s['transition']['reward'] for s in episode['steps']),
                   external_reward_status='scored')
    accounting['training_integration'] = THINKING_SEGMENT_VERSION
    episode['reward_accounting'] = accounting
    return episode
