"""Program-only rewards for complete saved Tasks; no reward-model dependency."""
import copy

from harness.game_progress import ADVANCEMENT_REWARD
from harness.task_conditions import assess_conditions

REWARD_VERSION = 'program-task-outcome-max-milestones-v1'
CONTINUATION_VERSION = 'task-post-handoff-advancements-v1'


def score_world(episodes, events, deaths, settings, progress_rewards, *, conditions_only=False):
    """Reuse native conditions and first-progress events, retaining action ownership."""
    result = copy.deepcopy(episodes)
    steps = {step['harness_turn']: (episode, step) for episode in result for step in episode['steps']}
    milestones, seen, last_tool = [], set(), None
    for line, event in enumerate(events, 1):
        if event['type'] == 'harness_tool_result':
            last_tool = (event['data']['mode'], event['data']['turn'], line)
        elif event['type'] == 'harness_transition':
            last_tool = None
        elif event['type'] == 'global_reward':
            for progress in event['data']['events']:
                if progress['kind'] != 'milestone' or progress['id'] in seen:
                    continue
                seen.add(progress['id'])
                record = dict(event_line=line, time=event['time'], progress=copy.deepcopy(progress),
                              task_id=None, decision_id=None, tool_result_line=None)
                if last_tool is not None and last_tool[0] == 'task' and last_tool[1] in steps:
                    episode, step = steps[last_tool[1]]
                    record.update(task_id=episode['task_id'], decision_id=step['decision_id'],
                                  tool_result_line=last_tool[2])
                milestones.append(record)
    for episode in result:
        task = episode['logical_task']
        initial = assess_conditions(task['success_conditions'], task['initial_observation'])
        final = assess_conditions(task['success_conditions'], task['final_observation'])
        success = settings['task_success_reward']*float(
            initial['state'] == 'unsatisfied' and final['state'] == 'satisfied')
        owned = [] if conditions_only else [m for m in milestones if m['task_id'] == episode['task_id']]
        for milestone in owned:
            identifier = milestone['progress']['id']
            milestone['reward'] = (progress_rewards['pearl_reward'] if identifier == 'ender_pearl'
                                   else ADVANCEMENT_REWARD)
        milestone_total = sum(m['reward'] for m in owned)
        task_deaths = {d['death']: d for d in deaths if d['responsibility'] == 'task'
                       and d.get('logical_task_id') == episode['logical_task_id']}
        for index, step in enumerate(episode['steps']):
            terminal = index == len(episode['steps'])-1
            eligible = [r for r in step['environment_results'] if r['status'] == 'succeeded'
                        and r['tool'] in settings['successful_tool_scope'] and not conditions_only]
            errors = sorted(set(step['invalid_reasons']) & set(settings['model_error_codes']))
            progress = [m for m in owned if m['decision_id'] == step['decision_id']]
            components = dict(milestone=sum(m['reward'] for m in progress),
                task_success_topup=max(0., success-milestone_total) if terminal else 0.,
                successful_tool=settings['successful_tool_reward']*len(eligible),
                model_error_penalty=settings['model_error_penalty'] if errors else 0.,
                task_death_penalty=settings['task_death_penalty']*len(task_deaths) if terminal else 0.)
            step['transition'].update(components=components, reward=components['milestone']+
                components['task_success_topup']+components['successful_tool']-
                components['model_error_penalty']-components['task_death_penalty'])
            step['reward_evidence'] = dict(milestones=progress, successful_tools=eligible,
                model_errors=errors, task_deaths=list(task_deaths.values()) if terminal else [],
                condition_assessments=dict(initial=initial, final=final) if terminal else None)
        episode.update(reward=sum(s['transition']['reward'] for s in episode['steps']),
            reward_status='scored', reward_mode=REWARD_VERSION, task_death_ids=sorted(task_deaths),
            program_outcome=dict(success=success, milestone_total=milestone_total,
                combined=max(success, milestone_total), initial_state=initial['state'], final_state=final['state']))
    return result, milestones
