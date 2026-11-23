"""Attribute course objective gains to retained on-policy decisions."""
from datetime import datetime
import json


def score_objective(world, episodes, role, cutoff, objective, gain):
    """Credit Thinking and retain the observed course gains in Task evidence."""
    steps = [step for episode in episodes for step in episode['steps']]
    turn_key = 'harness_turn' if role == 'task' else 'turn'
    owners = {step[turn_key]: step for step in steps}
    component = f'{objective}_objective'
    active = None
    initialized = False
    evidence = []
    with (world / 'events.jsonl').open() as stream:
        for line in stream:
            event = json.loads(line)
            if cutoff is not None and datetime.fromisoformat(event['timestamp']).timestamp() >= cutoff:
                break
            kind, data = event['type'], event['data']
            if role == 'thinking' and kind == 'harness_transition':
                if data['from'] == 'thinking' and data['to'] == 'task':
                    step = owners.get(data['turn'])
                    active = step if step is not None and step.get('issued_task_id') else None
                elif data['to'] == 'thinking':
                    active = None
            if kind != 'rollout_objective':
                continue
            turn = data['turn']
            if turn is None:
                gain(data)
                initialized = True
                continue
            if not initialized:
                raise ValueError(f'Missing initial {objective} evidence in {world}')
            reward, details = gain(data)
            if reward:
                step = owners.get(turn)
                if role == 'thinking' and step is None:
                    step = active
                if role == 'thinking' and step is not None:
                    components = step['transition']['components']
                    components[component] = components.get(component, 0.) + reward
                evidence.append(dict(turn=turn, **details, reward=reward,
                                     decision_id=None if step is None else step['decision_id']))

    if not initialized:
        raise ValueError(f'Missing initial {objective} evidence in {world}')
    if role == 'thinking':
        for step in steps:
            transition = step['transition']
            components = transition['components']
            transition['reward'] += components.get(component, 0.) - components.pop('advancements', 0.)
        for episode in episodes:
            episode['reward'] = sum(step['transition']['reward'] for step in episode['steps'])
    (world / f'{objective}-reward.json').write_text(json.dumps(evidence, indent=2) + '\n')
