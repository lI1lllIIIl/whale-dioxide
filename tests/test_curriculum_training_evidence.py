import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from curriculum.distill.build_native_sft import unfold_teacher_worlds
from curriculum.engine.evaluate import read_world_metrics


class CurriculumTrainingEvidenceTests(unittest.TestCase):
    def test_distillation_requires_actual_digging_and_a_verified_return(self):
        contract = json.dumps(dict(subgoal='Gather oak', success_conditions=[
            dict(kind='item', item='minecraft:oak_log', count=1)]))
        observed = dict(pos=[0, 30, 0], inventory={}, inventory_items=[], equipment={})
        finished = {**observed, 'inventory': {'oak_log': 1},
                    'inventory_items': [dict(name='oak_log', count=1, slot=0)]}

        def event(kind, **data):
            return dict(type=kind, data=data)

        def result(tool, turn, **data):
            return event('harness_tool_result', mode='task', turn=turn, result=dict(
                tool=tool, call_id=f'call-{turn}', status='succeeded', data=data))

        def boundary(turn, observation):
            return event('ppo_task_boundary', turn=turn, source='task', target='thinking', observation=observation)

        rows = [
            event('harness_transition', payload=contract, **{'from': 'thinking', 'to': 'task'}),
            event('game_tool_result', tool='observe', status='succeeded', data=dict(result=observed)),
            event('game_tool_result', tool='observe', status='succeeded', data=dict(result={**observed, 'pos': [3, 27, 0]})),
            result('switch_mode', 1, to='thinking'),
            boundary(1, observed),
            event('harness_model_request_world', mode='task', messages=[
                dict(role='user', content=json.dumps(dict(kind='observation', state=observed)))]),
            event('harness_model_response_world', mode='task', reply=dict(message=dict(tool_calls=[
                dict(id='call-2', function=dict(name='dig_staircase', arguments='{"direction":"east","steps":2}'))]))),
            result('dig_staircase', 2, result=dict(blocks_dug=3)),
            result('switch_mode', 3, to='thinking'),
            boundary(3, finished),
        ]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trace = root / '23-task/task-f01/events.jsonl'
            trace.parent.mkdir(parents=True)
            trace.write_text('\n'.join(map(json.dumps, rows)))
            samples = unfold_teacher_worlds(root, 'system', {'dig_staircase', 'switch_mode'})
        self.assertEqual([(r['meta']['tool'], r['meta']['teacher_call_id']) for r in samples],
                         [('dig_staircase', 'call-2'), ('switch_mode', 'call-3')])

    def test_eval_distinguishes_confirmed_zero_observed_deaths_and_missing_progress(self):
        with TemporaryDirectory() as temp:
            world = Path(temp)
            events = world / 'events.jsonl'
            events.write_text(json.dumps(dict(type='global_reward', data=dict(deaths=0))))
            self.assertIsNone(read_world_metrics(world, 1, 'normal')['deaths'])
            events.write_text(json.dumps(dict(type='global_reward', data=dict(deaths=5))))
            metrics = read_world_metrics(world, 1, 'normal')
            self.assertEqual((metrics['deaths'], metrics['death_count_source']), (5, 'events'))
            (world / 'ppo-final-progress.json').write_text(json.dumps(dict(deaths=0)))
            metrics = read_world_metrics(world, 1, 'normal')
            self.assertEqual((metrics['deaths'], metrics['death_count_source']), (0, 'final_progress'))
