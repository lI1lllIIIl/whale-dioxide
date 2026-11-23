import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from curriculum import load_course
from curriculum.armor import RECIPES, apply, objective
from curriculum.iron_pickaxe.learn_stage import thinking_episode
from curriculum.iron_pickaxe.task_prepare import harness_world_boundary


def stack(name, slot, count=1):
    return dict(name=name, count=count, slot=slot)


class ArmorCurriculumTests(unittest.TestCase):
    def test_four_distinct_pieces_can_be_worn_or_held(self):
        inventory = dict(items=[stack('diamond_helmet', 9), stack('diamond_leggings', 10),
                                stack('diamond_boots', 11), stack('iron_chestplate', 12)],
                         armor={'chest': stack('diamond_chestplate', 6)},
                         offhand=None)
        self.assertTrue(objective('diamond', inventory)['complete'])
        self.assertFalse(objective('iron', inventory)['complete'])
        inventory['armor']['chest'] = None
        inventory['items'].append(stack('diamond_helmet', 13))
        self.assertFalse(objective('diamond', inventory)['complete'])

    def test_missing_piece_and_acquisition_plans(self):
        with TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / 'starts.json').write_text(json.dumps({'checkpoints': [
                dict(tag='deep', seed=7, username='Explorer', source='shaft/world'),
            ]}))
            for name, material, raw in (('iron_armor', 'iron', 'iron_ingot'), ('diamond', 'diamond', 'diamond')):
                with self.subTest(course=name):
                    course = load_course(name, run_dir)
                    early = course.plan('22-thinking')
                    for world, (piece, cost) in zip(early, RECIPES.items(), strict=True):
                        self.assertEqual(world['starter_inventory'][raw], cost)
                        self.assertNotIn(f'{material}_{piece}', world['starter_inventory'])
                    late = course.plan('24-thinking')
                    self.assertEqual(len(late), 4)
                    self.assertEqual(late[2]['start'], 'restore')
                    self.assertEqual(late[2]['source'], str(run_dir / 'shaft/world'))
                    self.assertNotIn('starter_inventory', late[2])
                    self.assertEqual(late[3]['start'], 'fresh')

    def test_course_rewards_follow_the_thinking_assignment_and_record_task_evidence(self):
        def snapshot(turn, pieces, materials, complete=False):
            return dict(turn=turn, pieces=pieces, material_progress=materials, complete=complete)

        events = [
            ('rollout_objective', snapshot(None, ['helmet', 'leggings'], 16)),
            ('harness_transition', dict(turn=1, **{'from': 'thinking', 'to': 'task'})),
            ('rollout_objective', snapshot(2, ['helmet', 'leggings'], 20)),
            ('rollout_objective', snapshot(3, ['helmet', 'leggings', 'boots'], 20)),
            ('rollout_objective', snapshot(4, ['helmet', 'leggings'], 16)),
            ('rollout_objective', snapshot(5, ['helmet', 'leggings', 'boots'], 20)),
            ('rollout_objective', snapshot(6, list(RECIPES), 24, True)),
        ]
        with TemporaryDirectory() as temporary:
            world = Path(temporary)
            (world / 'events.jsonl').write_text(''.join(
                json.dumps(dict(type=kind, data=data, timestamp=f'2026-11-23T00:00:{index:02d}+00:00')) + '\n'
                for index, (kind, data) in enumerate(events)))
            task_steps = [dict(harness_turn=turn, decision_id=f'task-{turn}',
                               transition=dict(reward=.75, components=dict(milestone=1., task_death_penalty=.25)))
                          for turn in range(2, 7)]
            task = dict(steps=task_steps)
            apply(world, [task], 'task')
            self.assertEqual([step['transition']['reward'] for step in task_steps], [.75] * 5)
            evidence = json.loads((world / 'armor-reward.json').read_text())
            self.assertEqual([row['decision_id'] for row in evidence], ['task-2', 'task-3', 'task-6'])
            thinking = dict(steps=[dict(turn=1, issued_task_id='assignment', decision_id='thinking-1',
                                        transition=dict(reward=.9, components=dict(advancements=1.)))])
            apply(world, [thinking], 'thinking')
            self.assertAlmostEqual(thinking['reward'], 1. + 0.5 + 0.5 * 8 / 24 - .1)

    def test_incomplete_model_finish_is_an_episode_end(self):
        result = dict(reason='model_finished', cleanup_errors=[], objective=dict(complete=False))
        self.assertEqual(harness_world_boundary(result), ('model_finished', 'model_finished'))
        self.assertEqual(harness_world_boundary(dict(reason='world_completed', cleanup_errors=[])),
                         ('world_completed', 'world_completed'))
        self.assertEqual(harness_world_boundary(dict(reason='run_budget', cleanup_errors=[])),
                         ('world_time_budget', 'world_truncated'))

    def test_thinking_replay_keeps_the_assignment_that_completes_armor(self):
        progress = dict(deaths=0, actual_progress=dict(ready=True, completed_advancements=[]))
        obs = dict(kind='observation', state={}, global_progress=progress)
        events = [
            ('rollout_objective', dict(turn=None, pieces=['helmet', 'chestplate', 'leggings'],
                                       material_progress=24, complete=False)),
            ('harness_model_request', dict(turn=0, mode='thinking',
                                           messages=[dict(role='user', content=json.dumps(obs))])),
            ('harness_model_response_world', dict(mode='thinking', reply=dict(response_id='r1', message={}))),
            ('harness_transition', dict(turn=0, **{'from': 'thinking', 'to': 'task'})),
            ('ppo_task_lifecycle', dict(source='thinking', target='task', before=None,
                                        after=dict(task_id='t1', max_seconds=60, started_at=100))),
            ('rollout_objective', dict(turn=1, pieces=list(RECIPES), material_progress=24, complete=True)),
        ]
        with TemporaryDirectory() as temporary:
            world = Path(temporary)
            (world / 'events.jsonl').write_text(''.join(
                json.dumps(dict(type=kind, data=data, timestamp=f'2026-11-23T00:00:{index:02d}+00:00')) + '\n'
                for index, (kind, data) in enumerate(events)))
            (world / 'result.json').write_text(json.dumps(dict(reason='world_completed', cleanup_errors=[],
                finished_at_utc='2026-11-23T00:00:06+00:00')))
            (world / 'ppo-final-progress.json').write_text(json.dumps(progress))
            (world / 'thinking.accepted.jsonl').write_text(json.dumps(dict(response_id='r1', accepted_at_unix_ms=1)))
            (world / 'thinking.behavior.jsonl').write_text(json.dumps(dict(response_id='r1', completion_ids=[1])))
            episode = thinking_episode(world, 'interface', dict(goal='Full set of armor', episode_seconds=480), 1, 2)
            self.assertEqual([step['decision_id'] for step in episode['steps']], ['r1'])
            self.assertTrue(episode['terminated'])
            self.assertEqual(episode['bootstrap_value'], 0.)
            self.assertIsNone(episode['reward_cutoff_utc'])
            apply(world, [episode], 'thinking')
            self.assertEqual(episode['steps'][0]['transition']['components']['armor_objective'], 1.25)
            (world / 'result.json').write_text(json.dumps(dict(reason='model_finished', cleanup_errors=[],
                objective=dict(complete=False), finished_at_utc='2026-11-23T00:00:06+00:00')))
            episode = thinking_episode(world, 'interface', dict(goal='Full set of armor', episode_seconds=480), 1, 2)
            self.assertFalse(episode['course_success'])
            self.assertTrue(episode['terminated'])
            self.assertEqual(episode['logical_tasks'][0]['end_kind'], 'model_finished')
            self.assertEqual(episode['bootstrap_value'], 0.)
            events += [
                ('harness_model_request', dict(turn=2, mode='thinking',
                                               messages=[dict(role='user', content=json.dumps(obs))])),
                ('harness_model_response_world', dict(mode='thinking', reply=dict(response_id='r2', message={}))),
            ]
            (world / 'events.jsonl').write_text(''.join(
                json.dumps(dict(type=kind, data=data, timestamp=f'2026-11-23T00:00:{index:02d}+00:00')) + '\n'
                for index, (kind, data) in enumerate(events)))
            (world / 'result.json').write_text(json.dumps(dict(reason='run_budget', cleanup_errors=[],
                finished_at_utc='2026-11-23T00:00:09+00:00')))
            with (world / 'thinking.accepted.jsonl').open('a') as stream:
                stream.write('\n' + json.dumps(dict(response_id='r2', accepted_at_unix_ms=2)))
            with (world / 'thinking.behavior.jsonl').open('a') as stream:
                stream.write('\n' + json.dumps(dict(response_id='r2', completion_ids=[2], prompt_ids=[3])))
            episode = thinking_episode(world, 'interface', dict(goal='Full set of armor', episode_seconds=480), 1, 2)
            self.assertFalse(episode['course_success'])
            self.assertTrue(episode['truncated'])
            self.assertEqual(episode['bootstrap_prompt_ids'], [3])
            self.assertEqual([step['decision_id'] for step in episode['steps']], ['r1'])
