"""Tests for the unified curriculum registry, food course, and progression manager."""
import json
from pathlib import Path
import tempfile
import unittest

from curriculum import (
    ALL_SCENARIO_NAMES,
    BLIND_SEEDS,
    COURSE_NAMES,
    get_spec,
    list_specs,
    load_course,
    validate_no_blind_seed_leak,
)
from curriculum.food.course import apply as apply_food, objective as food_objective
from curriculum.manager import (
    DEFAULT_STAGES,
    build_run_command,
    plan_course,
    resolve_stage_outputs,
    run_pipeline,
    seed_parents,
)


class CurriculumManagerTests(unittest.TestCase):
    def test_registry_covers_all_courses_and_standalone_backends(self):
        for name in ('iron_pickaxe', 'food', 'iron_armor', 'diamond', 'navigation'):
            self.assertIn(name, COURSE_NAMES)
            self.assertEqual(get_spec(name).backend, 'cycle')
        self.assertIn('interrupt_combat', ALL_SCENARIO_NAMES)
        self.assertEqual(get_spec('interrupt_combat').backend, 'interrupt_grpo')
        self.assertIn('survival_alternating', ALL_SCENARIO_NAMES)
        self.assertEqual(get_spec('survival_alternating').backend, 'alternating')
        self.assertGreaterEqual(len(list_specs(backend='cycle')), 5)

    def test_blind_seed_guard_rejects_eval_seeds(self):
        sample_blind = next(iter(BLIND_SEEDS))
        with self.assertRaises(ValueError):
            validate_no_blind_seed_leak([{'seed': sample_blind}])
        validate_no_blind_seed_leak([{'seed': 20269999}])

    def test_food_course_plan_objective_and_reward_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            course = load_course('food', root)
            self.assertEqual(course.metric, 'food_supply')
            for st in DEFAULT_STAGES:
                worlds = course.plan(st)
                self.assertEqual(len(worlds), 4)
                validate_no_blind_seed_leak(worlds)

            # Objective progression check
            obj0 = food_objective({'items': [{'name': 'beef', 'count': 4}]}, {'food': 12})
            self.assertFalse(obj0['complete'])
            self.assertEqual((obj0['raw_meat'], obj0['ready_food'], obj0['food_level']), (4, 0, 12))
            obj1 = food_objective({'items': [{'name': 'cooked_beef', 'count': 6}]}, {'food': 18})
            self.assertTrue(obj1['complete'])

            # Reward attribution via score_objective
            world = root / 'world-food'
            world.mkdir()
            events = [
                {'timestamp': '2026-11-23T00:00:01+00:00', 'type': 'rollout_objective',
                 'data': {'turn': None, 'raw_meat': 0, 'ready_food': 0, 'food_level': 12, 'complete': False}},
                {'timestamp': '2026-11-23T00:00:05+00:00', 'type': 'rollout_objective',
                 'data': {'turn': 1, 'raw_meat': 4, 'ready_food': 0, 'food_level': 12, 'complete': False}},
                {'timestamp': '2026-11-23T00:00:10+00:00', 'type': 'rollout_objective',
                 'data': {'turn': 2, 'raw_meat': 0, 'ready_food': 6, 'food_level': 18, 'complete': True}},
            ]
            (world / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events) + '\n')
            episodes = [{'reward': 0.0, 'steps': [
                {'decision_id': 'd1', 'harness_turn': 1, 'transition': {'reward': 0.1, 'components': {'successful_tool': 0.1}}},
                {'decision_id': 'd2', 'harness_turn': 2, 'transition': {'reward': 0.0, 'components': {}}},
            ]}]
            apply_food(world, episodes, 'task', cutoff=None)
            self.assertGreater(episodes[0]['steps'][0]['transition']['components']['food_objective'], 0.0)
            self.assertGreater(episodes[0]['steps'][1]['transition']['components']['food_objective'], 1.0)
            self.assertNotIn('successful_tool', episodes[0]['steps'][0]['transition']['components'])
            self.assertTrue((world / 'food-reward.json').is_file())

    def test_all_cycle_courses_plan_cleanly_without_blind_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('food', 'iron_armor', 'diamond', 'navigation'):
                info = plan_course(name, root)
                self.assertEqual(info['course'], name)
                self.assertEqual(set(info['stages'].keys()), set(DEFAULT_STAGES))

    def test_pipeline_dry_run_and_checkpoint_handoff_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Test dry-run of a multi-course progression schedule
            sched = root / 'sched.json'
            sched.write_text(json.dumps({
                'name': 'test-progression',
                'steps': [
                    {'id': '01-food', 'course': 'food'},
                    {'id': '02-iron_armor', 'course': 'iron_armor'},
                    {'id': '03-navigation', 'course': 'navigation'},
                    {'id': '04-interrupt', 'course': 'interrupt_combat'},
                ],
            }))
            out = run_pipeline(sched, root / 'ws', dry_run=True)
            self.assertTrue(out['dry_run'])
            self.assertEqual([s['course'] for s in out['steps']], ['food', 'iron_armor', 'navigation', 'interrupt_combat'])
            # Verify parent handoff wiring from step 1 -> step 2 -> step 3
            self.assertTrue(out['steps'][1]['parent_handoff']['task'].endswith('01-food/25-task/checkpoint'))
            self.assertTrue(out['steps'][2]['parent_handoff']['thinking'].endswith('02-iron_armor/24-thinking/checkpoint'))

            # Test seed_parents + resolve_stage_outputs
            src_course = root / 'course-a'
            for st in ('24-thinking', '25-task'):
                ck = src_course / st / 'checkpoint'
                (ck / 'adapter').mkdir(parents=True)
                (ck / 'checkpoint.json').write_text(json.dumps({'policy_version': 13}))
                (ck / 'adapter/weights.bin').write_text('ok')
            outs = resolve_stage_outputs(src_course)
            self.assertEqual(outs['thinking'], src_course / '24-thinking/checkpoint')
            self.assertEqual(outs['task'], src_course / '25-task/checkpoint')

            dst_course = root / 'course-b'
            seed_parents(dst_course, outs['thinking'], outs['task'])
            self.assertTrue((dst_course / 'parents/thinking/checkpoint.json').is_file())
            self.assertTrue((dst_course / 'parents/task/adapter/weights.bin').is_file())

    def test_build_run_command_for_all_backends(self):
        cmd_cycle = build_run_command('food', Path('/tmp/r1'))
        self.assertIn('curriculum.engine.cycle', cmd_cycle)
        self.assertIn('food', cmd_cycle)
        cmd_int = build_run_command('interrupt_combat', Path('/tmp/r2'))
        self.assertIn('training.interrupt_grpo', cmd_int)
        cmd_alt = build_run_command('survival_alternating', Path('/tmp/r3'))
        self.assertIn('training.alternating', cmd_alt)



    def test_runtime_config_env_and_json_overrides_and_engine_is_course_agnostic(self):
        import os
        from curriculum.engine.runtime import RuntimeConfig
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / 'rt.json'
            cfg_file.write_text(json.dumps({
                'port_9b': 29611,
                'port_4b': 29612,
                'stages': ['22-thinking', '23-task'],
                'kl_beta': 0.02,
            }))
            old_env = os.environ.get('AIMC_PORT_9B')
            os.environ['AIMC_PORT_9B'] = '39611'
            try:
                rt = RuntimeConfig.load(cfg_file)
            finally:
                if old_env is None:
                    os.environ.pop('AIMC_PORT_9B', None)
                else:
                    os.environ['AIMC_PORT_9B'] = old_env
            self.assertEqual(rt.port_9b, 39611)  # env overrides JSON
            self.assertEqual(rt.port_4b, 29612)  # JSON overrides default
            self.assertEqual(rt.stages, ('22-thinking', '23-task'))
            self.assertAlmostEqual(rt.kl_beta, 0.02)
            self.assertIn(':39611/', rt.endpoint_env()['AIMC_TASK_ENDPOINT'])

        # Guardrail: shared engine collect.py & learn.py must NOT contain course-specific hardcoding
        root = Path(__file__).resolve().parents[1]
        for fname in ('collect.py', 'learn.py', 'cycle.py'):
            src = (root / 'curriculum/engine' / fname).read_text()
            self.assertNotIn('is_iron_pickaxe', src)
            self.assertNotIn('AIMC_NEW_RAW_IRON', src)
            self.assertNotIn('c202236235762e1c871ad0ccb60c8ee5ba337b9a', src)


    def test_mix_course_combines_worlds_with_unique_ports_and_subcourse_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = plan_course('mix:iron_armor=3,food=1', root, stages=('22-thinking',))
            self.assertEqual(info['metric'], 'mixed')
            worlds = info['stages']['22-thinking']
            self.assertEqual(len(worlds), 4)
            self.assertEqual([w['_subcourse'] for w in worlds], ['iron_armor', 'iron_armor', 'iron_armor', 'food'])
            self.assertEqual(len({w['port'] for w in worlds}), 4)
            self.assertEqual(len({w['tag'] for w in worlds}), 4)
            validate_no_blind_seed_leak(worlds)

            # Mix course also works inside pipeline schedules
            sched = root / 'mix_sched.json'
            sched.write_text(json.dumps({
                'name': 'anti-forgetting',
                'steps': [
                    {'id': '01-food', 'course': 'food'},
                    {'id': '02-armor-mix', 'course': 'mix:iron_armor=3,food=1'},
                ],
            }))
            out = run_pipeline(sched, root / 'ws', dry_run=True)
            self.assertEqual(out['steps'][1]['stage_world_counts']['22-thinking'], 4)
            self.assertTrue(out['steps'][1]['parent_handoff']['task'].endswith('01-food/25-task/checkpoint'))

    def test_scenario_folders_do_not_duplicate_training_engine_boilerplate(self):
        root = Path(__file__).resolve().parents[1]
        for scene in ('food', 'iron_armor', 'diamond', 'navigation'):
            for py_file in (root / 'curriculum' / scene).glob('*.py'):
                text = py_file.read_text()
                self.assertNotIn('HFPolicy', text, f'{py_file} should not duplicate learner engine')
                self.assertNotIn('update_group(', text, f'{py_file} should not duplicate PPO update loop')
                self.assertNotIn('vllm-rocm721', text, f'{py_file} should not hardcode host vLLM path')

if __name__ == '__main__':
    unittest.main()
