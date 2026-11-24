import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from harness.runner import HarnessOptions, Mode, ModeOptions
from tests.test_survival_eval import FrozenPolicy
from tests.test_survival_fragments import GameDouble, TOOLS
from training.fragments import GameClock
from training.survival_eval import FrozenRollout

from training.algorithms import ppo_targets
from training.policy import HFPolicy
from training.task_ppo import ROLLOUT_VERSION, calibrate_critic, prepare_world, realized_returns


class ActorWarmStartTests(unittest.TestCase):
    def test_actor_and_version_restore_without_previous_value_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root/'adapter'
            directory.mkdir()
            weights = directory/'weights'
            weights.write_bytes(b'actor')
            (root/'checkpoint.json').write_text('{"policy_version":14}')
            policy = HFPolicy.__new__(HFPolicy)
            policy.trainable, policy.value_head, policy.metadata = True, Mock(), {}
            with patch('training.policy.local_path', Path), patch('training.policy.ROOT', root), \
                    patch.object(policy, '_load_actor_weights', return_value=weights) as load:
                policy.load_training_adapter(directory, restore_critic=False)
            load.assert_called_once_with(directory)
            policy.value_head.load_state_dict.assert_not_called()
            self.assertEqual(policy.version, 14)
            self.assertEqual(policy.metadata['resumed_adapter']['policy_version'], 14)

    def test_calibration_uses_observed_discounted_return_after_each_decision(self):
        episode = dict(world_id='calibration', continuation=dict(reward=2.), steps=[
            dict(transition=dict(reward=0.), sample=dict(prompt_ids=[1])),
            dict(transition=dict(reward=3.), sample=dict(prompt_ids=[2]))])
        self.assertEqual(realized_returns(episode, .5), [2., 4.])
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        head = torch.nn.Linear(2, 1)
        def value(prompt):
            return head(torch.tensor([[[float(prompt[0]), 1.]]]))
        metrics = calibrate_critic(SimpleNamespace(value_head=head, value=value), [episode], .5)
        self.assertEqual(metrics['target_mean'], 3.)
        self.assertLess(metrics['fitted_mse'], metrics['zero_head_mse'])
        self.assertLess(value([1]).item(), value([2]).item())


def progress(*identifiers):
    return dict(advancements_ready=True, completed_advancements=list(identifiers))


def observation(count):
    return dict(inventory=dict(oak_log=count), equipment={}, offhand_item=None,
        inventory_items=[dict(name='oak_log', count=count, slot=0)] if count else [])


def logical_task(identifier, kind, reason, *advancements):
    return dict(task_id=identifier, assigned_by_turn=0, end_kind=kind, end_reason=reason, end_progress=progress(*advancements),
        initial_observation=observation(0), final_observation=observation(1),
        success_conditions=[dict(kind='item', item='minecraft:oak_log', count=1)],
        condition_assessment=dict(state='satisfied'))


def decision(turn, task):
    return dict(harness_turn=turn, decision_id=str(turn), logical_task_id=task,
                invalid_reasons=[], environment_results=[], sample=dict(old_value=.2))


def milestone(identifier):
    return dict(type='global_reward', time='boundary', data=dict(events=[
        dict(kind='milestone', source='advancement', id=identifier)]))


class TaskContinuationTests(unittest.TestCase):
    def setUp(self):
        self.baseline = 'minecraft:story/root'
        self.first = 'minecraft:story/mine_stone'
        self.later = 'minecraft:nether/root'
        self.mod = 'datapack:story/custom'
        self.recipe = 'minecraft:recipes/tools/tool'
        self.identity = dict(policy_version=17)
        self.world = dict(version=ROLLOUT_VERSION, behavior=self.identity, reason='world_time_budget',
            world_id='recorded-world', interface_sha256='interface', capture_start_turn=0, deaths=[], progress_rewards=dict(pearl_reward=5.),
            final_progress=progress(self.baseline,self.first,self.later,self.later,self.mod,self.recipe),
            tasks=[
                logical_task('returned','returned','model_handoff', self.baseline),
                logical_task('forced','budget_exhausted','task_budget_expired',self.baseline,self.first,self.recipe),
                logical_task('world-tail','world_truncated','world_time_budget',self.baseline,self.first,self.later),
            ],
            steps=[decision(1,'returned'),decision(2,'returned'),decision(5,'forced'),decision(8,'world-tail')],
            progress_events=[
                dict(type='harness_tool_result', data=dict(mode='task', turn=1)),
                milestone('cobblestone'),
                dict(type='harness_transition', data=dict(source='task',target='thinking')),
                milestone('enter_nether'), milestone('enter_nether'),
            ])

    def test_unique_native_continuation_is_one_terminal_target_and_never_duplicates_local_milestone(self):
        first, forced, tail = prepare_world(self.world, self.identity)
        self.assertEqual(first['continuation']['advancement_ids'], [self.later])
        self.assertEqual(forced['continuation']['advancement_ids'], [self.later])
        self.assertEqual(tail['continuation']['advancement_ids'], [])
        self.assertEqual(first['reward'], 1.)
        self.assertEqual(first['program_outcome']['milestone_total'], 1.)
        self.assertEqual(first['steps'][1]['transition']['components']['task_success_topup'], 0.)
        self.assertEqual(forced['reward'], 1.)
        self.assertEqual(tail['reward'], 1.)
        self.assertEqual(tail['reason'], 'world_time_budget')
        self.assertEqual([step['decision_id'] for step in tail['steps']], ['8'])
        settings = dict(gamma=1., gae_lambda=.95)
        targets = ppo_targets(first, settings)
        self.assertAlmostEqual(targets['advantages'][1], .8)
        self.assertAlmostEqual(targets['advantages'][0], 1.+.95*.8)
        self.assertAlmostEqual(targets['returns'][0], 1.+.95*.8+.2)
        self.assertEqual(ppo_targets(tail, settings)['returns'], [1.])

    def test_course_task_gets_reward_for_verified_assignment_only(self):
        self.world['tasks'][0]['final_observation'] = observation(0)
        self.world['tasks'][0]['condition_assessment'] = dict(state='unsatisfied')
        self.world['tasks'][1]['initial_observation'] = observation(1)
        self.world['steps'][0]['environment_results'] = [dict(status='succeeded', tool='dig_block')]
        first, already_satisfied, successful = prepare_world(
            self.world, self.identity, task_credit='task-local', conditions_only=True)
        self.assertEqual(first['reward'], 0.)
        self.assertEqual(already_satisfied['reward'], 0.)
        self.assertEqual(successful['reward'], 1.)
        self.assertEqual(first['continuation']['reward'], 0.)

    def test_resumed_task_uses_first_fresh_observation_for_local_success(self):
        self.world['capture_start_turn'] = 4
        self.world['steps'] = self.world['steps'][2:]
        self.world['steps'][0]['observation_before'] = observation(1)
        self.world['tasks'][2]['assigned_by_turn'] = 7
        forced, tail = prepare_world(self.world, self.identity)
        self.assertEqual(forced['program_outcome']['success'], 0.)
        self.assertEqual(forced['continuation']['reward'], 1)
        self.assertEqual(tail['program_outcome']['success'], 1.)
        self.world['steps'][0]['harness_turn'] = 3
        with self.assertRaisesRegex(ValueError, 'precede'):
            prepare_world(self.world, self.identity)

    def test_rejects_incomplete_world_unknown_baseline_and_different_behavior(self):
        with self.assertRaisesRegex(ValueError, 'different Task checkpoint'):
            prepare_world(self.world, dict(policy_version=16))
        self.world['tasks'][0]['end_progress']['advancements_ready'] = False
        with self.assertRaisesRegex(ValueError, 'must be ready'):
            prepare_world(self.world,self.identity)
        self.world['reason'] = 'evaluation_time_budget'
        with self.assertRaisesRegex(ValueError, 'complete world boundary'):
            prepare_world(self.world,self.identity)
        self.world.pop('version')
        with self.assertRaisesRegex(ValueError, 'lacks replay evidence'):
            prepare_world(self.world,self.identity)


class FrozenTaskPPOCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_admitted_last_action_is_retained_at_world_time_limit(self):
        class Game(GameDouble):
            async def progress(self):
                result = await super().progress()
                result['actual_progress'] = dict(ready=True, completed_advancements=[])
                return result
        game = Game()
        policies = {mode: FrozenPolicy(mode, game) for mode in Mode}
        options = HarnessOptions(modes={mode: ModeOptions(model=None, prompt=mode.value,
            tools=[] if mode == Mode.THINKING else TOOLS, execute=game.execute, observe=game.observe)
            for mode in Mode}, initial_mode=Mode.THINKING, max_turns=10, run_timeout_seconds=5,
            progress=game.progress, log=lambda kind, data: game.events.append(dict(type=kind, data=copy.deepcopy(data))))
        config = dict(goal='survive', max_turns=9, episode_seconds=2.5, task_max_decisions=8,
                      task_max_seconds=60, seed=17, record_task_ppo=True)
        rollout = FrozenRollout(options, policies, config, clock=GameClock(clock=lambda:game.t))
        ending = await rollout.evaluate()
        self.assertEqual(ending['reason'], 'world_time_budget')
        self.assertEqual(game.gathers, 2)
        self.assertEqual([s['harness_turn'] for s in rollout.task_ppo_steps], [1, 2])
        self.assertEqual([s['environment_results'][0]['tool'] for s in rollout.task_ppo_steps], ['gather', 'gather'])
        self.assertEqual(rollout.tasks.records[0]['end_kind'], 'world_truncated')
        self.assertNotIn('return_note', rollout.tasks.records[0])


if __name__ == '__main__':
    unittest.main()
