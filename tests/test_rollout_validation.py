"""Offline contracts for independent PPO trajectories and paired GRPO resets."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from harness.game import GameClient
from training.algorithms import ppo_targets, update_group
from training.rollout import validate_group
from training.trainer import run


PPO = dict(name='ppo', minibatch_episodes=1, gamma=1., gae_lambda=.95,
           value_coefficient=.5, value_clip_range=.2, normalize_advantages=False)


def episode():
    return dict(role='task', task_id='collect-oak', fixture_id='world-a', fixture_sha256='world-a-hash',
                split='train', policy_version=0, interface_sha256='shared-policy-interface',
                initial_observation=dict(dimension='overworld', position=dict(x=0, y=64, z=0),
                                         health=20, food=20, inventory={}, time_of_day=6000),
                terminated=True, truncated=False, terminal_for_learning=True, bootstrap_value=0., reward=1.,
                steps=[dict(sample=dict(policy_version=0, prompt_ids=[1, 2], completion_ids=[3],
                                        completion_mask=[1], old_logprobs=[-1.], old_value=.2,
                                        reference_logprobs=None), transition=dict(reward=1.))])


class RolloutValidation(unittest.TestCase):
    def test_ppo_accepts_independent_goals_worlds_and_initial_states(self):
        first = episode(); second = copy.deepcopy(first)
        second.update(task_id='craft-pickaxe', fixture_id='world-b', fixture_sha256='world-b-hash',
                      scenario_sha256='world-b-scene')
        second['initial_observation'].update(position=dict(x=30, y=70, z=4), inventory=dict(oak_log=3))
        validate_group([first, second], 2, algorithm='ppo')
        validate_group([first], 1, algorithm='ppo')

    def test_grpo_keeps_matched_task_scene_and_physical_state_checks(self):
        first = episode()
        validate_group([first, copy.deepcopy(first)], 2)
        for key, value in [('task_id', 'other'), ('fixture_id', 'other'), ('fixture_sha256', 'other'),
                           ('scenario_sha256', 'other')]:
            with self.subTest(key=key):
                second = copy.deepcopy(first); second[key] = value
                with self.assertRaises(ValueError): validate_group([first, second], 2)
        second = copy.deepcopy(first); second['initial_observation']['health'] = 19
        with self.assertRaisesRegex(ValueError, 'initial states'):
            validate_group([first, second], 2)
        # Legacy cache/slot details remain significant when the backend supplies them.
        for key, value in [('known_blocks', [dict(name='stone')]),
                           ('inventory_slots', [dict(slot=36, durability=1)]),
                           ('inventory_items', [dict(name='iron_sword', durability=[1, 250])])]:
            second = copy.deepcopy(first); second['initial_observation'][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'initial states'):
                validate_group([first, second], 2)

    def test_ppo_rejects_mixed_interfaces_roles_versions_and_frozen_peers(self):
        for key, value, error in [
            ('interface_sha256', 'other', 'interfaces'), ('role', 'thinking', 'roles'),
            ('policy_version', 1, 'policy_version'), ('split', 'eval', 'split'),
            ('frozen_task_policy_version', 1, 'frozen_task_policy_version'),
            ('frozen_thinking_policy_version', 1, 'frozen_thinking_policy_version'),
            ('frozen_interrupt_policy_version', 1, 'frozen_interrupt_policy_version'),
        ]:
            first = episode(); second = copy.deepcopy(first); second[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                validate_group([first, second], 2, algorithm='ppo')

    def test_ppo_requires_interface_and_per_trajectory_provenance(self):
        for key in ['interface_sha256', 'task_id', 'fixture_id', 'fixture_sha256']:
            invalid = episode(); invalid.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_group([invalid], 1, algorithm='ppo')
        for observation in [None, {}, dict(dimension='overworld')]:
            invalid = episode(); invalid['initial_observation'] = observation
            with self.subTest(observation=observation), self.assertRaises(ValueError):
                validate_group([invalid], 1, algorithm='ppo')

    def test_ppo_keeps_likelihood_reward_and_value_checks(self):
        for change in [dict(scoring_pending=True), dict(old_logprobs=None), dict(old_logprobs=[]),
                       dict(old_logprobs=[float('nan')]), dict(completion_mask=[0]), dict(policy_version=1),
                       dict(old_value=float('nan')), dict(old_values=[.2]), dict(reference_logprobs=[])]:
            invalid = episode(); invalid['steps'][0]['sample'].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_group([invalid], 1, algorithm='ppo')
        invalid = episode(); invalid['reward'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            validate_group([invalid], 1, algorithm='ppo')
        invalid = episode(); invalid['reward'] = 2.
        with self.assertRaisesRegex(ValueError, 'does not match'): ppo_targets(invalid, PPO)
        invalid = episode(); invalid['steps'][0]['sample'].pop('old_value')
        with self.assertRaisesRegex(ValueError, 'old_value'): ppo_targets(invalid, PPO)

    def test_ppo_bootstraps_collector_cutoff_but_not_true_terminal(self):
        item = episode(); item.update(terminated=False, truncated=True, terminal_for_learning=False,
                                      reason='collection_budget', bootstrap_value=.5)
        validate_group([item], 1, algorithm='ppo')
        self.assertEqual(ppo_targets(item, PPO)['returns'], [1.5])
        for value in [None, float('nan')]:
            item['bootstrap_value'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'bootstrap'):
                ppo_targets(item, PPO)
        item.update(terminal_for_learning=True, bootstrap_value=.5)
        with self.assertRaisesRegex(ValueError, 'Terminal'): ppo_targets(item, PPO)

    def test_thinking_ppo_rejects_a_task_reward_fixture_without_external_scores(self):
        item=episode(); item['role']='survival-thinking'
        with self.assertRaisesRegex(ValueError,'Thinking PPO requires complete external scores'):
            ppo_targets(item,PPO)

    def test_interrupt_ppo_still_requires_verified_matched_resets(self):
        from tests.test_interrupt_grpo import InterruptGRPOContracts
        items = InterruptGRPOContracts().group()
        validate_group(items, 2, algorithm='ppo')
        items[1]['initial_state_verified'] = False
        with self.assertRaisesRegex(ValueError, 'verified live resets'):
            validate_group(items, 2, algorithm='ppo')
        items = InterruptGRPOContracts().group(); items[1]['initial_observation']['health'] -= 1
        with self.assertRaisesRegex(ValueError, 'initial states'):
            validate_group(items, 2, algorithm='ppo')

    def test_update_dispatches_ppo_validation_before_loading_torch(self):
        item = episode()
        # Reaching the frozen-policy guard proves HTTP-shaped data passed the
        # production update entry's validator. No optimizer/model is constructed.
        policy = SimpleNamespace(version=0, trainable=False)
        with self.assertRaisesRegex(ValueError, 'loaded as frozen'):
            update_group(policy, None, [item], {}, algorithm=PPO)
        item['policy_version'] = item['steps'][0]['sample']['policy_version'] = 1
        with self.assertRaisesRegex(ValueError, 'Off-policy'):
            update_group(policy, None, [item], {}, algorithm=PPO)
        item = episode(); item['split'] = 'eval'
        with self.assertRaisesRegex(ValueError, 'Evaluation'):
            update_group(policy, None, [item], {}, algorithm=PPO)

    def test_trainer_uses_ppo_validation_before_any_optimizer_update(self):
        items = [episode(), episode()]; items[1]['initial_observation']['health'] = 18
        for item in items: item.update(reason='policy_finished', success=False)
        config = dict(split='train', max_groups=1, max_run_seconds=10, task_ids=['collect-oak'],
                      group_size=2, seed=0, optimizer=dict(kl_beta=0), algorithm=PPO)
        with tempfile.TemporaryDirectory() as temporary:
            with patch('training.trainer.collect_episode', side_effect=items):
                result = run(config, SimpleNamespace(version=0), None, Path(temporary), train=False)
            self.assertEqual(result['optimizer_steps'], 0)

    def test_invalid_algorithm_and_empty_or_incomplete_batches_are_rejected(self):
        for items, size, name in [([], 0, 'ppo'), ([episode()], 2, 'ppo'), ([episode()], 1, 'unknown')]:
            with self.subTest(size=size, name=name), self.assertRaises(ValueError):
                validate_group(items, size, algorithm=name)


class HttpObservationCompatibility(unittest.IsolatedAsyncioTestCase):
    async def test_actual_http_observation_assembler_needs_no_legacy_fields(self):
        status = dict(pos=[.5, 64, .5], dimension='overworld', health=20, food=20, time_of_day=6000)
        inventory = dict(items=[], armor={}, held=None, empty_slots=36)
        game = GameClient(None, None, None, 'http://127.0.0.1/api/v1')
        game._request = AsyncMock(side_effect=[status, inventory])

        async def post(path,**body):
            if path == '/get_entities': return dict(entities=[])
            if path == '/find_blocks': return dict(blocks=['stone','oak_log'])
            if path == '/get_block':
                point=body['pos']
                return dict(pos=point,name='stone' if point[1]<64 else 'air')
            raise AssertionError(f'Unexpected observation route: {path}')

        game._post = AsyncMock(side_effect=post)
        observation = await game._observe()
        self.assertNotIn('version', observation); self.assertNotIn('known_blocks', observation)
        game._request.assert_any_await('GET','/status')
        game._request.assert_any_await('GET','/inventory')
        self.assertEqual(observation['position'],dict(x=.5,y=64,z=.5))
        self.assertEqual(observation['nearby_blocks']['names'],['oak_log','stone'])
        local_map=observation['local_map']
        self.assertEqual(local_map['origin'],[0,64,0])
        width=2*local_map['radius']+1
        self.assertEqual(len(local_map['layers']),len(game.local_map['y_offsets']))
        for layer in local_map['layers']:
            symbol='石' if layer['dy']<0 else '.'
            self.assertEqual(layer['rows'],[' '.join([symbol]*width)]*width)
        reads=[call.kwargs['pos'] for call in game._post.await_args_list if call.args==('/get_block',)]
        self.assertEqual(len(reads),width**2*len(local_map['layers']))
        self.assertEqual(len({tuple(point) for point in reads}),len(reads))
        # This test verifies observation provenance for either role. PPO reward
        # eligibility is covered independently, without inventing judge scores.
        item = episode(); item.update(role='survival-thinking', initial_observation=observation,
                                      frozen_task_policy_version=5)
        validate_group([item], 1, algorithm='ppo')
        # Validation did not mutate or add fictitious terrain data to the input.
        self.assertNotIn('known_blocks', observation)


if __name__ == '__main__': unittest.main()
