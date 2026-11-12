import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import trainer


def episode(member):
    return {'task_id': 'stage1-navigation', 'fixture_sha256': 'f', 'fixture_id': 'rl-resources-train-v2',
            'split': 'eval', 'policy_version': 0, 'initial_observation': {}, 'reward': 1.0, 'success': True,
            'reason': 'goal_satisfied', 'steps': [{}], 'terminated': True, 'truncated': False,
            'instance_id': f's{member}'}


class ParallelAdapterRouting(unittest.TestCase):
    def test_collection_uses_the_supplied_adapter_for_every_group(self):
        directory = Path('/runs/eval')
        self.assertEqual(trainer.rollout_adapter(False, 0, directory, Path('runs/train/group-0000/adapter')),
                         'runs/train/group-0000/adapter')
        self.assertEqual(trainer.rollout_adapter(False, 3, directory, 'runs/train/group-0000/adapter'),
                         'runs/train/group-0000/adapter')
        self.assertIsNone(trainer.rollout_adapter(False, 0, directory))

    def test_training_chains_only_from_the_previous_saved_checkpoint(self):
        directory = Path('/runs/train')
        self.assertIsNone(trainer.rollout_adapter(True, 0, directory, 'cli-adapter-is-collection-only'))
        self.assertEqual(trainer.rollout_adapter(True, 2, directory), '/runs/train/group-0001/adapter')

    def test_collection_group_forwards_the_adapter_to_workers(self):
        config = {'task_ids': ['stage1-navigation'], 'max_groups': 2, 'group_size': 2, 'split': 'eval',
                  'seed': 7, 'max_run_seconds': 60, 'optimizer': {'kl_beta': 0.0},
                  'algorithm': {'name': 'grpo', 'minibatch_episodes': 2}, 'parallel_rollouts': True}
        calls = []

        def fake_collect(config_, policy_, group_dir, index, task_id, deadline, adapter_dir):
            calls.append((index, task_id, adapter_dir))
            return [episode(member) for member in range(2)]

        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch('training.parallel.collect_group', fake_collect), \
                mock.patch('training.trainer.validate_group', lambda episodes, size, **kwargs: None):
            trainer.run(config, SimpleNamespace(version=0), object(), Path(temporary), train=False,
                        adapter_dir=Path('runs/train/group-0005/adapter'))

        self.assertEqual([call[0] for call in calls], [0, 1])
        self.assertEqual([call[2] for call in calls], ['runs/train/group-0005/adapter'] * 2)


if __name__ == '__main__':
    unittest.main()
