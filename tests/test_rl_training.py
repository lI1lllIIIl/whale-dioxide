import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.config import read_config
from training.objective import group_advantages
from training.rollout import validate_group, transport_failure, collect_episode


class OfflineContracts(unittest.TestCase):
    def test_configuration_is_offline_and_rejects_sampling_mismatch(self):
        config = read_config(ROOT / 'configs/rl/train-qwen35.json')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'bad.json'
            config['policy']['temperature'] = .7
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'On-policy'):
                read_config(path)

    def test_only_evaluation_may_use_single_episode_groups(self):
        source = json.loads((ROOT / 'configs/rl/eval-stage1-qwen35.json').read_text())
        source['group_size'] = 1
        source['algorithm']['minibatch_episodes'] = 1
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'one.json'
            path.write_text(json.dumps(source))
            self.assertEqual(read_config(path)['group_size'], 1)
            source['split'] = 'train'
            path.write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError, 'two episodes'):
                read_config(path)

    def test_group_advantages_and_zero_variance(self):
        self.assertEqual(group_advantages([1, 1, 1]), [0, 0, 0])
        values = group_advantages([0, 1, 2])
        self.assertAlmostEqual(sum(values), 0)
        self.assertLess(values[0], 0); self.assertGreater(values[-1], 0)
        with self.assertRaises(ValueError): group_advantages([float('nan'), 0])

    def test_groups_do_not_mix_tasks_or_policy_versions(self):
        sample = {'policy_version': 0, 'prompt_ids': [1, 2], 'completion_ids': [3],
                  'old_logprobs': [-1.0], 'completion_mask': [1]}
        base = {'task_id': 'wood', 'fixture_sha256': 'a', 'fixture_id': 'f', 'split': 'train',
                'policy_version': 0, 'initial_observation': {'version': '1.20.4', 'dimension': 'overworld',
                'position': {}, 'health': 20, 'food': 20, 'inventory': {}, 'time_of_day': 6000, 'known_blocks': []},
                'reward': 0., 'steps': [{'sample': sample}], 'terminated': True, 'truncated': False}
        other = copy.deepcopy(base)
        validate_group([base, other], 2)
        other['reward'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'): validate_group([base, other], 2)
        other['reward'] = 0.
        other['policy_version'] = 1
        with self.assertRaisesRegex(ValueError, 'policy_version'):
            validate_group([base, other], 2)
        other = copy.deepcopy(base)
        base['initial_observation']['inventory_slots'] = [{'slot': 36, 'item': {'name': 'iron_pickaxe', 'count': 1, 'durability': {'remaining': 1}}}]
        other['initial_observation']['inventory_slots'] = [{'slot': 36, 'item': {'name': 'iron_pickaxe', 'count': 1, 'durability': {'remaining': 250}}}]
        with self.assertRaisesRegex(ValueError, 'initial states'):
            validate_group([base, other], 2)

    def test_handoff_packet_is_preserved_without_counting_success(self):
        from types import SimpleNamespace
        import time
        packet = {'actor_report': {'reason': 'missing_resources'}, 'observation': {'health': 20}, 'recent_tool_results': []}
        initial = {'episode_id': 'e', 'fixture_id': 'f', 'fixture_sha256': 'hash', 'split': 'eval',
                   'task': {'goal': 'test'}, 'observation': {'health': 20}, 'tools': []}
        env = SimpleNamespace(reset=lambda *args: initial, step=lambda *args: {
            'reason': 'handoff_requested', 'observation': {'health': 20}, 'reward': -.2,
            'tool_result': {'status': 'succeeded'}, 'terminated': True, 'truncated': False,
            'success': False, 'handoff': packet})
        policy = SimpleNamespace(version=0, config={'history_turns': 1}, encode=lambda *args: [1],
            sample=lambda *args, **kwargs: {'message': {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'h', 'function': {'name': 'handoff', 'arguments': '{}'}}]}, 'parse_error': None})
        episode = collect_episode(env, policy, 'task', 'eval', 0, time.monotonic()+10)
        self.assertEqual(episode['handoff'], packet)
        self.assertEqual(episode['reason'], 'handoff_requested')
        self.assertFalse(episode['success'])

    def test_transport_and_deliberate_skill_disconnects_are_distinct(self):
        transition = {'reason': 'environment_terminated', 'observation': {'health': 20},
                      'environment_error': {'code': 'connection_error'}, 'tool_result': None}
        self.assertTrue(transport_failure(transition))
        transition['environment_error']['code'] = 'disconnected'
        transition['tool_result'] = {'error': {'code': 'timeout'}}
        self.assertFalse(transport_failure(transition))
        transition['environment_error']['code'] = 'death'
        self.assertFalse(transport_failure(transition))

    def test_partial_output_is_saved_before_transport_failure(self):
        from types import SimpleNamespace
        from training.environment import InfrastructureError
        import time
        saved = []
        initial = {'episode_id': 'e', 'fixture_id': 'f', 'fixture_sha256': 'hash', 'split': 'eval',
                   'task': {'goal': 'test'}, 'observation': {'health': 20}, 'tools': []}
        env = SimpleNamespace(reset=lambda *args: initial, finish=lambda: {
            'reason': 'environment_terminated', 'observation': {'health': 20}, 'reward': 0.,
            'tool_result': None, 'environment_error': {'code': 'connection_error'}})
        policy = SimpleNamespace(version=0, config={'history_turns': 1}, encode=lambda *args: [1],
            sample=lambda *args, **kwargs: {'message': {'role': 'assistant', 'content': 'done'}, 'parse_error': None})
        with self.assertRaises(InfrastructureError):
            collect_episode(env, policy, 'task', 'eval', 0, time.monotonic()+10,
                            on_progress=lambda partial: saved.append(copy.deepcopy(partial)))
        self.assertEqual(len(saved), 2)
        self.assertEqual(len(saved[-1]['steps']), 1)

    def test_tokenizer_dictionary_is_not_counted_as_two_tokens(self):
        from types import SimpleNamespace
        from training.policy import HFPolicy, ContextBudgetError
        policy = HFPolicy.__new__(HFPolicy)
        policy.config = {'max_context_tokens': 20, 'max_new_tokens': 4}
        policy.tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: {'input_ids': list(range(10)), 'attention_mask': [1]*10})
        self.assertEqual(policy.encode([{'role': 'user', 'content': 'x'}], []), list(range(10)))
        policy.config['max_context_tokens'] = 12
        with self.assertRaises(ContextBudgetError): policy.encode([], [])

    def test_truncated_prose_does_not_end_an_episode(self):
        from types import SimpleNamespace
        import time
        initial = {'episode_id': 'e', 'fixture_id': 'f', 'fixture_sha256': 'hash', 'split': 'eval',
                   'task': {'goal': 'test'}, 'observation': {'health': 20}, 'tools': []}
        rejected = []
        def transition(end):
            return {'reason': 'policy_finished' if end else 'continue', 'observation': {'health': 20},
                    'reward': 0., 'tool_result': None, 'terminated': end, 'truncated': False, 'success': False}
        def reject(reason): rejected.append(reason); return transition(False)
        env = SimpleNamespace(reset=lambda *args: initial, reject=reject, finish=lambda: transition(True))
        samples = iter([{'message': {'role': 'assistant', 'content': 'Let me think...'}, 'parse_error': None, 'eos_reached': False},
                        {'message': {'role': 'assistant', 'content': 'done'}, 'parse_error': None, 'eos_reached': True}])
        policy = SimpleNamespace(version=0, config={'history_turns': 1}, encode=lambda *args: [1], sample=lambda *args, **kwargs: next(samples))
        episode = collect_episode(env, policy, 'task', 'eval', 0, time.monotonic()+10)
        self.assertEqual(len(episode['steps']), 2)
        self.assertEqual(len(rejected), 1)
        self.assertIn('Generation limit', rejected[0])

    def test_server_lock_excludes_an_independent_controller(self):
        from scripts.server_control import server_lock
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'control.lock'
            with server_lock(lock_path=path) as fd:
                inherited = subprocess.run([sys.executable, '-c', 'import sys\nfrom scripts.server_control import server_lock\nwith server_lock(int(sys.argv[1]), lock_path=sys.argv[2]): pass', str(fd), str(path)],
                                           cwd=ROOT, pass_fds=(fd,), capture_output=True)
                self.assertEqual(inherited.returncode, 0, inherited.stderr)
                result = subprocess.run([sys.executable, '-c', 'import sys\nfrom scripts.server_control import server_lock\nwith server_lock(lock_path=sys.argv[1]): pass', str(path)],
                                        cwd=ROOT, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'owned by another', result.stderr)



@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch is not installed in this interpreter')
class CpuObjective(unittest.TestCase):
    def test_clipped_surrogate_and_kl(self):
        import torch
        from training.objective import token_loss
        new = torch.tensor([0.0, .69314718], requires_grad=True)
        old = torch.tensor([0.0, 0.0])
        self.assertTrue(torch.allclose(token_loss(new, old, 1., .2), torch.tensor([-1., -1.2])))
        self.assertTrue(torch.allclose(token_loss(new, old, -1., .2), torch.tensor([1., 2.])))
        reference = torch.tensor([0.0, 0.0])
        self.assertTrue((token_loss(new, old, 0., .2, reference, 1.) >= 0).all())

    def test_completion_alignment_and_real_adapter_update(self):
        import torch
        from types import SimpleNamespace
        from training.objective import completion_logprobs
        from training.trainer import update_group
        class ToyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = torch.nn.Parameter(torch.zeros(5, 5), requires_grad=False)
                self.lora_test = torch.nn.Parameter(torch.zeros(5, 5))
            def forward(self, input_ids, attention_mask, use_cache, logits_to_keep):
                logits = (self.base + self.lora_test)[input_ids]
                return SimpleNamespace(logits=logits[:, -logits_to_keep:])
        model = ToyPolicy()
        old = completion_logprobs(model, [0, 1], [2, 3]).detach().tolist()
        self.assertEqual(len(old), 2)
        policy = SimpleNamespace(model=model, version=0, trainable=True)
        initial = {'version': '1', 'dimension': 'overworld', 'position': {}, 'health': 20,
                   'food': 20, 'inventory': {}, 'time_of_day': 0, 'known_blocks': []}
        def episode(reward, ids):
            logprobs = completion_logprobs(model, [0, 1], ids).detach().tolist()
            return {'task_id': 'x', 'fixture_sha256': 'hash', 'fixture_id': 'f', 'split': 'train', 'policy_version': 0,
                'initial_observation': initial, 'terminated': True, 'reward': reward,
                'steps': [{'sample': {'policy_version': 0, 'prompt_ids': [0, 1], 'completion_ids': ids,
                    'completion_mask': [1]*len(ids), 'old_logprobs': logprobs, 'reference_logprobs': None}}]}
        episodes = [episode(1, [2, 3]), episode(0, [4, 4])]
        optimizer = torch.optim.SGD([model.lora_test], lr=.1)
        result = update_group(policy, optimizer, episodes, {'epochs_per_group': 1, 'clip_range': .2, 'kl_beta': 0, 'max_grad_norm': 1})
        self.assertEqual(result['optimizer_steps'], 1)
        self.assertEqual(policy.version, 1)
        self.assertTrue(torch.equal(model.base, torch.zeros_like(model.base)))
        self.assertFalse(torch.equal(model.lora_test, torch.zeros_like(model.lora_test)))
        # The first prompt token never supplies an output label.
        self.assertTrue(torch.equal(model.lora_test[0], torch.zeros(5)))


if __name__ == '__main__':
    unittest.main()
