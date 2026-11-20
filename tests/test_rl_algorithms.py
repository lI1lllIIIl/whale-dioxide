"""Algorithm contracts and actual CPU gradients on tiny test-only policies."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.config import read_config, read_algorithm
from training.objective import generalized_advantages
from training.algorithms import ppo_targets, update_group, trainable_parameters
from training.environment import InfrastructureError
from training.rollout import validate_group


def algorithm(name='ppo'):
    result = {'name': name, 'minibatch_episodes': 2}
    if name == 'ppo':
        result.update(gamma=1., gae_lambda=1., value_coefficient=.5, value_clip_range=.2, normalize_advantages=True)
    return result


def decision_algorithm(minibatch=16, microbatch=2):
    result = algorithm()
    result.pop('minibatch_episodes')
    result.update(minibatch_decisions=minibatch, microbatch_decisions=microbatch)
    return result


SETTINGS = {'learning_rate': .01, 'clip_range': .2, 'kl_beta': 0., 'epochs_per_group': 2, 'max_grad_norm': 1.}


class OfflineAlgorithmTests(unittest.TestCase):
    def test_decision_minibatch_config_is_independent_of_trajectory_count(self):
        selected = decision_algorithm()
        self.assertEqual(read_algorithm(selected, 1), selected)
        alternating = json.loads((ROOT/'configs/rl/survival-alternating-9b.json').read_text())
        self.assertEqual(read_algorithm(alternating['training']['algorithm'], 1)['minibatch_decisions'], 16)

    def test_legacy_and_new_algorithm_configs(self):
        legacy = read_config(ROOT/'configs/rl/train-qwen35.json')
        self.assertEqual(legacy['algorithm'], {'name': 'grpo', 'minibatch_episodes': 4})
        for name in ('ppo', 'grpo'):
            config = read_config(ROOT/f'configs/rl/train-actor-{name}-qwen35.json')
            self.assertEqual(config['algorithm']['name'], name)
            self.assertEqual(config['task_ids'], ['inventory-sort', 'replace-worn-tool'])
        bad = read_config(ROOT/'configs/rl/train-actor-ppo-qwen35.json')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'bad.json'
            for mutate in [lambda c: c['algorithm'].update(gae_lambda=2),
                           lambda c: c['algorithm'].update(minibatch_episodes=5),
                           lambda c: c['algorithm'].update(normalize_advantages=1),
                           lambda c: c['optimizer'].update(epochs_per_group=0),
                           lambda c: c['algorithm'].update(name='unknown')]:
                config = copy.deepcopy(bad); mutate(config); path.write_text(json.dumps(config))
                with self.assertRaises(ValueError): read_config(path)

    def test_gae_matches_hand_calculated_returns_and_bootstrap(self):
        advantage, returns = generalized_advantages([0, 1], [.2, .3], .9, 1.)
        self.assertAlmostEqual(advantage[0], .7); self.assertAlmostEqual(advantage[1], .7)
        self.assertAlmostEqual(returns[0], .9); self.assertAlmostEqual(returns[1], 1.)
        advantage, returns = generalized_advantages([.5], [.2], .9, .95, bootstrap=2.)
        self.assertAlmostEqual(advantage[0], 2.1); self.assertAlmostEqual(returns[0], 2.3)
        with self.assertRaises(ValueError): generalized_advantages([math.nan], [0], 1, 1)

    def test_environment_reward_is_on_tool_decisions_and_budgets_are_terminal(self):
        episode = {'reward': 1., 'reason': 'step_budget', 'terminated': False, 'truncated': True, 'steps': [
            {'sample': {'completion_ids': [3, 4], 'old_value': 0.}, 'transition': {'reward': .25}},
            {'sample': {'completion_ids': [5], 'old_value': 0.}, 'transition': {'reward': .75}}]}
        target = ppo_targets(episode, algorithm())
        self.assertEqual(target['returns'], [1., .75])
        episode['reason'] = 'collector_cut'
        with self.assertRaisesRegex(ValueError, 'bootstrap'): ppo_targets(episode, algorithm())
        episode['bootstrap_value'] = .5
        self.assertEqual(ppo_targets(episode, algorithm())['returns'], [1.5, 1.25])
        episode['terminal_for_learning'] = True
        with self.assertRaisesRegex(ValueError, 'Terminal'): ppo_targets(episode, algorithm())

    def test_decision_gae_does_not_decay_through_function_syntax_tokens(self):
        setting = algorithm(); setting['gae_lambda'] = .95
        def episode(length):
            return {'reward': .98, 'terminated': True, 'steps': [
                {'sample': {'completion_ids': [3]*length, 'old_value': .2}, 'transition': {'reward': -.01}},
                {'sample': {'completion_ids': [4], 'old_value': .3}, 'transition': {'reward': .99}}]}
        short, long = ppo_targets(episode(1), setting), ppo_targets(episode(200), setting)
        self.assertEqual(short, long)
        self.assertAlmostEqual(short['advantages'][0], .7455)
        self.assertAlmostEqual(short['returns'][0], .9455)
        legacy = episode(1); legacy['steps'][0]['sample']['old_values'] = [.2]
        with self.assertRaisesRegex(ValueError, 'recollect'): ppo_targets(legacy, setting)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch required for real CPU optimizer tests')
class CpuAlgorithmTests(unittest.TestCase):
    def test_frozen_projection_matches_linear_input_gradient(self):
        import torch
        from training.frozen_mlp import _FrozenProjection
        weight = torch.randn(5, 3, dtype=torch.float64)
        bias = torch.randn(5, dtype=torch.float64)
        inputs = torch.randn(4, 2, 3, dtype=torch.float64).transpose(0, 1).requires_grad_()
        gradient = torch.randn(4, 2, 5, dtype=torch.float64).transpose(0, 1)
        reference = torch.nn.functional.linear(inputs, weight, bias)
        streamed = _FrozenProjection.apply(inputs, weight, bias)
        torch.testing.assert_close(streamed, reference)
        torch.testing.assert_close(torch.autograd.grad(streamed, inputs, gradient)[0],
                                   torch.autograd.grad(reference, inputs, gradient)[0])

    def setUp(self):
        import torch
        from training.objective import completion_statistics
        self.torch = torch
        torch.manual_seed(123)

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(7, 4)
                self.embedding.requires_grad_(False)
                self.lora_test = torch.nn.Parameter(torch.zeros(7, 4))
                self.lm_head = torch.nn.Linear(4, 7, bias=False)
                self.lm_head.requires_grad_(False)

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids, attention_mask, use_cache, logits_to_keep, position_ids=None):
                hidden = self.embedding(input_ids) + self.lora_test[input_ids]
                return SimpleNamespace(logits=self.lm_head(hidden[:, -logits_to_keep:]))

        self.model = TinyModel()
        head = torch.nn.Linear(4, 1); torch.nn.init.zeros_(head.weight); torch.nn.init.zeros_(head.bias)
        self.policy = SimpleNamespace(model=self.model, value_head=head, version=0, trainable=True, metadata={'test_only': True})
        initial = {'version': '1', 'dimension': 'overworld', 'position': {}, 'health': 20,
                   'food': 20, 'inventory': {}, 'time_of_day': 0, 'known_blocks': []}
        self.episodes = []
        for reward, ids in [(1., [2, 3]), (0., [4, 4])]:
            with torch.no_grad(): logprobs, values = completion_statistics(self.model, [0, 1], ids, head)
            self.episodes.append({'task_id': 'x', 'fixture_sha256': 'hash', 'fixture_id': 'f', 'split': 'train', 'policy_version': 0,
                'interface_sha256': 'test-only-interface',
                'initial_observation': initial, 'terminated': True, 'truncated': False, 'terminal_for_learning': True,
                'bootstrap_value': 0., 'reason': 'goal_satisfied' if reward else 'policy_finished', 'reward': reward,
                'success': bool(reward),
                'steps': [{'sample': {'policy_version': 0, 'prompt_ids': [0, 1], 'completion_ids': ids,
                    'completion_mask': [1]*len(ids), 'old_logprobs': logprobs.tolist(), 'old_value': float(values), 'reference_logprobs': None},
                    'transition': {'reward': reward}}]})

    def optimizer(self):
        return self.torch.optim.AdamW(trainable_parameters(self.policy), lr=.01)

    def varied_episodes(self):
        from training.objective import completion_statistics
        episodes = copy.deepcopy(self.episodes)
        for index, episode in enumerate(episodes):
            episode['steps'] = []
            for decision in range(3-index):
                prompt = [0, 1]+[4]*decision
                ids = [2+index, 3]*(decision+1)
                reward = episode['reward'] if decision == 2-index else 0.
                with self.torch.no_grad():
                    probs, value = completion_statistics(self.model, prompt, ids, self.policy.value_head)
                episode['steps'].append({'sample': {'policy_version': 0, 'prompt_ids': prompt,
                    'completion_ids': ids, 'completion_mask': [1]*len(ids), 'old_logprobs': probs.tolist(),
                    'old_value': float(value), 'reference_logprobs': probs.tolist()}, 'transition': {'reward': reward}})
        return episodes

    def test_decision_batches_shuffle_after_gae_and_cover_each_decision_per_epoch(self):
        episodes = self.varied_episodes()
        before = copy.deepcopy(episodes)
        selected = decision_algorithm(2, 2)
        selected['normalize_advantages'] = False
        result = update_group(self.policy, self.optimizer(), episodes, SETTINGS, algorithm=selected, seed=7)
        self.assertEqual(result['optimizer_steps'], 6)
        self.assertEqual(self.policy.version, 6)
        self.assertEqual(episodes, before)
        self.assertEqual(result['advantages'], [1., 0.])
        rng = random.Random(7)
        for epoch in range(2):
            expected = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
            rng.shuffle(expected)
            batches = [update for update in result['updates'] if update['epoch'] == epoch]
            self.assertEqual([len(update['decisions']) for update in batches], [2, 2, 1])
            actual = [(item['episode'], item['decision']) for update in batches for item in update['decisions']]
            self.assertEqual(actual, expected)

    def test_microbatch_size_preserves_chunked_updates_and_adam_state(self):
        episodes = self.varied_episodes()
        outcomes = []
        calls = []
        for size in (1, 2, 3):
            policy = copy.deepcopy(self.policy)
            optimizer = self.torch.optim.AdamW(trainable_parameters(policy), lr=.01)
            shapes = []
            hook = policy.model.register_forward_pre_hook(lambda module, args, kwargs: shapes.append(tuple(kwargs['input_ids'].shape)), with_kwargs=True)
            result = update_group(policy, optimizer, episodes,
                {**SETTINGS, 'completion_chunk_tokens': 2, 'kl_beta': .1}, algorithm=decision_algorithm(3, size), seed=19)
            hook.remove()
            outcomes.append((policy, optimizer.state_dict(), result))
            calls.append(len(shapes))
            self.assertLessEqual(max(shape[0] for shape in shapes), size)
            if size > 1: self.assertGreater(max(shape[0] for shape in shapes), 1)
        self.assertLess(calls[1], calls[0])
        expected, expected_state, expected_result = outcomes[0]
        for policy, state, result in outcomes[1:]:
            for left, right in zip(trainable_parameters(expected), trainable_parameters(policy)):
                self.torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
            for index, values in expected_state['state'].items():
                for key, value in values.items():
                    self.torch.testing.assert_close(value, state['state'][index][key], atol=1e-6, rtol=1e-5)
            for left, right in zip(expected_result['updates'], result['updates']):
                self.assertEqual(left['decisions'], right['decisions'])
                for key in ('actor_loss', 'value_loss', 'approx_kl', 'reference_kl', 'gradient_norm'):
                    self.assertAlmostEqual(left[key], right[key], places=5)

    def test_decision_batches_weight_decisions_equally_across_different_task_lengths(self):
        episodes = self.varied_episodes()
        selected = decision_algorithm(16, 2)
        selected.update(gamma=0., normalize_advantages=False)
        result = update_group(self.policy, self.optimizer(), episodes,
            {**SETTINGS, 'epochs_per_group': 1}, algorithm=selected)
        self.assertEqual(result['optimizer_steps'], 1)
        self.assertAlmostEqual(result['updates'][0]['actor_loss'], -.2, places=6)
        self.assertAlmostEqual(result['updates'][0]['value_loss'], .1, places=6)

    def test_completion_chunk_size_preserves_the_actor_and_critic_update(self):
        from training.objective import completion_statistics
        outcomes=[]
        for chunk in (1,128,1024):
            policy=copy.deepcopy(self.policy);episode=copy.deepcopy(self.episodes[0])
            ids=[2,3,4,5]*75
            with self.torch.no_grad():probs,value=completion_statistics(policy.model,[0,1],ids,policy.value_head)
            episode['steps'][0]['sample'].update(completion_ids=ids,completion_mask=[1]*len(ids),
                old_logprobs=probs.tolist(),old_value=float(value))
            calls=[];hook=policy.model.register_forward_hook(lambda *args:calls.append(1))
            selected=algorithm();selected.update(minibatch_episodes=1,normalize_advantages=False)
            optimizer=self.torch.optim.SGD(trainable_parameters(policy),lr=.01)
            result=update_group(policy,optimizer,[episode],{**SETTINGS,'epochs_per_group':1,
                'completion_chunk_tokens':chunk},algorithm=selected)
            hook.remove()
            self.assertEqual(len(calls),math.ceil(len(ids)/chunk))
            self.assertEqual(result['optimizer_steps'],1)
            outcomes.append([p.detach().clone() for p in trainable_parameters(policy)])
        for result in outcomes[1:]:
            for expected,actual in zip(outcomes[0],result):
                self.assertTrue(self.torch.allclose(expected,actual,atol=1e-6,rtol=1e-5))

    def test_real_ppo_updates_actor_and_critic_without_changing_frozen_weights(self):
        frozen = {name: p.detach().clone() for name, p in self.model.named_parameters() if not p.requires_grad}
        critic = self.policy.value_head.weight.detach().clone()
        result = update_group(self.policy, self.optimizer(), self.episodes, SETTINGS, algorithm=algorithm())
        self.assertEqual(result['optimizer_steps'], 2); self.assertEqual(self.policy.version, 2)
        self.assertFalse(self.torch.equal(self.model.lora_test, self.torch.zeros_like(self.model.lora_test)))
        self.assertFalse(self.torch.equal(critic, self.policy.value_head.weight))
        for name, p in self.model.named_parameters():
            if name in frozen: self.assertTrue(self.torch.equal(p, frozen[name]))
        # Position 0 only appears in the prompt and has no prediction label.
        self.assertTrue(self.torch.equal(self.model.lora_test[0], self.torch.zeros(4)))
        self.assertEqual(len(self.model.lm_head._forward_pre_hooks), 0)
        self.assertTrue(all(math.isfinite(v) for row in result['updates'] for v in row.values() if isinstance(v, float)))

    def test_values_align_with_pre_action_hidden_states(self):
        from training.objective import completion_statistics
        torch = self.torch
        with torch.no_grad():
            self.policy.value_head.weight.fill_(1.)
            self.policy.value_head.bias.zero_()
        _, values = completion_statistics(self.model, [0, 1], [2, 3], self.policy.value_head)
        expected = self.model.embedding(torch.tensor(1)).sum()
        self.assertTrue(torch.allclose(values, expected))
        self.assertEqual(len(self.model.lm_head._forward_pre_hooks), 0)

    def test_ppo_weights_complete_decisions_equally_instead_of_completion_lengths(self):
        from training.objective import completion_statistics
        results = []
        for length in [1, 20]:
            policy = copy.deepcopy(self.policy)
            episode = copy.deepcopy(self.episodes[0])
            episode['steps'] = []
            for ids, reward in [([2]*length, 0.), ([3], 1.)]:
                with self.torch.no_grad():
                    probs, value = completion_statistics(policy.model, [0, 1], ids, policy.value_head)
                episode['steps'].append({'sample': {'policy_version': 0, 'prompt_ids': [0, 1],
                    'completion_ids': ids, 'completion_mask': [1]*len(ids), 'old_logprobs': probs.tolist(),
                    'old_value': float(value)}, 'transition': {'reward': reward}})
            setting = algorithm(); setting.update(minibatch_episodes=1, gamma=0., normalize_advantages=False)
            optimizer = self.torch.optim.AdamW(trainable_parameters(policy), lr=.01)
            result = update_group(policy, optimizer, [episode], {**SETTINGS, 'epochs_per_group': 1}, algorithm=setting)
            results.append(result['updates'][0])
        for result in results:
            self.assertAlmostEqual(result['actor_loss'], -.5, places=5)
            self.assertAlmostEqual(result['value_loss'], .25, places=5)

    def test_value_clipping_has_the_expected_gradient(self):
        from training.objective import clipped_value_loss
        torch = self.torch
        value = torch.tensor([.5], requires_grad=True)
        loss = clipped_value_loss(value, torch.tensor([0.]), torch.tensor([1.]), .2)
        self.assertAlmostEqual(float(loss.detach()), .32, places=6)
        loss.sum().backward(); self.assertEqual(float(value.grad), 0.)

    def test_grpo_zero_variance_skips_but_ppo_still_learns_values(self):
        for episode in self.episodes:
            episode['reward'] = .5; episode['steps'][0]['transition']['reward'] = .5
        optimizer = self.optimizer()
        skipped = update_group(self.policy, optimizer, self.episodes, SETTINGS, algorithm=algorithm('grpo'))
        self.assertEqual(skipped['reason'], 'zero_group_variance'); self.assertEqual(self.policy.version, 0)
        learned = update_group(self.policy, optimizer, self.episodes, SETTINGS, algorithm=algorithm())
        self.assertEqual(learned['optimizer_steps'], 2)

    def test_minibatches_reuse_fixed_old_statistics_and_advance_versions(self):
        frozen_old = copy.deepcopy(self.episodes)
        selected = algorithm(); selected['minibatch_episodes'] = 1
        result = update_group(self.policy, self.optimizer(), self.episodes, SETTINGS, algorithm=selected, seed=33)
        self.assertEqual(result['optimizer_steps'], 4); self.assertEqual(self.policy.version, 4)
        self.assertEqual(self.episodes, frozen_old)
        with self.assertRaisesRegex(ValueError, 'Off-policy'):
            update_group(self.policy, self.optimizer(), self.episodes, SETTINGS, algorithm=selected)

    def test_eval_and_invalid_critic_buffers_are_rejected_before_update(self):
        self.episodes[0]['split'] = 'eval'
        with self.assertRaisesRegex(ValueError, 'Evaluation'): update_group(self.policy, self.optimizer(), self.episodes, SETTINGS, algorithm=algorithm())
        self.episodes[0]['split'] = 'train'
        self.episodes[0]['steps'][0]['sample']['old_value'] = math.nan
        with self.assertRaisesRegex(ValueError, 'value'): validate_group(self.episodes, 2)

    def test_budget_failure_never_starts_optimizer_step(self):
        optimizer = self.optimizer(); before = self.model.lora_test.detach().clone()
        with self.assertRaises(InfrastructureError) as caught:
            update_group(self.policy, optimizer, self.episodes, SETTINGS, deadline=time.monotonic()-1, algorithm=algorithm())
        self.assertEqual(caught.exception.applied_optimizer_steps, 0)
        self.assertTrue(self.torch.equal(before, self.model.lora_test)); self.assertEqual(self.policy.version, 0)

    def test_partial_update_failure_records_actual_progress(self):
        optimizer = self.optimizer(); original = optimizer.step; steps = 0
        def fail_second(*args, **kwargs):
            nonlocal steps
            steps += 1
            if steps == 2: raise RuntimeError('test optimizer failure')
            return original(*args, **kwargs)
        optimizer.step = fail_second
        with self.assertRaisesRegex(RuntimeError, 'test optimizer failure') as caught:
            update_group(self.policy, optimizer, self.episodes, SETTINGS, algorithm=algorithm())
        self.assertEqual(caught.exception.applied_optimizer_steps, 1)
        self.assertTrue(caught.exception.update_state_uncertain); self.assertEqual(self.policy.version, 1)

    def test_checkpoint_roundtrip_restores_critic_optimizer_rng_and_next_group(self):
        from training.checkpoint import save_checkpoint, restore_checkpoint
        from training.config import read_config
        from training.policy import HFPolicy
        from unittest.mock import patch
        torch = self.torch
        policy = self.policy; optimizer = self.optimizer()
        update_group(policy, optimizer, self.episodes, SETTINGS, algorithm=algorithm())
        # Test-only serialization callbacks: exercise complete boundary/RNG logic
        # without claiming to load real Qwen/PEFT weights.
        def save(directory):
            directory.mkdir(); torch.save(policy.model.state_dict(), directory/'actor.pt')
            torch.save(policy.value_head.state_dict(), directory/'value_head.pt')
        def load(directory):
            policy.model.load_state_dict(torch.load(directory/'actor.pt', weights_only=True))
            policy.value_head.load_state_dict(torch.load(directory/'value_head.pt', weights_only=True))
            policy.version = json.loads((directory.parent/'checkpoint.json').read_text())['policy_version']
        policy.save = save; policy.load_training_adapter = load
        config = read_config(ROOT/'configs/rl/train-actor-ppo-qwen35.json')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = copy.deepcopy(policy.model.state_dict()); critic = copy.deepcopy(policy.value_head.state_dict())
            save_checkpoint(root, policy, optimizer, config, 'interface', 1)
            expected_random = (random.random(), torch.rand(1).item())
            with torch.no_grad(): policy.model.lora_test.add_(2); policy.value_head.weight.add_(3)
            policy.version = 99
            with patch('training.checkpoint.local_path', lambda value: Path(value) if Path(value).is_absolute() else ROOT/value):
                start = restore_checkpoint(root, policy, optimizer, config, 'interface')
            self.assertEqual(start, 1); self.assertEqual(policy.version, 2)
            self.assertEqual((random.random(), torch.rand(1).item()), expected_random)
            for name, value in expected.items(): self.assertTrue(torch.equal(value, policy.model.state_dict()[name]))
            for name, value in critic.items(): self.assertTrue(torch.equal(value, policy.value_head.state_dict()[name]))
            self.assertTrue(optimizer.state)
            (root/'adapter/actor.pt').write_bytes(b'corrupted')
            with patch('training.checkpoint.local_path', lambda value: Path(value) if Path(value).is_absolute() else ROOT/value):
                with self.assertRaisesRegex(ValueError, 'mismatch'): restore_checkpoint(root, policy, optimizer, config, 'interface')

    @unittest.skipUnless(importlib.util.find_spec('transformers') and importlib.util.find_spec('peft'), 'Transformers/PEFT integration dependencies required')
    def test_tiny_random_qwen_peft_ppo_and_production_adapter_reload(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from peft import LoraConfig, get_peft_model
        from training.policy import HFPolicy
        from training.objective import completion_statistics
        from training.checkpoint import save_checkpoint, restore_checkpoint
        torch = self.torch
        config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=32, attention_dropout=0.)
        model = Qwen3ForCausalLM(config); model.requires_grad_(False)
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        model.eval()
        policy = HFPolicy.__new__(HFPolicy)
        policy.model = model; policy.value_head = torch.nn.Linear(32, 1)
        torch.nn.init.zeros_(policy.value_head.weight); torch.nn.init.zeros_(policy.value_head.bias)
        policy.trainable = True; policy.version = 0; policy.config = {'test_only_random_model': True}
        policy.metadata = {'model': 'test-only-random-Qwen3', 'revision': 'test-only', 'quantization': 'none',
            'lora_targets': ['q_proj', 'v_proj'], 'lora_r': 2, 'lora_alpha': 4}
        # Tokenizer is not used in this scoring/adapter test; mark that explicitly.
        policy.tokenizer = SimpleNamespace(save_pretrained=lambda path: (Path(path)/'test-tokenizer-marker.txt').write_text('No tokenizer used by this test'))
        episodes = copy.deepcopy(self.episodes)
        for episode in episodes:
            sample = episode['steps'][0]['sample']
            with torch.no_grad(): old, values = completion_statistics(model, sample['prompt_ids'], sample['completion_ids'], policy.value_head)
            sample['old_logprobs'] = old.tolist(); sample['old_value'] = float(values)
        optimizer = torch.optim.AdamW(trainable_parameters(policy), lr=.001)
        result = update_group(policy, optimizer, episodes, {**SETTINGS, 'epochs_per_group': 1}, algorithm=algorithm())
        self.assertEqual(result['optimizer_steps'], 1)
        expected = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        saved_head = copy.deepcopy(policy.value_head.state_dict())
        run_config = read_config(ROOT/'configs/rl/train-actor-ppo-qwen35.json'); run_config['policy'] = policy.config
        with tempfile.TemporaryDirectory(prefix='cpu-peft-test-', dir=ROOT/'runs') as temporary:
            directory = Path(temporary)
            save_checkpoint(directory, policy, optimizer, run_config, 'test-interface', 1)
            with torch.no_grad():
                for p in trainable_parameters(policy): p.zero_()
            restore_checkpoint(directory, policy, optimizer, run_config, 'test-interface')
            for name, p in model.named_parameters():
                if name in expected:
                    self.assertTrue(p.requires_grad); self.assertTrue(torch.equal(p, expected[name]))
            for name, tensor in saved_head.items(): self.assertTrue(torch.equal(tensor, policy.value_head.state_dict()[name]))
            # Frozen PPO collectors must restore the saved critic, not a fresh head.
            policy.trainable=False
            with torch.no_grad():
                policy.value_head.weight.zero_();policy.value_head.bias.zero_()
            policy.load_evaluation_adapter(directory/'adapter')
            for name,tensor in saved_head.items():self.assertTrue(torch.equal(tensor,policy.value_head.state_dict()[name]))
            self.assertFalse(any(p.requires_grad for p in policy.value_head.parameters()))
            self.assertIn('checkpoint_critic_sha256',policy.metadata)
            with torch.no_grad():
                for p in trainable_parameters(policy): p.zero_()
            # Actor-only evaluation can consume a PPO checkpoint without a critic.
            policy.trainable = False; policy.value_head = None
            policy.load_evaluation_adapter(directory/'adapter')
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            for name, p in model.named_parameters():
                if name in expected: self.assertTrue(torch.equal(p, expected[name]))

    def test_trainer_dispatch_checkpoint_and_resume_with_test_only_collector(self):
        from training.trainer import run
        from training.interface import interface_manifest
        from unittest.mock import patch
        torch = self.torch
        policy = self.policy
        config = read_config(ROOT/'configs/rl/train-actor-ppo-qwen35.json')
        config.update(max_groups=1, group_size=2, task_ids=['inventory-sort'])
        policy.config = config['policy']
        env = SimpleNamespace(spec={'tools': []})
        contract = interface_manifest(policy.config, [])
        collected = []
        def collect(*args, **kwargs):
            from training.objective import completion_statistics
            episode = copy.deepcopy(self.episodes[len(collected)%2]); collected.append(args[2])
            episode.update(task_id=args[2], policy_version=policy.version, interface_sha256=contract['sha256'])
            sample = episode['steps'][0]['sample']; sample['policy_version'] = policy.version
            with torch.no_grad(): probs, values = completion_statistics(policy.model, sample['prompt_ids'], sample['completion_ids'], policy.value_head)
            sample.update(old_logprobs=probs.tolist(), old_value=float(values))
            return episode
        def save(path):
            path.mkdir(); torch.save(policy.model.state_dict(), path/'actor.pt')
            torch.save(policy.value_head.state_dict(), path/'value_head.pt')
        def load(path):
            policy.model.load_state_dict(torch.load(path/'actor.pt', weights_only=True))
            policy.value_head.load_state_dict(torch.load(path/'value_head.pt', weights_only=True))
            policy.version = json.loads((path.parent/'checkpoint.json').read_text())['policy_version']
        policy.save = save; policy.load_training_adapter = load
        with tempfile.TemporaryDirectory(prefix='cpu-trainer-test-', dir=ROOT/'runs') as temporary:
            root = Path(temporary)
            first = root/'first'; first.mkdir()
            with patch('training.trainer.collect_episode', collect):
                result = run(config, policy, env, first, train=True)
            self.assertEqual(len(collected), 2); self.assertEqual(result['optimizer_steps'], 2)
            self.assertTrue((first/'group-0000/checkpoint.json').is_file())
            config['max_groups'] = 2
            resumed = root/'resumed'; resumed.mkdir()
            with patch('training.trainer.collect_episode', collect):
                result = run(config, policy, env, resumed, train=True, resume=first/'group-0000')
            self.assertEqual(result['start_group'], 1); self.assertEqual(len(collected), 4)
            self.assertEqual(policy.version, 4); self.assertTrue((resumed/'group-0001/checkpoint.json').is_file())
            policy.trainable = False
            evaluated = root/'evaluation'; evaluated.mkdir(); before = policy.version
            with patch('training.trainer.collect_episode', collect):
                result = run({**config, 'max_groups': 1}, policy, env, evaluated, train=False)
            self.assertEqual(result['optimizer_steps'], 0); self.assertEqual(policy.version, before)
            self.assertFalse((evaluated/'group-0000/checkpoint.json').exists())


if __name__ == '__main__': unittest.main()
