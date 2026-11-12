"""Dispatch/scoring ordering and CPU likelihood equivalence; no game/GPU run."""
import copy
import asyncio
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.interrupt_grpo import NativeClient, worker_async, scoring_barrier
from training.interrupt_metrics import atomic_json
from training.interrupt_scenarios import digest
from training.policy import HFPolicy


class RecordingPolicy:
    def __init__(self, *args, **kwargs):
        self.version = 0
        self.config = dict(model='test-only-policy')
        self.metadata = {}
        self.value_head = None
        self.scored = []

    def encode(self, messages, tools):
        return [1, 2]

    def sample(self, prompt_ids, tools, **kwargs):
        if not kwargs['defer_scoring']:
            raise AssertionError('Interrupt dispatch must not wait for scores')
        return dict(policy_version=0, prompt_ids=prompt_ids, completion_ids=[3],
                    old_logprobs=None, reference_logprobs=None, scoring_pending=True,
                    message=dict(role='assistant', content=None, tool_calls=[]))

    def score_sample(self, sample):
        self.scored.append(sample)
        sample.update(old_logprobs=[-.5], scoring_pending=False)


class DeferredInterruptScoring(unittest.IsolatedAsyncioTestCase):
    async def test_action_returns_before_any_scoring_and_deadline_is_enforced(self):
        policy = RecordingPolicy()
        client = NativeClient(policy, True, time.monotonic()+100)
        client.reset_case(3)
        response = await client.complete([dict(role='user', content='act')], [])
        self.assertEqual(response['resolved_model'], 'test-only-policy')
        self.assertEqual(policy.scored, [])
        self.assertTrue(client.steps[0]['sample']['scoring_pending'])
        with self.assertRaisesRegex(TimeoutError, 'budget'):
            client.score_episode(time.monotonic()-1)
        self.assertEqual(policy.scored, [])
        client.score_episode(time.monotonic()+100)
        self.assertEqual(len(policy.scored), 1)
        self.assertFalse(client.steps[0]['sample']['scoring_pending'])

    async def test_worker_scores_only_after_case_cleanup_and_saves_likelihoods(self):
        order = []
        class Policy(RecordingPolicy):
            def score_sample(self, sample):
                self_test.assertEqual(order[-1], 'game_closed')
                order.append('scored')
                super().score_sample(sample)
        class Runtime:
            def __init__(self, *args):
                self.cleanup_errors = []
            async def start_server(self):
                order.append('server_started')
            def close(self):
                order.append('server_closed')
        async def finished_case(runtime, spec, client, directory, deadline):
            directory.mkdir()
            client.reset_case(1)
            await client.complete([], [])
            order.extend(['action_executed', 'followup_finished', 'game_closed'])
            return dict(status='finished', cleanup_errors=[])
        def checked_episode(record, steps, *args):
            self.assertEqual(order[-1], 'scored')
            self.assertEqual(steps[0]['sample']['old_logprobs'], [-.5])
            return dict(test_only=True)
        self_test = self
        payload = dict(index=0, game_port=25565, settings={}, adapter='unused',
                       config=dict(policy={}, seed=1, episode_seconds=120,
                                   max_turns=16, algorithm=dict(name='grpo'), optimizer=dict(kl_beta=.01)),
                       policy_version=0, members=[dict(index=0, sampling_seed=1)],
                       scene={}, interface_sha256='test')
        summary = dict(episodes=[])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary:
            with patch.dict('sys.modules', torch=SimpleNamespace(set_num_threads=lambda n: None)), \
                 patch('training.policy.HFPolicy', Policy), \
                 patch('training.interrupt_grpo.ScenarioRuntime', Runtime), \
                 patch('training.interrupt_grpo.case', finished_case), \
                 patch('training.interrupt_grpo.episode_record', checked_episode):
                await worker_async(payload, Path(temporary), time.monotonic()+1000, summary)
            saved = json.loads((Path(temporary)/'member-00/policy-samples.json').read_text())
        self.assertFalse(saved[0]['sample']['scoring_pending'])
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(order, ['server_started', 'action_executed', 'followup_finished',
                                 'game_closed', 'scored', 'server_closed'])

    async def test_group_scoring_waits_for_every_member_of_every_worker(self):
        closed, scored = [], []
        class Policy(RecordingPolicy):
            def score_sample(self, sample):
                self_test.assertEqual(len(closed), 4, 'A peer still has gameplay pending')
                scored.append(sample)
                super().score_sample(sample)
        class Runtime:
            def __init__(self, output, *args):
                self.index = int(output.name[-2:])
                self.cleanup_errors = []
            async def start_server(self):
                pass
            def close(self):
                pass
        async def finished_case(runtime, spec, client, directory, deadline):
            directory.mkdir()
            client.reset_case(runtime.sampling_seed)
            await client.complete([], [])
            await asyncio.sleep(.03 if runtime.index else 0)
            closed.append(str(directory))
            return dict(status='finished', cleanup_errors=[])
        self_test = self
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary:
            root = Path(temporary)
            config = dict(policy={}, seed=1, workers=2, episode_seconds=120,
                          max_turns=16, algorithm=dict(name='grpo'), optimizer=dict(kl_beta=.01))
            jobs = []
            summaries = []
            with patch.dict('sys.modules', torch=SimpleNamespace(set_num_threads=lambda n: None)), \
                 patch('training.policy.HFPolicy', Policy), \
                 patch('training.interrupt_grpo.ScenarioRuntime', Runtime), \
                 patch('training.interrupt_grpo.case', finished_case), \
                 patch('training.interrupt_grpo.episode_record', return_value=dict(test_only=True)):
                for index in range(2):
                    output = root/f'worker-{index:02d}'
                    output.mkdir()
                    payload = dict(index=index, game_port=25565+index, settings={}, adapter=None,
                                   config=config, policy_version=0,
                                   members=[dict(index=m, sampling_seed=m) for m in range(index,4,2)],
                                   scene={}, interface_sha256='test')
                    summary = dict(episodes=[])
                    summaries.append(summary)
                    jobs.append(worker_async(payload, output, time.monotonic()+1000, summary))
                await asyncio.gather(*jobs)
            self.assertEqual(len(scored), 4)
            self.assertTrue(all(s['status']=='complete' and len(s['episodes'])==2 for s in summaries))

    async def test_failed_peer_or_wrong_group_cannot_release_scoring_barrier(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            output=root/'worker-00';output.mkdir()
            peer=root/'worker-01';peer.mkdir()
            payload=dict(index=0,config=dict(workers=2),scene={},policy_version=0,interface_sha256='test')
            atomic_json(peer/'worker-result.json',dict(status='failed'))
            with self.assertRaisesRegex(RuntimeError,'Peer collection failed'):
                await scoring_barrier(payload,output,time.monotonic()+1)
            (peer/'worker-result.json').unlink()
            atomic_json(peer/'collection-complete.json',dict(worker=1,scene_sha256=digest({}),
                        policy_version=99,interface_sha256='test'))
            with self.assertRaisesRegex(ValueError,'identity mismatch'):
                await scoring_barrier(payload,output,time.monotonic()+1)
            (peer/'collection-complete.json').unlink()
            with self.assertRaisesRegex(TimeoutError,'deadline'):
                await scoring_barrier(payload,output,time.monotonic()-1)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'CPU PyTorch and Transformers are required')
class DeferredLikelihoodEquivalence(unittest.TestCase):
    def policy(self):
        import torch
        class ToyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.arange(25).reshape(5, 5).float()/10)
                self.adapter_enabled = True
                self.scoring_calls = 0
            def generate(self, input_ids, **kwargs):
                return torch.cat([input_ids, torch.tensor([[2, 3]])], dim=1)
            def forward(self, input_ids, attention_mask, use_cache, logits_to_keep):
                self.scoring_calls += 1
                logits = self.weight[input_ids]
                if self.adapter_enabled:
                    logits = logits + torch.tensor([.1, -.2, .3, -.4, .5])
                return SimpleNamespace(logits=logits[:, -logits_to_keep:])
            @contextmanager
            def disable_adapter(self):
                self.adapter_enabled = False
                try:
                    yield
                finally:
                    self.adapter_enabled = True
        policy = HFPolicy.__new__(HFPolicy)
        policy.model = ToyModel()
        policy.value_head = None
        policy.version = 7
        policy.stop_ids = [3]
        policy.config = dict(temperature=1., top_p=1., top_k=0, max_new_tokens=256)
        policy.tokenizer = SimpleNamespace(eos_token_id=3, decode=lambda *args, **kwargs: 'test')
        return policy

    def test_deferred_and_synchronous_scores_match_without_changing_response(self):
        policy = self.policy()
        message = dict(role='assistant', content=None, tool_calls=[])
        with patch('training.policy.parse_tools', return_value=message):
            pending = policy.sample([0, 1], [], 1, reference=True, defer_scoring=True)
            self.assertEqual(policy.model.scoring_calls, 0)
            self.assertIsNone(pending['old_logprobs'])
            response = copy.deepcopy(pending['message'])
            action_ready_seconds = pending['inference_seconds']
            policy.score_sample(pending)
            self.assertEqual(policy.model.scoring_calls, 2)
            synchronous = policy.sample([0, 1], [], 1, reference=True)
        for key in ('prompt_ids', 'completion_ids', 'old_logprobs', 'reference_logprobs', 'message'):
            self.assertEqual(pending[key], synchronous[key])
        self.assertNotEqual(pending['old_logprobs'], pending['reference_logprobs'])
        self.assertEqual(pending['message'], response)
        self.assertEqual(pending['inference_seconds'], action_ready_seconds)
        self.assertGreaterEqual(pending['generation_seconds'], 0)
        self.assertGreaterEqual(pending['scoring_seconds'], 0)
        self.assertFalse(pending['scoring_pending'])
        with self.assertRaisesRegex(ValueError, 'already scored'):
            policy.score_sample(pending)

    def test_policy_drift_is_rejected_and_failed_reference_stays_pending(self):
        policy = self.policy()
        with patch('training.policy.parse_tools', return_value=dict(role='assistant', content='test')):
            sample = policy.sample([0, 1], [], 1, reference=True, defer_scoring=True)
        policy.version += 1
        with self.assertRaisesRegex(ValueError, 'different policy'):
            policy.score_sample(sample)
        self.assertEqual(policy.model.scoring_calls, 0)
        policy.version -= 1
        with patch('training.policy.completion_logprobs', side_effect=RuntimeError('reference failed')):
            with self.assertRaisesRegex(RuntimeError, 'reference failed'):
                policy.score_sample(sample)
        self.assertTrue(sample['scoring_pending'])
        self.assertIsNone(sample['old_logprobs'])
        self.assertIsNone(sample['reference_logprobs'])
        self.assertTrue(policy.model.adapter_enabled)


if __name__ == '__main__':
    unittest.main()
