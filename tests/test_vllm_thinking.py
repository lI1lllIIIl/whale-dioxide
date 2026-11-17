"""CPU contracts for phased sampling and PPO; not a GPU/gameplay result."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from harness.runner import HarnessOptions, Mode, ModeOptions
from training.fragments import GameClock, WorldBoundary
from training.vllm_thinking import CollectionWorld, train, score_episodes, sampling_config
from training.thinking_segments import retained_episode
from training.rollout import validate_group
from tests.test_thinking_segments import session_fixture, collect_fixture, config_fixture, ScorerFixture
from tests.test_survival_fragments import GameDouble, PolicyDouble, TOOLS
from training.config import ROOT
from training.vllm_policy import VLLMPolicy


def collection_world(game, policies=None):
    policies = policies or {m: PolicyDouble(m, game, finish_after=2 if m == Mode.TASK else None) for m in Mode}
    c = dict(role='survival-thinking', goal='survive', seed=0, fragment_decisions=1,
        task_max_decisions=2, task_max_seconds=600, episode_seconds=900, max_turns=1000)
    options = HarnessOptions(modes={m: ModeOptions(model=None, prompt=m.value+' prompt',
        tools=[] if m == Mode.THINKING else TOOLS, execute=game.execute, observe=game.observe) for m in Mode},
        initial_mode=Mode.THINKING, max_turns=1001, progress=game.progress,
        log=lambda kind, data: game.events.append((kind, copy.deepcopy(data))))
    world = CollectionWorld(c, policies, Path('/unused'), 0, time.monotonic()+2000,
        dict(sha256='test-interface'))
    session = world.make_collector(options)
    session.clock = session.tasks.clock = GameClock(clock=lambda: game.t)
    world.collector = session
    return world, policies


class DeferredCollectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_continuous_fragments_keep_world_clock_running_and_refresh_observation(self):
        game = GameDouble()
        observation = game.observation
        def ticking_observation():
            return dict(observation(), time_of_day=6000+int(game.t))
        game.observation = ticking_observation
        world, policies = collection_world(game)
        for policy in policies.values():
            policy.value = lambda *_: self.fail('critic evaluated during collection')
            policy.score_sample = lambda *_: self.fail('sample scored during collection')
        first = await world.collector.collect()
        self.assertEqual(first['reason'], 'collection_cutoff')
        self.assertFalse(world.frozen)
        self.assertFalse(world.collector.clock.paused)
        self.assertIsNone(world.collector.runtime.pending_request)
        game.t += 17  # Caller writes a fragment while the live world advances.
        self.assertEqual(world.collector.clock.now(), first['game_seconds']+17)
        fresh_time = game.observation()['time_of_day']
        await world.collector.collect()  # No tick-unfreeze or clock resume.
        request = json.loads(policies[Mode.THINKING].requests[1][-1]['content'])
        self.assertEqual(request['state']['time_of_day'], fresh_time)
        self.assertFalse(world.collector.clock.paused)

    async def test_thinking_started_before_cutoff_delivers_its_handoff_without_starting_task(self):
        game = GameDouble()
        class LateThinking(PolicyDouble):
            def sample(self, *args, **kwargs):
                self.last_budget = kwargs['max_time']
                sample = super().sample(*args, **kwargs)
                game.t += 5
                return sample
        policies = {m: (LateThinking if m == Mode.THINKING else PolicyDouble)(m, game) for m in Mode}
        world, _ = collection_world(game, policies)
        game.t = 899
        with self.assertRaisesRegex(WorldBoundary, 'world_time_budget'):
            await world.collector.collect()
        self.assertEqual(policies[Mode.THINKING].last_budget, 110)
        self.assertEqual((policies[Mode.THINKING].n, policies[Mode.TASK].n), (1, 0))
        self.assertEqual(world.collector.runtime.switches, 1)
        self.assertTrue(world.collector.thinking_steps[0]['accepted'])
        self.assertFalse(any(kind == 'generation_discarded' for kind, _ in game.events))

    async def test_task_generation_and_tool_started_before_cutoff_finish_without_another_generation(self):
        for crosses_during in ('generation', 'tool'):
            with self.subTest(crosses_during=crosses_during):
                game = GameDouble()
                class LateTask(PolicyDouble):
                    def sample(self, *args, **kwargs):
                        self.last_budget = kwargs['max_time']
                        sample = super().sample(*args, **kwargs)
                        if self.mode == Mode.TASK and crosses_during == 'generation': game.t += 5
                        return sample
                execute = game.execute
                async def late_tool(call, args):
                    game.t += 7
                    return await execute(call, args)
                game.execute = late_tool
                policies = {m: LateTask(m, game) for m in Mode}
                world, _ = collection_world(game, policies)
                game.t = 895
                with self.assertRaisesRegex(WorldBoundary, 'world_time_budget'):
                    await world.collector.collect()
                self.assertEqual(policies[Mode.TASK].last_budget, 110)
                self.assertEqual((policies[Mode.THINKING].n, policies[Mode.TASK].n), (1, 1))
                self.assertEqual(game.gathers, 1)
                self.assertEqual(world.collector.observation['inventory']['oak_log'], 1)
                self.assertEqual(world.collector.tasks.current['decisions'], 1)
                self.assertGreater(world.collector.clock.now(), 900)

    async def test_final_task_return_remains_in_the_retained_thinking_prefix(self):
        game = GameDouble()
        class LateReturn(PolicyDouble):
            def sample(self, *args, **kwargs):
                sample = super().sample(*args, **kwargs)
                if self.mode == Mode.TASK: game.t += 5
                return sample
        policies = {m: LateReturn(m, game, finish_after=1 if m == Mode.TASK else None) for m in Mode}
        world, _ = collection_world(game, policies)
        game.t = 898
        fragment = await world.collector.collect()
        self.assertTrue(world.collector.world_done)
        world.collector.retain_thinking_tail()
        episode = retained_episode(world.collector, collection_reason='world_time_budget')
        self.assertEqual(policies[Mode.THINKING].n, 1)
        self.assertEqual(episode['logical_tasks'][0]['end_kind'], 'returned')
        self.assertTrue(episode['logical_tasks'][0]['normal_return'])
        self.assertGreater(episode['game_seconds'], 900)
        self.assertEqual(fragment['reason'], 'world_time_budget')

    async def test_soft_play_cutoff_does_not_relax_the_hard_run_deadline(self):
        game = GameDouble()
        class HardDeadline(PolicyDouble):
            def sample(self, *args, **kwargs):
                sample = super().sample(*args, **kwargs)
                world.deadline = time.monotonic()+119
                return sample
        policies = {m: HardDeadline(m, game) for m in Mode}
        world, _ = collection_world(game, policies)
        with self.assertRaisesRegex(WorldBoundary, 'run_budget'):
            await world.collector.collect()
        self.assertEqual(world.collector.runtime.switches, 0)
        self.assertEqual(world.collector.thinking_steps, [])

    async def test_sampler_retains_native_chosen_token_likelihoods_for_ppo(self):
        class Engine:
            async def generate(self,prompt,params,request_id,**kwargs):
                self.parameters=params
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[3,4],finish_reason='stop',
                    logprobs=[{3:SimpleNamespace(logprob=-.3)},{4:SimpleNamespace(logprob=-.4)}])])
        policy=object.__new__(VLLMPolicy)
        policy.config=dict(temperature=1.,top_p=1.,top_k=0,max_new_tokens=2,family='qwen3')
        policy.engine=Engine(); policy.adapter=None; policy.stop_ids=[99]; policy.version=0
        policy.tokenizer=SimpleNamespace(decode=lambda *a,**k:'text');policy.log=lambda *_:None
        policy.record_logprobs=True
        with patch.dict('sys.modules',{'vllm':SimpleNamespace(SamplingParams=lambda **kw:kw)}):
            sample=await policy.sample_async([1],[],1)
        self.assertEqual(policy.engine.parameters['logprobs'],0)
        self.assertEqual(sample['behavior_logprobs'],[-.3,-.4])
        self.assertIsNone(sample['old_logprobs'])
        self.assertTrue(sample['scoring_pending'])

    async def test_vllm_boundaries_never_fabricate_critic_or_score_before_play_ends(self):
        game=GameDouble(); session,policies=session_fixture(game)
        session.defer_behavior_scoring=True
        for policy in policies.values():
            original=policy.sample
            def pending(*args,_sample=original,**kwargs):
                sample=_sample(*args,**kwargs)
                sample.update(old_logprobs=None,scoring_pending=True,behavior_logprobs=[-1.])
                sample.pop('old_value',None)
                return sample
            policy.sample=pending
            policy.value=lambda *_: self.fail('critic evaluated during vLLM collection')
            policy.score_sample=lambda *_: self.fail('behavior scored during vLLM collection')
        fragments=await collect_fixture(session)
        self.assertTrue(any(f['bootstrap_value'] is None for f in fragments if f.get('truncated')))
        episode=retained_episode(session,collection_reason='world_time_budget')
        self.assertEqual(episode['bootstrap_value'],0.)
        self.assertTrue(all(s['sample']['scoring_pending'] for s in episode['steps']))
        self.assertTrue(all('old_value' not in s['sample'] for s in episode['steps']))
        # No partially prepared fragment or retained prefix is trainable yet.
        with self.assertRaises((ValueError,TypeError)):
            validate_group([episode],1,algorithm='ppo')

    async def test_scorer_failure_preserves_evidence_without_returning_trainable_batch(self):
        game=GameDouble(); session,_=session_fixture(game)
        await collect_fixture(session)
        episode=retained_episode(session,collection_reason='world_time_budget')
        class FailedScorer(ScorerFixture):
            async def score(self,request): raise ValueError('explicit API failure')
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-phased-rm-') as temp:
            root=Path(temp); collection=root/'collect'; collection.mkdir(); out=root/'update';out.mkdir()
            path=collection/'episode.json';path.write_text(json.dumps(episode))
            (collection/'manifest.json').write_text(json.dumps(dict(status='completed',worlds=[
                dict(world_index=0,status='collected',episode=str(path.relative_to(ROOT)))])))
            with self.assertRaisesRegex(ValueError,'explicit API failure'):
                await score_episodes(config_fixture(),collection,out,FailedScorer())
            self.assertTrue((out/'world-0000/reward-input.json').is_file())
            self.assertTrue((out/'world-0000/reward-error.json').is_file())
            self.assertEqual(json.loads((out/'world-0000/episode.json').read_text())['external_reward_status'],'pending')

    async def test_failed_world_does_not_discard_completed_world_or_rewrite_failure(self):
        game=GameDouble();session,_=session_fixture(game);await collect_fixture(session)
        episode=retained_episode(session,collection_reason='world_time_budget')
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-phased-partial-') as temp:
            root=Path(temp);collection=root/'collect';collection.mkdir();out=root/'update';out.mkdir()
            path=collection/'episode.json';path.write_text(json.dumps(episode))
            manifest=collection/'manifest.json'
            manifest.write_text(json.dumps(dict(status='failed',worlds=[
                dict(world_index=0,status='failed',error='explicit disconnect fixture'),
                dict(world_index=1,status='collected',episode=str(path.relative_to(ROOT)))])))
            original=manifest.read_bytes()
            episodes=await score_episodes(config_fixture(),collection,out,ScorerFixture())
            self.assertEqual(len(episodes),1)
            self.assertEqual(episodes[0]['external_reward_status'],'scored')
            self.assertEqual(manifest.read_bytes(),original)
            self.assertFalse((out/'world-0000').exists())


class SchedulingTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch'),'Requires the training runtime')
    def test_critic_scoring_keeps_actual_behavior_probabilities(self):
        import torch
        from training.policy import HFPolicy
        policy=object.__new__(HFPolicy);policy.version=0;policy.model=SimpleNamespace(eval=lambda:None)
        policy.value_head=object()
        sample=dict(policy_version=0,scoring_pending=True,reference_requested=False,
            prompt_ids=[1],completion_ids=[2,3],behavior_logprobs=[-.3,-.4])
        with patch('training.policy.completion_statistics',return_value=(torch.tensor([-.31,-.42]),torch.tensor(1.25))):
            policy.score_sample(sample)
        self.assertEqual(sample['old_logprobs'],[-.3,-.4])
        self.assertEqual(sample['old_value'],1.25)
        self.assertFalse(sample['scoring_pending'])
        self.assertAlmostEqual(sample['behavior_hf_logprob_difference']['max_abs'],.02,places=6)

    def test_every_update_receives_completed_collection_and_next_round_uses_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-phased-order-') as temp:
            out=Path(temp)
            c=dict(rounds=3,initial_checkpoint=None,world_seed_start=100,max_worlds=8,max_run_seconds=14400,
                collect_timeout_seconds=100,update_timeout_seconds=100)
            calls=[]
            def launch(command,timeout):
                phase=command[5]; directory=Path(command[command.index('--output')+1]);directory.mkdir()
                config=json.loads(Path(command[command.index('--config')+1]).read_text())
                index=len(calls)//2
                self.assertEqual(config['world_seed_start'],100+index*8)
                self.assertEqual(config['initial_checkpoint'],None if index==0 else f'runs/explicit-fixture-{index}')
                if phase=='update':
                    collection=Path(command[command.index('--collection')+1])
                    self.assertEqual(json.loads((collection/'manifest.json').read_text())['status'],'completed')
                result=dict(status='completed',checkpoint=f'runs/explicit-fixture-{index+1}',
                    optimizer_steps=8,policy_version_final=(index+1)*8)
                (directory/'manifest.json').write_text(json.dumps(result));calls.append(phase)
            with patch('training.vllm_thinking.configured_scorer'), \
                 patch('scripts.workspace.archive_sources',return_value={}):
                result=train(c,out,run=launch)
            self.assertEqual(calls,['collect','update']*3)
            self.assertEqual(result['status'],'completed')
            self.assertEqual(result['checkpoint'],'runs/explicit-fixture-3')

    def test_role_mapping_keeps_task_and_thinking_adapters_separate(self):
        c=dict(policy='thinking-config',task_policy='task-config',initial_checkpoint='runs/previous',
            task_adapter=None,interrupt_adapter='runs/interrupt/adapter')
        result=sampling_config(c)
        self.assertEqual(result['policy'],'task-config')
        self.assertEqual(result['thinking_policy'],'thinking-config')
        self.assertEqual(result['thinking_adapter'],'runs/previous/adapter')
        self.assertEqual(result['interrupt_adapter'],c['interrupt_adapter'])
        self.assertNotIn('thinking_adapter',c)


class ExperimentEvaluationTests(unittest.TestCase):
    def test_real_launcher_config_reaches_frozen_eval_with_final_checkpoint_and_failure_status(self):
        from scripts.experiments.thinking_experiment import run
        from training.survival_eval import thinking_evaluation_config, FrozenRollout
        from tests.test_survival_eval import FrozenPolicy, rollout
        source=json.loads((ROOT/'configs/rl/survival-thinking-vllm-deepseek.json').read_text())
        commands=[]
        def launch(command,**kwargs):
            commands.append(command)
            path=Path(command[command.index('--output')+1]);path.mkdir()
            config=json.loads(Path(command[command.index('--config')+1]).read_text())
            if len(commands)==1:
                result=dict(status='completed',checkpoint='runs/fixture-final-checkpoint')
            else:
                self.assertIn('training.survival_eval',command)
                self.assertIn('--thinking-experiment',command)
                frozen=thinking_evaluation_config(config,config['initial_checkpoint'])
                self.assertEqual(frozen['thinking_adapter'],str(ROOT/'runs/fixture-final-checkpoint/adapter'))
                self.assertEqual(frozen['policy'],source['task_policy'])
                game=GameDouble();policies={m:FrozenPolicy(m,game) for m in Mode}
                rollout(game,policies) # Constructor enforces every role frozen.
                self.assertTrue(all(not p.trainable for p in policies.values()))
                result=dict(status='failed')
            (path/'manifest.json').write_text(json.dumps(result))
            return SimpleNamespace(returncode=0 if len(commands)==1 else 1)
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-launcher-test-') as temp:
            config=Path(temp)/'source.json';config.write_text(json.dumps(source))
            output=Path(temp)/'result'
            with self.assertRaisesRegex(RuntimeError,'evaluation failed'):run(config,output,launch=launch)
            result=json.loads((output/'finished.json').read_text())
            self.assertEqual(result['training_status'],'completed')
            self.assertEqual(result['evaluation_status'],'failed')
            self.assertEqual(result['status'],'failed')

    def test_legacy_eval_collect_routes_to_frozen_run_without_training_load(self):
        from training.vllm_thinking import main
        source=json.loads((ROOT/'configs/rl/survival-thinking-vllm-deepseek.json').read_text())
        source.update(split='eval',initial_checkpoint='runs/final-saved')
        with tempfile.TemporaryDirectory() as directory:
            config=Path(directory)/'eval.json';config.write_text(json.dumps(source))
            with patch('sys.argv',['vllm_thinking','collect','--config',str(config),'--output','runs/frozen-only']), \
                 patch('training.vllm_thinking.load_config',side_effect=AssertionError('train validation')), \
                 patch('training.survival_eval.run',return_value=dict(status='failed')) as frozen:
                with self.assertRaisesRegex(RuntimeError,'did not complete'):main()
                passed=frozen.call_args.args[0]
                self.assertEqual(passed['split'],'eval');self.assertEqual(passed['role'],'survival-evaluation')
                self.assertEqual(passed['thinking_adapter'],str(ROOT/'runs/final-saved/adapter'))

    def test_launcher_training_failure_marks_evaluation_not_run(self):
        from scripts.experiments.thinking_experiment import run
        source=json.loads((ROOT/'configs/rl/survival-thinking-vllm-deepseek.json').read_text())
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-launcher-test-') as directory:
            config=Path(directory)/'source.json';config.write_text(json.dumps(source))
            out=Path(directory)/'result'
            with self.assertRaisesRegex(OSError,'launch fixture'):
                run(config,out,launch=lambda *args,**kwargs: (_ for _ in ()).throw(OSError('launch fixture')))
            result=json.loads((out/'finished.json').read_text())
            self.assertEqual(result['training_status'],'failed');self.assertEqual(result['evaluation_status'],'not_run')

    def test_eval_split_cannot_enter_ppo_or_train_validation(self):
        from training.vllm_thinking import main
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'eval.json'
            path.write_text(json.dumps(dict(split='eval',initial_checkpoint='runs/final')))
            with patch('sys.argv',['vllm_thinking','train','--config',str(path)]), \
                 patch('training.vllm_thinking.update') as update:
                with self.assertRaisesRegex(ValueError,'only supports frozen'):main()
                update.assert_not_called()


if __name__=='__main__': unittest.main()
