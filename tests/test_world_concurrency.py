"""Offline concurrency/barrier tests; no Minecraft or GPU training claim."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.runner import Mode, TransportError
from training.parallel_survival import collect_round, train
from training.policy import model_operation, serialized_hf
from training.vllm_policy import inference_settings, VLLMPolicy
from training.world_workers import workers, concurrency
from training.survival_eval import evaluate_worlds

ROOT = Path(__file__).resolve().parents[1]


class WorkerTests(unittest.TestCase):
    def test_distinct_resources_and_no_arbitrary_concurrency_ceiling(self):
        c = dict(instance=30,world_concurrency=17,environment='configs/harness/survival-thinking-training.json')
        slots = workers(c)
        for key in ('instance','port','username','server_directory','session','lock_path'):
            self.assertEqual(len({slot[key] for slot in slots}),17,key)
        self.assertEqual(slots[-1]['instance'],46)
        self.assertTrue(all(len(w['username']) <= 16 for w in slots))
        self.assertTrue(all('aimc-1.21.11' in w['server_directory'] for w in slots))
        self.assertEqual(concurrency({}),1)
        for invalid in (0,-1,True,1.5):
            with self.assertRaises(ValueError): concurrency(dict(world_concurrency=invalid))
        c['world_concurrency']=65536
        with self.assertRaisesRegex(ValueError,'ports'): workers(c)

    def test_hf_process_lock_serializes_roles_and_model_scoring(self):
        active = 0; peak = 0
        @serialized_hf
        def operation():
            nonlocal active,peak
            active += 1; peak=max(peak,active)
            time.sleep(.01)
            active -= 1
        with ThreadPoolExecutor(3) as pool: list(pool.map(lambda _:operation(),range(6)))
        self.assertEqual(peak,1)


class ParallelTests(unittest.IsolatedAsyncioTestCase):
    async def test_evaluation_runs_worlds_concurrently_and_isolates_one_failure(self):
        active=0; peak=0; worlds=[]
        class World:
            def __init__(self,c,policies,directory,index,*args,**kwargs):
                self.directory,self.index,self.level=directory,index,'offline-'+str(index)
                self.final_progress=dict(total_reward=0,deaths=0,completed=[])
                self.collector=None; self.closed=False; worlds.append(self)
            async def open(self):
                self.directory.mkdir()
                self.collector=SimpleNamespace(evaluate=self.evaluate,metrics=lambda:dict(game_seconds=1),
                    tasks=SimpleNamespace(finish=lambda *a:None))
                async def observe(): return dict(connected=True)
                self.game=SimpleNamespace(observe=observe)
            async def evaluate(self):
                nonlocal active,peak
                active+=1; peak=max(peak,active)
                await asyncio.sleep(.01); active-=1
                if self.index==0: raise TransportError('offline_failed_world','fixture')
                return dict(reason='world_turn_budget')
            async def close(self): self.closed=True
        config=dict(instance=30,world_concurrency=2,environment='configs/harness/survival-thinking-training.json',
            world_seeds=[10,11,12])
        manifest=dict(episodes=[])
        with tempfile.TemporaryDirectory() as temp:
            with patch('training.survival_eval.EvaluationWorld',World):
                await evaluate_worlds(config,{},Path(temp),manifest,{},time.monotonic()+5)
            self.assertTrue((Path(temp)/'world-0002/result.json').exists())
        self.assertEqual(peak,2)
        self.assertEqual([e['status'] for e in manifest['episodes']],['failed','completed','completed'])
        self.assertEqual(manifest['summary']['completed_worlds'],2)
        self.assertTrue(all(w.closed for w in worlds))

    async def test_cancel_during_normal_cleanup_does_not_start_another_world(self):
        cleaning=asyncio.Event(); release=asyncio.Event(); started=[]; cleaned=[]
        class World:
            def __init__(self,c,policies,directory,index,*args,**kwargs):
                self.directory,self.index,self.level=directory,index,'offline-cleanup'
                self.collector=None; self.final_progress=None
            async def open(self):
                self.directory.mkdir(); started.append(self.index)
                async def evaluate(): return dict(reason='world_turn_budget')
                async def observe(): return dict(connected=True)
                self.collector=SimpleNamespace(evaluate=evaluate,metrics=lambda:dict(game_seconds=0))
                self.game=SimpleNamespace(observe=observe)
            async def close(self):
                cleaning.set(); await release.wait(); cleaned.append(self.index)
        config=dict(instance=30,world_concurrency=1,environment='configs/harness/survival-thinking-training.json',
            world_seeds=[10,11])
        with tempfile.TemporaryDirectory() as temp:
            with patch('training.survival_eval.EvaluationWorld',World):
                task=asyncio.create_task(evaluate_worlds(config,{},Path(temp),dict(episodes=[]),{},time.monotonic()+5))
                await cleaning.wait(); task.cancel(); await asyncio.sleep(.01)
                self.assertFalse(task.done()); release.set()
                with self.assertRaises(asyncio.CancelledError): await task
        self.assertEqual(started,[0]); self.assertEqual(cleaned,[0])

    async def test_thinking_collects_both_worlds_before_external_scoring_and_batch_update(self):
        from tests.test_thinking_segments import config_fixture, session_fixture, ScorerFixture
        from tests.test_survival_fragments import GameDouble, PPO
        from training.algorithms import ppo_targets
        policy=SimpleNamespace(version=0); policies={mode:policy for mode in Mode}
        worlds=[]; active=0; peak=0
        class World:
            def __init__(self,c,policies,directory,index,*args,**kwargs):
                self.directory,self.index,self.level=directory,index,'offline-thinking-'+str(index)
                self.collector,_=session_fixture(GameDouble())
                self.final_progress=None; self.closed=False; worlds.append(self)
            async def open(self):
                nonlocal active,peak
                self.directory.mkdir(); active+=1; peak=max(peak,active)
                await asyncio.sleep(.01)
            async def resume(self): self.collector.clock.resume()
            async def close(self):
                nonlocal active
                if not self.closed: active-=1; self.closed=True
        scorer=ScorerFixture(); original=scorer.score
        async def score(request):
            self.assertTrue(all(w.closed for w in worlds)); self.assertEqual(active,0)
            self.assertEqual(policy.version,0)
            return await original(request)
        scorer.score=score
        updates=[]
        def update(p,opt,episodes,*args,**kwargs):
            self.assertEqual(len(episodes),2); self.assertEqual(active,0)
            for episode in episodes: ppo_targets(episode,PPO)
            updates.extend(episodes); policy.version+=1
            return dict(optimizer_steps=1)
        config=dict(config_fixture(),world_concurrency=2)
        manifest=dict(groups=[],optimizer_steps=0)
        with tempfile.TemporaryDirectory() as temp:
            with patch('training.survival.SurvivalWorld',World), \
                 patch('training.survival.update_group',update), \
                 patch('training.survival.save_checkpoint'):
                await train(config,policies,None,Path(temp),manifest,dict(sha256='test'),time.monotonic()+1000,scorer=scorer)
            self.assertTrue(all((w.directory/'behavior-samples.json').exists() for w in worlds))
        self.assertEqual(peak,2); self.assertEqual(len(updates),2)
        self.assertEqual(len(scorer.requests),2)
        self.assertEqual(manifest['optimizer_steps'],1)

    async def test_round_failure_does_not_cancel_peer_and_cancellation_drains(self):
        completed = []
        async def failed():
            await asyncio.sleep(0)
            raise TransportError('fixture_failure','offline fixture')
        async def healthy():
            await asyncio.sleep(.01); completed.append('healthy'); return 4
        results=await collect_round([failed(),healthy()])
        self.assertIsInstance(results[0],TransportError)
        self.assertEqual(results[1],4); self.assertEqual(completed,['healthy'])
        started=asyncio.Event(); cleaned=asyncio.Event()
        async def cancellable():
            started.set()
            try: await asyncio.Event().wait()
            finally:
                await asyncio.sleep(.01); cleaned.set()
        task=asyncio.create_task(collect_round([cancellable()]))
        await started.wait(); task.cancel()
        with self.assertRaises(asyncio.CancelledError): await task
        self.assertTrue(cleaned.is_set())

    async def test_cancelled_hf_scoring_joins_actual_thread(self):
        started=threading.Event(); release=threading.Event(); done=threading.Event()
        def score(): started.set(); release.wait(2); done.set()
        task=asyncio.create_task(model_operation(score))
        while not started.is_set(): await asyncio.sleep(.001)
        task.cancel(); await asyncio.sleep(.01)
        self.assertFalse(task.done())
        release.set()
        with self.assertRaises(asyncio.CancelledError): await task
        self.assertTrue(done.is_set())

    async def test_parallel_task_sampling_uses_one_policy_version_per_update(self):
        policy=SimpleNamespace(version=0)
        policies={mode:policy for mode in Mode}
        live=0; peak=0; worlds=[]; updates=[]
        class World:
            def __init__(self,c,policies,directory,index,deadline,contract,**kwargs):
                self.directory,self.index,self.level=directory,index,'offline-'+str(index)
                self.collector=None; self.closed=False; worlds.append(self)
            async def open(self):
                self.directory.mkdir()
                self.collector=SimpleNamespace(world_done=True, collect=self.collect)
            async def resume(self): pass
            async def collect(self):
                nonlocal live,peak
                version=policy.version; live += 1; peak=max(peak,live)
                await asyncio.sleep(.01)
                self_version=policy.version; live -= 1
                if self_version != version: raise AssertionError('Weights changed while collecting')
                return dict(policy_version=version,world_done=True,steps=[])
            async def close(self): self.closed=True
            def snapshot(self): return {}
        def update(p,opt,episodes,*args,**kwargs):
            self.assertEqual(live,0)
            self.assertTrue(all(e['policy_version']==policy.version for e in episodes))
            updates.append((policy.version,len(episodes)))
            policy.version += 1
            return dict(optimizer_steps=1)
        config=dict(role='survival-task',world_concurrency=2,max_worlds=4,max_groups=2,
            optimizer={},algorithm={},seed=0)
        manifest=dict(groups=[],optimizer_steps=0)
        with tempfile.TemporaryDirectory() as temp:
            with patch('training.survival.SurvivalWorld',World), \
                 patch('training.survival.update_group',update), \
                 patch('training.survival.save_checkpoint') as checkpoint:
                await train(config,policies,None,Path(temp),manifest,dict(sha256='offline'),time.monotonic()+1000)
            self.assertEqual(checkpoint.call_count,2)
            self.assertTrue((Path(temp)/'group-0000/episodes.json').exists())
        self.assertEqual(peak,2)
        self.assertEqual(len(worlds),4)
        self.assertTrue(all(w.closed for w in worlds))
        self.assertEqual(updates,[(0,2),(1,2)])
        self.assertEqual(manifest['optimizer_steps'],2)

    async def test_vllm_cancel_aborts_only_one_of_two_shared_engine_requests(self):
        calls=[]; ready=asyncio.Event(); both=asyncio.Event(); active=set()
        class Engine:
            async def generate(self,prompt,params,request_id,**kwargs):
                active.add(request_id)
                if len(active)==2: both.set()
                await both.wait()
                if params['seed']==1: await ready.wait()
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[99],finish_reason='stop')])
            async def abort(self,request_id): calls.append(request_id)
            async def pause_generation(self,**kwargs): raise AssertionError('Global pause affects peers')
        policy=object.__new__(VLLMPolicy)
        policy.config=dict(temperature=1.,top_p=1.,top_k=0,max_new_tokens=2,family='qwen3')
        policy.engine=Engine(); policy.adapter=None; policy.stop_ids=[99]; policy.version=0
        policy.tokenizer=SimpleNamespace(decode=lambda *a,**k:'done');policy.log=lambda *a:None
        with patch.dict('sys.modules',{'vllm':SimpleNamespace(SamplingParams=lambda **kw:kw)}):
            one=asyncio.create_task(policy.sample_async([1],[],1,max_time=3))
            two=asyncio.create_task(policy.sample_async([1],[],2,max_time=3))
            await both.wait(); one.cancel()
            with self.assertRaises(asyncio.CancelledError): await one
            result=await two
        self.assertEqual(result['finish_reason'],'stop')
        self.assertEqual(len(calls),1)
        self.assertEqual(inference_settings(dict(max_num_seqs=17))['max_num_seqs'],17)
        for value in (0,True,-1):
            with self.assertRaises(ValueError): inference_settings(dict(max_num_seqs=value))


if __name__=='__main__': unittest.main()
