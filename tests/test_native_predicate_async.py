"""Offline native codec scheduling, shared assets and cancellation regressions."""
import asyncio
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

from harness import native_item_predicates as bridge
from harness.runner import Mode, run_harness
from harness.task_conditions import normalize_task_payload, assess_conditions
from scripts.minecraft_assets import asset_root
from tests.test_harness import ModelDouble, options, switch
from tests.test_interrupt_manager import manager
from tests.test_task_conditions_rewards import state
from training.fragments import TaskLifecycle, GameClock
from training.survival import SurvivalWorld


class NativeSchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_prepare_yields_and_concurrent_worlds_share_one_start(self):
        bridge.close();bridge._request.cache_clear()
        release=threading.Event();entered=asyncio.Event();loop=asyncio.get_running_loop()
        def start():
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(1):raise AssertionError('Codec initialization blocked the event loop')
        with patch.object(bridge,'_start',side_effect=start):
            pending=asyncio.create_task(bridge.prepare())
            try:
                await asyncio.wait_for(entered.wait(),2)
                self.assertFalse(pending.done())
            finally:release.set()
            await pending
        with patch.object(bridge.subprocess,'run',wraps=bridge.subprocess.run) as compile:
            await asyncio.gather(*(bridge.prepare() for _ in range(8)))
        self.assertEqual(compile.call_count,1)
        values=await asyncio.gather(*(asyncio.to_thread(bridge.query,{'count':n},components={},count=n,
            components_complete=True) for n in range(1,9)))
        self.assertTrue(all(value['matches'] is True for value in values))

    async def test_shared_assets_from_environment_and_java_runtime_are_used(self):
        original_root=bridge.ROOT;assets=asset_root(original_root)
        with tempfile.TemporaryDirectory(prefix='aimc-codec-shared-') as directory:
            host=Path(directory)/'host';runtime=host/'.runtime';(runtime/'java21/bin').mkdir(parents=True)
            for name in ('java','javac'):
                (runtime/'java21/bin'/name).symlink_to((original_root/'.runtime/java21/bin'/name).resolve())
            (runtime/'minecraft').symlink_to(assets,target_is_directory=True)
            snapshot=Path(directory)/'snapshot';(snapshot/'.runtime').mkdir(parents=True)
            (snapshot/'.runtime/java21').symlink_to(runtime/'java21',target_is_directory=True)
            source=snapshot/'scripts/native/ItemPredicateBridge.java';source.parent.mkdir(parents=True)
            shutil.copy2(original_root/'scripts/native/ItemPredicateBridge.java',source)
            for explicit in (False,True):
                with self.subTest(explicit_asset_root=explicit):
                    bridge.close();bridge._request.cache_clear()
                    with patch.dict(os.environ,{}),patch.object(bridge,'ROOT',snapshot):
                        os.environ.pop('AIMC_MINECRAFT_ASSETS',None)
                        if explicit:
                            (runtime/'minecraft').unlink()
                            os.environ['AIMC_MINECRAFT_ASSETS']=str(assets)
                        self.assertEqual(asset_root(snapshot),assets)
                        await bridge.prepare()
                        result=await asyncio.to_thread(bridge.query,{'items':'oak_log'})
                        self.assertEqual(result['normalized']['items'],'minecraft:oak_log')
                    bridge.close();bridge._request.cache_clear()

    async def test_world_prepares_codec_before_server_or_game_clock_starts(self):
        events=[]
        async def prepare():
            self.assertIsNone(world.collector)
            self.assertFalse(world.directory.exists())
            await asyncio.sleep(0)
            events.append('codec_ready')
        def prepare_world(seed):
            self.assertEqual(events,['codec_ready'])
            events.append('server_setup')
            raise RuntimeError('fixture stops before launching a server')
        with tempfile.TemporaryDirectory() as directory:
            world=SurvivalWorld(dict(world_seed_start=1),{},Path(directory)/'world',0,100,{})
            try:
                with patch.object(bridge,'prepare',side_effect=prepare),patch.object(world,'prepare_world',side_effect=prepare_world):
                    with self.assertRaisesRegex(RuntimeError,'fixture stops'):await world.open()
                self.assertEqual(events,['codec_ready','server_setup'])
            finally:
                if world.events:world.events.close()

    async def test_interrupt_polling_continues_during_handoff_validation(self):
        entered=threading.Event();release=threading.Event();sent=False;transitions=[]
        def normalize(*args,**kwargs):
            entered.set()
            if not release.wait(1):raise AssertionError('Handoff validation blocked Interrupt polling')
            return normalize_task_payload(*args,**kwargs)
        async def read_events(cursor):
            nonlocal sent
            if entered.is_set() and not sent:
                sent=True;release.set()
                return dict(events=[dict(type='combat',seq=1)],last_seq=1)
            return dict(events=[],last_seq=cursor)
        async def thinking(*_):return switch('assign','task',dict(overall_goal='g',subgoal='s',dimension='overworld'))
        config=options(thinking=ModelDouble(thinking));config.initial_mode=Mode.THINKING;config.max_turns=1
        config.interrupts=manager(read_events=read_events,poll_seconds=.005)
        config.log=lambda kind,data:transitions.append(data) if kind=='harness_transition' else None
        with patch('harness.task_conditions.normalize_task_payload',side_effect=normalize):
            result=await run_harness(config,'goal')
        self.assertTrue(sent)
        self.assertEqual(result['mode'],'interrupt')
        self.assertEqual([event['to'] for event in transitions],['interrupt'])

    async def test_lifecycle_observation_and_thinking_context_yield_during_native_reads(self):
        tasks=TaskLifecycle(GameClock(clock=lambda:0))
        tasks.transition(dict(**{'from':'thinking','to':'task'},payload=normalize_task_payload(json.dumps(dict(
            success_conditions=[dict(kind='item',item='oak_log',count=1)])))))
        observed=state([dict(name='oak_log',slot=9,count=1)])
        messages=[dict(role='user',content=json.dumps(dict(kind='observation',state=observed)))]
        for operation in (lambda:tasks.observe(observed),lambda:tasks.context(messages,Mode.THINKING)):
            release=threading.Event();entered=asyncio.Event();loop=asyncio.get_running_loop()
            def assess(*args):
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(1):raise AssertionError('Native assessment blocked the event loop')
                return assess_conditions(*args)
            with patch('training.fragments.assess_conditions',side_effect=assess):
                pending=asyncio.create_task(operation())
                try:
                    await asyncio.wait_for(entered.wait(),2)
                    self.assertFalse(pending.done())
                finally:release.set()
                await pending
        self.assertEqual(tasks.current['condition_assessment']['state'],'satisfied')

    async def test_cancelled_assessment_cannot_commit_late_lifecycle_state(self):
        tasks=TaskLifecycle(GameClock(clock=lambda:0))
        tasks.transition(dict(**{'from':'thinking','to':'task'},payload='gather wood'))
        before=copy.deepcopy(tasks.current)
        release=threading.Event();entered=asyncio.Event();finished=asyncio.Event();loop=asyncio.get_running_loop()
        def assess(*args):
            loop.call_soon_threadsafe(entered.set)
            try:
                if not release.wait(1):raise AssertionError('Cancelled worker was not released')
                return assess_conditions(*args)
            finally:loop.call_soon_threadsafe(finished.set)
        with patch('training.fragments.assess_conditions',side_effect=assess):
            pending=asyncio.create_task(tasks.observe(state()))
            try:
                await asyncio.wait_for(entered.wait(),2)
                pending.cancel()
                with self.assertRaises(asyncio.CancelledError):await pending
            finally:release.set()
            await asyncio.wait_for(finished.wait(),2)
        self.assertEqual(tasks.current,before)
        self.assertIsNone(tasks.latest_observation)


if __name__=='__main__':unittest.main()
