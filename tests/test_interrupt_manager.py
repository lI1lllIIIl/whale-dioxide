"""Offline control/race tests with explicit model and HTTP doubles, no game/GPU."""
import asyncio
import gc
import json
import threading
import time
from types import SimpleNamespace
import unittest

from harness.game import GameClient
from harness.game_tools import BY_NAME
from harness.interrupts import InterruptManager, combat_manager
from harness.runner import HarnessError, HarnessState, Mode, run_harness
from tests.test_harness import ModelDouble, call, options, reply, switch
from training.policy import HFPolicy, GenerationCancelled
from training.fragments import FragmentCollector
from training.rollout import validate_group
from tests.test_survival_fragments import GameDouble, PolicyDouble, TOOLS


def manager(**kwargs):
    result = InterruptManager(quiet_seconds=0, **kwargs)
    result.register('combat', lambda event: event['type'] == 'combat', priority=10)
    return result


class EventTests(unittest.IsolatedAsyncioTestCase):
    async def test_multiple_triggers_priority_dedup_and_unknown_hurt(self):
        m = combat_manager(quiet_seconds=0)
        self.assertFalse(m.feed(dict(seq=1, type='hurt', monster_damage=None)))
        self.assertTrue(m.feed(dict(seq=2, type='hurt', monster_damage=True)))
        self.assertTrue(m.feed(dict(seq=3, type='damage_source', responsible_entity_id=17)))
        self.assertFalse(m.feed(dict(seq=3, type='damage_source', responsible_entity_id=17)))
        self.assertTrue(m.check(Mode.TASK))
        entered = json.loads(m.enter(Mode.TASK, dict(dimension='overworld'), phase='generation'))
        self.assertEqual(entered['events'][0]['trigger'], 'entity_damage')
        self.assertEqual(len(entered['events']), 2)
        self.assertFalse(m.check(Mode.INTERRUPT))
        self.assertTrue(m.feed(dict(seq=4, type='hurt', monster_damage=True)))
        self.assertEqual(len(m.frame['events']), 2)
        hurt = next(item for item in m.frame['events'] if item['trigger'] == 'hostile_hurt')
        self.assertEqual(hurt['count'], 2)
        self.assertFalse(m.pending)

    def test_policy_can_hand_back_with_a_pending_kill_request(self):
        m = combat_manager(quiet_seconds=2)
        obs = dict(dimension='overworld', health=12,
                   nearby_entities=[dict(id=i, type='animal', line_of_sight=True) for i in (21, 33)])
        request = json.dumps({'kill_entity_ids': [21, 21, 33]})
        with self.assertRaisesRegex(HarnessError, 'absent from the current encounter'):
            m.enter(Mode.TASK, dict(nearby_entities=[]), phase='manual', payload=request)
        self.assertIsNone(m.active_context())
        m.enter(Mode.TASK, obs, phase='manual', payload=request)
        self.assertEqual(m.active_context()['kill_entity_ids'], [21, 33])
        with self.assertRaisesRegex(HarnessError, 'Recent combat'):
            m.exit(Mode.TASK, '{}', obs)
        target, payload = m.exit(Mode.TASK, '{}', obs, native_reason='policy_handoff')
        self.assertEqual(target, Mode.TASK)
        self.assertEqual(json.loads(payload)['reason'], 'policy_handoff')

    async def test_snapshot_keeps_suspended_context_and_quiet_time(self):
        now = [10.]
        context = dict(task_id='task-1', contract='gather wood', status='suspended', decisions=3)
        m = combat_manager(quiet_seconds=2, context=lambda: context, clock=lambda: now[0])
        m.feed(dict(seq=1, type='hurt', monster_damage=True))
        m.enter(Mode.TASK, dict(dimension='overworld'), phase='tool', result=dict(gained=2))
        now[0] = 11
        saved = json.loads(json.dumps(m.snapshot()))
        restored = combat_manager(quiet_seconds=2, context=lambda: context, clock=lambda: now[0])
        restored.restore(saved)
        with self.assertRaisesRegex(HarnessError, 'Recent combat'): restored.exit(Mode.TASK, 'done', dict(dimension='overworld'))
        now[0] = 12
        target, payload = restored.exit(Mode.TASK, 'done', dict(dimension='overworld'))
        self.assertEqual(target, Mode.TASK)
        value = json.loads(payload)
        self.assertEqual(value['task']['task_id'], 'task-1')
        self.assertEqual(value['interrupted_result'], dict(gained=2))
        self.assertFalse(value['report_verified'])
        context['budget_expired'] = True
        self.assertEqual(restored.exit(Mode.TASK, 'done', dict(dimension='overworld'))[0], Mode.THINKING)


    def test_exit_allows_thinking_after_death_and_redirects_task_to_thinking(self):
        now = [10.0]
        m = combat_manager(quiet_seconds=2, clock=lambda: now[0])
        m.feed(dict(seq=1, type='damage_source', t=1000))
        m.enter(Mode.TASK, dict(dimension='overworld', last_death=None), phase='dispatch')
        now[0] = 10.2  # Within quiet_seconds, but death happened after pre-death hit (t=1500 >= 1000).
        obs = dict(dimension='overworld', connected=True, alive=True, health=20, last_death=dict(t=1500))
        target, payload = m.exit(Mode.TASK, 'respawned', obs)
        self.assertEqual(target, Mode.THINKING)
        self.assertEqual(json.loads(payload)['reason'], 'suspended_task_invalid')


class HarnessIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_repeated_interrupts_keep_the_original_contract_without_wrapping_it_again(self):
        m = manager(); requests = asyncio.Queue(); n = 0; exits = 0
        async def task(*_):
            nonlocal n
            n += 1
            if n <= 2:
                await requests.put(n)
                await asyncio.sleep(10)
            return reply()
        async def interrupt(*_):
            nonlocal exits
            exits += 1
            self.assertEqual(m.frame['task']['contract'],'original contract')
            return switch('return-'+str(exits),'task')
        o = options(task=ModelDouble(task),interrupt=ModelDouble(interrupt)); o.interrupts=m
        async def publish():
            for _ in range(2):
                seq=await requests.get(); m.feed(dict(type='combat',seq=seq))
        publisher=asyncio.create_task(publish())
        result=await run_harness(o,'original contract')
        await publisher
        self.assertEqual(result['switches'],4); self.assertEqual(exits,2)

    async def test_generation_interrupt_preserves_source_context(self):
        m = manager(); begun = asyncio.Event()
        n = 0
        async def task(messages, tools):
            nonlocal n
            n += 1
            if n == 1:
                begun.set()
                await asyncio.sleep(10)
            return reply()
        async def interrupt(messages, tools):
            self.assertNotIn('task-private-prompt', json.dumps(messages))
            entered = [json.loads(message['content']) for message in messages if message['role'] == 'user']
            payload = json.loads(next(e['payload'] for e in entered if e.get('kind') == 'mode_entry'))
            self.assertEqual(payload['task']['contract'], 'collect three logs')
            return switch('exit', 'task', 'threat handled')
        o = options(task=ModelDouble(task), interrupt=ModelDouble(interrupt)); o.interrupts = m
        async def publish(): await begun.wait(); m.feed(dict(seq=1, type='combat'))
        publisher = asyncio.create_task(publish()); state = HarnessState()
        result = await run_harness(o, 'collect three logs', state=state)
        await publisher
        self.assertEqual(result['mode'], 'task')
        self.assertEqual(result['switches'], 2)
        self.assertEqual(len(o.modes[Mode.TASK].model.requests), 2)
        self.assertIn('interrupt_return', json.dumps(o.modes[Mode.TASK].model.requests[-1]))
        self.assertIsNone(state.interrupt_state['frame']); self.assertIsNone(m.monitor)


class ClientTests(unittest.IsolatedAsyncioTestCase):
    def client(self, handler):
        class Client:
            async def request(self, method, url, json=None, **kwargs):
                value = await handler(url.rsplit('/', 1)[-1], json)
                if isinstance(value, SimpleNamespace): return value
                return SimpleNamespace(status_code=200, json=lambda: dict(ok=True, result=value))
            async def aclose(self): pass
        return GameClient(None, None, Client(), 'http://test/api/v1')

    async def test_reading_interrupt_events_does_not_consume_reward_cursor(self):
        async def handler(path, body):
            self.assertEqual(body['since'], 7)
            return dict(last_seq=8, events=[dict(seq=8, type='hurt', monster_damage=True)])
        game = self.client(handler); game.tracker.cursor = 7
        m = combat_manager(read_events=game.interrupt_events)
        await m.poll()
        self.assertEqual(m.cursor, 8); self.assertEqual(game.tracker.cursor, 7)

    async def test_collect_interrupt_preserves_completed_digs_before_handoff(self):
        begun = asyncio.Event(); stopped = asyncio.Event(); calls = []; digs = 0; turns = 0
        async def handler(path, body):
            nonlocal digs
            calls.append(path)
            if path == 'find_blocks':
                return dict(blocks=[dict(pos=[x,64,0]) for x in range(3)])
            if path == 'dig':
                digs += 1
                if digs == 1: return dict(gained=dict(oak_log=1))
                begun.set(); await stopped.wait()
                return SimpleNamespace(status_code=200, json=lambda: dict(ok=False,
                    error=dict(code='interrupted', message='Action stopped', interrupted_by='stop')))
            if path == 'stop':
                stopped.set(); return dict(stopped=True)
            self.fail(path)
        game = self.client(handler); m = manager(stop=game.stop_action)
        async def task(*_):
            nonlocal turns
            turns += 1
            return reply(call('gather', 'collect_blocks', dict(block='oak_log', count=3, radius=8))) if turns == 1 else reply()
        async def interrupt(*_):
            result = m.frame['interrupted_result']
            self.assertEqual(result['status'], 'cancelled')
            self.assertEqual(result['error']['details']['gained'], dict(oak_log=1))
            return switch('return', 'task')
        o = options(task=ModelDouble(task), interrupt=ModelDouble(interrupt)); o.interrupts = m
        o.modes[Mode.TASK].tools = [BY_NAME['collect_blocks']]
        o.modes[Mode.TASK].execute = game.execute
        async def publish():
            await begun.wait(); m.feed(dict(type='combat'))
        publisher = asyncio.create_task(publish())
        result = await run_harness(o, 'collect three logs')
        await publisher
        self.assertEqual(result['switches'], 2)
        self.assertEqual(digs, 2); self.assertEqual(calls.count('stop'), 1)
        self.assertFalse(game.closed)

    async def test_smelt_wait_is_interruptible_and_confirmed_input_is_retained(self):
        waiting = asyncio.Event(); calls = []; views = 0
        async def handler(path, body):
            nonlocal views
            calls.append((path,body))
            if path == 'view':
                views += 1
                if views == 2: waiting.set()
                return dict(window='furnace',sections=dict(input=[],fuel=[],output=[]))
            if path == 'act': return dict(done=2)
            if path == 'stop': return dict(stopped=True)
            self.fail(path)
        game = self.client(handler)
        args = dict(item='beef',fuel='oak_planks',count=2,fuel_count=2,furnace_position=dict(x=0,y=64,z=0))
        operation = asyncio.create_task(game.execute(call('smelt','smelt',{}),args))
        await waiting.wait(); await asyncio.wait_for(game.stop_action(),1)
        result = await operation
        self.assertEqual(result['status'],'cancelled')
        self.assertEqual(result['error']['details']['confirmed_input_placed'],dict(beef=2))
        self.assertEqual(result['error']['details']['confirmed_fuel_placed'],dict(oak_planks=2))
        self.assertEqual(sum(path=='act' for path,body in calls),1)


class AsyncPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_racing_a_completed_model_error_leaves_no_unretrieved_exception(self):
        loop=asyncio.get_running_loop();unhandled=[]
        previous=loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop,context:unhandled.append(context))
        try:
            async def exercise():
                owner=asyncio.current_task()
                async def completed():
                    loop.call_soon(owner.cancel)
                    raise RuntimeError('model reached its world boundary')
                await manager().guard(completed,mode=Mode.TASK,phase='generation')
            running=asyncio.create_task(exercise())
            with self.assertRaises(asyncio.CancelledError):await running
            del running
            gc.collect();await asyncio.sleep(0)
            self.assertEqual(unhandled,[])
        finally:loop.set_exception_handler(previous)

    async def test_cancelling_waiter_joins_the_real_worker_thread(self):
        # Exercise the actual HF async wrapper with a CPU worker double. This
        # checks ownership/cancellation, not Transformers or model quality.
        policy = object.__new__(HFPolicy); begun = threading.Event(); ended = threading.Event()
        def sample(*args, cancel, **kwargs):
            begun.set()
            if not cancel.wait(1): raise AssertionError('Worker did not receive cancellation')
            time.sleep(.01); ended.set(); raise GenerationCancelled()
        policy.sample = sample
        operation = asyncio.create_task(policy.sample_async([], [], 1))
        for _ in range(1000):
            if begun.is_set(): break
            await asyncio.sleep(.001)
        self.assertTrue(begun.is_set()); operation.cancel()
        with self.assertRaises(asyncio.CancelledError): await operation
        self.assertTrue(ended.is_set())

    async def test_generation_cleanup_finishes_after_outer_or_drain_timeout(self):
        for outer_timeout in (True, False):
            with self.subTest(outer_timeout=outer_timeout):
                policy = object.__new__(HFPolicy)
                begun, release, ended = threading.Event(), threading.Event(), threading.Event()
                def sample(*args, cancel, **kwargs):
                    begun.set()
                    try:
                        if not release.wait(2): raise AssertionError('Worker was not released')
                        if cancel.is_set(): raise GenerationCancelled()
                    finally: ended.set()
                policy.sample = sample
                async def task(*_): return await policy.sample_async([], [], 1)
                m = manager(drain_seconds=.3 if outer_timeout else .02)
                o = options(task=ModelDouble(task)); o.interrupts = m
                o.run_timeout_seconds = .05 if outer_timeout else 1
                async def publish():
                    while not begun.is_set(): await asyncio.sleep(.001)
                    m.feed(dict(type='combat'))
                    await asyncio.sleep(.1); release.set()
                publisher = asyncio.create_task(publish())
                try:
                    with self.assertRaises(HarnessError) as error:
                        await run_harness(o, 'gather')
                    self.assertEqual(error.exception.code, 'run_budget' if outer_timeout else 'interrupt_drain_timeout')
                    self.assertTrue(ended.is_set())
                finally:
                    release.set()
                    await publisher


class FragmentIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_frozen_task_revocation_does_not_consume_its_budget_during_thinking_training(self):
        game = GameDouble(); m = manager()
        class AsyncPolicy(PolicyDouble):
            async def sample_async(self, *args, **kwargs):
                sample = super().sample(*args, **kwargs)
                if self.mode == Mode.TASK and self.n == 1:
                    asyncio.get_running_loop().call_soon(m.feed, dict(seq=1,type='combat'))
                return sample
        policies = {mode: AsyncPolicy(mode,game) for mode in Mode}
        policies[Mode.TASK].finish_after = 2
        o = options(); o.initial_mode = Mode.THINKING; o.max_turns = 30; o.progress = game.progress; o.interrupts = m
        for mode, profile in o.modes.items():
            profile.tools = [] if mode == Mode.THINKING else TOOLS
            profile.execute, profile.observe = game.execute, game.observe
        collector = FragmentCollector(o,policies,Mode.THINKING,'survive','test',decisions=1)
        m.context = lambda: collector.tasks.current
        fragment = await collector.collect()
        self.assertEqual(collector.tasks.current['decisions'],1)
        self.assertEqual(collector.tasks.current['status'],'returned')
        self.assertEqual(len(fragment['steps']),1)
        self.assertEqual(fragment['role'],'survival-thinking')
        validate_group([fragment],1,algorithm='ppo')

    async def test_completed_but_undispatched_sample_is_removed_and_rewards_cross_combat(self):
        game = GameDouble(); m = manager(); frozen = []; scores = []
        class AsyncPolicy(PolicyDouble):
            async def sample_async(self, *args, **kwargs):
                sample = super().sample(*args, **kwargs)
                sample.update(scoring_pending=True, old_logprobs=None)
                sample.pop('old_value')
                if self.mode == Mode.TASK and self.n == 2:
                    # Deliver the event after complete tokens exist but before
                    # the harness accepts/displays the second tool action.
                    asyncio.get_running_loop().call_soon(m.feed, dict(seq=1, type='combat'))
                return sample
            def score_sample(self, sample):
                if not frozen: raise AssertionError('Scoring delayed play instead of running at the frozen boundary')
                if sample['policy_version'] != self.version: raise AssertionError('Behavior version drifted')
                sample.update(scoring_pending=False, old_logprobs=[-1.], old_value=2.+self.version)
                scores.append(sample)
        policies = {mode: AsyncPolicy(mode, game) for mode in Mode}
        o = options(); o.initial_mode = Mode.THINKING; o.max_turns = 40; o.progress = game.progress; o.interrupts = m
        for mode, profile in o.modes.items():
            profile.tools = [] if mode == Mode.THINKING else TOOLS
            profile.execute, profile.observe = game.execute, game.observe
        async def pause(): frozen.append(True)
        collector = FragmentCollector(o, policies, Mode.TASK, 'survive', 'test-interface', decisions=2,
            clock=SimpleNamespace(now=lambda: game.t, pause=lambda: None, paused=True), pause=pause)
        m.context = lambda: collector.tasks.current
        fragment = await collector.collect()
        self.assertEqual(game.gathers, 2)
        self.assertEqual(policies[Mode.TASK].n, 3)
        self.assertEqual(collector.tasks.current['decisions'], 2)
        self.assertEqual(len(fragment['steps']), 2)
        self.assertEqual([step['sample']['message']['tool_calls'][0]['id'] for step in fragment['steps']], ['task-1','task-3'])
        self.assertEqual(fragment['steps'][0]['transition']['reward'], .375)
        self.assertEqual(fragment['reward'], .625)
        self.assertEqual(len(scores), 2)
        self.assertEqual(fragment['logical_task_id'], collector.tasks.current['task_id'])
        self.assertEqual(collector.tasks.current['status'], 'active')
        self.assertFalse(fragment['terminal_for_learning'])
        validate_group([fragment], 1, algorithm='ppo')
        saved = json.loads(json.dumps(collector.snapshot()))
        self.assertEqual(saved['harness']['interrupt_state']['epoch'], 1)
        self.assertIsNone(saved['harness']['interrupt_state']['frame'])

    async def test_cancelled_incomplete_generation_never_enters_actor_data(self):
        game = GameDouble(); m = manager(); cancelled = []; attempts = []
        class AsyncPolicy(PolicyDouble):
            async def sample_async(self, *args, **kwargs):
                if self.mode == Mode.TASK and not attempts:
                    attempts.append(True); m.feed(dict(seq=1, type='combat'))
                    try: await asyncio.sleep(10)
                    except asyncio.CancelledError: cancelled.append(True); raise
                return super().sample(*args, **kwargs)
        policies = {mode: AsyncPolicy(mode, game) for mode in Mode}
        o = options(); o.initial_mode = Mode.THINKING; o.max_turns = 30; o.progress = game.progress; o.interrupts = m
        for mode, profile in o.modes.items():
            profile.tools = [] if mode == Mode.THINKING else TOOLS
            profile.execute, profile.observe = game.execute, game.observe
        collector = FragmentCollector(o, policies, Mode.TASK, 'survive', 'test', decisions=1)
        m.context = lambda: collector.tasks.current
        fragment = await collector.collect()
        self.assertEqual(cancelled, [True]); self.assertEqual(len(fragment['steps']), 1)
        self.assertEqual(game.gathers, 1); self.assertEqual(collector.tasks.current['decisions'], 1)
        validate_group([fragment], 1, algorithm='ppo')


    def test_official_1316_hurt_events_trigger_and_filter_non_combat(self):
        from harness.interrupts import combat_manager
        m = combat_manager()
        # 1. Official 1.3.16 hurt with source_entity -> triggers entity_damage (priority 100) and normalizes fields
        self.assertTrue(m.feed(dict(seq=1, type='hurt', health=16.0, damage=4.0,
            source='mob_attack', source_entity={'id': 142, 'name': 'zombie'},
            likely_attacker={'id': 142, 'name': 'zombie', 'dist': 2.3})))
        self.assertEqual(m.pending[0]['trigger'], 'entity_damage')
        self.assertEqual(m.pending[0]['event']['responsible_entity_id'], 142)
        self.assertEqual(m.pending[0]['event']['attacker_name'], 'zombie')

        # 2. Official 1.3.16 hurt with likely_attacker and no source -> triggers hostile_hurt (priority 90)
        m2 = combat_manager()
        self.assertTrue(m2.feed(dict(seq=2, type='hurt', health=18.0, damage=2.0,
            likely_attacker={'id': 99, 'name': 'skeleton', 'dist': 9.5})))
        self.assertEqual(m2.pending[0]['trigger'], 'hostile_hurt')
        self.assertEqual(m2.pending[0]['event']['attacker_name'], 'skeleton')

        # 3. Environmental fall / starve damage MUST NOT trigger combat interrupt even if a hostile is nearby
        m3 = combat_manager()
        self.assertFalse(m3.feed(dict(seq=3, type='hurt', health=17.0, damage=3.0,
            source='fall', likely_attacker={'id': 99, 'name': 'zombie', 'dist': 12.0})))
        self.assertFalse(m3.feed(dict(seq=4, type='hurt', health=16.0, damage=1.0,
            source='starve', likely_attacker={'id': 99, 'name': 'zombie', 'dist': 12.0})))
        self.assertEqual(m3.pending, [])

        # 4. Legacy builtin events still work identically
        m4 = combat_manager()
        self.assertTrue(m4.feed(dict(seq=5, type='damage_source', responsible_entity_id=77)))
        self.assertEqual(m4.pending[0]['trigger'], 'entity_damage')
        m5 = combat_manager()
        self.assertTrue(m5.feed(dict(seq=6, type='hurt', monster_damage=True)))
        self.assertEqual(m5.pending[0]['trigger'], 'hostile_hurt')


if __name__ == '__main__': unittest.main()
