"""Explicit offline policy/game doubles; these are not Minecraft or learning acceptance."""
import copy
import asyncio
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from harness.game_progress import GameProgress
from harness.runner import HarnessOptions, Mode, ModeOptions
from training.algorithms import ppo_targets, update_group
from training.fragments import FragmentCollector, GameClock, TaskLifecycle, WorldBoundary
from training.rollout import validate_group
from training.survival import SurvivalWorld, interface, train_fragments
from training.checkpoint import digest, load_continuation
from tests.world_contract_fixtures import load_fresh_survival as load_config


PPO = dict(name='ppo', minibatch_episodes=1, gamma=1., gae_lambda=.95,
           value_coefficient=.5, value_clip_range=.2, normalize_advantages=False)
TOOLS = [dict(name='gather', parameters=dict(type='object', properties={}))]


class GameDouble:
    def __init__(self):
        self.t = 0.; self.reward = 0.; self.gathers = 0
        self.events = []

    def observation(self):
        return dict(connected=True, dimension='overworld', position=dict(x=0, y=64, z=0),
                    health=20, food=20, inventory=dict(oak_log=self.gathers), time_of_day=6000)

    async def observe(self): return self.observation()

    async def execute(self, call, args):
        self.t += 1; self.gathers += 1; self.reward += .25
        return dict(call_id=call['id'], tool='gather', status='succeeded', data=dict(result=dict(gained=1)))

    async def progress(self):
        reward, self.reward = self.reward, 0.
        return dict(reward=reward, total_reward=self.gathers*.25, completed=[], events=[])


class PolicyDouble:
    def __init__(self, mode, game, *, finish_after=None, interrupt_at=None, contract=None):
        self.mode, self.game, self.finish_after, self.interrupt_at = mode, game, finish_after, interrupt_at
        self.contract = contract if contract is not None else dict(overall_goal='survive', subgoal='collect logs',
            target_position=None, dimension='overworld', success_conditions=None, return_conditions=None,
            confirmed_facts=[], next_action='gather', fallback='return to Thinking',
            budget=dict(max_decisions=64, max_seconds=600))
        self.version = 0; self.n = 0; self.requests = []; self.value_requests = []
        self.trainable = True

    def encode(self, messages, tools):
        self.last_messages = copy.deepcopy(messages)
        return list(json.dumps(messages, sort_keys=True).encode())

    def value(self, ids):
        self.value_requests.append(copy.deepcopy(self.last_messages))
        return (2. if self.mode == Mode.TASK else 7.) + self.version

    def sample(self, ids, tools, seed, **kwargs):
        self.n += 1; self.game.t += .5
        self.requests.append(copy.deepcopy(self.last_messages))
        if self.mode == Mode.THINKING:
            name, args = 'switch_mode', dict(mode='task', payload=json.dumps(self.contract))
        elif self.mode == Mode.INTERRUPT:
            self.game.reward += .125
            name, args = 'switch_mode', dict(mode='task', payload='resume the existing contract')
        elif self.n == self.interrupt_at:
            name, args = 'switch_mode', dict(mode='interrupt', payload='combat handoff')
        elif self.finish_after is not None and self.n == self.finish_after:
            name, args = 'switch_mode', dict(mode='thinking', payload=json.dumps(dict(outcome='success')))
        else:
            name, args = 'gather', {}
        call = dict(id=f'{self.mode.value}-{self.n}', type='function',
                    function=dict(name=name, arguments=json.dumps(args)))
        return dict(policy_version=self.version, prompt_ids=ids, completion_ids=[3], completion_mask=[1],
                    old_logprobs=[-1.], old_value=(2. if self.mode == Mode.TASK else 7.)+self.version,
                    message=dict(role='assistant', content=None, tool_calls=[call]), parse_error=None)


def collector(game, *, mode=Mode.TASK, limit=2, policies=None, **kwargs):
    policies = policies or {m: PolicyDouble(m, game) for m in Mode}
    options = HarnessOptions(modes={m:ModeOptions(model=None, prompt=m.value+' prompt', tools=[] if m == Mode.THINKING else TOOLS,
        execute=game.execute, observe=game.observe) for m in Mode}, initial_mode=Mode.THINKING,
        max_turns=80, progress=game.progress, log=lambda kind,data: game.events.append((kind,copy.deepcopy(data))))
    result = FragmentCollector(options, policies, mode, 'survive', 'test-interface', decisions=limit,
                               world_id='test-world', clock=GameClock(clock=lambda:game.t), **kwargs)
    return result, policies


class TaskBudgetTests(unittest.TestCase):
    def test_contract_budgets_are_clamped_and_expire_by_either_limit(self):
        cases = [
            ({'budget': {'max_decisions': 15, 'max_seconds': 120}}, (15, 120)),
            ({'resources_limit': {'max_decisions': 15, 'max_seconds': 120}}, (15, 120)),
            ({'budget': {'max_decisions': 20, 'max_seconds': 90},
              'resources_limit': {'max_decisions': 15, 'max_seconds': 120}}, (15, 90)),
            ({'resources_limit': {'max_decisions': 100, 'max_seconds': 900}}, (64, 600)),
            ({'budget': None, 'resources_limit': {'max_decisions': 15, 'max_seconds': 120}}, (15, 120)),
            ({'budget': {'max_decisions': True, 'max_seconds': -1},
              'resources_limit': {'max_decisions': '15', 'max_seconds': 0}}, (64, 600)),
        ]
        for contract, (decisions, seconds) in cases:
            with self.subTest(contract=contract):
                game = GameDouble()
                tasks = TaskLifecycle(GameClock(clock=lambda: game.t))
                tasks.transition({'from': 'thinking', 'to': 'task', 'payload': json.dumps(contract)})
                self.assertEqual((tasks.current['max_decisions'], tasks.current['max_seconds']),
                                 (decisions, seconds))
                tasks.current['decisions'] = decisions - 1
                game.t = seconds - .01
                self.assertFalse(tasks.expired())
                tasks.current['decisions'] += 1
                self.assertTrue(tasks.expired())
                tasks.current['decisions'] -= 1
                game.t = seconds
                self.assertTrue(tasks.expired())


class FragmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_reply_before_dispatch_rolls_back_task_decision(self):
        game = GameDouble()
        class CancelledPolicy(PolicyDouble):
            def sample(self, *args, **kwargs):
                sample = super().sample(*args, **kwargs)
                asyncio.get_running_loop().call_soon(asyncio.current_task().cancel)
                return sample
        policies = {m:(CancelledPolicy if m == Mode.TASK else PolicyDouble)(m, game) for m in Mode}
        session, _ = collector(game, policies=policies)
        with self.assertRaises(asyncio.CancelledError):
            await session.collect()
        self.assertEqual(game.gathers, 0)
        self.assertEqual(session.tasks.current['decisions'], 0)
        self.assertEqual(session.fragment['steps'], [])
        self.assertIsNone(session.candidate)
        discarded = [d for kind, d in game.events if kind == 'generation_discarded']
        self.assertEqual(discarded[-1]['reason'], 'collection_ended_before_dispatch')
        self.assertFalse(discarded[-1]['eligible_for_update'])

    async def test_deadline_during_task_generation_excludes_issuing_thinking(self):
        from training.thinking_segments import NoTrainablePrefix, retained_episode
        game = GameDouble()
        class DeadlinePolicy(PolicyDouble):
            def sample(self, *args, **kwargs):
                sample = super().sample(*args, **kwargs)
                game.t += 5
                sample.update(finish_reason='time_limit', engine_finish_reason='abort', eos_reached=False)
                return sample
        policies = {m:(DeadlinePolicy if m == Mode.TASK else PolicyDouble)(m, game) for m in Mode}
        session, _ = collector(game, mode=Mode.THINKING, policies=policies,
            stop=lambda: 'world_time_budget' if game.t >= 5 else None)
        with self.assertRaisesRegex(WorldBoundary, 'world_time_budget'):
            await session.collect()
        session.retain_thinking_tail()
        self.assertEqual(game.gathers, 0)
        self.assertEqual(session.tasks.current['decisions'], 0)
        self.assertEqual(session.tasks.current['end_kind'], 'world_truncated')
        self.assertEqual(len(session.thinking_steps), 1)
        with self.assertRaises(NoTrainablePrefix):
            retained_episode(session, collection_reason='world_time_budget')

    async def test_resources_limit_returns_task_before_default_budget(self):
        game = GameDouble()
        contract = dict(subgoal='collect logs', resources_limit=dict(max_decisions=15, max_seconds=120))
        policies = {m: PolicyDouble(m, game, contract=contract) for m in Mode}
        session, policies = collector(game, limit=20, policies=policies)
        result = await session.collect()
        notes = [data for kind, data in game.events if kind == 'task_return_note']
        self.assertEqual(len(notes), 1)
        self.assertFalse(notes[0]['eligible_for_update'])
        self.assertEqual(game.gathers, 15)
        self.assertEqual(policies[Mode.TASK].n, game.gathers + len(notes))
        self.assertEqual(len(ppo_targets(result, PPO)['returns']), game.gathers)
        self.assertTrue(result['terminal_for_learning'])
        self.assertEqual(result['task_state']['return_reason'], 'task_budget_expired')
        self.assertEqual(result['task_state']['max_seconds'], 120)
        observation = json.loads(policies[Mode.TASK].requests[0][-1]['content'])
        self.assertEqual(observation['logical_task']['decisions_remaining'], 15)
        self.assertLessEqual(observation['logical_task']['seconds_remaining'], 120)

    async def test_long_task_continues_after_updates_with_same_contract_and_exact_bootstrap_request(self):
        game = GameDouble(); session, policies = collector(game)
        session.options.coordinate_binding = True
        session.runtime.identifiers.data(dict(task_id='prior-completed-task'))
        first = await session.collect()
        self.assertEqual(len(first['steps']), 2); self.assertEqual(first['reward'], .5)
        self.assertFalse(first['terminal_for_learning']); self.assertEqual(first['bootstrap_value'], 2.)
        self.assertEqual(session.runtime.mode, Mode.TASK)
        current = json.loads(first['steps'][0]['messages'][-1]['content'])
        self.assertEqual(current['logical_task']['task_id'], 't2')
        self.assertEqual(current['state']['position']['y'], 64)
        self.assertEqual(session.runtime.pending_request['observation']['position']['y'], 64)
        task_id = first['logical_task_id']; policies[Mode.TASK].version = 1
        game.t += 100  # Optimization time is excluded from task/game budgets.
        self.assertEqual(session.clock.now(), first['game_seconds'])
        session.clock.resume()
        second = await session.collect()
        self.assertEqual(second['logical_task_id'], task_id)
        self.assertEqual(second['task_contract'], first['task_contract'])
        self.assertEqual(second['policy_version'], 1)
        self.assertEqual(second['steps'][0]['sample']['prompt_ids'], first['bootstrap_prompt_ids'])
        self.assertEqual(policies[Mode.THINKING].n, 1)
        self.assertEqual(session.tasks.current['decisions'], 4)
        self.assertTrue(all(s['sample']['completion_mask'] == [1] for s in second['steps']))
        validate_group([first], 1, algorithm='ppo'); validate_group([second], 1, algorithm='ppo')
        with self.assertRaisesRegex(ValueError, 'policy_version'): validate_group([first, second], 2, algorithm='ppo')
        with self.assertRaisesRegex(ValueError, 'Off-policy'): update_group(policies[Mode.TASK], None, [first], {}, algorithm=PPO)

    async def test_real_task_return_is_terminal_without_claiming_verified_success(self):
        game = GameDouble(); policies = {m: PolicyDouble(m, game, finish_after=3 if m == Mode.TASK else None) for m in Mode}
        session, policies = collector(game, limit=8, policies=policies)
        result = await session.collect()
        self.assertTrue(result['terminal_for_learning']); self.assertEqual(result['bootstrap_value'], 0.)
        self.assertFalse(result['success']); self.assertEqual(result['reason'], 'task_returned')
        self.assertEqual(result['task_state']['status'], 'returned')
        self.assertEqual(policies[Mode.THINKING].n, 1)
        self.assertEqual(ppo_targets(result, PPO)['returns'][-1], 0.)
        self.assertFalse(policies[Mode.TASK].value_requests)

    async def test_task_budget_is_cumulative_and_controller_handoff_is_not_a_sample(self):
        game = GameDouble(); session, policies = collector(game, task_max_decisions=3)
        first = await session.collect(); session.clock.resume()
        second = await session.collect()
        self.assertEqual(len(second['steps']), 1)
        self.assertTrue(second['terminal_for_learning'])
        self.assertEqual(second['task_state']['return_reason'], 'task_budget_expired')
        notes = [data for kind, data in game.events if kind == 'task_return_note']
        self.assertEqual(len(notes), 1)
        self.assertFalse(notes[0]['eligible_for_update'])
        self.assertEqual(game.gathers, 3)
        self.assertEqual(policies[Mode.TASK].n, game.gathers + len(notes))
        controls = [data for kind,data in game.events if kind == 'harness_transition' and data.get('origin') == 'controller']
        self.assertEqual(len(controls), 1)
        targets = [ppo_targets(episode, PPO) for episode in (first, second)]
        self.assertEqual(sum(len(target['returns']) for target in targets), game.gathers)

    async def test_combat_pause_keeps_task_and_credits_intervening_reward_and_time(self):
        game = GameDouble(); policies = {m: PolicyDouble(m, game, interrupt_at=1 if m == Mode.TASK else None) for m in Mode}
        session, policies = collector(game, limit=1, policies=policies)
        result = await session.collect()
        self.assertEqual(result['reward'], .125)
        self.assertEqual(result['task_state']['status'], 'active')
        self.assertEqual(result['task_state']['task_id'], result['logical_task_id'])
        self.assertEqual(len(result['steps']), 1); self.assertEqual(policies[Mode.INTERRUPT].n, 1)
        self.assertGreaterEqual(result['steps'][0]['transition']['game_seconds'], 1.)

    async def test_thinking_bootstrap_waits_for_real_thinking_boundary(self):
        game = GameDouble(); policies = {m: PolicyDouble(m, game, finish_after=4 if m == Mode.TASK else None) for m in Mode}
        session, policies = collector(game, mode=Mode.THINKING, limit=1, policies=policies)
        result = await session.collect()
        self.assertEqual(result['bootstrap_value'], 7.)
        self.assertEqual(policies[Mode.TASK].n, 4)
        self.assertEqual(len(result['steps']), 1)
        self.assertEqual(session.runtime.mode, Mode.THINKING)
        self.assertFalse(any(d.get('origin') == 'controller' for k,d in game.events if k == 'harness_transition'))

    async def test_cutoff_inside_task_preserves_ineligible_thinking_partial(self):
        game = GameDouble(); session, policies = collector(game, mode=Mode.THINKING,
            stop=lambda: 'world_budget' if game.gathers >= 2 else None)
        with self.assertRaisesRegex(WorldBoundary, 'world_budget'): await session.collect()
        self.assertEqual(policies[Mode.THINKING].n, 1)
        self.assertEqual(session.tasks.current['end_kind'], 'world_truncated')
        self.assertNotIn('bootstrap_value', session.fragment)
        self.assertNotIn('transition', session.fragment['steps'][-1])

    async def test_serialized_continuation_restores_progress_histories_versions_and_next_request(self):
        game = GameDouble(); session, policies = collector(game)
        first = await session.collect(); policies[Mode.TASK].version += 1
        snapshot = json.loads(json.dumps(session.snapshot()))
        restored, _ = collector(game, policies=policies)
        restored.restore(snapshot, live_observation=game.observation())
        self.assertEqual(restored.runtime.snapshot(), session.runtime.snapshot())
        self.assertEqual(restored.tasks.current, session.tasks.current)
        restored.clock.resume(); second = await restored.collect()
        self.assertEqual(second['fragment_index'], 1)
        self.assertEqual(second['logical_task_id'], first['logical_task_id'])
        self.assertEqual(second['steps'][0]['sample']['prompt_ids'], first['bootstrap_prompt_ids'])
        self.assertEqual(policies[Mode.THINKING].n, 1)

    async def test_continuation_rejects_changed_world_interface_and_policy(self):
        game = GameDouble(); session, policies = collector(game)
        await session.collect(); snapshot = session.snapshot()
        for key,value in [('world_id','other'), ('interface_sha256','other'), ('mode','thinking')]:
            bad = copy.deepcopy(snapshot); bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): session.restore(bad, live_observation=game.observation())
        policies[Mode.TASK].version += 1
        with self.assertRaisesRegex(ValueError, 'versions'): session.restore(snapshot, live_observation=game.observation())
        policies[Mode.TASK].version -= 1
        changed = game.observation(); changed['inventory'] = {}
        with self.assertRaisesRegex(ValueError, 'world state'): session.restore(snapshot, live_observation=changed)

    async def test_failed_pause_does_not_produce_a_trainable_boundary(self):
        game = GameDouble()
        async def failed_pause(): raise RuntimeError('freeze acknowledgement missing')
        session, policies = collector(game, pause=failed_pause)
        with self.assertRaisesRegex(RuntimeError, 'acknowledgement'): await session.collect()
        self.assertNotIn('bootstrap_value', session.fragment)

    async def test_long_tool_has_one_real_decision_and_records_generation_and_action_time(self):
        game = GameDouble(); execute = game.execute
        async def long_action(call, args):
            game.t += 80
            return await execute(call, args)
        game.execute = long_action
        session, _ = collector(game, limit=1)
        result = await session.collect()
        self.assertEqual(len(result['steps']), 1)
        self.assertGreaterEqual(result['steps'][0]['transition']['game_seconds'], 81.5)

    async def test_verified_world_success_is_terminal_for_both_roles(self):
        for mode in (Mode.TASK, Mode.THINKING):
            game = GameDouble(); progress = game.progress
            async def completed_progress():
                result = await progress()
                if game.gathers: result['completed'] = ['kill_dragon']
                return result
            game.progress = completed_progress
            session, _ = collector(game, mode=mode, limit=8)
            result = await session.collect()
            self.assertTrue(result['success']); self.assertTrue(result['terminal_for_learning'])
            self.assertEqual(result['bootstrap_value'], 0.)

    async def test_native_pause_rejects_player_state_drift_before_resuming(self):
        game = GameDouble(); session, policies = collector(game)
        await session.collect()
        world = SurvivalWorld({}, policies, Path('/unused'), 0, time.monotonic()+30, {})
        world.collector = session; world.frozen = True; world.pause_started = time.monotonic()
        changed = game.observation(); changed['health'] = 19
        world.game = type('NativeGameDouble', (), dict(observe=AsyncMock(return_value=changed)))()
        world.command = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, 'changed during optimizer pause'): await world.resume()
        world.command.assert_not_called()

    async def test_native_resume_requires_unchanged_event_stream_then_unfreezes(self):
        game = GameDouble(); session, policies = collector(game)
        await session.collect()
        world = SurvivalWorld({}, policies, Path('/unused'), 0, time.monotonic()+30, {})
        world.events = io.StringIO()
        world.collector = session; world.frozen = True; world.pause_started = time.monotonic()
        tracker = GameProgress(); tracker.pause()
        world.game = SimpleNamespace(observe=AsyncMock(return_value=game.observation()), tracker=tracker,
                                     _post=AsyncMock(return_value=dict(events=[dict(type='hurt')])))
        world.command = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, 'emitted events'): await world.resume()
        world.command.assert_not_called()
        world.game._post.return_value = dict(events=[])
        await world.resume()
        self.assertFalse(world.frozen); self.assertFalse(session.clock.paused)
        self.assertIsNone(tracker.paused_at)
        world.command.assert_awaited_once()

    async def test_training_entry_updates_two_fragments_in_one_world_and_saves_matching_continuations(self):
        game = GameDouble(); policies = {m:PolicyDouble(m, game) for m in Mode}
        worlds, saved = [], []
        class WorldDouble:
            def __init__(self, config, policies, directory, index, deadline, contract, *, lock_fd=None):
                self.directory, self.level = directory, 'test-world'
                self.collector, _ = collector(game, policies=policies)
                self.closed = False; worlds.append(self)
            async def open(self): self.directory.mkdir()
            async def resume(self): self.collector.clock.resume()
            def snapshot(self): return self.collector.snapshot()
            async def close(self): self.closed = True
        def update(policy, optimizer, episodes, *args, **kwargs):
            self.assertTrue(worlds[0].collector.clock.paused)
            validate_group(episodes, 1, algorithm='ppo'); ppo_targets(episodes[0], PPO)
            self.assertEqual(episodes[0]['policy_version'], policy.version)
            policy.version += 1
            return dict(optimizer_steps=1)
        def checkpoint(directory, policy, optimizer, config, identity, next_group, *, continuation):
            self.assertEqual(continuation['policy_versions']['task'], policy.version)
            saved.append(copy.deepcopy(continuation))
        config = dict(role='survival-task', max_worlds=2, max_groups=2, optimizer={}, algorithm=PPO, seed=0)
        manifest = dict(groups=[], optimizer_steps=0)
        with tempfile.TemporaryDirectory() as directory:
            with patch('training.survival.SurvivalWorld', WorldDouble), \
                 patch('training.survival.update_group', update), \
                 patch('training.survival.save_checkpoint', checkpoint):
                await train_fragments(config, policies, None, Path(directory), manifest, dict(sha256='test'), time.monotonic()+1000)
        self.assertEqual(len(worlds), 1); self.assertTrue(worlds[0].closed)
        self.assertEqual(manifest['optimizer_steps'], 2)
        self.assertEqual(saved[0]['task']['task_id'], saved[1]['task']['task_id'])
        self.assertEqual([s['policy_versions']['task'] for s in saved], [1, 2])
        # A failed checkpoint must not erase an already applied update or retry
        # the next fragment/world. This still uses an explicit optimizer double.
        worlds.clear(); failed_manifest = dict(groups=[], optimizer_steps=0)
        with tempfile.TemporaryDirectory() as directory:
            with patch('training.survival.SurvivalWorld', WorldDouble), \
                 patch('training.survival.update_group', update), \
                 patch('training.survival.save_checkpoint', side_effect=RuntimeError('checkpoint write failed')):
                with self.assertRaisesRegex(RuntimeError, 'checkpoint write failed'):
                    await train_fragments(config, policies, None, Path(directory), failed_manifest,
                                          dict(sha256='test'), time.monotonic()+1000)
                interrupted = json.loads((Path(directory)/'world-0000/interrupted-state.json').read_text())
                self.assertEqual(interrupted['logical_tasks'][-1]['end_kind'], 'infrastructure_failure')
                self.assertIn('raw_progress_events', interrupted)
        self.assertEqual(failed_manifest['optimizer_steps'], 1)
        self.assertEqual(failed_manifest['applied_optimizer_steps_before_error'], 1)
        self.assertEqual(failed_manifest['groups'][0]['checkpoint_status'], 'saving')
        self.assertEqual(len(worlds), 1); self.assertTrue(worlds[0].closed)


class ProgressPauseTests(unittest.TestCase):
    def test_role_reasoning_contract(self):
        c = load_config('configs/rl/train-survival-thinking-ppo-qwen35.json')
        self.assertEqual(interface(c)['role_reasoning'], dict(thinking=True, task=True, interrupt=False))

    def test_optimizer_pause_does_not_consume_death_recovery_budget(self):
        tracker = GameProgress(); tracker.pending = dict(deadline=200000, dimension='overworld',
            position=dict(x=0,y=64,z=0), before={}, recovered={})
        with patch('harness.game_progress.time.time', return_value=100.): tracker.pause()
        snapshot = json.loads(json.dumps(tracker.snapshot())); tracker = GameProgress.restore(snapshot)
        with patch('harness.game_progress.time.time', return_value=400.):
            tracker.update(dict(alive=False), {}, [], [])
        self.assertIsNotNone(tracker.pending)
        with patch('harness.game_progress.time.time', return_value=400.): tracker.resume()
        self.assertEqual(tracker.pending['deadline'], 500000)
        self.assertIsNone(tracker.paused_at)

    def test_existing_config_migrates_fragment_limit_without_reusing_it_as_task_budget(self):
        c = load_config('configs/rl/train-survival-thinking-ppo-qwen35.json')
        self.assertEqual(c['fragment_decisions'], 8)
        self.assertEqual(c['task_max_decisions'], 64)
        self.assertNotIn('task_turn_budget', c)
        self.assertEqual(interface(c)['version'], 'survival-role-fragments-world-v7-thinking-prefix-v1')

    def test_legacy_budget_field_is_only_a_fragment_limit(self):
        c = json.loads(Path('configs/rl/train-survival-thinking-ppo-qwen35.json').read_text())
        c['task_turn_budget'] = c.pop('fragment_decisions')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'legacy.json'; path.write_text(json.dumps(c))
            migrated = load_config(path)
            self.assertEqual(migrated['fragment_decisions'], 8)
            self.assertEqual(migrated['task_max_decisions'], 64)
            c['fragment_decisions'] = 2; path.write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError, 'instead of'): load_config(path)

    def test_continuation_artifact_requires_matching_hash_interface_and_policy_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root/'continuation.json'
            value = dict(interface_sha256='interface', policy_versions=dict(task=3))
            path.write_text(json.dumps(value))
            record = dict(config=dict(role='survival-task'), interface_sha256='interface', policy_version=3,
                          artifacts_sha256={'continuation.json':digest(path)})
            (root/'checkpoint.json').write_text(json.dumps(record))
            self.assertEqual(load_continuation(root), value)
            value['policy_versions']['task'] = 4; path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'corrupt'): load_continuation(root)
            record['artifacts_sha256']['continuation.json'] = digest(path)
            (root/'checkpoint.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'saved policy'): load_continuation(root)


if __name__ == '__main__': unittest.main()
