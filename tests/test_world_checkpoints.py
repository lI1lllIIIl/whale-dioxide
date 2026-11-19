"""Checkpoint capture boundaries, replay pools and clean branch ledgers."""
import json
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from harness.runner import HarnessState, Mode, Session, run_harness
from tests.test_harness import call, reply, ModelDouble, options, TOOL
from training.fragments import GameClock, TaskLifecycle
from training.survival_eval import evaluate_worlds
from training.world_checkpoints import (Checkpoint, CheckpointStore, DEFAULT_PREDICATES,
    MixedStartSampler, branch_collector, collector_state, rollout_start_batches)


def checkpoint(name, origin, advancements=(), bottlenecks=()):
    return Checkpoint(Path(name), dict(origin_world=origin, advancements=advancements, bottlenecks=bottlenecks))


class SamplerTests(unittest.TestCase):
    def test_mix_uses_distinct_lineages_within_each_category(self):
        a = checkpoint('a', 'one', ['first', 'second'], ['wood'])
        b = checkpoint('b', 'one', ['third'], ['wood'])
        c = checkpoint('c', 'two', ['first'], ['wood'])
        starts = MixedStartSampler().sample([a, b, c], 8, random.Random(0))
        self.assertEqual([start.kind for start in starts], ['fresh']*4+['advancement']*2+['bottleneck']*2)
        for pair in (starts[4:6], starts[6:8]):
            self.assertEqual({start.checkpoint.state['origin_world'] for start in pair}, {'one', 'two'})
        single = MixedStartSampler().sample([a, b], 8, random.Random(0))
        self.assertEqual([start.kind for start in single],
            ['fresh']*4+['advancement', 'fresh', 'bottleneck', 'fresh'])

    def test_pool_freezes_before_dispatch_and_refreshes_for_next_batch(self):
        pool = []
        store = SimpleNamespace(pool=lambda: list(pool), sampler=MixedStartSampler())
        batches = rollout_start_batches(dict(seed=3, world_seed_start=9), 16, 2, store=store)
        offset, first = next(batches)
        pool.append(checkpoint('a', 'one', ['first'], ['wood']))
        self.assertEqual(offset, 0)
        self.assertEqual([start.kind for start in first], ['fresh']*8)
        offset, second = next(batches)
        self.assertEqual(offset, 8)
        self.assertEqual([start.kind for start in second],
            ['fresh']*4+['advancement', 'fresh', 'bottleneck', 'fresh'])

    def test_archive_publishes_an_independent_copy(self):
        with tempfile.TemporaryDirectory() as directory, patch('training.world_checkpoints.local_path', Path):
            root = Path(directory)
            source = root/'source'
            source.mkdir()
            (source/'level.dat').write_bytes(b'level metadata')
            (source/'session.lock').touch()
            store = CheckpointStore(dict(directory=str(root/'pool'), item_predicates={}))
            saved = store.capture(source, dict(origin_world='source'))
            held_out = CheckpointStore(dict(directory=str(root/'pool'), item_predicates={}), partition='held_out')
            reserved = held_out.capture(source, dict(origin_world='held-out'))
            self.assertEqual([reserved], held_out.pool())
            (source/'level.dat').write_bytes(b'continued state')
            self.assertEqual([saved], store.pool())
            self.assertEqual((saved.directory/'world/level.dat').read_bytes(), b'level metadata')
            self.assertFalse((saved.directory/'world/session.lock').exists())

    def test_pickaxe_in_inventory_needs_no_equip_and_triggers_once(self):
        store = CheckpointStore(dict(directory='runs/test-checkpoints', item_predicates=DEFAULT_PREDICATES))
        observation = dict(held=None, items=[dict(name='wooden_pickaxe', count=1, slot=15)], armor={}, offhand=None)
        trigger, = DEFAULT_PREDICATES
        self.assertEqual(store.bottlenecks(observation, set(), set()), [trigger])
        self.assertEqual(store.bottlenecks(observation, set(), {trigger}), [])
        self.assertEqual(store.bottlenecks(observation, {'minecraft:story/mine_stone'}, set()), [])


class BranchTests(unittest.IsolatedAsyncioTestCase):
    async def test_held_out_start_is_captured_once_before_first_decision(self):
        with tempfile.TemporaryDirectory() as directory, patch('training.world_checkpoints.local_path', Path):
            root = Path(directory)
            order = []
            class World:
                def __init__(self, config, policies, path, index, *args, **kwargs):
                    self.directory, self.level, self.final_progress = path, str(index), {}

                async def open(self):
                    self.directory.mkdir()
                    self.game = SimpleNamespace(observe=AsyncMock(return_value={}))
                    self.collector = SimpleNamespace(runtime=HarnessState(), options=SimpleNamespace(settled_action=object()),
                        clock=GameClock(), evaluate=self.evaluate, metrics=lambda: {})

                async def capture_world_checkpoint(self, runtime, *, initial):
                    order.append(('capture', runtime.turns, initial))
                    return SimpleNamespace(directory=root/'saved')

                async def evaluate(self):
                    order.append(('evaluate', self.collector.options.settled_action))
                    return dict(reason='world_time_budget')

            config = dict(world_seeds=[42], world_concurrency=1, held_out_world_checkpoint_output=dict(
                directory=str(root/'held-out'), item_predicates={}, initial_only=True))
            manifest = dict(episodes=[])
            with patch('training.survival_eval.workers', return_value=[dict(slot=0)]), \
                    patch('training.survival_eval.EvaluationWorld', World), \
                    patch('training.survival_eval.close_world', new_callable=AsyncMock):
                await evaluate_worlds(config, {}, root, manifest, {}, time.monotonic()+10)
            self.assertEqual(order, [('capture', 0, True), ('evaluate', None)])
            self.assertEqual(manifest['episodes'][0]['initial_checkpoint'], str(root/'saved'))

    async def test_recorded_task_batch_uses_training_starts_and_restored_player_for_death_credit(self):
        with tempfile.TemporaryDirectory() as directory, patch('training.world_checkpoints.local_path', Path):
            root = Path(directory)
            source = root/'source'
            source.mkdir()
            pool_config = dict(directory=str(root/'pool'), item_predicates={})
            pool = CheckpointStore(pool_config)
            for index in range(2):
                pool.capture(source, dict(world_seed=101+index, origin_world=str(index),
                    source_world=str(index), parent_checkpoint=None, username=f'Source{index}', advancements=['minecraft:story/root'],
                    bottlenecks=['wooden_pickaxe_before_mine_stone']))
            log = root/'logs/latest.log'
            log.parent.mkdir()
            log.touch()
            worker = dict(slot=0, server_directory=str(root), username='FreshPlayer')

            class World:
                def __init__(self, config, policies, path, index, *args, **kwargs):
                    self.directory, self.level = path, str(index)
                    self.final_progress = {}

                async def open(self):
                    self.directory.mkdir()
                    (self.directory/'events.jsonl').touch()
                    name = self.start.checkpoint.state['username'] if self.start.checkpoint else worker['username']
                    self.game = SimpleNamespace(observe=AsyncMock(return_value=dict(username=name)))
                    async def finish():
                        with log.open('a') as stream:
                            stream.write(f'[00:00:00] [Server thread/INFO]: {name} drowned\n')
                        return dict(reason='world_time_budget')
                    event = dict(kind='death', component='base', occurred_at_unix_ms=0, death=1)
                    self.collector = SimpleNamespace(evaluate=finish, metrics=lambda: {},
                        task_ppo_record=lambda *args: dict(raw_progress_events=[event]))

            config = dict(record_task_ppo=True, world_checkpoints=pool_config, world_concurrency=1,
                seed=7, world_seeds=list(range(8)))
            manifest = dict(episodes=[], task_ppo_behavior={})
            with patch('training.survival_eval.workers', return_value=[worker]), \
                    patch('training.survival_eval.EvaluationWorld', World), \
                    patch('training.survival_eval.close_world', new_callable=AsyncMock):
                await evaluate_worlds(config, {}, root, manifest, {}, time.monotonic()+10)
            self.assertEqual(manifest['summary']['completed_worlds'], 8)
            records = [json.loads(path.read_text()) for path in sorted(root.glob('world-*/task-ppo-rollout.json'))]
            self.assertEqual([r['start']['kind'] for r in records], ['fresh']*4+['advancement']*2+['bottleneck']*2)
            self.assertTrue(all(r['deaths'][0]['responsibility'] == 'task' for r in records))

    async def test_hook_runs_after_result_is_in_private_history_and_before_next_request(self):
        calls = []
        async def model(*_):
            if not calls:
                return reply(call('action-1', TOOL['name'], {}))
            self.assertEqual(calls, ['captured'])
            return reply()
        async def execute(*_):
            return {'tool': TOOL['name'], 'status': 'succeeded'}
        async def settled(runtime):
            self.assertIsNone(runtime.pending_request)
            self.assertEqual(runtime.turns, 1)
            self.assertEqual(runtime.sessions[Mode.TASK].history[-1][-1]['tool_call_id'], 'action-1')
            calls.append('captured')
        config = options(task=ModelDouble(model))
        config.modes[Mode.TASK].tools = [TOOL]
        config.modes[Mode.TASK].execute = execute
        config.settled_action = settled
        self.assertEqual((await run_harness(config))['reason'], 'model_finished')

    async def test_branch_preserves_context_and_residual_task_without_old_rewards_or_samples(self):
        clock = GameClock(elapsed=150, clock=lambda: 0)
        runtime = HarnessState(mode=Mode.TASK, turns=70, sessions={
            mode: Session([], history=[[{'role': 'assistant', 'content': mode.value}]]) for mode in Mode},
            interrupt_state=dict(cursor=3210, last_event_seq=3210, pending=[]))
        tasks = TaskLifecycle(clock)
        tasks.current = dict(status='active', started_game_seconds=120, decisions=8, max_decisions=10,
            max_seconds=60, assigned_by_decision_id='source-thinking', environment_results=['old result'],
            environment_evidence=['old evidence'])
        tasks.inventory_high_water = {'oak_log': 4}
        state = collector_state(SimpleNamespace(runtime=runtime, tasks=tasks, clock=clock))
        new_clock = GameClock(clock=lambda: 0)
        branch = SimpleNamespace(options=SimpleNamespace(max_turns=101), tasks=TaskLifecycle(new_clock),
                                 thinking_steps=[], reward=0, sample_index=0)
        branch_collector(branch, state, {'inventory': {'wooden_pickaxe': 1}}, cursor=2)
        self.assertEqual(branch.options.max_turns, 171)
        self.assertEqual(branch.turn_start, 70)
        self.assertEqual(branch.runtime.turns, 70)
        self.assertEqual(branch.runtime.interrupt_state['last_event_seq'], 2)
        self.assertEqual(branch.runtime.snapshot()['sessions'], runtime.snapshot()['sessions'])
        self.assertEqual(branch.tasks.current['decisions'], 8)
        self.assertEqual(branch.tasks.current['started_game_seconds'], -30)
        self.assertEqual(branch.tasks.current['environment_results'], [])
        self.assertEqual(branch.tasks.current['environment_evidence'], [])
        self.assertNotIn('assigned_by_decision_id', branch.tasks.current)
        self.assertEqual(branch.tasks.inventory_high_water, {'oak_log': 4, 'wooden_pickaxe': 1})
        self.assertEqual((branch.thinking_steps, branch.reward, branch.sample_index, branch.tasks.records),
                         ([], 0, 0, []))


if __name__ == '__main__':
    unittest.main()
