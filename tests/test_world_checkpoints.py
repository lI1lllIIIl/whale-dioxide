"""Checkpoint capture boundaries, replay pools and clean branch ledgers."""
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.runner import HarnessState, Mode, Session, run_harness
from tests.test_harness import call, reply, ModelDouble, options, TOOL
from training.fragments import GameClock, TaskLifecycle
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
