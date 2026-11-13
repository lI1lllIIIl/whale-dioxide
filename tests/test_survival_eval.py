"""Frozen harness checks with explicit CPU policy/game fixtures, not game acceptance."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from harness.interrupts import combat_manager
from harness.game_progress import GameProgress
from harness.runner import HarnessOptions, Mode, ModeOptions
from training.alternating import load_config
from training.config import ROOT
from training.fragments import GameClock
from training.survival import interface
from training.survival_eval import FrozenRollout, evaluation_config, evaluate_worlds
from tests.test_survival_fragments import GameDouble, PolicyDouble, TOOLS


class FrozenPolicy(PolicyDouble):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.trainable = False
        self.sampling_options = []

    async def sample_async(self,*args,**kwargs):
        self.sampling_options.append(kwargs)
        return self.sample(*args,**kwargs)


def rollout(game,policies):
    shared = load_config(ROOT/'configs/rl/survival-alternating-9b.json')
    c = evaluation_config(shared,{r:None for r in shared['roles']})
    c.update(max_turns=10,task_max_decisions=3)
    options = HarnessOptions(modes={m:ModeOptions(model=None,prompt=m.value+' prompt',
        tools=[] if m==Mode.THINKING else TOOLS,execute=game.execute,observe=game.observe) for m in Mode},
        initial_mode=Mode.THINKING,max_turns=c['max_turns']+1,run_timeout_seconds=2,
        progress=game.progress,log=lambda k,d:game.events.append((k,copy.deepcopy(d))))
    session = FrozenRollout(options,policies,c,clock=GameClock(clock=lambda:game.t))
    return session


class FrozenEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_global_cutoff_during_the_last_world_is_incomplete_but_world_timeout_completes(self):
        for episode_seconds, remaining, expected in ((600,.05,'incomplete'),(1,5,'completed')):
            with self.subTest(expected=expected):
                shared=load_config(ROOT/'configs/rl/survival-alternating-9b.json')
                c=evaluation_config(shared,{r:None for r in shared['roles']})
                c.update(world_seeds=[11],episode_seconds=episode_seconds)
                c['interrupts']['enabled']=False
                game=GameDouble()
                observation=game.observation(); observation['inventory']={}
                progress=GameProgress().update(observation,{},[],[])
                game.rpc=AsyncMock(return_value=dict(observation=observation))
                game.observe=AsyncMock(return_value=observation)
                game.progress=AsyncMock(return_value=progress)
                game.close=AsyncMock()
                cancelled=asyncio.Event()
                class SlowPolicy(FrozenPolicy):
                    async def sample_async(self,*args,**kwargs):
                        try: await asyncio.Event().wait()
                        finally: cancelled.set()
                policies={m:SlowPolicy(m,game) for m in Mode}
                with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-evaluation-cutoff-') as directory:
                    out=Path(directory); manifest=dict(episodes=[])
                    # Keep server setup out of the budget fixture. The actual
                    # harness timeout, cancellation, cleanup and aggregation run.
                    with patch('training.survival.GameClient.start',new=AsyncMock(return_value=game)), \
                         patch('training.survival_eval.prepare_server',return_value='offline-budget-world'), \
                         patch('training.survival.controller'), \
                         patch('training.survival_eval.time',SimpleNamespace(monotonic=lambda:100.)):
                        await evaluate_worlds(c,policies,out,manifest,interface(c),100.+remaining)
                    episode=manifest['episodes'][0]
                    reason='evaluation_time_budget' if expected=='incomplete' else 'world_time_budget'
                    self.assertEqual(episode['ending']['reason'],reason)
                    self.assertEqual(episode['status'],expected)
                    self.assertEqual(manifest['status'],expected)
                    self.assertEqual(manifest['summary']['worlds'],1)
                    self.assertEqual(manifest['summary']['completed_worlds'],int(expected=='completed'))
                    self.assertEqual(episode['global_progress'],progress)
                    self.assertEqual(json.loads((out/'world-0000/result.json').read_text()),episode)
                    self.assertTrue(cancelled.is_set())
                    game.close.assert_awaited_once()

    async def test_native_evaluation_world_lifecycle_reuses_contract_and_preserves_repeat_seed_worlds(self):
        shared=load_config(ROOT/'configs/rl/survival-alternating-9b.json')
        c=evaluation_config(shared,{r:None for r in shared['roles']})
        c.update(world_seeds=[11,11],max_turns=6)
        games,levels=[],[]
        class Game(GameDouble):
            def __init__(self):
                super().__init__(); self.tracker=GameProgress(); self.closed=False
            def observation(self):
                state=super().observation(); state['inventory']={}; return state
            async def rpc(self,method): return dict(observation=self.observation())
            async def execute(self,call,args):
                return dict(call_id=call['id'],tool='observe',status='succeeded',data=self.observation())
            async def progress(self,finalize=False):
                return self.tracker.update(self.observation(),{},[],[],finalize=finalize)
            async def interrupt_events(self,cursor): return dict(events=[],last_seq=cursor)
            async def stop_action(self): pass
            async def close(self): self.closed=True
        class ObservePolicy(FrozenPolicy):
            def sample(self,*args,**kwargs):
                sample=super().sample(*args,**kwargs)
                call=sample['message']['tool_calls'][0]
                if call['function']['name']=='gather':
                    call['function'].update(name='observe',arguments='{}')
                return sample
        policies={m:ObservePolicy(m,Game()) for m in Mode}
        async def connect(*args,**kwargs):
            game=Game(); games.append(game)
            for policy in policies.values(): policy.game=game
            return game
        def prepare(seed,*,level_name,lock_fd=None):
            levels.append((seed,level_name)); return level_name
        contract=interface(c)
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-frozen-worlds-') as directory:
            out=Path(directory); manifest=dict(episodes=[])
            with patch('training.survival.GameClient.start',new=AsyncMock(side_effect=connect)), \
                 patch('training.survival_eval.prepare_server',side_effect=prepare), \
                 patch('training.survival.controller'), \
                 patch('training.survival_eval.FrozenRollout',wraps=FrozenRollout) as rollouts:
                await evaluate_worlds(c,policies,out,manifest,contract,time.monotonic()+5)
            modes=rollouts.call_args.args[0].modes
            for mode in (Mode.TASK,Mode.INTERRUPT):
                self.assertIn('use_item',{tool['name'] for tool in modes[mode].tools})
            self.assertTrue({'dig_block','smelt','inspect_container','transfer_container_item'} <=
                            {tool['name'] for tool in modes[Mode.TASK].tools})
            self.assertEqual(modes[Mode.THINKING].tools,[])
            self.assertEqual(manifest['status'],'completed')
            self.assertEqual(manifest['summary']['worlds'],2)
            self.assertTrue(all(e['global_progress']['total_reward']==0 for e in manifest['episodes']))
            self.assertTrue(all(not e['success'] for e in manifest['episodes']))
            self.assertTrue(all(g.closed for g in games))
            self.assertEqual([seed for seed,_ in levels],[11,11])
            self.assertNotEqual(levels[0][1],levels[1][1])
            self.assertTrue((out/'world-0001/result.json').is_file())
            for mode in (Mode.THINKING,Mode.TASK):
                policy=policies[mode]
                self.assertTrue(policy.requests)
                self.assertEqual(policy.requests[0][0]['content'],contract['prompts'][mode.value])

    async def test_frozen_rollout_keeps_task_budgets_and_combat_handoffs_without_scoring(self):
        game = GameDouble()
        policies = {m:FrozenPolicy(m,game,interrupt_at=1 if m==Mode.TASK else None) for m in Mode}
        session = rollout(game,policies)
        ending = await session.evaluate()
        metrics = session.metrics()
        self.assertEqual(ending['reason'],'world_turn_budget')
        self.assertEqual(metrics['interrupt_entries'],1)
        self.assertEqual(metrics['interrupt_returns'],1)
        self.assertGreaterEqual(metrics['task_returns'],1)
        transitions = [d for k,d in game.events if k=='harness_transition']
        self.assertTrue(any(d.get('reason')=='task_budget_expired' for d in transitions))
        task_observations = [[json.loads(m['content']) for m in request
            if m['role']=='user' and json.loads(m['content']).get('kind')=='observation'][-1]
            for request in policies[Mode.TASK].requests]
        self.assertTrue(task_observations)
        self.assertTrue(all('logical_task' in o for o in task_observations))
        self.assertEqual(task_observations[0]['logical_task']['task_id'],
                         task_observations[1]['logical_task']['task_id'])
        for policy in policies.values():
            self.assertEqual(policy.version,0)
            self.assertFalse(policy.value_requests)
            self.assertTrue(all(k['defer_scoring'] and not k['reference'] for k in policy.sampling_options))
        generations = [d for k,d in game.events if k=='generation']
        self.assertTrue(generations)
        self.assertTrue(all(d['eligible_for_update'] is False for d in generations))

    async def test_event_during_frozen_generation_uses_the_same_interrupt_manager(self):
        game = GameDouble(); begun = asyncio.Event(); cancelled = asyncio.Event()
        class WaitingTask(FrozenPolicy):
            async def sample_async(self,*args,**kwargs):
                if not begun.is_set():
                    begun.set()
                    try: await asyncio.Event().wait()
                    finally: cancelled.set()
                return await super().sample_async(*args,**kwargs)
        policies = {m:FrozenPolicy(m,game) for m in Mode}
        policies[Mode.TASK] = WaitingTask(Mode.TASK,game)
        session = rollout(game,policies)
        manager = combat_manager(quiet_seconds=0,context=lambda:session.tasks.current)
        session.options.interrupts = manager
        async def publish():
            await begun.wait()
            manager.feed(dict(seq=1,type='hurt',monster_damage=True))
        publisher = asyncio.create_task(publish())
        await session.evaluate(); await publisher
        self.assertTrue(cancelled.is_set())
        metrics = session.metrics()
        self.assertEqual(metrics['automatic_interrupts'],1)
        self.assertEqual(metrics['interrupt_returns'],1)
        self.assertEqual(metrics['generations']['interrupt'],1)
        self.assertTrue(all(p.version==0 for p in policies.values()))


if __name__=='__main__': unittest.main()
