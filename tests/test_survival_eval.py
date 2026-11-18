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
from tests.world_contract_fixtures import load_fresh_alternating as load_config
from training.config import ROOT
from training.fragments import GameClock
from training.survival import interface
from training.survival_eval import FrozenRollout, evaluation_config, evaluate_worlds
from training.vllm_policy import VLLMPolicy, inference_policy, inference_settings
from training.policy import ContextBudgetError, HFPolicy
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
    async def test_engine_fault_is_not_a_completed_frozen_world(self):
        from harness.runner import HarnessError
        game=GameDouble()
        class FaultPolicy(FrozenPolicy):
            def sample(self,*args,**kwargs):
                sample=super().sample(*args,**kwargs)
                sample.update(finish_reason='error',engine_finish_reason='error')
                return sample
        policies={m:FaultPolicy(m,game) for m in Mode};session=rollout(game,policies)
        with self.assertRaises(HarnessError) as caught:await session.evaluate()
        self.assertEqual(caught.exception.code,'generation_failure')
        self.assertEqual(game.gathers,0)

    async def test_generation_limits_have_distinct_feedback_and_use_the_existing_turn_budget(self):
        for reason,parse_error,expected in [('stop','Incomplete native tool call','invalid_model_output'),
                                           ('length','Incomplete native tool call','generation_token_limit'),
                                           ('time_limit',None,'generation_time_limit')]:
            with self.subTest(reason=reason):
                game=GameDouble()
                class IncompletePolicy(FrozenPolicy):
                    def sample(self,*args,**kwargs):
                        sample=super().sample(*args,**kwargs)
                        sample.update(message=dict(role='assistant',content='<tool_call>'),raw='<tool_call>',
                                      parse_error=parse_error,finish_reason=reason,engine_finish_reason=reason,
                                      generation_seconds=1.)
                        return sample
                policies={m:IncompletePolicy(m,game) for m in Mode}
                session=rollout(game,policies)
                session.c['max_turns']=2; session.options.max_turns=3
                ending=await session.evaluate()
                self.assertEqual(ending['reason'],'world_turn_budget')
                event='harness_model_output_error' if expected=='invalid_model_output' else 'harness_generation_limit'
                errors=[d['error'] for k,d in game.events if k==event]
                self.assertEqual([e['code'] for e in errors],[expected]*2)
                self.assertTrue(all(e['finish_reason']==reason and e['parse_error']==parse_error for e in errors))
                if expected!='invalid_model_output':
                    self.assertFalse(any(k=='harness_model_output_error' for k,d in game.events))
                self.assertEqual(session.generations['thinking'],2)
                self.assertEqual(session.tool_results,0)
                self.assertEqual(game.gathers,0)

    async def test_malformed_handoff_payload_is_still_rejected_without_json_repair(self):
        game=GameDouble()
        class MalformedHandoff(FrozenPolicy):
            def sample(self,*args,**kwargs):
                sample=super().sample(*args,**kwargs)
                call=sample['message']['tool_calls'][0]
                call['function']['arguments']=json.dumps(dict(mode='task',payload='{"subgoal":"wood"}}'))
                sample.update(finish_reason='stop',engine_finish_reason='stop')
                return sample
        session=rollout(game,{m:MalformedHandoff(m,game) for m in Mode})
        session.options.coordinate_binding=True
        session.c['max_turns']=1; session.options.max_turns=2
        await session.evaluate()
        errors=[d['error'] for k,d in game.events if k=='harness_model_output_error']
        self.assertEqual([e['code'] for e in errors],['invalid_model_output'])
        self.assertIn('JSON object',errors[0]['message'])
        self.assertEqual(session.runtime.switches,0)
        self.assertEqual(game.gathers,0)

    async def test_hard_evaluation_deadline_revokes_late_generation_without_retry_feedback(self):
        for episode,run_seconds,world_time,wall_time,expected,complete_call in [
                (600,.5,1,.5,'evaluation_time_budget',False),
                (1,.5,2,2,'evaluation_time_budget',False), (1,.5,2,2,'evaluation_time_budget',True)]:
            with self.subTest(expected=expected,world_time=world_time):
                game=GameDouble(); wall=[0.]
                class ExpiringPolicy(FrozenPolicy):
                    def sample(self,*args,**kwargs):
                        sample=super().sample(*args,**kwargs)
                        game.t=world_time; wall[0]=wall_time
                        if not complete_call: sample['message']=dict(role='assistant',content='Still reasoning')
                        sample.update(raw='Still reasoning',parse_error=None,
                                      finish_reason='stop' if complete_call else 'time_limit',engine_finish_reason=None)
                        return sample
                session=rollout(game,{m:ExpiringPolicy(m,game) for m in Mode})
                session.c['episode_seconds']=episode; session.options.run_timeout_seconds=run_seconds
                with patch('training.survival_eval.time',SimpleNamespace(monotonic=lambda:wall[0])):
                    ending=await session.evaluate()
                self.assertEqual(ending['reason'],expected)
                self.assertEqual(session.generations['thinking'],1)
                self.assertEqual(session.tool_results,0)
                self.assertEqual(session.runtime.switches,0)
                self.assertFalse(any(k in ('harness_model_output_error','harness_generation_limit') for k,d in game.events))
                samples=[d['sample'] for k,d in game.events if k=='generation']
                self.assertEqual(samples[0]['finish_reason'],'stop' if complete_call else 'time_limit')
                self.assertEqual(samples[0]['raw'],'Still reasoning')

    async def test_play_cutoff_waits_for_current_generation_and_its_tool_call(self):
        for phase in ('thinking_generation', 'task_generation', 'task_tool'):
            with self.subTest(phase=phase):
                game = GameDouble()
                class LateAction(FrozenPolicy):
                    def sample(self, *args, **kwargs):
                        sample = super().sample(*args, **kwargs)
                        if phase == self.mode.value+'_generation': game.t += 10
                        return sample
                execute = game.execute
                async def late_tool(call, args):
                    if phase == 'task_tool': game.t += 10
                    return await execute(call, args)
                game.execute = late_tool
                policies = {m: LateAction(m, game) for m in Mode}
                session = rollout(game, policies)
                session.c['episode_seconds'] = 900
                session.options.run_timeout_seconds = 2000
                game.t = 895
                ending = await session.evaluate()
                self.assertEqual(ending['reason'], 'world_time_budget')
                self.assertEqual(policies[Mode.THINKING].n, 1)
                self.assertEqual(policies[Mode.TASK].n, 0 if phase == 'thinking_generation' else 1)
                self.assertEqual(game.gathers, 0 if phase == 'thinking_generation' else 1)
                self.assertEqual(session.tool_results, 1 if phase == 'thinking_generation' else 2)
                self.assertGreater(session.clock.now(), 900)
                for policy in policies.values():
                    self.assertTrue(all(options['max_time'] == 110 for options in policy.sampling_options))

    async def test_vllm_preserves_engine_finish_reason_and_cleans_up_timed_out_requests(self):
        for reason in ('length',None):
            with self.subTest(engine_finish_reason=reason):
                calls=[]
                class Engine:
                    async def generate(self,*args,**kwargs):
                        yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1,2],finish_reason=reason)])
                        if reason is None: await asyncio.Event().wait()
                    async def abort(self,request_id): calls.append('abort')
                    async def pause_generation(self,**kwargs): calls.append('pause')
                    async def resume_generation(self): calls.append('resume')
                policy=object.__new__(VLLMPolicy)
                policy.config=dict(temperature=1.,top_p=1.,top_k=0,max_new_tokens=2,family='qwen3')
                policy.engine=Engine(); policy.adapter=None; policy.stop_ids=[99]; policy.version=0
                policy.tokenizer=SimpleNamespace(decode=lambda *a,**k:'<tool_call>')
                policy.log=lambda *a:None
                with patch.dict('sys.modules',{'vllm':SimpleNamespace(SamplingParams=lambda **kw:kw)}):
                    sample=await policy.sample_async([1],[],1,max_time=.01)
                self.assertEqual(sample['engine_finish_reason'],reason)
                self.assertEqual(sample['finish_reason'],'length' if reason else 'time_limit')
                self.assertEqual(sample['raw'],'<tool_call>')
                self.assertIsNotNone(sample['parse_error'])
                self.assertEqual(calls,[] if reason else ['abort'])

    def test_evaluation_window_accepts_the_failed_prompt_without_changing_checkpoint_policy(self):
        shared = load_config(ROOT/'configs/rl/survival-alternating-9b.json')
        saved = copy.deepcopy(shared['roles']['task']['policy'])
        saved['max_new_tokens'] = 2048
        original = copy.deepcopy(saved)
        settings = inference_settings(shared['evaluation']['inference'])
        self.assertEqual(settings['max_context_tokens'], 131072)
        runtime = inference_policy(saved, settings)
        self.assertEqual(saved, original)
        self.assertEqual(runtime['max_new_tokens'], 2048)
        self.assertEqual(inference_policy(saved, inference_settings()), saved)
        # Replay the observed input length through the real pre-dispatch check.
        template_flags = []
        def template(*args, **kwargs):
            template_flags.append(kwargs['enable_thinking'])
            return [1]*6177
        tokenizer = SimpleNamespace(apply_chat_template=template)
        policy = SimpleNamespace(config=saved, tokenizer=tokenizer, enable_thinking=True)
        with self.assertRaises(ContextBudgetError):
            HFPolicy.encode(policy, [], [])
        policy.config = runtime
        self.assertEqual(len(HFPolicy.encode(policy, [], [])), 6177)
        self.assertEqual(len(VLLMPolicy.encode(policy, [], [])), 6177)
        self.assertTrue(all(template_flags))
        tokenizer.apply_chat_template = lambda *a, **k: [1]*(131072-2048+1)
        with self.assertRaises(ContextBudgetError):
            HFPolicy.encode(policy, [], [])
        for value in (True, 8192.5, 1023, 131073):
            with self.subTest(value=value), self.assertRaises(ValueError):
                inference_settings(dict(max_context_tokens=value))

    async def test_resources_limit_replans_within_the_world_turn_budget(self):
        game = GameDouble()
        contract = dict(subgoal='collect logs', resources_limit=dict(max_decisions=15, max_seconds=120))
        policies = {m: FrozenPolicy(m, game, contract=contract) for m in Mode}
        session = rollout(game, policies)
        session.c['max_turns'] = 20
        session.options.max_turns = 21
        session.tasks.max_decisions = 64
        ending = await session.evaluate()
        self.assertEqual(ending['reason'], 'world_turn_budget')
        returns = [d for k,d in game.events if k == 'harness_transition'
                   and d.get('reason') == 'task_budget_expired']
        self.assertEqual(len(returns), 1)
        self.assertEqual(policies[Mode.THINKING].n, 2)
        task_ids = [d['task_id'] for k,d in game.events if k == 'generation' and d['mode'] == 'task']
        self.assertEqual(task_ids.count(task_ids[0]), 15)
        self.assertNotEqual(task_ids[0], task_ids[-1])

    async def test_world_cutoff_drains_current_action_but_hard_deadline_remains_incomplete(self):
        for episode_seconds, remaining, complete_after, expected in (
                (600,.05,None,'incomplete'), (1,1.1,None,'incomplete'), (1,5,1.05,'completed')):
            with self.subTest(expected=expected):
                shared=load_config(ROOT/'configs/rl/survival-alternating-9b.json')
                c=evaluation_config(shared,{r:None for r in shared['roles']})
                c.update(world_seeds=[11],episode_seconds=episode_seconds,max_context_chars=131072)
                c['interrupts']['enabled']=False
                game=GameDouble()
                observation=game.observation(); observation['inventory']={}
                progress=GameProgress().update(observation,{},[],[])
                game.rpc=AsyncMock(return_value=dict(observation=observation))
                game.observe=AsyncMock(return_value=observation)
                game.progress=AsyncMock(return_value=progress)
                game.close=AsyncMock()
                exited=asyncio.Event()
                class SlowPolicy(FrozenPolicy):
                    async def sample_async(self,*args,**kwargs):
                        try:
                            if complete_after is None: await asyncio.Event().wait()
                            await asyncio.sleep(complete_after)
                            return await super().sample_async(*args,**kwargs)
                        finally: exited.set()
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
                    self.assertIn('ending', episode, episode.get('error'))
                    reason='evaluation_time_budget' if expected=='incomplete' else 'world_time_budget'
                    self.assertEqual(episode['ending']['reason'],reason)
                    self.assertEqual(episode['status'],expected)
                    self.assertEqual(manifest['status'],expected)
                    self.assertEqual(manifest['summary']['worlds'],1)
                    self.assertEqual(manifest['summary']['completed_worlds'],int(expected=='completed'))
                    self.assertEqual(episode['global_progress'],progress)
                    self.assertEqual(json.loads((out/'world-0000/result.json').read_text()),episode)
                    self.assertTrue(exited.is_set())
                    game.close.assert_awaited_once()

    async def test_native_evaluation_world_lifecycle_reuses_contract_and_preserves_repeat_seed_worlds(self):
        shared=load_config(ROOT/'configs/rl/survival-alternating-9b.json')
        c=evaluation_config(shared,{r:None for r in shared['roles']})
        c.update(world_seeds=[11,11],max_turns=6,max_context_chars=131072)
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
        def prepare(seed,*,level_name,lock_fd=None,instance=10,port=None,checkpoint=None):
            self.assertIsNone(checkpoint)
            levels.append((seed,level_name)); return level_name
        contract=interface(c)
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-frozen-worlds-') as directory:
            out=Path(directory); manifest=dict(episodes=[])
            with patch('training.survival.GameClient.start',new=AsyncMock(side_effect=connect)), \
                 patch('training.survival_eval.prepare_server',side_effect=prepare), \
                 patch('training.survival.controller'), \
                 patch('training.survival_eval.FrozenRollout',wraps=FrozenRollout) as rollouts:
                await evaluate_worlds(c,policies,out,manifest,contract,time.monotonic()+5)
            self.assertEqual(rollouts.call_args.args[0].max_context_chars, 131072)
            modes=rollouts.call_args.args[0].modes
            for mode in (Mode.TASK,Mode.INTERRUPT):
                self.assertIn('use_item',{tool['name'] for tool in modes[mode].tools})
            self.assertTrue({'dig_block','smelt','inspect_container','transfer_container_item','query_recipe'} <=
                            {tool['name'] for tool in modes[Mode.TASK].tools})
            self.assertEqual({tool['name'] for tool in modes[Mode.THINKING].tools},{'query_recipe'})
            self.assertNotIn('query_recipe',{tool['name'] for tool in modes[Mode.INTERRUPT].tools})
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
