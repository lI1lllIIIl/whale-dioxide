"""Regressions reproduced through HTTP serialization and real collector/scorer paths."""
import copy
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch, AsyncMock

from harness.context import clean
from harness.game import GameClient
from harness.game_progress import GameProgress
from harness.game_tools import TOOLS
from harness.presentation import compact_messages
from harness.runner import HarnessOptions, Mode, ModeOptions, run_harness
from harness.task_conditions import evaluate_conditions
from training.reward_evidence import boundary_state, model_evidence
from training.task_rewards import account_scores, reward_input, REWARD_VERSION
from tests.test_task_conditions_rewards import request_fixture, score_fixture
from tests.test_survival_fragments import GameDouble, PolicyDouble, collector
from tests.test_thinking_segments import collect_fixture, retained_episode

ROOT=Path(__file__).resolve().parents[1]


def serialized_items(count=36):
    return json.loads(subprocess.run(['node',str(ROOT/'tests/fixtures/item-observation.ts'),str(count)],
        cwd=ROOT,capture_output=True,text=True,check=True).stdout)


async def observed_inventory(items):
    game=GameClient(None,None,None,'http://fixture')
    async def request(method,path,body=None):
        if path=='/status':return dict(pos=[0,64,0],dimension='overworld',alive=True,ready=True,health=20,food=20)
        if path=='/inventory':return items
        if path=='/get_entities':return dict(entities=[],origin=[0,64,0])
        if path=='/find_blocks':return dict(blocks={})
        raise AssertionError(path)
    game._request=request;game._read_local_map=AsyncMock(return_value={})
    return await game._observe()


class ObservationRegression(unittest.IsolatedAsyncioTestCase):
    async def test_one_handoff_validation_serves_lifecycle_and_repeated_observations(self):
        from harness import task_conditions
        from training.fragments import WorldBoundary
        game=GameDouble()
        original=game.observation
        game.observation=lambda:dict(original(),inventory_items=[dict(slot=9,name='oak_log',count=game.gathers)],
            equipment={},offhand_item=None)
        contract=dict(overall_goal='g',subgoal='s',success_conditions=[dict(kind='item',item='oak_log',count=1)])
        policies={mode:PolicyDouble(mode,game,contract=contract) for mode in Mode}
        session,_=collector(game,mode=Mode.THINKING,limit=1,policies=policies)
        session.options.max_turns=3
        with patch.object(task_conditions,'validate_conditions',wraps=task_conditions.validate_conditions) as validate:
            with self.assertRaises(WorldBoundary):await session.collect()
        self.assertEqual(validate.call_count,1)
        self.assertEqual(game.gathers,2)
        self.assertEqual(session.tasks.current['condition_assessment']['state'],'satisfied')

    async def test_codec_dependency_failure_stops_handoff_without_model_feedback(self):
        game=GameDouble()
        contract=dict(overall_goal='g',subgoal='s',success_conditions=[dict(kind='item',count=1,predicate=dict(items='oak_log'))])
        policies={mode:PolicyDouble(mode,game,contract=contract) for mode in Mode}
        session,_=collector(game,mode=Mode.THINKING,limit=1,policies=policies)
        with patch('harness.item_predicates.query',side_effect=FileNotFoundError('missing-native-assets')) as codec:
            with self.assertRaisesRegex(FileNotFoundError,'missing-native-assets'):await session.collect()
        self.assertEqual(codec.call_count,1)
        self.assertEqual(game.gathers,0)
        self.assertFalse(any(kind in ('harness_tool_result','harness_transition') for kind,_ in game.events))

    async def test_full_inventory_survives_real_observation_and_all_model_views(self):
        raw=await observed_inventory(serialized_items())
        wanted=[dict(kind='item',count=2304,predicate=dict(items='#minecraft:logs',components={'max_stack_size':64}))]
        self.assertEqual(evaluate_conditions(wanted,raw)['state'],'satisfied')
        from training.fragments import TaskLifecycle,GameClock
        from harness.runner import Entry
        tasks=TaskLifecycle(GameClock(clock=lambda:0),goal='g')
        tasks.transition(dict(**{'from':'thinking','to':'task'},payload=json.dumps(dict(success_conditions=wanted))))
        await tasks.observe(raw);tasks.finish('returned','model_handoff',normal_return=True)
        entry=tasks.prepare_entry(Entry(Mode.TASK,Mode.THINKING,None),'model_handoff')
        messages=[dict(role='user',content=json.dumps(dict(kind='mode_entry',payload=entry.payload))),
            dict(role='user',content=json.dumps(dict(kind='observation',state=clean(raw))))]
        shown=await tasks.context(messages,Mode.THINKING)
        self.assertEqual(json.loads(json.loads(shown[0]['content'])['payload'])['condition_state'],'satisfied')
        display=clean(raw)
        self.assertLess(len(json.dumps(display)),16000)
        for role in Mode:
            calls=[]
            class Model:
                async def complete(self,messages,tools):
                    calls.append(messages)
                    return dict(message=dict(role='assistant',content='done'))
            options=HarnessOptions(modes={mode:ModeOptions(model=Model(),prompt=(ROOT/f'configs/harness/prompts/{mode.value}.txt').read_text(),
                tools=TOOLS,execute=lambda *_:None,observe=AsyncMock(return_value=raw)) for mode in Mode},
                initial_mode=role,max_turns=1,max_context_chars=131072)
            await run_harness(options,'offline serialization regression')
            self.assertTrue(calls)
            rendered=json.dumps(calls)
            self.assertNotIn('known_components',rendered)
            self.assertNotIn('_predicate',rendered)
        messages=compact_messages([dict(role='tool',content=json.dumps(dict(result=raw)))])
        self.assertNotIn('known_components',json.dumps(messages))
        view=boundary_state(raw,0,None)
        payload=model_evidence(dict(goal='g',available_milestones={},process_pool=.5,states=[view],intervals=[]))
        self.assertLess(len(json.dumps(payload)),16000)
        self.assertEqual(evaluate_conditions(wanted,raw)['state'],'satisfied')

    async def test_production_death_serializer_does_not_create_a_rounding_mismatch(self):
        from harness.model_coordinates import DecisionCoordinates
        death=serialized_items('death')
        self.assertEqual(death['pos'],[-50.5,70.1,9.6])
        raw=dict(connected=True,position=dict(x=0,y=64,z=0),dimension='overworld',last_death=death)
        self.assertEqual(clean(raw)['last_death'],death)
        decision=DecisionCoordinates([dict(role='user',content=json.dumps(dict(kind='observation',state=clean(raw))))])
        message=decision.resolve_message(dict(role='assistant',content=None,tool_calls=[dict(id='one',type='function',
            function=dict(name='navigate',arguments=json.dumps(dict(position=dict(x=1,z=0)))))]))
        game=GameClient(None,None,None,'http://fixture')
        game._request=AsyncMock(return_value=dict(raw,alive=True,ready=True,pos=[0,64,0]))
        game._post=AsyncMock(return_value=dict(pos=[1,64,0]))
        call=message['tool_calls'][0];args=json.loads(call['function']['arguments'])
        self.assertEqual((await game.execute(call,args))['status'],'succeeded')
        game._request.return_value['last_death']=dict(death,t=death['t']+1)
        self.assertEqual((await game.execute(call,args))['error']['code'],'stale_coordinate_frame')

    async def test_invalid_tag_handoff_is_feedback_not_world_failure(self):
        game=GameDouble(); original=game.observation
        game.observation=lambda:dict(original(),inventory_items=[dict(slot=9,name='oak_log',count=1)],equipment={},offhand_item=None,
            item_tags={'minecraft:logs':['minecraft:oak_log']})
        contract=dict(overall_goal='g',subgoal='s',success_conditions=[dict(kind='item',item='#minecraft:does_not_exist',count=1)])
        policies={mode:PolicyDouble(mode,game,contract=contract) for mode in Mode}
        session,_=collector(game,mode=Mode.THINKING,limit=1,policies=policies)
        session.options.max_turns=2
        try:await session.collect()
        except Exception as error:
            from training.fragments import WorldBoundary
            if not isinstance(error,WorldBoundary):raise
        failures=[d['result'] for k,d in game.events if k=='harness_tool_result' and d['result']['status']=='failed']
        self.assertTrue(any(r['error']['code']=='invalid_task_conditions' for r in failures))
        self.assertEqual(game.gathers,0)

    async def test_registry_becoming_ready_invalidates_conditions_with_controller_feedback(self):
        game=GameDouble();original=game.observation
        def observation():
            return dict(original(),inventory_items=[dict(slot=9,name='oak_log',count=1)],equipment={},offhand_item=None,
                item_tags=None if game.gathers==0 else {'minecraft:logs':['minecraft:oak_log']})
        game.observation=observation
        contract=dict(overall_goal='g',subgoal='s',success_conditions=[dict(kind='item',item='#minecraft:does_not_exist',count=1)])
        policies={mode:PolicyDouble(mode,game,contract=contract) for mode in Mode}
        session,_=collector(game,mode=Mode.THINKING,limit=1,policies=policies)
        session.options.max_turns=5
        from training.fragments import WorldBoundary
        for _ in range(4):
            session.clock.resume()
            try:await session.collect()
            except WorldBoundary:break
        transitions=[data for kind,data in game.events if kind=='harness_transition']
        self.assertTrue(any(t.get('reason')=='invalid_task_conditions' for t in transitions))
        self.assertEqual(game.gathers,1)
        reports=[json.loads(t['payload']) for t in transitions if t.get('reason')=='invalid_task_conditions']
        self.assertEqual(reports[0]['condition_state'],'unknown')
        self.assertEqual(reports[0]['validation_error']['code'],'invalid_task_conditions')

    async def test_death_during_generation_cannot_belong_to_the_newly_accepted_decision(self):
        game=GameDouble();tracker=GameProgress();pending=[];clock=[1000.]
        class DyingThinking(PolicyDouble):
            def sample(self,*args,**kwargs):
                value=super().sample(*args,**kwargs)
                if self.n<=2:
                    clock[0]+=1
                    pending.append(dict(type='death',t=clock[0]*1000,seq=self.n,pos=[0,64,0]))
                    clock[0]+=1
                return value
        async def progress():
            events=pending[:];pending.clear()
            return tracker.update(dict(alive=True,dimension='overworld'),game.observation()['inventory'],events,[])
        policies={mode:(DyingThinking if mode==Mode.THINKING else PolicyDouble)(mode,game,
            finish_after=2 if mode==Mode.TASK else None) for mode in Mode}
        session,_=collector(game,mode=Mode.THINKING,limit=1,policies=policies,
            task_max_decisions=2,stop=lambda:'world_time_budget' if game.gathers>=4 else None)
        session.base_progress=progress
        with patch('training.fragments.time.time',lambda:clock[0]):await collect_fixture(session)
        events=[e for e in session.tasks.raw_progress_events if e.get('component')=='base']
        self.assertIsNone(events[0].get('thinking_decision_id'))
        first=next(s for s in session.thinking_steps if s.get('accepted'))
        self.assertEqual(events[1].get('thinking_decision_id'),first['decision_id'])


class PoolRegression(unittest.TestCase):
    def test_unearned_dragon_pool_is_rejected(self):
        request=request_fixture()
        request['states']=[dict(completed_milestones=[],completed_advancements=[],advancements_ready=True)]*3
        scores=score_fixture();scores['allocations'][0].update(milestones=[dict(id='kill_dragon',score=15)],process=0.)
        with self.assertRaises(ValueError):account_scores(request,scores)



class DiagnosticRegression(unittest.TestCase):
    def test_real_saved_encounters_never_share_a_later_attack(self):
        from scripts.experiments.rl_three_round_metrics import diagnostics
        path=ROOT/'runs/early-strategy-rl-fresh-20261116T185301Z-continued-20261116T202320Z/evidence/three-round-audit.json'
        if not path.exists():self.skipTest('Historical audit is not shipped with the source tree')
        result=diagnostics(json.loads(path.read_text()))
        rows=[r for r in result['combat']['encounters'] if r['round']==1 and r['world_index']==6]
        second=next(r for r in rows if r['interrupt_id']==2)
        third=next(r for r in rows if r['interrupt_id']==3)
        self.assertIsNone(second['first_action']);self.assertIsNone(second['first_successful_action'])
        self.assertEqual(third['first_action']['time'],'2026-11-16T19:27:43.362484+00:00')

class DeathOrderingRegression(unittest.TestCase):
    def test_reward_does_not_drop_a_missing_or_unknown_death_owner(self):
        event=dict(kind='death',component='base',death=1)
        with self.assertRaises(KeyError):request_fixture(events=[event])
        with self.assertRaisesRegex(ValueError,'no retained Thinking decision'):
            request_fixture(events=[dict(event,thinking_decision_id='not-retained')])

    def test_delayed_polling_uses_occurrence_time_and_never_guesses_without_it(self):
        from training.fragments import TaskLifecycle,GameClock
        tasks=TaskLifecycle(GameClock(clock=lambda:0))
        tasks.accept_thinking('first',1000);tasks.accept_thinking('second',2000)
        for index,(occurred,owner) in enumerate([(999,None),(1000,None),(1500,'first'),(2100,'second')],1):
            event=dict(kind='death',component='base',death=index,occurred_at_unix_ms=occurred,reward=-.05)
            tasks.progress_events([event]);self.assertEqual(tasks.raw_progress_events[-1]['thinking_decision_id'],owner)
        tasks.accept_thinking('second',9999)
        self.assertEqual(len(tasks.thinking_acceptance),2)
        for occurred in (None, 'missing', float('nan'), float('inf')):
            with self.subTest(occurred=occurred),self.assertRaisesRegex(RuntimeError,'occurrence time'):
                tasks.progress_events([dict(kind='death',component='base',death=5,occurred_at_unix_ms=occurred)])
        self.assertEqual(len(tasks.raw_progress_events),4)


class NativeFailureRegression(unittest.TestCase):
    def tearDown(self):
        from harness import native_item_predicates as bridge
        bridge.close();bridge._request.cache_clear()

    def test_compile_failure_preserves_error_and_compiler_diagnostics_without_retry(self):
        from harness import native_item_predicates as bridge
        from harness.task_conditions import validate_conditions
        bridge.close();bridge._request.cache_clear()
        def fail(command,**kwargs):
            kwargs['stderr'].write('fixture compiler diagnostic');kwargs['stderr'].flush()
            raise subprocess.CalledProcessError(1,command)
        with patch.object(bridge.subprocess,'run',side_effect=fail) as compile:
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                validate_conditions([dict(kind='item',count=1,predicate=dict(items='oak_log'))])
        self.assertEqual(compile.call_count,1)
        self.assertIn('fixture compiler diagnostic','\n'.join(raised.exception.__notes__))
        self.assertIsNone(bridge._process)

    def test_selected_malformed_component_is_a_native_failure_not_unknown(self):
        from tests.test_task_conditions_rewards import state
        item=dict(name='diamond_pickaxe',slot=9,count=1,_predicate=dict(components_complete=True,
            unknown_components=[],components={'minecraft:damage':'not-an-integer'}))
        wanted=[dict(kind='item',count=1,predicate=dict(components={'damage':0}))]
        with self.assertRaisesRegex(RuntimeError,'Vanilla predicate codec exited'):
            evaluate_conditions(wanted,state([item]))


class SnapshotOrderingRegression(unittest.IsolatedAsyncioTestCase):
    async def test_acceptance_history_survives_snapshot_and_missing_ledger_stops_restore(self):
        from tests.test_thinking_segments import session_fixture
        game=GameDouble();source,policies=session_fixture(game)
        await source.collect()
        saved=source.snapshot()
        self.assertTrue(saved['thinking_acceptance'])
        restored,_=collector(game,mode=Mode.THINKING,limit=1,policies=policies)
        restored.restore(saved,live_observation=game.observation())
        self.assertEqual(restored.tasks.thinking_acceptance,saved['thinking_acceptance'])
        entry=saved['thinking_acceptance'][0]
        event=dict(kind='death',component='base',death=1,reward=-.05,occurred_at_unix_ms=entry['accepted_at_unix_ms']+.01)
        restored.tasks.progress_events([event])
        self.assertEqual(restored.tasks.raw_progress_events[-1]['thinking_decision_id'],entry['decision_id'])
        del saved['thinking_acceptance']
        with self.assertRaises(KeyError):restored.restore(saved,live_observation=game.observation())

    async def test_world_cutoff_revokes_unaccepted_generation_and_its_owner(self):
        from tests.test_thinking_segments import session_fixture
        from training.fragments import WorldBoundary
        game=GameDouble();session,policies=session_fixture(game)
        first=await session.collect();first_count=len(session.tasks.thinking_acceptance)
        sample=policies[Mode.THINKING].sample
        reached=[False]
        def late(*args,**kwargs):
            value=sample(*args,**kwargs);reached[0]=True;return value
        policies[Mode.THINKING].sample=late
        session.stop=lambda:'world_time_budget' if reached[0] else None
        session.clock.resume()
        with self.assertRaises(WorldBoundary):await session.collect()
        self.assertEqual(len(session.tasks.thinking_acceptance),first_count)
        self.assertIsNone(session.candidate)


class NewMilestoneRegression(unittest.TestCase):
    def test_new_initial_existing_and_unknown_boundary_facts_control_pools(self):
        from training.task_rewards import earned_milestone_pools
        empty=dict(completed_milestones=[],completed_advancements=[],advancements_ready=True)
        reached=dict(completed_milestones=['crafting_table'],completed_advancements=['minecraft:story/root'],advancements_ready=True)
        rewards=dict(crafting_table=1.,kill_dragon=15.)
        self.assertEqual(earned_milestone_pools([empty,reached],rewards),dict(crafting_table=1.))
        self.assertEqual(earned_milestone_pools([reached,reached],rewards),{})
        self.assertEqual(earned_milestone_pools([{},reached],rewards),{})
        self.assertEqual(earned_milestone_pools([dict(empty,advancements_ready=False),reached],rewards),{})
        self.assertEqual(earned_milestone_pools([empty,empty],rewards),{})

class RemoteEventClockRegression(unittest.IsolatedAsyncioTestCase):
    async def test_remote_clock_offset_is_bounded_before_assigning_delayed_death(self):
        from training.fragments import TaskLifecycle,GameClock
        game=GameClient(None,None,None,'http://remote-fixture')
        game.tracker.started=0
        async def post(path,**body):
            if path=='/events':return dict(events=[dict(type='death',t=100000,seq=1,pos=[0,64,0])],
                last_seq=1,has_more=False,read_at_unix_ms=100010)
            if path=='/advancements':return dict(ready=True,advancements=[])
            raise AssertionError(path)
        game._post=post
        async def request(method,path,body=None):
            if path=='/status':return dict(alive=True,dimension='overworld')
            if path=='/inventory':return dict(items=[],armor={},offhand=None,held=None)
            raise AssertionError(path)
        game._request=request
        with patch('harness.game.time.time',side_effect=[2.,2.01,2.01]):progress=await game._progress()
        event=progress['events'][0]
        self.assertEqual(event['occurred_local_time_bounds_ms'],[1990.,2000.])
        tasks=TaskLifecycle(GameClock(clock=lambda:0));tasks.accept_thinking('first',1950);tasks.accept_thinking('second',2005)
        tasks.progress_events([event]);self.assertEqual(tasks.raw_progress_events[-1]['thinking_decision_id'],'first')
        event['occurred_local_time_bounds_ms']=[1990.,2010.]
        with self.assertRaisesRegex(RuntimeError,'attribution is unresolved'):tasks.progress_events([event])
        self.assertEqual(len(tasks.raw_progress_events),1)


if __name__=='__main__':unittest.main()
