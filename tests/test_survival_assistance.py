import copy
import importlib.util
import json
import unittest
from types import SimpleNamespace

from harness.cli import manage_cli_tasks
from harness.assistance import combat_reflex
from harness.game_tools import BY_NAME, collect, validate
from harness.interrupts import InterruptManager
from harness.model import ChatModel
from harness.runner import HarnessError, HarnessState, Mode, run_harness
from tests.test_harness import options, call, reply, ModelDouble
from tests.test_survival_eval import FrozenPolicy, rollout
from tests.test_survival_fragments import GameDouble
from training.generation import output_error


class AssistanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_rollout_distinguishes_controller_and_sampled_actions(self):
        class World(GameDouble):
            def observation(self):
                mob = dict(id=21, name='zombie', type='hostile', position=dict(x=1, y=64, z=0))
                return {**super().observation(), 'held_item': 'stone_sword',
                        'nearby_entities': [] if self.gathers else [mob]}
            async def execute(self, call, args):
                assert call['function']['name'] == 'attack_entity' and args['entity_id'] == 21
                self.gathers += 1
                return dict(call_id=call['id'], tool='attack_entity', status='succeeded')
        class TaskPolicy(FrozenPolicy):
            def sample(self, ids, tools, *args, **kwargs):
                sample = super().sample(ids, tools, *args, **kwargs)
                if self.n > 1:
                    sample.update(message=dict(role='assistant', content='done'), finish_reason='stop')
                return sample
        game = World()
        policies = {m: FrozenPolicy(m, game) for m in Mode}
        policies[Mode.TASK] = TaskPolicy(Mode.TASK, game, interrupt_at=1)
        session = rollout(game, policies)
        manager = InterruptManager(quiet_seconds=0, context=lambda:session.tasks.current)
        session.options.interrupts = manager
        session.options.controller_assistance = True
        session.options.modes[Mode.INTERRUPT].tools = [BY_NAME['attack_entity']]
        session.task_ppo_steps = []
        session.options.before_task_return = session.poll_task_return_progress
        session.c['max_turns'] = 5
        result = await session.evaluate()
        self.assertEqual(result['mode'], 'thinking')
        self.assertEqual(game.gathers, 1)
        self.assertEqual(session.generations, dict(thinking=1, task=2, interrupt=0))
        self.assertEqual([d['reason'] for k,d in game.events if k=='harness_controller_action'],
                         ['melee', 'combat_clear'])
        self.assertTrue(all(d['eligible_for_update'] is False for k,d in game.events if d.get('origin')=='controller'))
        self.assertEqual(len(session.task_ppo_steps), 2)
        self.assertNotIn('tool_calls', session.task_ppo_steps[-1]['sample']['message'])
        self.assertEqual(session.task_ppo_steps[-1]['invalid_reasons'], ['invalid_model_output'])
        self.assertEqual(session.transitions[-1]['origin'], 'controller')
        self.assertEqual(session.tasks.records[-1]['end_reason'], 'task_empty_reply')
        attack = next(r for r in session.tasks.records[-1]['environment_results'] if r['tool']=='attack_entity')
        self.assertEqual((attack['origin'], attack['eligible_for_update']), ('controller', False))

    def test_reflex_uses_current_inventory_and_falls_back_after_failures(self):
        state = dict(position=dict(x=0,y=64,z=0), health=20, food=18, inventory={},
                     nearby_entities=[dict(type='hostile',name='creeper',id=7,position=dict(x=1,y=64,z=0))])
        m = SimpleNamespace(frame=dict(source='task'), clock=lambda:9, last_event=0, quiet_seconds=2, entered_at=0)
        tools = [BY_NAME[n] for n in ('attack_entity','equip','navigate','use_item')]
        self.assertLess(combat_reflex(m,state,tools)[2]['position']['x'],0)
        state['nearby_entities'][0]['name'] = 'zombie'
        state['inventory']['stone_sword'] = 1
        self.assertEqual(combat_reflex(m,state,tools)[:2], ('arm','equip'))
        state.update(nearby_entities=[], health=10, inventory={'bread':1})
        self.assertEqual(combat_reflex(m,state,tools)[:2], ('eat','use_item'))
        m.frame['reflex_failures']=2
        self.assertIsNone(combat_reflex(m,state,tools))
        self.assertEqual(combat_reflex(m,state,tools,decisions=12)[2]['mode'],'thinking')
        m.last_event = 9
        self.assertIsNone(combat_reflex(m,state,tools,decisions=12))

    async def test_manual_interrupt_without_event_monitor_resumes_source_after_reflex(self):
        from tests.test_harness import switch
        async def task(*args): return switch('enter', 'interrupt')
        async def unused(*args): self.fail('Quiet manual Interrupt should return without sampling')
        async def observe(): return dict(position=dict(x=0,y=64,z=0), dimension='overworld',health=20,nearby_entities=[])
        config = options(task=ModelDouble(task), interrupt=ModelDouble(unused))
        config.controller_assistance = True
        config.modes[Mode.INTERRUPT].observe = observe
        config.max_turns = 2
        runtime = HarnessState()
        result = await run_harness(config,'original contract',state=runtime)
        self.assertEqual(result['mode'],'task')
        self.assertEqual(result['switches'],2)
        self.assertEqual(json.loads(runtime.sessions[Mode.TASK].entry_payload)['task']['contract'],'original contract')

    async def test_standalone_task_budget_forces_one_return_and_keeps_only_the_note(self):
        game = GameDouble()
        async def task(messages, tools):
            if tools: return reply(call('g1','gather',{}))
            return {'message': {'role':'assistant','content':'{"note":"ore visible"}'}}
        config = options(task=ModelDouble(task))
        runtime = HarnessState()
        config.max_turns = 2
        config.progress = game.progress
        config.log = lambda k,d:game.events.append((k,copy.deepcopy(d)))
        config.modes[Mode.TASK].tools = [{'name':'gather'}]
        config.modes[Mode.TASK].execute = game.execute
        for profile in config.modes.values(): profile.observe = game.observe
        goal = json.dumps(dict(overall_goal='survive',subgoal='mine',budget=dict(max_decisions=1)))
        tasks = manage_cli_tasks(config,runtime,goal)
        result = await run_harness(config,goal,state=runtime)
        self.assertEqual(result['mode'],'thinking')
        self.assertEqual(tasks.records[0]['decisions'],1)
        transfer = next(d for k,d in game.events if k=='harness_transition')
        self.assertEqual(transfer['reason'],'task_budget_expired')
        report = json.loads(transfer['payload'])
        self.assertEqual(report['note'],'ore visible')
        self.assertNotIn('environment_results',report)

    async def test_empty_return_after_confirmed_respawn_skips_note(self):
        from training.fragments import task_return_note_messages
        task = SimpleNamespace(current={'end_kind':'death'}, latest_observation={'alive':True,'health':20},
                               latest_progress={})
        self.assertIsNone(await task_return_note_messages(task, [], 'task_empty_reply'))

    def test_empty_task_return_requires_a_completed_parseable_generation(self):
        sample = dict(message=dict(role='assistant',content=None), finish_reason='stop')
        self.assertIsNone(output_error(dict(sample), allow_text=True))
        self.assertEqual(output_error(dict(sample)).code,'invalid_model_output')
        for more,code in [({'finish_reason':'length'},'generation_token_limit'),
                          ({'finish_reason':'time_limit'},'generation_time_limit'),
                          ({'parse_error':'incomplete'},'invalid_model_output'),
                          ({'finish_reason':'abort'},'generation_revoked')]:
            self.assertEqual(output_error({**sample, **more},allow_text=True).code,code)

    async def test_block_collection_prioritizes_new_columns_but_keeps_other_heights(self):
        for last_needed, expected in [(False,[64,64]),(True,[64,64,65])]:
            positions = [[1,64,1],[1,65,1],[2,64,1]]
            attempts = []
            async def post(path, **body):
                if path == '/find_blocks':
                    self.assertEqual(body['types'], ['stone'])
                    return dict(blocks=[dict(pos=p) for p in positions])
                attempts.append(body['pos'])
                if len(attempts) == 1 or last_needed and len(attempts) == 2:
                    raise HarnessError('path_not_found', 'blocked')
                return dict(gained={'cobblestone':1})
            result = await collect(post, dict(block='minecraft:stone',count=1,radius=8))
            self.assertEqual(result['gained'], {'cobblestone':1})
            self.assertEqual([p[1] for p in attempts],expected)
            self.assertEqual(attempts[:2],[positions[0],positions[2]])

    def test_invalid_arguments_identify_the_nested_field_and_enum(self):
        with self.assertRaises(HarnessError) as caught:
            validate(BY_NAME['attack_entity']['parameters'],dict(entity_id=3,stop_on=['unknown']))
        for detail in ('arguments.stop_on[0]','hurt','death','unknown'):
            self.assertIn(detail,str(caught.exception))

    @unittest.skipUnless(importlib.util.find_spec('httpx'), 'requires httpx')
    async def test_retry_and_reasoning_option_in_actual_http_body(self):
        import httpx
        requests = []
        async def handler(request):
            requests.append(json.loads(request.content))
            if len(requests)==1: return httpx.Response(503)
            return httpx.Response(200,json=dict(choices=[dict(message=dict(role='assistant',content=None),finish_reason='length')]))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = ChatModel(dict(model_env='M',endpoint_env='E',api_key_env='K',
                max_completion_tokens=64,timeout_ms=1000,enable_thinking=False,
                transient_retries=1,retry_backoff_ms=0,cancellation='client'),
                dict(M='test',E='http://fixture.test/completions'),client)
            with self.assertRaises(HarnessError) as caught: await model.complete([],[])
        self.assertEqual(caught.exception.code,'generation_token_limit')
        self.assertEqual(len(requests),2)
        self.assertEqual(requests[0]['chat_template_kwargs'],{'enable_thinking':False})
