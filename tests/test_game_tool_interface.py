"""Regression coverage for model-tool adapters versus Agent API v1.3 inputs."""
import asyncio
import copy
import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from harness.game_tools import TOOLS, execute, validate
from harness.game import GameClient
from harness.context import ContextMemory, compact_turn
from harness.model import ChatModel
from harness.runner import HarnessError, TransportError
from scripts.local_model_server import parse_tools


class RecordingAPI:
    def __init__(self):
        self.requests=[]

    async def _post(self,path,**body):
        self.requests.append((path,copy.deepcopy(body)))
        return dict(pos=[body.get('x',0),body.get('y',100),body.get('z',0)]) if path=='/move_to' else dict(killed=False,fired=True)


class ToolInterfaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_query_recipe_is_a_read_only_native_tool_and_preserves_recipe_details(self):
        recipe=dict(item='stick',requested_count=5,recipes=[dict(output_count=4,total_output=8,
            requires_table=False,ingredients=[dict(item='oak_planks',required=4,available=3,missing=1)])],next_offset=2)
        game=SimpleNamespace(_post=AsyncMock(return_value=recipe))
        native=[dict(type='function',function=tool) for tool in TOOLS]
        message=parse_tools('<tool_call><function=query_recipe><parameter=item>stick</parameter><parameter=count>5</parameter></function></tool_call>','qwen35',native)
        function=message['tool_calls'][0]['function']
        result=await execute(game,function['name'],json.loads(function['arguments']))
        self.assertEqual(result,recipe)
        game._post.assert_awaited_once_with('/query_recipe',item='stick',count=5)
        await execute(game,'query_recipe',dict(item='stick',count=5,limit=2,offset=2))
        game._post.assert_awaited_with('/query_recipe',item='stick',count=5,limit=2,offset=2)
        for bad in [dict(item='stick',count=0),dict(item='stick',count=1,limit=33),
                    dict(item='stick',count=1,offset=-1)]:
            with self.assertRaises(HarnessError):await execute(game,'query_recipe',bad)
        self.assertEqual(game._post.await_count,2)
        memory=ContextMemory()
        memory.record(dict(tool='query_recipe',status='succeeded',data=dict(result=recipe)),dict(item='stick',count=5))
        self.assertEqual(memory.effects,[])

    async def test_navigation_uses_integer_grid_and_harness_fixes_range(self):
        game=RecordingAPI()
        position=dict(x=2,y=100,z=-3)
        result=await execute(game,'navigate',dict(position=position))
        self.assertEqual(game.requests,[('/move_to',dict(x=2,y=100,z=-3,range=1))])
        self.assertEqual(result['position'],position)
        for args in (dict(position=position,range=10),dict(position=position,range=1),
                     dict(position=dict(x=2,y=None,z=-3)),dict(position=dict(x=2.5,y=100,z=-3))):
            with self.assertRaises(HarnessError):
                await execute(game,'navigate',args)
        self.assertEqual(len(game.requests),1)

    async def test_native_horizontal_navigation_omits_y_and_preserves_action_controls(self):
        game=RecordingAPI();native=[dict(type='function',function=tool) for tool in TOOLS]
        message=parse_tools('<tool_call><function=navigate><parameter=position>{"x":50,"z":-2}</parameter><parameter=timeout>5000</parameter><parameter=stop_on>["death"]</parameter></function></tool_call>','qwen35',native)
        function=message['tool_calls'][0]['function']
        result=await execute(game,function['name'],json.loads(function['arguments']))
        self.assertEqual(game.requests,[('/move_to',dict(x=50,z=-2,range=1,timeout=5000,stop_on=['death']))])
        self.assertEqual(result['position'],dict(x=50,y=100,z=-2))
        for name,field in [('dig_block','position'),('inspect_block','position'),('interact','position'),
                           ('place_block','reference_position'),('smelt','furnace_position')]:
            spec=next(t for t in TOOLS if t['name']==name)
            self.assertEqual(spec['parameters']['properties'][field]['required'],['x','y','z'])

    async def test_combat_api_defaults_are_not_filled(self):
        game=RecordingAPI()
        await execute(game,'attack_entity',dict(entity_id=7))
        self.assertEqual(game.requests[-1],('/attack',dict(entity_id=7)))

    async def test_native_combat_controls_are_validated_and_forwarded(self):
        game=RecordingAPI();native=[dict(type='function',function=tool) for tool in TOOLS]
        message=parse_tools('<tool_call><function=attack_entity><parameter=entity_id>7</parameter><parameter=stop_on>["hurt", "death"]</parameter><parameter=timeout>2500</parameter></function></tool_call>','qwen35',native)
        args=json.loads(message['tool_calls'][0]['function']['arguments'])
        await execute(game,'attack_entity',args)
        self.assertEqual(game.requests[-1],('/attack',dict(entity_id=7,stop_on=['hurt','death'],timeout=2500)))
        await execute(game,'ranged_attack_at',dict(position=dict(x=1.5,y=65.5,z=-3.7),weapon='bow',stop_on=['hurt','death'],timeout=3000))
        self.assertEqual(game.requests[-1],('/shoot',dict(pos=[1.5,65.5,-3.7],weapon='bow',stop_on=['hurt','death'],timeout=3000)))
        await execute(game,'navigate',dict(position=dict(x=2,y=64,z=3),stop_on=['death'],timeout=5000))
        self.assertEqual(game.requests[-1],('/move_to',dict(x=2,y=64,z=3,range=1,stop_on=['death'],timeout=5000)))

    async def test_use_item_preserves_defaults_and_maps_native_aim_and_controls(self):
        game=RecordingAPI(); native=[dict(type='function',function=tool) for tool in TOOLS]
        await execute(game,'use_item',dict(item='bread'))
        self.assertEqual(game.requests[-1],('/use_item',dict(item='bread')))
        message=parse_tools('<tool_call><function=use_item><parameter=item>shield</parameter><parameter=position>{"x":1.5,"y":65.5,"z":-3.7}</parameter><parameter=source>off-hand</parameter><parameter=ms>800</parameter><parameter=stop_on>["death"]</parameter><parameter=timeout>3000</parameter></function></tool_call>','qwen35',native)
        function=message['tool_calls'][0]['function']
        await execute(game,function['name'],json.loads(function['arguments']))
        self.assertEqual(game.requests[-1],('/use_item',dict(item='shield',target=dict(pos=[1.5,65.5,-3.7]),
            source='off-hand',ms=800,stop_on=['death'],timeout=3000)))
        await execute(game,'use_item',dict(item='spyglass',entity_id=7,ms=800))
        self.assertEqual(game.requests[-1],('/use_item',dict(item='spyglass',target=dict(entity_id=7),ms=800)))

    async def test_native_coordinate_dig_forwards_collect_and_action_controls(self):
        response=dict(dug='stone',dig_ms=1150,tool='stone_pickaxe',gained={},sneaked=False)
        game=SimpleNamespace(_post=AsyncMock(return_value=response))
        native=[dict(type='function',function=tool) for tool in TOOLS]
        message=parse_tools('<tool_call><function=dig_block><parameter=position>{"x":1,"y":64,"z":-2}</parameter><parameter=collect>false</parameter><parameter=stop_on>["hurt", "death"]</parameter><parameter=timeout>5000</parameter></function></tool_call>','qwen35',native)
        function=message['tool_calls'][0]['function']
        result=await execute(game,function['name'],json.loads(function['arguments']))
        game._post.assert_awaited_once_with('/dig',pos=[1,64,-2],collect=False,stop_on=['hurt','death'],timeout=5000)
        self.assertEqual(result,response)
        await execute(game,'dig_block',dict(position=dict(x=1,y=64,z=-2)))
        game._post.assert_awaited_with('/dig',pos=[1,64,-2])
        message=parse_tools('<tool_call><function=dig_block><parameter=position>{"x":1,"y":64,"z":-2}</parameter><parameter=clear_path>true</parameter></function></tool_call>','qwen35',native)
        function=message['tool_calls'][0]['function']
        await execute(game,function['name'],json.loads(function['arguments']))
        game._post.assert_awaited_with('/dig',pos=[1,64,-2],clear_path=True)

    async def test_nonempty_furnace_inspection_and_section_transfers(self):
        position=dict(x=1,y=64,z=2); target=dict(pos=[1,64,2])
        window=dict(window='furnace',sections=dict(input=[dict(name='raw_iron',count=3)],
            fuel=[],output=[dict(name='iron_ingot',count=1)]),info=dict(burning=False,progress=0,fuel_left=0))
        game=SimpleNamespace(_post=AsyncMock(return_value=window))
        self.assertEqual(await execute(game,'inspect_container',dict(position=position)),{**window,'position':position})
        game._post.assert_awaited_once_with('/window/view',target=target)
        native=[dict(type='function',function=tool) for tool in TOOLS]
        message=parse_tools('<tool_call><function=transfer_container_item><parameter=position>{"x":1,"y":64,"z":2}</parameter><parameter=direction>deposit</parameter><parameter=item>oak_planks</parameter><parameter=count>2</parameter><parameter=section>fuel</parameter></function></tool_call>','qwen35',native)
        function=message['tool_calls'][0]['function']
        game._post.return_value=dict(window='furnace',done=[dict(op='put',item='oak_planks',count=2)])
        result=await execute(game,function['name'],json.loads(function['arguments']))
        self.assertEqual(result['done'],[dict(op='put',item='oak_planks',count=2)])
        game._post.assert_awaited_with('/window/act',target=target,ops=[dict(op='put',to='fuel',item='oak_planks',count=2)])
        game._post.return_value=dict(window='furnace',done=[dict(op='put',item='raw_iron',count=1)])
        await execute(game,'transfer_container_item',dict(position=position,direction='deposit',item='raw_iron',count=1,section='input'))
        game._post.assert_awaited_with('/window/act',target=target,ops=[dict(op='put',to='input',item='raw_iron',count=1)])
        game._post.return_value=dict(window='furnace',done=[dict(op='take',item='iron_ingot',count=1)])
        await execute(game,'transfer_container_item',dict(position=position,direction='withdraw',item='iron_ingot',count=1,section='output'))
        game._post.assert_awaited_with('/window/act',target=target,ops=[dict(op='take',**{'from':'output'},item='iron_ingot',count=1)])

    async def test_smelt_uses_observed_food_charcoal_and_ore_output_and_selected_fuel_count(self):
        position=dict(x=1,y=64,z=2); target=dict(pos=[1,64,2])
        for material,output,fuel,fuel_count in [('beef','cooked_beef','oak_planks',2),
                                             ('oak_log','charcoal','stick',4),('raw_iron','iron_ingot','coal',None)]:
            with self.subTest(material=material):
                empty=dict(window='furnace',sections=dict(input=[],fuel=[],output=[]))
                ready=dict(window='furnace',sections=dict(input=[],fuel=[],output=[dict(name=output,count=2)]))
                game=SimpleNamespace(_post=AsyncMock(side_effect=[empty,dict(done=[
                    dict(op='put',item=material,count=2),dict(op='put',item=fuel,count=fuel_count or 1)]),
                    ready,dict(done=[dict(op='take',item=output,count=2)])]))
                args=dict(item=material,fuel=fuel,count=2,furnace_position=position)
                if fuel_count is not None: args['fuel_count']=fuel_count
                self.assertEqual(await execute(game,'smelt',args),dict(item=output,produced=2,furnace_position=position))
                self.assertEqual(game._post.await_args_list[1].kwargs,dict(target=target,ops=[
                    dict(op='put',item=material,count=2,to='input'),dict(op='put',item=fuel,count=fuel_count or 1,to='fuel')]))
                self.assertEqual(game._post.await_args_list[-1].kwargs,dict(target=target,ops=[
                    dict(op='take',**{'from':'output'},item=output,count=2)]))

    async def test_bad_types_unknown_parameters_and_block_coordinates_still_reject(self):
        game=RecordingAPI()
        bad=[('navigate',dict(position=dict(x=.5))),
             ('navigate',dict(position=dict(x=True,z=1))),
             ('navigate',dict(position=dict(x=30_000_001,z=1))),
             ('navigate',dict(position=dict(x=float('nan'),z=1))),
             ('navigate',dict(position=dict(x=1,z=1),range=float('inf'))),
             ('navigate',dict(position=dict(x=1,z=1),range=129)),
             ('navigate',dict(position=dict(x=1,z=1),typo=3)),
             ('attack_entity',dict(entity_id=7,timeout=0)),
             ('attack_entity',dict(entity_id=7,timeout=True)),
             ('attack_entity',dict(entity_id=7,stop_on='hurt')),
             ('attack_entity',dict(entity_id=7,stop_on=['unknown'])),
             ('attack_entity',dict(entity_id=7,min_health=5)),
             ('attack_entity',dict(entity_id=2_147_483_648)),
             ('use_item',dict(item='')),
             ('use_item',dict(item='x'*81)),
             ('use_item',dict(item='spyglass',entity_id=7,position=dict(x=1,y=65,z=2))),
             ('interact',dict(position=dict(x=.5,y=100,z=.5)))]
        for name,args in bad:
            with self.subTest(name=name,args=args),self.assertRaises(HarnessError):
                await execute(game,name,args)
        self.assertEqual(game.requests,[])

    @unittest.skipUnless(importlib.util.find_spec('httpx'),'HTTP transport dependency unavailable')
    async def test_model_request_does_not_claim_strict_output_for_optional_controls(self):
        import httpx
        requests=[]
        async def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200,json=dict(choices=[dict(message=dict(role='assistant',content='done'))]))
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:
            client=ChatModel(dict(endpoint_env='E',model_env='M',api_key_env='K',timeout_ms=1000,max_completion_tokens=50),
                             env=dict(E='https://model.test/v1/chat/completions',M='test'),client=transport)
            await client.complete([dict(role='user',content='test')],TOOLS)
        tools={tool['function']['name']:tool['function'] for tool in requests[0]['tools']}
        self.assertTrue(tools['observe']['strict'])
        self.assertFalse(tools['navigate']['strict'])
        self.assertFalse(tools['attack_entity']['strict'])
        self.assertEqual(tools['attack_entity']['parameters']['required'],['entity_id'])
        self.assertFalse(tools['use_item']['strict'])
        self.assertEqual(tools['use_item']['parameters']['required'],['item'])
        # The outgoing schema is compact, while execute() above still rejects
        # coordinates, IDs and item names outside the original API bounds.
        self.assertEqual(tools['use_item']['parameters']['properties']['item'],dict(type='string'))
        position=tools['navigate']['parameters']['properties']['position']
        self.assertEqual(position['required'],['x','z'])
        self.assertEqual(position['properties']['x'],dict(type='integer'))
        self.assertEqual(tools['dig_block']['parameters']['properties']['position']['properties']['x'],dict(type='integer'))
        self.assertNotIn('range',tools['navigate']['parameters']['properties'])

    async def test_collection_distinguishes_search_dig_and_drop_failures_and_preserves_gains(self):
        args=dict(block='oak_log',count=2,radius=16)
        candidates=dict(blocks=[dict(pos=[1,64,0]),dict(pos=[2,64,0])])
        unknown=HarnessError('unknown_block','Unknown registry name')
        blocked=HarnessError('path_not_found','No route to the second candidate')
        pickup=HarnessError('goal_not_reached','Pickup path ended early')
        pickup.details=dict(dug='oak_log',gained={},incomplete_stage='pickup')
        for responses,code,gains,dug in [
                ([unknown],'unknown_block',{},0),
                ([dict(blocks=[])],'no_candidates',{},0),
                ([candidates,dict(gained=dict(oak_log=1)),blocked],'insufficient_drops',dict(oak_log=1),1),
                ([dict(blocks=candidates['blocks'][:1]),pickup],'insufficient_drops',{},1),
                ([dict(blocks=candidates['blocks'][:1]),HarnessError('undiggable','Cannot dig')],'insufficient_drops',{},0),
                ([candidates,dict(gained={}),dict(gained={})],'insufficient_drops',{},2)]:
            game=SimpleNamespace(_post=AsyncMock(side_effect=responses))
            with self.subTest(code=code),self.assertRaises(HarnessError) as caught:
                await execute(game,'collect_blocks',args)
            self.assertEqual(caught.exception.code,code)
            self.assertEqual(caught.exception.details['gained'],gains)
            self.assertEqual(caught.exception.details['blocks_dug'],dug)

    async def test_collection_merges_the_failed_candidates_confirmed_effects_once_from_http_errors(self):
        for prior,partial,expected in [({}, {}, {}), ({'oak_log':1}, {}, {'oak_log':1}),
                                       ({'oak_log':1}, {'oak_log':2,'stick':1}, {'oak_log':3,'stick':1})]:
            with self.subTest(prior=prior,partial=partial):
                payloads = [dict(ok=True,result=dict(blocks=[dict(pos=[1,64,0]),dict(pos=[2,64,0])])),
                            dict(ok=True,result=dict(dug='oak_log',gained=prior)),
                            dict(ok=False,error=dict(code='goal_not_reached',message='Pickup path ended early',
                                 dug='oak_log',gained=partial,incomplete_stage='pickup'))]
                responses = [SimpleNamespace(status_code=200,json=lambda p=p:p) for p in payloads]
                transport = SimpleNamespace(request=AsyncMock(side_effect=responses))
                game = GameClient(None,None,transport,'http://127.0.0.1:8080/api/v1')
                result=await game._step('collect','collect_blocks',dict(block='oak_log',count=4,radius=4))
                self.assertEqual(result['status'],'failed')
                self.assertEqual(result['error']['code'],'insufficient_drops')
                self.assertEqual(result['error']['details']['gained'],expected)
                self.assertEqual(result['error']['details']['blocks_dug'],2)
                failure=result['error']['details']['candidate_failures'][0]
                self.assertEqual(failure['code'],'goal_not_reached')
                self.assertEqual(failure['details']['incomplete_stage'],'pickup')
                self.assertEqual(failure['details']['gained'],partial)
                retained=compact_turn([dict(role='tool',tool_call_id='collect',content=json.dumps(result))])
                self.assertEqual(json.loads(retained[0]['content'])['error']['details'],result['error']['details'])
                self.assertEqual(transport.request.await_count,3)

    async def test_collection_stops_when_confirmed_gains_meet_the_requested_count(self):
        game=SimpleNamespace(_post=AsyncMock(side_effect=[
            dict(blocks=[dict(pos=[1,64,0]),dict(pos=[2,64,0])]), dict(dug='oak_log',gained=dict(oak_log=2))]))
        result=await execute(game,'collect_blocks',dict(block='oak_log',count=2,radius=4))
        self.assertEqual(result,dict(block='oak_log',gained=dict(oak_log=2),blocks_dug=1))
        self.assertEqual(game._post.await_count,2)

    async def test_collection_skips_settled_search_timeout_through_http_and_counts_partials_once(self):
        for partial in (None,{},dict(oak_log=1,stick=2),dict(oak_log=2)):
            with self.subTest(partial=partial):
                digs=[]
                first=dict(code='timeout',message='Search limit reached',timeout_kind='path_search',action_status='failed')
                if partial is not None:
                    first.update(dug='oak_log',gained=partial,incomplete_stage='pickup')
                async def request(method,url,json,timeout):
                    path=url.rsplit('/',1)[-1]
                    if path=='find_blocks':payload=dict(ok=True,result=dict(blocks=[dict(pos=[i,64,0]) for i in range(3)]))
                    elif path=='dig':
                        digs.append(json['pos'])
                        payload=dict(ok=False,error=first) if len(digs)==1 else dict(ok=True,result=dict(dug='oak_log',gained=dict(oak_log=2)))
                    elif path=='status':payload=dict(ok=True,result=dict(alive=True,ready=True,pos=[0,64,0],dimension='overworld'))
                    else:
                        self.assertEqual(path,'get_block');payload=dict(ok=True,result=dict(name='air'))
                    return SimpleNamespace(status_code=200,json=lambda:payload)
                game=GameClient(None,None,SimpleNamespace(request=request),'http://unused/api/v1')
                result=await game._step('collect','collect_blocks',dict(block='oak_log',count=2,radius=4))
                self.assertEqual(result['status'],'succeeded')
                data=result['data']['result']
                already_enough=partial==dict(oak_log=2)
                self.assertEqual(data['gained'],partial if already_enough else
                                 dict(oak_log=3,stick=2) if partial else dict(oak_log=2))
                self.assertEqual(data['blocks_dug'],1 if partial is None or already_enough else 2)
                self.assertEqual(digs,[[0,64,0]] if already_enough else [[0,64,0],[1,64,0]])
                failure=data['candidate_failures'][0]
                self.assertEqual(failure['code'],'timeout')
                self.assertEqual(failure['details']['navigation']['failure_kind'],'search_timeout')
                self.assertEqual(failure['details']['navigation']['stage'],'navigation_or_approach' if partial is None else 'pickup')
                self.assertEqual(failure['details'].get('gained'),partial)

    async def test_collection_timeout_requires_typed_settled_search_and_never_diagnostic_text(self):
        for error_type,code,details in [
                (HarnessError,'timeout',{}),
                (HarnessError,'timeout',dict(navigation=dict(failure_kind='search_timeout',stage='navigation_or_approach'))),
                (HarnessError,'timeout',dict(timeout_kind='path_search')),
                (HarnessError,'timeout',dict(timeout_kind='path_search',action_status='timed_out')),
                (HarnessError,'timeout',dict(timeout_kind='tool_budget',action_status='failed')),
                (HarnessError,'timeout',dict(timeout_kind='path_search',action_status='cancelled')),
                (HarnessError,'timeout',dict(timeout_kind='path_search',action_status='failed',interrupted_by='hurt')),
                *[(kind,code,dict(timeout_kind='path_search',action_status='failed')) for kind,code in (
                    (HarnessError,'interrupted'),(HarnessError,'death'),(HarnessError,'dead'),
                    (HarnessError,'damage'),(TransportError,'timeout'))]]:
            with self.subTest(code=code,details=details,error_type=error_type):
                error=error_type(code,'Took to long to decide path to goal!');error.details=details
                game=SimpleNamespace(_post=AsyncMock(side_effect=[
                    dict(blocks=[dict(pos=[1,64,0]),dict(pos=[2,64,0])]),error]))
                with self.assertRaises(error_type) as caught:
                    await execute(game,'collect_blocks',dict(block='oak_log',count=1,radius=4))
                self.assertIs(caught.exception,error)
                self.assertEqual(game._post.await_count,2)

    async def test_collection_search_timeouts_exhaust_with_pickup_diagnostics_and_actual_totals(self):
        search=HarnessError('timeout','Search limit reached')
        search.details=dict(timeout_kind='path_search',action_status='failed')
        pickup=HarnessError('timeout','Pickup search limit reached')
        pickup.details=dict(timeout_kind='path_search',action_status='failed',dug='oak_log',
                            gained=dict(oak_log=1,stick=2),incomplete_stage='pickup')
        game=SimpleNamespace(_post=AsyncMock(side_effect=[
            dict(blocks=[dict(pos=[i,64,0]) for i in range(3)]),
            dict(dug='oak_log',gained=dict(oak_log=1)),search,pickup]))
        with self.assertRaises(HarnessError) as caught:
            await execute(game,'collect_blocks',dict(block='oak_log',count=3,radius=4))
        self.assertEqual(caught.exception.code,'insufficient_drops')
        details=caught.exception.details
        self.assertEqual(details['gained'],dict(oak_log=2,stick=2))
        self.assertEqual(details['blocks_dug'],2)
        self.assertEqual([f['details'] for f in details['candidate_failures']],[search.details,pickup.details])
        self.assertEqual(game._post.await_count,4)

    async def test_collection_transport_timeout_or_cancellation_does_not_start_another_candidate(self):
        for error in (TimeoutError('HTTP outcome unknown'),ConnectionError('connection lost'),asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                game=SimpleNamespace(_post=AsyncMock(side_effect=[
                    dict(blocks=[dict(pos=[1,64,0]),dict(pos=[2,64,0])]),error]))
                with self.assertRaises(type(error)):
                    await execute(game,'collect_blocks',dict(block='oak_log',count=1,radius=4))
                self.assertEqual(game._post.await_count,2)

    async def test_collection_skips_failed_candidate_and_tries_the_next_once(self):
        blocked=HarnessError('path_not_found','No route')
        blocked.details=dict(navigation=dict(reachability='undetermined'))
        game=SimpleNamespace(_post=AsyncMock(side_effect=[
            dict(blocks=[dict(pos=[1,64,0]),dict(pos=[2,64,0])]), blocked,
            dict(dug='oak_log',gained=dict(oak_log=1))]))
        result=await execute(game,'collect_blocks',dict(block='oak_log',count=1,radius=4))
        self.assertEqual(result['gained'],dict(oak_log=1))
        self.assertEqual(result['blocks_dug'],1)
        self.assertEqual(result['candidate_failures'],[dict(position=dict(x=1,y=64,z=0),
            code='path_not_found',message='No route',details=blocked.details)])
        self.assertEqual([call.kwargs['pos'] for call in game._post.await_args_list[1:]],[[1,64,0],[2,64,0]])

    async def test_collection_retains_partial_dig_and_gains_once_while_continuing(self):
        pickup=HarnessError('effect_unconfirmed','Pickup did not complete')
        pickup.details=dict(dug='oak_log',gained=dict(oak_log=1,stick=2),incomplete_stage='pickup')
        game=SimpleNamespace(_post=AsyncMock(side_effect=[
            dict(blocks=[dict(pos=[x,64,0]) for x in range(4)]),
            dict(dug='oak_log',gained=dict(oak_log=1)),pickup,
            dict(dug='oak_log',gained=dict(oak_log=1))]))
        result=await execute(game,'collect_blocks',dict(block='oak_log',count=3,radius=4))
        self.assertEqual(result['gained'],dict(oak_log=3,stick=2))
        self.assertEqual(result['blocks_dug'],3)
        self.assertEqual(result['candidate_failures'][0]['details']['gained'],dict(oak_log=1,stick=2))
        self.assertEqual(game._post.await_count,4)

    async def test_collection_stops_when_failed_dig_partial_gains_already_meet_count(self):
        pickup=HarnessError('goal_not_reached','Pickup movement incomplete')
        pickup.details=dict(dug='oak_log',gained=dict(oak_log=2),incomplete_stage='pickup')
        game=SimpleNamespace(_post=AsyncMock(side_effect=[
            dict(blocks=[dict(pos=[1,64,0]),dict(pos=[2,64,0])]),pickup]))
        result=await execute(game,'collect_blocks',dict(block='oak_log',count=2,radius=4))
        self.assertEqual(result['gained'],dict(oak_log=2))
        self.assertEqual(result['blocks_dug'],1)
        self.assertEqual(result['candidate_failures'][0]['details']['incomplete_stage'],'pickup')
        self.assertEqual(game._post.await_count,2)

    async def test_collection_fatal_errors_propagate_with_confirmed_partials_without_more_digs(self):
        for error_type,code in [(HarnessError,code) for code in (
                'interrupted','dead','death','damage','timeout','run_budget','world_time_budget','execution_error','unsafe_route')
                ]+[(TransportError,'game_transport'),(TransportError,'path_not_found')]:
            with self.subTest(code=code,error_type=error_type):
                error=error_type(code,'Stop immediately')
                error.details=dict(dug='oak_log',gained=dict(oak_log=1),incomplete_stage='pickup')
                game=SimpleNamespace(_post=AsyncMock(side_effect=[
                    dict(blocks=[dict(pos=[x,64,0]) for x in range(3)]),
                    dict(dug='oak_log',gained=dict(oak_log=1)),error]))
                with self.assertRaises(error_type) as caught:
                    await execute(game,'collect_blocks',dict(block='oak_log',count=2,radius=4))
                self.assertIs(caught.exception,error)
                self.assertEqual(error.details['gained'],dict(oak_log=2))
                self.assertEqual(error.details['blocks_dug'],2)
                self.assertEqual(game._post.await_count,3)

    async def test_collection_exhausts_one_bounded_candidate_list_with_original_failure_details(self):
        codes=['path_not_found','out_of_reach','target_too_far','goal_not_reached',
               'nothing_to_dig','undiggable','not_loaded','unsafe_dig']
        errors=[]
        for code in codes:
            error=HarnessError(code,code+' detail')
            error.details=dict(candidate_marker=code)
            errors.append(error)
        game=SimpleNamespace(_post=AsyncMock(side_effect=[
            dict(blocks=[dict(pos=[i,64,0]) for i in range(len(codes))]),*errors]))
        with self.assertRaises(HarnessError) as caught:
            await execute(game,'collect_blocks',dict(block='oak_log',count=1,radius=4))
        self.assertEqual(caught.exception.code,'insufficient_drops')
        details=caught.exception.details
        self.assertEqual(details['gained'],{})
        self.assertEqual(details['blocks_dug'],0)
        self.assertEqual([failure['code'] for failure in details['candidate_failures']],codes)
        self.assertEqual([failure['details']['candidate_marker'] for failure in details['candidate_failures']],codes)
        game._post.assert_any_await('/find_blocks',types=['oak_log'],radius=4,limit=32,for_collection=True)
        self.assertEqual(game._post.await_count,1+len(codes))

    async def test_collection_does_not_swallow_task_cancellation(self):
        error=asyncio.CancelledError()
        game=SimpleNamespace(_post=AsyncMock(side_effect=[
            dict(blocks=[dict(pos=[1,64,0]),dict(pos=[2,64,0])]),error]))
        with self.assertRaises(asyncio.CancelledError):
            await execute(game,'collect_blocks',dict(block='oak_log',count=2,radius=4))
        self.assertEqual(game._post.await_count,2)


class NumericSchemaValidation(unittest.TestCase):
    def test_optional_numeric_bounds_are_independent(self):
        for kind in ('integer','number'):
            for bounds,accepted,rejected in [({},[-100,0,100],[]),
                    (dict(minimum=0),[0,100],[-1]),
                    (dict(maximum=0),[-100,0],[1]),
                    (dict(minimum=0,maximum=1),[0,1],[-1,2])]:
                schema=dict(type=kind,**bounds)
                with self.subTest(schema=schema):
                    for value in accepted:
                        validate(schema,value)
                    for value in rejected+[True,'0',None,float('nan'),float('inf'),-float('inf')]:
                        with self.subTest(value=value),self.assertRaises(HarnessError):
                            validate(schema,value)
        validate(dict(type='number'),.5)
        with self.assertRaises(HarnessError):
            validate(dict(type='integer'),.5)


if __name__=='__main__':unittest.main()
