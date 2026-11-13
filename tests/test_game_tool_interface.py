"""Regression coverage for model-tool adapters versus Agent API v1.3 inputs."""
import copy
import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from harness.game_tools import TOOLS, execute
from harness.model import ChatModel
from harness.runner import HarnessError
from scripts.local_model_server import parse_tools


class RecordingAPI:
    def __init__(self):
        self.requests=[]

    async def _post(self,path,**body):
        self.requests.append((path,copy.deepcopy(body)))
        return dict(pos=[body.get('x',0),body.get('y',100),body.get('z',0)]) if path=='/move_to' else dict(killed=False,fired=True)


class ToolInterfaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_observed_fractional_coordinates_reach_http_unchanged(self):
        game=RecordingAPI()
        position=dict(x=.5,y=100,z=.5)
        result=await execute(game,'navigate',dict(position=position,range=1))
        self.assertEqual(game.requests,[('/move_to',dict(x=.5,y=100,z=.5,range=1))])
        self.assertEqual(result['position'],position)
        await execute(game,'navigate',dict(position=dict(x=8.4,y=100,z=7.6),range=10))
        self.assertEqual(game.requests[-1],('/move_to',dict(x=8.4,y=100,z=7.6,range=10)))

    async def test_horizontal_navigation_and_api_defaults_are_not_filled_or_truncated(self):
        game=RecordingAPI()
        await execute(game,'navigate',dict(position=dict(x=-2.7,z=8.4)))
        self.assertEqual(game.requests,[('/move_to',dict(x=-2.7,z=8.4))])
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
        await execute(game,'navigate',dict(position=dict(x=2.5,z=3.5),stop_on=['death'],timeout=5000))
        self.assertEqual(game.requests[-1],('/move_to',dict(x=2.5,z=3.5,stop_on=['death'],timeout=5000)))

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
        self.assertEqual(position['properties']['x'],dict(type='number'))
        self.assertEqual(tools['dig_block']['parameters']['properties']['position']['properties']['x'],dict(type='integer'))
        self.assertEqual(tools['navigate']['parameters']['properties']['range']['maximum'],128)


if __name__=='__main__':unittest.main()
