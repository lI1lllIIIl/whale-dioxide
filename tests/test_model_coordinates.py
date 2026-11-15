"""World model/dispatch integration regressions; CPU fixtures, no game run."""
import copy
import json
import unittest
from unittest.mock import AsyncMock

from harness.context import clean
from harness.coordinates import COORDINATE_VERSION
from harness.game import GameClient
from harness.game_tools import TOOLS
from harness.interrupts import combat_manager
from harness.model_coordinates import DecisionCoordinates, WorldCoordinateModel, TOOL_POSITIONS
from harness.runner import HarnessError, HarnessOptions, HarnessState, Mode, ModeOptions, run_harness


def assignment(target=None, dimension='overworld', **changes):
    return dict(dict(overall_goal='survive', subgoal='inspect target', target_position=target,
        dimension=dimension, success_conditions=None, return_conditions=None, confirmed_facts=[],
        next_action='inspect the target', fallback='return to Thinking',
        budget=dict(max_decisions=15, max_seconds=120)), **changes)


def observation(x=48.5, dimension='overworld'):
    return dict(position=dict(x=x, y=100, z=.5), dimension=dimension,
                connected=True, alive=True, ready=True, health=20, inventory={},
                local_map=dict(origin=[int(x), 100, 0], radius=4,
                               layers=[dict(dy=0, rows=['. . . . . . . . .'] * 9)]))


def request(state=None, **extra):
    return [dict(role='user', content=json.dumps(dict(kind='observation', state=state or observation(), **extra)))]


def message(name, args, identity='one'):
    return dict(role='assistant', content=None, tool_calls=[dict(id=identity, type='function',
        function=dict(name=name, arguments=json.dumps(args)))])


def arguments(reply):
    return json.loads(reply['tool_calls'][0]['function']['arguments'])


class WorldCoordinatesTests(unittest.TestCase):
    def test_every_tool_keeps_world_position_and_never_adds_observation_origin(self):
        exposed = {s['name'] for s in TOOLS if set(s['parameters']['properties']) &
                   {'position', 'reference_position', 'furnace_position'}}
        self.assertEqual(set(TOOL_POSITIONS), exposed)
        for mode in Mode:
            decision = DecisionCoordinates(request(), mode.value)
            for name, (field, block) in TOOL_POSITIONS.items():
                target = dict(x=50, y=100, z=-2) if block else dict(x=50.125, y=100.75, z=-2.625)
                native = message(name, {field: target})
                original = copy.deepcopy(native)
                resolved = decision.resolve_message(native)
                with self.subTest(mode=mode, tool=name):
                    self.assertEqual(arguments(resolved)[field], target)
                    self.assertEqual(resolved['tool_calls'][0]['_coordinate_frame'],
                        dict(version=COORDINATE_VERSION, dimension='overworld', last_death=None))
                    self.assertEqual(native, original)
            self.assertEqual(arguments(decision.resolve_message(message('attack_entity',dict(entity_id=7)))),dict(entity_id=7))

    def test_observations_history_feedback_memory_and_foreign_locations_keep_world_values(self):
        old = observation(-.25)
        old.update(nearby_entities=[dict(id=7, name='cow', type='animal', position=dict(x=1.125,y=100.5,z=-2.25))],
                   entity_scan=dict(origin=dict(x=-.25,y=100,z=.5)))
        recovery = dict(dimension='the_nether', position=dict(x=12, y=60, z=-8))
        raw = request(clean(old), memory=dict(containers=[dict(position=dict(x=50,y=100,z=-2),
            _coordinate_dimension='overworld', slots=[])]), global_progress=dict(recovery=recovery))
        raw += [message('navigate',dict(position=dict(x=50,y=100,z=-2))),
                dict(role='tool', tool_call_id='one', content=json.dumps(dict(tool='navigate', status='succeeded',
                    _coordinate_dimension='overworld',data=dict(result=dict(position=dict(x=49.75,y=100,z=-2),
                        moved_distance=5.25, eye_vector=[2,0,-1], velocity=dict(x=1,y=0,z=0), yaw=1.2)))))]
        raw += request(observation(80.5, 'the_end'))
        original = copy.deepcopy(raw)
        for mode in Mode:
            rendered = DecisionCoordinates(raw, mode.value).messages()
            value = json.loads(rendered[0]['content'])
            self.assertEqual(value['state']['position'], old['position'])
            self.assertNotIn('global_position',value['state'])
            self.assertEqual(value['state']['local_map'],old['local_map'])
            cow=next(group['cow']['nearest'][0] for group in value['state']['nearby_entities']['sectors'].values() if 'cow' in group)
            self.assertEqual(cow['position'],dict(x=1.125,y=100.5,z=-2.25))
            self.assertEqual(value['global_progress']['recovery'], recovery)
            self.assertEqual(value['memory']['containers'][0]['dimension'],'overworld')
            self.assertEqual(value['memory']['containers'][0]['position'],dict(x=50,y=100,z=-2))
            self.assertEqual(arguments(rendered[1]),dict(position=dict(x=50,y=100,z=-2)))
            feedback=json.loads(rendered[2]['content'])
            self.assertEqual(feedback['dimension'],'overworld')
            self.assertEqual(feedback['data']['result'],json.loads(raw[2]['content'])['data']['result'])
            self.assertNotIn('_coordinate_',json.dumps(rendered))
        self.assertEqual(raw, original)

    def test_handoffs_keep_world_xz_xyz_null_and_dimension_after_movement(self):
        for target in (dict(x=50,y=100,z=-2),dict(x=50,z=-2),None):
            canonical = assignment(target, 'the_nether')
            thinking = DecisionCoordinates(request(), 'thinking')
            native=message('switch_mode',dict(mode='task',payload=json.dumps(canonical)))
            payload=json.loads(arguments(thinking.resolve_message(native))['payload'])
            self.assertEqual(payload,canonical)
            for mode in ('task','interrupt'):
                for x in (48.5,80.5):
                    raw=[dict(role='user',content=json.dumps(dict(kind='mode_entry',payload=json.dumps(payload)))),*request(observation(x))]
                    decision=DecisionCoordinates(raw,mode)
                    delivered=json.loads(json.loads(decision.messages()[0]['content'])['payload'])
                    self.assertEqual(delivered,canonical)
                    returned=decision.resolve_message(message('switch_mode',dict(mode='thinking',payload=json.dumps(delivered))))
                    self.assertEqual(json.loads(arguments(returned)['payload']),canonical)

    def test_rejects_legacy_references_metadata_malformed_handoffs_and_invalid_positions(self):
        decision=DecisionCoordinates(request(),'thinking')
        for payload in (None,'go to row 2',json.dumps(dict(subgoal='north')),
                        json.dumps(assignment(dict(x=1))),json.dumps(assignment(dict(x=True,z=2))),
                        json.dumps(assignment(extra='unsupported'))):
            with self.subTest(payload=payload),self.assertRaises(ValueError):
                decision.resolve_message(message('switch_mode',dict(mode='task',payload=payload)))
        task=DecisionCoordinates(request())
        for payload in (dict(position_ref='location_old'),dict(_coordinate_dimension='the_end')):
            with self.assertRaises(ValueError):
                task.resolve_message(message('switch_mode',dict(mode='thinking',payload=json.dumps(payload))))
        for target in (dict(x=1),dict(x=1,y=None,z=2),dict(x=1.5,y=100,z=2),dict(x=1,y=float('inf'),z=2)):
            with self.assertRaises(ValueError):task.resolve_message(message('navigate',dict(position=target)))

    def test_only_navigation_accepts_horizontal_world_positions_in_every_role(self):
        target=dict(x=50,z=-2)
        for mode in Mode:
            decision=DecisionCoordinates(request(),mode.value)
            native=message('navigate',dict(position=target))
            resolved=decision.resolve_message(native)
            self.assertEqual(arguments(resolved),dict(position=target))
            self.assertEqual(native,message('navigate',dict(position=target)))
            rendered=DecisionCoordinates([resolved,*request(observation(80.5))],mode.value).messages()
            self.assertEqual(arguments(rendered[0]),dict(position=target))
            for tool,(field,_) in TOOL_POSITIONS.items():
                if tool=='navigate':continue
                with self.subTest(mode=mode,tool=tool),self.assertRaises(ValueError):
                    decision.resolve_message(message(tool,{field:target}))


class DispatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_horizontal_navigation_never_fills_generation_or_dispatch_height(self):
        target=dict(x=50,z=-2)
        test=self
        class Native:
            async def complete(self,messages,tools):
                spec=next(t for t in tools if t['name']=='navigate')
                test.assertEqual(spec['parameters']['properties']['position']['required'],['x','z'])
                return dict(message=message('navigate',dict(position=target)))
        for mode in ('task','interrupt'):
            model=WorldCoordinateModel(Native(),mode=mode,log=lambda *_:None)
            resolved=(await model.complete(request(),TOOLS))['message']
            game=GameClient(None,None,None,'http://unused')
            game._request=AsyncMock(return_value=dict(dimension='overworld',alive=True,ready=True,pos=[80,99,0]))
            game._post=AsyncMock(return_value=dict(pos=[49.25,70.5,-2.25],moved_distance=30.1,
                                                  distance_to_target=1,already_within_range=False))
            result=await game.execute(resolved['tool_calls'][0],arguments(resolved))
            game._post.assert_awaited_once_with('/move_to',x=50,z=-2,range=1)
            self.assertEqual(result['status'],'succeeded')
            self.assertEqual(result['data']['result']['position'],dict(x=49.25,y=70.5,z=-2.25))
            self.assertEqual(result['data']['result']['moved_distance'],30.1)
            self.assertEqual(result['data']['result']['distance_to_target'],1)
        for change in (dict(dimension='the_nether'),dict(last_death=dict(t=1,pos=[0,64,0])),dict(alive=False),dict(ready=False)):
            game._post.reset_mock()
            game._request.return_value=dict(dimension='overworld',alive=True,ready=True,pos=[80,99,0])
            game._request.return_value.update(change)
            result=await game.execute(resolved['tool_calls'][0],arguments(resolved))
            self.assertEqual(result['error']['code'],'stale_coordinate_frame')
            game._post.assert_not_awaited()

    async def test_horizontal_path_failure_keeps_target_without_guessing_a_height(self):
        game=GameClient(None,None,None,'http://unused');reads=[]
        issue=HarnessError('timeout','Took too long to decide path to goal')
        issue.details=dict(pos=[49,70,-2],moved_distance=30,distance_to_target=1)
        async def request_api(method,path,body=None):
            if path=='/status':return dict(dimension='overworld',alive=True,ready=True,pos=[49,70,-2])
            if path=='/move_to':
                self.assertEqual(body,dict(x=50,z=-2,range=1))
                raise issue
            self.assertEqual(path,'/get_block');reads.append(body['pos'])
            return dict(name='air')
        game._request=request_api
        resolved=DecisionCoordinates(request()).resolve_message(message('navigate',dict(position=dict(x=50,z=-2))))
        result=await game.execute(resolved['tool_calls'][0],arguments(resolved))
        self.assertEqual(result['error']['code'],'timeout')
        details=result['error']['details'];evidence=details['navigation']
        self.assertEqual(details['moved_distance'],30)
        self.assertEqual(evidence['requested_target'],dict(position=dict(x=50,z=-2),height='unconstrained'))
        self.assertEqual(evidence['goal_condition'],dict(kind='within_range',range=1,axes='xz'))
        self.assertEqual(evidence['failure_kind'],'search_timeout')
        self.assertEqual(evidence['reachability'],'undetermined')
        self.assertNotIn('requested_target',evidence['terrain'])
        self.assertEqual(len(reads),15)

    async def test_find_result_is_copied_to_navigation_inspection_and_dig_without_map_bounds(self):
        # Includes the reported (50,100,-2) bug and a target outside every map layer.
        for state,target in [(observation(),dict(x=50,y=100,z=-2)),(observation(),dict(x=90,y=115,z=-20)),
                             ({k:v for k,v in observation().items() if k!='local_map'},dict(x=-20,y=64,z=40))]:
            game=GameClient(None,None,None,'http://unused')
            game._request=AsyncMock(return_value=dict(dimension='overworld',alive=True,ready=True,pos=[80,101,0]))
            responses={'/find_blocks':dict(blocks=[dict(name='oak_log',pos=list(target.values()))]),
                       '/move_to':dict(pos=list(target.values()),moved_distance=12,distance_to_target=0,already_within_range=False),
                       '/get_block':dict(name='oak_log',pos=list(target.values())),
                       '/dig':dict(dug='oak_log',gained={'oak_log':1})}
            async def post(path,**body):return responses[path]
            game._post=AsyncMock(side_effect=post)
            decision=DecisionCoordinates(request(state))
            found=decision.resolve_message(message('find_blocks',dict(block='oak_log',radius=64,limit=1)))
            result=await game.execute(found['tool_calls'][0],arguments(found))
            location=result['data']['result'][0]['position']
            self.assertEqual(location,target)
            for tool,endpoint in [('navigate','/move_to'),('inspect_block','/get_block'),('dig_block','/dig')]:
                resolved=decision.resolve_message(message(tool,dict(position=location)))
                result=await game.execute(resolved['tool_calls'][0],arguments(resolved))
                self.assertEqual(result['status'],'succeeded')
                expected=dict(**target,range=1) if tool=='navigate' else dict(pos=list(target.values()))
                self.assertEqual(game._post.call_args.args,(endpoint,))
                self.assertEqual(game._post.call_args.kwargs,expected)

    async def test_dispatch_rejects_dimension_death_unready_and_old_contract_but_allows_same_dimension_movement(self):
        resolved=DecisionCoordinates(request()).resolve_message(message('navigate',dict(position=dict(x=50,y=100,z=-2))))
        for change in (dict(dimension='the_nether'),dict(last_death=dict(pos=[0,64,0],t=1)),dict(alive=False),dict(ready=False),{}):
            game=GameClient(None,None,None,'http://unused')
            status=dict(dimension='overworld',alive=True,ready=True,pos=[90,120,0]);status.update(change)
            game._request=AsyncMock(return_value=status);game._post=AsyncMock(return_value=dict(pos=[50,100,-2]))
            result=await game.execute(resolved['tool_calls'][0],arguments(resolved))
            if change:
                self.assertEqual(result['error']['code'],'stale_coordinate_frame');game._post.assert_not_awaited()
            else:
                self.assertEqual(result['status'],'succeeded')
                game._post.assert_awaited_once_with('/move_to',x=50,y=100,z=-2,range=1)
        old=copy.deepcopy(resolved['tool_calls'][0]);old['_coordinate_frame']['version']='role-world-local-xyz-v4'
        result=await game.execute(old,arguments(resolved))
        self.assertEqual(result['error']['code'],'stale_coordinate_frame')

    async def test_three_role_history_and_handoffs_keep_the_same_world_target(self):
        state=observation();runtime=HarnessState();seen=[];turn=[0]
        target=dict(x=50,y=100,z=-2)
        async def complete(mode,messages,tools):
            seen.append(mode);fresh=json.loads(messages[-1]['content'])
            self.assertEqual(fresh['state']['position'],state['position'])
            self.assertEqual(fresh['state']['local_map']['origin'],state['local_map']['origin'])
            if mode!=Mode.TASK:
                entry=next(json.loads(m['content']) for m in reversed(messages) if m['role']=='user' and json.loads(m['content']).get('kind')=='mode_entry')
                payload=json.loads(entry['payload']);self.assertEqual(payload['target_position'],target)
                return dict(message=message('switch_mode',dict(mode='task',payload=json.dumps(assignment(target))),'return-'+mode.value))
            turn[0]+=1
            if turn[0]==1:
                state['position']['x']=49.5;state['local_map']['origin'][0]=49
                return dict(message=message('inspect_container',dict(position=target),'inspect'))
            if turn[0]==2:
                self.assertEqual(fresh['memory']['containers'][0]['position'],target)
                return dict(message=message('switch_mode',dict(mode='thinking',payload=json.dumps(dict(target_position=target))),'plan'))
            if turn[0]==3:
                return dict(message=message('switch_mode',dict(mode='interrupt',payload=json.dumps(dict(target_position=target))),'combat'))
            return dict(message=dict(role='assistant',content='fixture finished'))
        async def execute(call,args):
            self.assertEqual(args['position'],target)
            return dict(tool='inspect_container',status='succeeded',data=dict(result=dict(position=target,slots=[])))
        async def observe():return copy.deepcopy(state)
        profiles={}
        for mode in Mode:
            class Native:
                async def complete(self,messages,tools,current=mode):return await complete(current,messages,tools)
            profiles[mode]=ModeOptions(model=WorldCoordinateModel(Native(),mode=mode.value,log=lambda *_:None),
                prompt='fixture',observe=observe,tools=TOOLS,execute=execute)
        ending=await run_harness(HarnessOptions(modes=profiles,max_turns=7,coordinate_binding=True),state=runtime)
        self.assertEqual(ending['reason'],'model_finished');self.assertEqual(set(seen),set(Mode))
        self.assertEqual(next(iter(runtime.sessions[Mode.TASK].memory.containers.values()))['position'],target)

    async def test_managed_interrupt_keeps_world_event_and_return_report(self):
        state=observation();manager=combat_manager(quiet_seconds=0);seen=[]
        manager.feed(dict(seq=1,type='hurt',monster_damage=True,dimension='overworld',likely_attacker=dict(id=7,pos=[50.5,100,-2])))
        test=self
        class Native:
            async def complete(self,messages,tools):
                entry=next(json.loads(m['content']) for m in reversed(messages) if m['role']=='user' and json.loads(m['content']).get('kind')=='mode_entry')
                payload=json.loads(entry['payload']);seen.append(payload['kind'])
                if payload['kind']=='interrupt_entry':
                    test.assertEqual(payload['events'][0]['event']['likely_attacker']['pos'],[50.5,100,-2])
                    state['position']['x']=80.5;state['local_map']['origin'][0]=80
                    return dict(message=message('switch_mode',dict(mode='task',payload=json.dumps(dict(outcome='safe',position=dict(x=50,y=100,z=-2)))),'resume'))
                test.assertEqual(json.loads(payload['report'])['position'],dict(x=50,y=100,z=-2))
                return dict(message=dict(role='assistant',content='fixture finished'))
        async def observe():return copy.deepcopy(state)
        opts=HarnessOptions(modes={m:ModeOptions(prompt='fixture',observe=observe,
            model=WorldCoordinateModel(Native(),mode=m.value,log=lambda *_:None)) for m in Mode},interrupts=manager,max_turns=3,coordinate_binding=True)
        self.assertEqual((await run_harness(opts,'fixture goal'))['reason'],'model_finished')
        self.assertEqual(seen,['interrupt_entry','interrupt_return'])
