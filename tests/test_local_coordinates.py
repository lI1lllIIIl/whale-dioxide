"""Model-boundary and dispatch regressions; explicit CPU fixtures, no game run."""
import copy
import json
import unittest
from unittest.mock import AsyncMock

from harness.context import clean
from harness.coordinates import COORDINATE_VERSION
from harness.game import GameClient
from harness.game_tools import TOOLS
from harness.interrupts import combat_manager
from harness.local_coordinates import DecisionCoordinates, LocalCoordinateModel, TOOL_POSITIONS
from harness.runner import HarnessOptions, HarnessState, Mode, ModeOptions, run_harness


def assignment(target=None, dimension='overworld', **changes):
    return dict(dict(overall_goal='survive', subgoal='inspect target', target_position=target,
        dimension=dimension, success_conditions=None, return_conditions=None, confirmed_facts=[],
        next_action='inspect the target', fallback='return to Thinking',
        budget=dict(max_decisions=15, max_seconds=120)), **changes)


def observation(x=24.5, dimension='overworld'):
    return dict(position=dict(x=x, y=88, z=7.5), pos=[x, 88, 7.5], dimension=dimension,
                connected=True, alive=True, ready=True, health=20, inventory={},
                local_map=dict(origin=[int(x), 88, 7], radius=4,
                               layers=[dict(dy=0, rows=['. . . . . . . . .'] * 9)]))


def request(state=None, **extra):
    return [dict(role='user', content=json.dumps(dict(kind='observation', state=state or observation(), **extra)))]


def call(name, args, identity='one'):
    return dict(id=identity, type='function', function=dict(name=name, arguments=json.dumps(args)))


def message(name, args, identity='one'):
    return dict(role='assistant', content=None, tool_calls=[call(name, args, identity)])


def arguments(reply):
    return json.loads(reply['tool_calls'][0]['function']['arguments'])


class ProjectionTests(unittest.TestCase):
    def test_task_retains_own_world_position_across_movement_and_dimension_change(self):
        old = observation(x=-.25)
        old['local_map']['origin'][0] = -1
        current = observation(x=26.5, dimension='the_nether')
        raw = request(old) + request(current)
        original = copy.deepcopy(raw)
        rendered = DecisionCoordinates(raw, mode='task').messages()
        for source, entry in zip((old, current), rendered):
            state = json.loads(entry['content'])['state']
            self.assertEqual(state['global_position'], source['position'])
            self.assertEqual(state['dimension'], source['dimension'])
        self.assertEqual(json.loads(rendered[-1]['content'])['state']['position'], dict(x=.5, y=0, z=.5))
        for mode in ('thinking', 'interrupt'):
            state = json.loads(DecisionCoordinates(request(current), mode=mode).messages()[-1]['content'])['state']
            self.assertNotIn('global_position', state)
        self.assertEqual(raw, original)

    def test_thinking_task_contract_rejects_free_targets_and_preserves_horizontal_location(self):
        thinking = DecisionCoordinates(request(), mode='thinking')
        target = dict(x=27, z=7)
        native = message('switch_mode', dict(mode='task', payload=json.dumps(assignment(target))))
        original = copy.deepcopy(native)
        canonical = json.loads(arguments(thinking.resolve_message(native))['payload'])
        self.assertEqual(native, original)
        self.assertEqual(canonical['target_position'], target)
        for x, expected in [(24.5, 3), (26.5, 1)]:
            raw = [dict(role='user', content=json.dumps(dict(kind='mode_entry', payload=json.dumps(canonical)))),
                   *request(observation(x=x))]
            local = json.loads(json.loads(DecisionCoordinates(raw).messages()[0]['content'])['payload'])
            self.assertEqual(local['target_position'], dict(x=expected, z=0))
            self.assertNotIn('y', local['target_position'])
            restored = DecisionCoordinates(request(observation(x=x))).resolve_message(message(
                'switch_mode', dict(mode='thinking', payload=json.dumps(local))))
            self.assertEqual(json.loads(arguments(restored)['payload'])['target_position'], target)
        unknown = json.loads(arguments(thinking.resolve_message(message('switch_mode',
            dict(mode='task', payload=json.dumps(assignment())))))['payload'])
        self.assertIsNone(unknown['target_position'])
        self.assertIsNone(unknown['success_conditions'])
        foreign = DecisionCoordinates(request(observation(dimension='the_nether')))
        projected = foreign.project(canonical)
        self.assertNotIn('target_position', projected)
        self.assertIn('target_position_ref', projected)
        returned = foreign.resolve_message(message('switch_mode', dict(mode='thinking', payload=json.dumps(projected))))
        self.assertEqual(json.loads(arguments(returned)['payload'])['target_position'], target)
        for payload in (None, 'go to map row 2 column 0', json.dumps(dict(subgoal='go north')),
                        json.dumps(assignment(target, world_approx=[27, 88, 7])),
                        json.dumps(assignment(target, confirmed_facts=dict(position_x=27))),
                        json.dumps(assignment(target, next_action=dict(map_origin=[27, 88, 7]))),
                        json.dumps(assignment([27, 88, 7])), json.dumps(assignment(dict(x=27))),
                        json.dumps(assignment(dict(x=27, y=None, z=7))),
                        json.dumps(assignment(dict(x=True, z=7))),
                        json.dumps(assignment(dict(x=float('inf'), z=7)))):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                thinking.resolve_message(message('switch_mode', dict(mode='task', payload=payload)))
        # An inherited horizontal target does not relax any actual tool schema.
        with self.assertRaises(ValueError):
            DecisionCoordinates(request()).resolve_message(message('navigate', dict(position=dict(x=1, z=0))))

    def test_complete_input_projects_observations_feedback_and_memory_without_mutating_raw_data(self):
        state = observation()
        state.update(nearby_entities=[dict(id=7, name='cow', type='animal', position=dict(x=25.125, y=88.5, z=6.25))],
                     entity_scan=dict(origin=dict(x=24.5, y=88, z=7.5)))
        raw = request(clean(state),
            memory=dict(containers=[dict(position=dict(x=27, y=88, z=7), _coordinate_dimension='overworld',
                slots=[dict(slot=2, item=dict(name='iron_ingot', count=3))])]),
            global_progress=dict(recovery=dict(dimension='overworld', position=dict(x=20, y=87, z=10))))
        raw.insert(0, dict(role='tool', tool_call_id='old', content=json.dumps(dict(tool='use_item', status='succeeded',
            _coordinate_dimension='overworld', data=dict(result=dict(pos=[26.5, 88, 7.5],
                landed_at=[27, 88, 7], eye_vector=[2, 0, -1], velocity=dict(x=1, y=0, z=0),
                aim=dict(origin=dict(x=24.5, y=89.625, z=7.5), target_position=dict(x=28, y=89, z=7))))))))
        original = copy.deepcopy(raw)
        rendered = DecisionCoordinates(raw).messages()
        value = json.loads(rendered[-1]['content'])
        self.assertEqual(value['state']['position'], dict(x=.5, y=0, z=.5))
        self.assertEqual(value['state']['global_position'], state['position'])
        self.assertNotIn('pos', value['state'])
        self.assertEqual(value['state']['local_map']['origin'], [0, 0, 0])
        cow = value['state']['nearby_entities']['sectors']['NE']['cow']['nearest'][0]
        self.assertEqual(cow['position'], dict(x=1.125, y=.5, z=-.75))
        self.assertEqual(cow['id'], 7)
        self.assertEqual(value['memory']['containers'][0]['position'], dict(x=3, y=0, z=0))
        self.assertEqual(value['memory']['containers'][0]['slots'][0]['slot'], 2)
        self.assertEqual(value['global_progress']['recovery']['position'], dict(x=-4, y=-1, z=3))
        result = json.loads(rendered[0]['content'])['data']['result']
        self.assertEqual(result['pos'], [2.5, 0, .5])
        self.assertEqual(result['landed_at'], [3, 0, 0])
        self.assertEqual(result['eye_vector'], [2, 0, -1])
        self.assertEqual(result['velocity'], dict(x=1, y=0, z=0))
        self.assertEqual(result['aim']['origin'], dict(x=.5, y=1.625, z=.5))
        self.assertNotIn('_coordinate_', json.dumps(rendered))
        self.assertEqual(raw, original)

    def test_every_position_tool_resolves_a_copy_against_the_decision_frame(self):
        decision = DecisionCoordinates(request())
        native = dict(x=2, y=0, z=-3)
        exposed = {spec['name'] for spec in TOOLS if
                   set(spec['parameters']['properties']) & {'position', 'reference_position', 'furnace_position'}}
        self.assertEqual(set(TOOL_POSITIONS), exposed)
        for name, (field, _) in TOOL_POSITIONS.items():
            with self.subTest(tool=name):
                response = message(name, {field: native})
                original = copy.deepcopy(response)
                resolved = decision.resolve_message(response)
                self.assertEqual(arguments(resolved)[field], dict(x=26, y=88, z=4))
                self.assertEqual(resolved['tool_calls'][0]['_coordinate_frame']['dimension'], 'overworld')
                self.assertEqual(response, original)
        # Older horizontal navigation remains readable in retained history.
        horizontal = message('navigate',dict(position=dict(x=26.5,z=5.75)))
        history = [horizontal, *request(observation(x=26.5))]
        reprojected = DecisionCoordinates(history).messages()[0]
        self.assertEqual(arguments(reprojected), dict(position=dict(x=.5, z=-1.25)))
        self.assertEqual(arguments(decision.resolve_message(message('attack_entity', dict(entity_id=7)))), dict(entity_id=7))

    def test_foreign_locations_survive_structured_handoff_and_become_local_on_return(self):
        raw_location = dict(dimension='overworld', position=dict(x=27, y=88, z=7))
        decision = DecisionCoordinates(request(observation(dimension='the_nether'),
            global_progress=dict(recovery=raw_location)))
        value = json.loads(decision.messages()[-1]['content'])
        location = value['global_progress']['recovery']
        self.assertNotIn('position', location)
        self.assertEqual(location['dimension'], 'overworld')
        self.assertTrue(location['position_ref'].startswith('location_'))
        payload = dict(subgoal='return later', recovery=location, report='Keep this location')
        resolved = decision.resolve_message(message('switch_mode', dict(mode='task', payload=json.dumps(payload))))
        canonical = json.loads(arguments(resolved)['payload'])
        self.assertEqual(canonical['recovery'], raw_location)
        raw = request(observation(x=26.5))
        raw.insert(0, dict(role='user', content=json.dumps(dict(kind='mode_entry', payload=json.dumps(canonical)))))
        returned = json.loads(json.loads(DecisionCoordinates(raw).messages()[0]['content'])['payload'])
        self.assertEqual(returned['recovery']['position'], dict(x=1, y=0, z=0))
        self.assertNotIn('position_ref', returned['recovery'])
        self.assertEqual(returned['report'], 'Keep this location')
        with self.assertRaisesRegex(ValueError, 'reference'):
            decision.resolve_message(message('switch_mode', dict(mode='task', payload=json.dumps(
                dict(recovery=dict(position_ref='unknown'))))))


class BoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_three_mode_requests_reproject_canonical_history_memory_and_handoffs_after_movement(self):
        state, runtime, seen = observation(), HarnessState(), []
        task_turn = 0

        async def native_complete(mode, messages, tools):
            nonlocal task_turn
            seen.append((mode, copy.deepcopy(messages)))
            fresh = json.loads(messages[-1]['content'])
            if mode == Mode.TASK:
                self.assertEqual(fresh['state']['global_position'], state['position'])
            self.assertEqual(fresh['state']['local_map']['origin'],
                             [26, 88, 7] if mode == Mode.THINKING else [0, 0, 0])
            if mode in (Mode.THINKING, Mode.INTERRUPT):
                entry = next(json.loads(m['content']) for m in messages if m['role'] == 'user'
                             and json.loads(m['content']).get('kind') == 'mode_entry')
                payload = json.loads(entry['payload'])
                self.assertEqual(payload['chest']['position'],
                                 dict(x=27, y=88, z=7) if mode == Mode.THINKING else dict(x=1, y=0, z=0))
                if mode == Mode.THINKING:
                    payload = assignment(payload['chest']['position'])
                return dict(message=message('switch_mode', dict(mode='task', payload=json.dumps(payload)), 'return-' + mode.value))
            task_turn += 1
            if task_turn == 1:
                # The body moves after the supplied observation, while the model generates.
                state['position']['x'] = 25.5; state['pos'][0] = 25.5; state['local_map']['origin'][0] = 25
                return dict(message=message('inspect_container', dict(position=dict(x=3, y=0, z=0)), 'inspect'))
            if task_turn == 2:
                self.assertEqual(fresh['memory']['containers'][0]['position'], dict(x=2, y=0, z=0))
                return dict(message=message('navigate', dict(position=dict(x=1, y=0, z=0)), 'move'))
            if task_turn == 3:
                return dict(message=message('switch_mode', dict(mode='thinking', payload=json.dumps(
                    dict(subgoal='inspect chest', chest=dict(position=dict(x=1, y=0, z=0))))), 'plan'))
            if task_turn == 4:
                return dict(message=message('switch_mode', dict(mode='interrupt', payload=json.dumps(
                    dict(subgoal='fixture encounter', chest=dict(position=dict(x=1, y=0, z=0))))), 'combat'))
            self.assertEqual(fresh['memory']['containers'][0]['position'], dict(x=1, y=0, z=0))
            self.assertTrue(fresh['memory']['containers'][0]['requires_inspection'])
            return dict(message=dict(role='assistant', content='fixture finished'))

        async def execute(call, args):
            name = call['function']['name']
            if name == 'inspect_container':
                self.assertEqual(args['position'], dict(x=27, y=88, z=7))
                value = dict(position=args['position'], slots=[])
            else:
                self.assertEqual(args['position'], dict(x=26, y=88, z=7))
                state['position']['x'] = 26.5; state['pos'][0] = 26.5; state['local_map']['origin'][0] = 26
                value = dict(position=copy.deepcopy(state['position']))
            return dict(call_id=call['id'], tool=name, status='succeeded', data=dict(result=value))

        async def observe(): return copy.deepcopy(state)
        profiles = {}
        for mode in Mode:
            class Native:
                async def complete(self, messages, tools, current=mode):
                    return await native_complete(current, messages, tools)
            profiles[mode] = ModeOptions(model=LocalCoordinateModel(Native(), mode=mode.value, log=lambda *_: None),
                prompt='coordinate fixture', observe=observe, tools=TOOLS if mode == Mode.TASK else [], execute=execute)
        ending = await run_harness(HarnessOptions(modes=profiles, max_turns=7, local_coordinates=True), state=runtime)
        self.assertEqual(ending['reason'], 'model_finished')
        memory = runtime.sessions[Mode.TASK].memory
        self.assertEqual(next(iter(memory.containers.values()))['position'], dict(x=27, y=88, z=7))
        self.assertEqual(runtime.sessions[Mode.TASK].entry_payload and json.loads(runtime.sessions[Mode.TASK].entry_payload)['chest']['position'],
                         dict(x=27, y=88, z=7))
        self.assertEqual({mode for mode, _ in seen}, set(Mode))

    async def test_managed_interrupt_reprojects_event_entry_and_return_report(self):
        state = observation()
        manager = combat_manager(quiet_seconds=0)
        manager.feed(dict(seq=1, type='hurt', monster_damage=True, dimension='overworld',
                          likely_attacker=dict(id=7, pos=[27.5, 88, 7.5])))
        seen = []

        class Native:
            async def complete(self, messages, tools):
                entry = next(json.loads(m['content']) for m in reversed(messages) if m['role'] == 'user'
                             and json.loads(m['content']).get('kind') == 'mode_entry')
                payload = json.loads(entry['payload'])
                seen.append(payload['kind'])
                if payload['kind'] == 'interrupt_entry':
                    attacker = payload['events'][0]['event']['likely_attacker']
                    self_test.assertEqual(attacker['pos'], [3.5, 0, .5])
                    state['position']['x'] = 26.5; state['pos'][0] = 26.5; state['local_map']['origin'][0] = 26
                    return dict(message=message('switch_mode', dict(mode='task', payload=json.dumps(
                        dict(outcome='safe', position=dict(x=3, y=0, z=0)))), 'resume'))
                report = json.loads(payload['report'])
                self_test.assertEqual(report['position'], dict(x=1, y=0, z=0))
                return dict(message=dict(role='assistant', content='fixture finished'))

        self_test = self
        async def observe(): return copy.deepcopy(state)
        options = HarnessOptions(modes={mode: ModeOptions(prompt='fixture', observe=observe,
            model=LocalCoordinateModel(Native(), mode=mode.value, log=lambda *_: None)) for mode in Mode},
            interrupts=manager, max_turns=3, local_coordinates=True)
        ending = await run_harness(options, 'fixture goal')
        self.assertEqual(ending['reason'], 'model_finished')
        self.assertEqual(seen, ['interrupt_entry', 'interrupt_return'])

    async def test_real_game_dispatch_rejects_stale_dimension_or_life_without_rebasing_targets(self):
        decision = DecisionCoordinates(request())
        resolved = decision.resolve_message(message('navigate', dict(position=dict(x=2, y=0, z=0))))
        call = resolved['tool_calls'][0]
        for change in (dict(dimension='the_nether'), dict(last_death=dict(pos=[0, 64, 0], t=1)), dict(alive=False), {}):
            with self.subTest(change=change):
                game = GameClient(None, None, None, 'http://unused')
                game._request = AsyncMock(return_value=dict(dimension='overworld', alive=True, ready=True,
                    pos=[25.5, 88, 7.5], **{k: v for k, v in change.items() if k not in ('dimension', 'alive')}))
                game._request.return_value.update(change)
                game._post = AsyncMock(return_value=dict(pos=[26, 88, 7]))
                result = await game.execute(call, arguments(resolved))
                if change:
                    self.assertEqual(result['error']['code'], 'stale_coordinate_frame')
                    game._post.assert_not_awaited()
                else:
                    self.assertEqual(result['status'], 'succeeded')
                    game._post.assert_awaited_once_with('/move_to', x=26, y=88, z=7, range=1)

    async def test_navigation_checks_decision_map_bounds_and_layers_before_dispatch(self):
        state=observation()
        state['local_map']['layers'].append(dict(dy=2,rows=['. . . . . . . . .']*9))
        decision=DecisionCoordinates(request(state))
        # A later map/config and body position must not widen the supplied map.
        game=GameClient(None,None,None,'http://unused',local_map=dict(radius=20,y_offsets=[0,1,2]))
        game._request=AsyncMock(return_value=dict(dimension='overworld',alive=True,ready=True,pos=[30,88,7]))
        game._post=AsyncMock(return_value=dict(pos=[28,90,3]))
        for target,allowed in [(dict(x=4,y=2,z=-4),True),(dict(x=-4,y=0,z=4),True),
                               (dict(x=5,y=0,z=0),False),(dict(x=0,y=0,z=-5),False),
                               (dict(x=0,y=1,z=0),False)]:
            game._post.reset_mock(); game._request.reset_mock()
            resolved=decision.resolve_message(message('navigate',dict(position=target)))
            result=await game.execute(resolved['tool_calls'][0],arguments(resolved))
            with self.subTest(target=target):
                if allowed:
                    self.assertEqual(result['status'],'succeeded')
                    game._post.assert_awaited_once_with('/move_to',x=24+target['x'],y=88+target['y'],z=7+target['z'],range=1)
                else:
                    self.assertEqual(result['error']['code'],'target_outside_map')
                    game._post.assert_not_awaited(); game._request.assert_not_awaited()
        state.pop('local_map')
        resolved=DecisionCoordinates(request(state)).resolve_message(message('navigate',dict(position=dict(x=0,y=0,z=0))))
        game._post.reset_mock()
        result=await game.execute(resolved['tool_calls'][0],arguments(resolved))
        self.assertEqual(result['error']['code'],'navigation_map_unavailable')
        game._post.assert_not_awaited()

    async def test_single_block_inspection_resolves_target_and_projects_registry_result(self):
        decision=DecisionCoordinates(request())
        resolved=decision.resolve_message(message('inspect_block',dict(position=dict(x=2,y=0,z=-1))))
        game=GameClient(None,None,None,'http://unused')
        game._request=AsyncMock(return_value=dict(dimension='overworld',alive=True,ready=True))
        game._post=AsyncMock(return_value=dict(name='oak_log',pos=[26,88,6],diggable=True))
        result=await game.execute(resolved['tool_calls'][0],arguments(resolved))
        game._post.assert_awaited_once_with('/get_block',pos=[26,88,6])
        local=decision.project(result)['data']['result']
        self.assertEqual(local,dict(name='oak_log',position=dict(x=2,y=0,z=-1),diggable=True))
