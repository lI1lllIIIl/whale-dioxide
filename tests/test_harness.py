"""Offline harness contracts. Model/tool doubles are explicit; no Minecraft connection."""
import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.runner import Mode, Entry, StateMachine, ModeOptions, HarnessOptions, HarnessError, TransportError, run_harness
from harness.config import read_config
from harness.game import GameClient
from harness.model import ChatModel


def call(identity, name, args):
    return {'id': identity, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}


def reply(*calls):
    message = {'role': 'assistant', 'content': 'source-only explanation' if calls else 'finished'}
    if calls:
        message['tool_calls'] = list(calls)
    return {'message': message, 'usage': None}


def switch(identity, mode, payload=None):
    return reply(call(identity, 'switch_mode', {'mode': mode, 'payload': payload}))


class ModelDouble:
    def __init__(self, function):
        self.function = function
        self.requests = []

    async def complete(self, messages, tools):
        self.requests.append(copy.deepcopy((messages, tools)))
        return await self.function(messages, tools)


async def finish(*_):
    return reply()


def options(**models):
    return HarnessOptions(modes={mode: ModeOptions(model=models.get(mode.value, ModelDouble(finish)), prompt=mode.value+'-private-prompt') for mode in Mode})


TOOL = {'name': 'local_tool', 'description': 'Test-only local tool', 'parameters': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_guides_are_pinned_and_scoped_to_the_thinking_assignment(self):
        from harness.game_skills import READ_SKILL, execute_game_skill, guides
        from harness.runner import HarnessState

        catalog = guides()
        read_name, assigned_name = 'early_tools', 'mining'
        plan = dict(overall_goal='Mine iron', subgoal='Open a passage', dimension='overworld')
        planning = iter([
            reply(call('read', 'read_skill', dict(guide=read_name))),
            switch('unknown', 'task', dict(plan, skill_refs=['missing'])),
            switch('assign', 'task', dict(plan, skill_refs=['iron_mining', 'mining_survey', 'cave_passage', assigned_name])),
            switch('empty', 'task', dict(plan, skill_refs=[])),
            switch('reassign', 'task', dict(plan, skill_refs=[read_name])),
            switch('omit', 'task', plan),
        ])
        actions = iter([switch('defend', 'interrupt'), switch('done1', 'thinking'),
                        switch('done2', 'thinking'), switch('done3', 'thinking'), reply()])

        async def planner(*_):
            return next(planning)

        async def task(*_):
            return next(actions)

        async def resume(*_):
            return switch('resume', 'task')

        async def execute(call, args):
            value = await execute_game_skill(None, 'read_skill', args)
            return dict(call_id=call['id'], tool='read_skill', status='succeeded', data=dict(result=value))

        cfg = options(thinking=ModelDouble(planner), task=ModelDouble(task), interrupt=ModelDouble(resume))
        cfg.initial_mode = Mode.THINKING
        cfg.history_turns = 1
        cfg.modes[Mode.THINKING].tools = [READ_SKILL]
        cfg.modes[Mode.THINKING].execute = execute
        state = HarnessState()
        cfg.max_turns = 4
        await run_harness(cfg, state=state)
        self.assertEqual(state.mode, Mode.INTERRUPT)
        state = HarnessState.restore(json.loads(json.dumps(state.snapshot())))
        cfg.max_turns = 20
        await run_harness(cfg, state=state)

        def verify(request, name):
            messages, _ = request
            blocks = [json.loads(m['content']) for m in messages if m['role'] == 'user']
            bodies = [b['guides'] for b in blocks if b.get('kind') == 'loaded_skills']
            expected = [{name: catalog[name].read_text().strip()}] if name else []
            self.assertEqual(bodies, expected)
            for guide in (read_name, assigned_name):
                encoded = json.dumps(catalog[guide].read_text().strip())[1:-1]
                self.assertEqual(sum(m['content'].count(encoded) for m in messages if m.get('content')),
                                 int(guide == name))

        planning_requests = cfg.modes[Mode.THINKING].model.requests
        verify(planning_requests[0], None)
        for request in planning_requests[1:]:
            verify(request, read_name)
        self.assertIn('unknown_guide', str(planning_requests[2][0]))
        task_requests = cfg.modes[Mode.TASK].model.requests
        self.assertEqual(len(task_requests), 5)
        for request, name in zip(task_requests, [assigned_name, assigned_name, None, read_name, None]):
            verify(request, name)
        verify(cfg.modes[Mode.INTERRUPT].model.requests[0], None)

    async def test_activate_think_one_turn_and_resume(self):
        from harness.runner import HarnessState
        from harness.thinking_gate import follows_activation, reasoning_enabled

        observed = []
        async def planner(messages, tools):
            enabled = reasoning_enabled()
            observed.append((enabled, 'activate_think' in [t['name'] for t in tools]))
            if len(observed) == 1:
                return reply(call('bad', 'activate_think', {'unknown': True}))
            if len(observed) == 2:
                return reply(call('activate', 'activate_think', {}))
            if enabled:
                self.assertTrue(follows_activation(messages))
                raise HarnessError('generation_token_limit', 'truncated')
            return switch('handoff', 'task', 'obtain wood')

        settings = options(thinking=ModelDouble(planner))
        settings.initial_mode = Mode.THINKING
        state = HarnessState()
        settings.max_turns = 2
        await run_harness(settings, state=state)
        state = HarnessState.restore(json.loads(json.dumps(state.snapshot())))
        settings.max_turns = 5
        await run_harness(settings, state=state)
        self.assertEqual(observed, [(False, True), (False, True), (True, False), (False, True)])
        self.assertIsNone(reasoning_enabled())
        self.assertNotIn('activate_think', [t['name'] for t in settings.modes[Mode.TASK].model.requests[0][1]])

    async def test_collection_feedback_fits_with_previous_tool_turn(self):
        from harness.game_tools import BY_NAME
        from harness.model_coordinates import model_request

        position = {'x': 12, 'y': 65, 'z': -4}
        warnings = [{'message': 'Lava can flow into the dig site.', 'position': position}]
        partial = {'dug': 'stone', 'gained': {}, 'incomplete_stage': 'pickup'}
        # Route diagnostics are attached separately to each failed candidate.
        candidates = [{'position': {**position, 'x': x}, 'code': 'path_not_found',
                       'message': 'Path ended outside the goal',
                       'details': {'navigation': {'terrain': 'x' * 3500},
                                   **(partial if x == 0 else {})}}
                      for x in range(20)]
        collection = {'blocks_dug': 2, 'gained': {'cobblestone': 1}, 'warnings': warnings,
                      'candidate_failures': candidates}

        for succeeded in (True, False):
            with self.subTest(succeeded=succeeded):
                result = {'call_id': 'collect', 'tool': 'collect_blocks',
                          'status': 'succeeded' if succeeded else 'failed'}
                if succeeded:
                    result['data'] = {'result': {'block': 'stone', **collection}}
                else:
                    result['error'] = {'code': 'insufficient_drops', 'message': 'Candidate budget exhausted',
                                       'details': collection}
                events, requests = [], []

                async def model(messages, tools):
                    _, public = await model_request(messages, log=lambda *_: None, mode='task', turn=len(requests))
                    requests.append(public)
                    if len(requests) == 1:
                        return reply(call('scan', 'find_blocks', {'block': 'stone', 'radius': 4, 'limit': 1}))
                    if len(requests) == 2:
                        return reply(call('collect', 'collect_blocks',
                                          {'block': 'stone', 'count': 1 if succeeded else 2, 'radius': 4}))
                    return reply()

                async def execute(tool_call, _):
                    if tool_call['id'] == 'collect':
                        return copy.deepcopy(result)
                    return {'call_id': 'scan', 'tool': 'find_blocks', 'status': 'succeeded',
                            'data': {'result': [{'name': 'stone', 'position': position}]}}

                async def observe():
                    return {'dimension': 'overworld', 'position': position}

                config = options(task=ModelDouble(model))
                config.max_context_chars = 60_000
                config.history_turns = 1
                config.modes[Mode.TASK].history_turns = 2
                config.log = lambda kind, data: events.append((kind, data))
                config.modes[Mode.TASK].tools = [BY_NAME[name] for name in ('find_blocks', 'collect_blocks')]
                config.modes[Mode.TASK].execute = execute
                config.modes[Mode.TASK].observe = observe
                self.assertGreater(len(json.dumps(result)), config.max_context_chars)
                await run_harness(config)

                retained = [m for m in requests[-1] if m['role'] == 'tool']
                calls = [c for m in requests[-1] for c in m.get('tool_calls', [])]
                self.assertEqual([c['function']['name'] for c in calls], ['find_blocks', 'collect_blocks'])
                self.assertEqual([m['tool_call_id'] for m in retained], [c['id'] for c in calls])
                visible = json.loads(retained[-1]['content'])
                if succeeded:
                    visible = visible['data']['result']
                else:
                    self.assertEqual(visible['error']['code'], 'insufficient_drops')
                    visible = visible['error']['details']
                self.assertEqual(visible['blocks_dug'], 2)
                self.assertEqual(visible['gained'], {'cobblestone': 1})
                self.assertEqual(visible['warnings'], warnings)
                expected = [{k: v for k, v in candidate.items() if k != 'details'} for candidate in candidates]
                expected[0]['details'] = partial
                self.assertEqual(visible['candidate_failures'], expected)
                self.assertIn(('harness_tool_result', {'mode': 'task', 'turn': 1, 'result': result}), events)

    async def test_tool_programming_errors_propagate_without_model_feedback(self):
        async def model(*_):return reply(call('broken','local_tool',{}))
        async def execute(*_):raise KeyError('missing_internal_state')
        config=options(task=ModelDouble(model))
        config.modes[Mode.TASK].tools=[TOOL];config.modes[Mode.TASK].execute=execute
        with self.assertRaisesRegex(KeyError,'missing_internal_state'):await run_harness(config)
        self.assertEqual(len(config.modes[Mode.TASK].model.requests),1)

    async def test_invalid_handoff_schema_is_feedback_before_entry_and_can_be_corrected(self):
        good=dict(overall_goal='survive',subgoal='collect logs',dimension='overworld')
        for bad in (dict(subgoal='north'),dict(good,extra='unsupported')):
            with self.subTest(bad=bad):
                turn=0
                async def thinking(messages,_):
                    nonlocal turn
                    turn+=1
                    if turn==1:return switch('bad','task',bad)
                    self.assertIn('invalid_task_conditions',json.dumps(messages))
                    return switch('corrected','task',good)
                config=options(thinking=ModelDouble(thinking));config.initial_mode=Mode.THINKING
                self.assertEqual((await run_harness(config))['switches'],1)
                self.assertEqual(len(config.modes[Mode.TASK].model.requests),1)

    async def test_reentry_has_one_current_entry_and_keeps_prior_feedback_as_history(self):
        from harness.runner import ControllerTransition
        for controlled in (False, True):
            with self.subTest(controlled=controlled):
                turns = 0
                async def task(messages, _):
                    nonlocal turns
                    turns += 1
                    if turns == 1:
                        return switch('leave', 'thinking', 'previous task results')
                    entries = [json.loads(m['content']) for m in messages if m['role'] == 'user']
                    current = [e for e in entries if e.get('kind') == 'mode_entry']
                    self.assertEqual(len(current), 1)
                    self.assertEqual(current[0]['payload'], 'new task')
                    historical = [e for e in entries if e.get('kind') == 'historical_mode_entry']
                    self.assertEqual(historical[0]['payload'], 'old task')
                    self.assertTrue(any(m.get('tool_call_id') == 'leave' for m in messages))
                    return reply()
                async def thinking(*_):
                    if controlled:
                        raise ControllerTransition(Mode.TASK, 'new task', 'fixture')
                    return switch('return', 'task', 'new task')
                config = options(task=ModelDouble(task), thinking=ModelDouble(thinking))
                await run_harness(config, 'old task')

    async def test_all_six_transitions_and_self_rejection(self):
        for source in Mode:
            for target in Mode:
                machine = StateMachine(source)
                if source == target:
                    with self.assertRaisesRegex(HarnessError, 'another mode'):
                        machine.switch(target)
                else:
                    machine.switch(target)
                    self.assertEqual(machine.mode, target)
            async def model(messages, tools):
                schema = next(tool for tool in tools if tool['name'] == 'switch_mode')
                self.assertEqual(schema['parameters']['properties']['mode']['enum'],
                                 [target.value for target in Mode if target != source])
                return reply()
            config = options(**{source.value: ModelDouble(model)})
            config.initial_mode = source
            await run_harness(config)

    async def test_private_contexts_and_return_to_own_history(self):
        count = 0
        async def task(messages, _):
            nonlocal count
            count += 1
            text = json.dumps(messages)
            self.assertIn('task-secret', text)
            for forbidden in ('thinking-private-prompt', 'interrupt-private-prompt', 'thinking-call', 'interrupt-call', 'source-only explanation', 'interrupt-secret'):
                self.assertNotIn(forbidden, text)
            if count == 1:
                return switch('task-call', 'thinking', 'explicit-request')
            self.assertIn('task-call', text)
            self.assertIn('explicit-return', text)
            return reply()
        async def thinking(messages, _):
            text = json.dumps(messages)
            self.assertIn('explicit-request', text)
            for forbidden in ('task-secret', 'task-private-prompt', 'task-call'):
                self.assertNotIn(forbidden, text)
            return switch('thinking-call', 'interrupt', 'interrupt-secret')
        async def interrupt(messages, _):
            text = json.dumps(messages)
            self.assertIn('interrupt-secret', text)
            self.assertNotIn('explicit-request', text)
            self.assertNotIn('thinking-call', text)
            return switch('interrupt-call', 'task', 'explicit-return')
        result = await run_harness(options(task=ModelDouble(task), thinking=ModelDouble(thinking), interrupt=ModelDouble(interrupt)), 'task-secret')
        self.assertEqual(result, dict(reason='model_finished', mode='task', turns=4, switches=3, text='finished'))

    async def test_multiple_calls_have_no_effects_or_switches(self):
        turn = effects = 0
        async def model(messages, _):
            nonlocal turn
            turn += 1
            if turn == 1:
                return reply(call('a', 'switch_mode', {'mode': 'interrupt', 'payload': None}), call('b', 'local_tool', {}))
            self.assertEqual(len([m for m in messages if m['role'] == 'tool']), 2)
            self.assertIn('multiple_calls', json.dumps(messages))
            return reply()
        async def execute(*_):
            nonlocal effects
            effects += 1
            raise AssertionError('Must not execute')
        config = options(task=ModelDouble(model)); config.modes[Mode.TASK].tools = [TOOL]; config.modes[Mode.TASK].execute = execute
        result = await run_harness(config)
        self.assertEqual(result['switches'], 0); self.assertEqual(effects, 0)

    async def test_bad_arguments_unknown_tools_and_self_switch_remain_in_source(self):
        actions = [call('a', 'switch_mode', {'mode': 'unknown', 'payload': None}),
                   call('b', 'switch_mode', {'mode': 'task', 'payload': None}),
                   call('c', 'switch_mode', {'mode': 'thinking'}),
                   call('d', 'switch_mode', {'mode': 'thinking', 'payload': None, 'history': 'leak'}),
                   call('e', 'local_tool', {}), call('f', 'switch_mode', {'mode': 'thinking', 'payload': 3})]
        async def model(*_):
            return reply(actions.pop(0)) if actions else reply()
        result = await run_harness(options(task=ModelDouble(model)))
        self.assertEqual(result['switches'], 0); self.assertEqual(result['mode'], 'task')

    async def test_hooks_validate_before_commit_and_do_not_receive_source_context(self):
        turn = 0
        async def task(messages, _):
            nonlocal turn
            turn += 1
            if turn == 1:
                return switch('bad', 'thinking', 'bad')
            self.assertIn('payload rejected', json.dumps(messages))
            return switch('good', 'thinking', 'allowed')
        async def thinking(messages, _):
            self.assertIn('formatted allowed', json.dumps(messages))
            self.assertNotIn('private-source', json.dumps(messages))
            return reply()
        config = options(task=ModelDouble(task), thinking=ModelDouble(thinking))
        def validate(entry):
            self.assertEqual(set(entry.envelope()), {'from', 'to', 'payload'})
            if entry.payload != 'allowed':
                raise HarnessError('invalid_entry','payload rejected')
        config.modes[Mode.THINKING].validate_entry = validate
        config.modes[Mode.THINKING].format_entry = lambda entry: [{'role': 'user', 'content': 'formatted '+entry.payload}]
        self.assertEqual((await run_harness(config, 'private-source'))['switches'], 1)

    async def test_duplicate_call_ids_cannot_repeat_effects_across_modes(self):
        turn = effects = 0
        async def task(*_):
            nonlocal turn
            turn += 1
            return reply(call('once', 'local_tool', {})) if turn == 1 else switch('next', 'thinking')
        async def thinking(messages, _):
            if not any(m['role'] == 'tool' for m in messages):
                return reply(call('once', 'local_tool', {}))
            self.assertIn('duplicate_call_id', json.dumps(messages))
            return reply()
        async def execute(c, _):
            nonlocal effects
            effects += 1
            return {'call_id': c['id'], 'tool': c['function']['name'], 'status': 'succeeded'}
        config = options(task=ModelDouble(task), thinking=ModelDouble(thinking))
        for mode in (Mode.TASK, Mode.THINKING):
            config.modes[mode].tools = [TOOL]; config.modes[mode].execute = execute
        await run_harness(config)
        self.assertEqual(effects, 1)

    async def test_late_provider_cannot_switch_after_cancellation(self):
        started = asyncio.Event(); transitions = []
        async def model(*_):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return switch('late', 'interrupt')  # Deliberately uncooperative model double.
        config = options(task=ModelDouble(model))
        config.log = lambda kind, data: transitions.append(data) if kind == 'harness_transition' else None
        running = asyncio.create_task(run_harness(config))
        await started.wait(); running.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await running
        self.assertEqual(transitions, [])

    async def test_global_timeout_and_turn_budget(self):
        async def forever(*_):
            await asyncio.Event().wait()
        config = options(task=ModelDouble(forever)); config.run_timeout_seconds = .02
        with self.assertRaisesRegex(HarnessError, 'wall-clock'):
            await run_harness(config)
        number = 0
        def mode_model(target):
            async def model(*_):
                nonlocal number
                number += 1
                return switch(str(number), target)
            return ModelDouble(model)
        config = options(task=mode_model('thinking'), thinking=mode_model('task')); config.max_turns = 3
        self.assertEqual((await run_harness(config))['reason'], 'turn_budget')

    async def test_context_eviction_keeps_tool_pairs_and_entry(self):
        turn = 0
        async def model(messages, _):
            nonlocal turn
            turn += 1
            self.assertIn('pinned-goal', json.dumps(messages))
            calls = [c['id'] for m in messages for c in m.get('tool_calls', [])]
            self.assertEqual(calls, [m['tool_call_id'] for m in messages if m['role'] == 'tool'])
            if turn == 4:
                self.assertEqual(calls, ['turn-3']); return reply()
            return reply(call('turn-'+str(turn), 'local_tool', {}))
        async def execute(c, _):
            return {'call_id': c['id'], 'tool': 'local_tool', 'status': 'succeeded'}
        config = options(task=ModelDouble(model)); config.history_turns = 1
        config.modes[Mode.TASK].tools = [TOOL]; config.modes[Mode.TASK].execute = execute
        await run_harness(config, 'pinned-goal')
        config.max_context_chars = 10
        with self.assertRaisesRegex(HarnessError, 'context budget'):
            await run_harness(config, 'pinned-goal')

    async def test_new_runs_do_not_reuse_sessions_and_models_cannot_mutate_history(self):
        count = 0
        async def model(messages, tools):
            nonlocal count
            count += 1
            if count == 1:
                messages[0]['content'] = 'mutated'; tools[0]['name'] = 'mutated'
                return switch('go', 'thinking')
            self.assertNotIn('old-secret', json.dumps(messages))
            self.assertNotIn('mutated', json.dumps(messages))
            return reply()
        config = options(task=ModelDouble(model))
        await run_harness(config, 'old-secret'); await run_harness(config, 'new-input')

    async def test_transport_failure_aborts_instead_of_becoming_recoverable_feedback(self):
        async def model(*_):
            return reply(call('fatal', 'local_tool', {}))
        async def execute(*_):
            raise TransportError('game_transport', 'gone')
        config = options(task=ModelDouble(model)); config.modes[Mode.TASK].tools = [TOOL]; config.modes[Mode.TASK].execute = execute
        with self.assertRaises(TransportError):
            await run_harness(config)


class GameBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_collection_warnings_reach_next_task_request_on_success_failure_and_history_eviction(self):
        from unittest.mock import AsyncMock
        from harness.cli import feedback
        from harness.game_tools import TOOLS
        warning = dict(message='Lava can flow into the dig site.', position=dict(x=3,y=65,z=1))
        args = dict(block='iron_ore',count=1,radius=8)
        for outcome in ('success', 'exhausted', 'interrupted'):
            for evict in (False, True):
                with self.subTest(outcome=outcome, evict=evict):
                    game = GameClient(None,None,None,'http://localhost')
                    unsafe = HarnessError('unsafe_dig','Adjacent lava')
                    unsafe.details = dict(warnings=[warning])
                    last = dict(dug='iron_ore',gained={'raw_iron':1},warnings=[warning])
                    if outcome == 'exhausted': last = unsafe
                    if outcome == 'interrupted':
                        last = HarnessError('interrupted','Stopped by hurt')
                        last.details = dict(interrupted_by='hurt')
                    game._post = AsyncMock(side_effect=[
                        dict(blocks=[dict(pos=[2,65,1]),dict(pos=[0,65,1])],warnings=[warning]), unsafe, last])
                    async def execute(call_, arguments):
                        return feedback(await game._step(call_['id'],'collect_blocks',arguments), True)
                    async def model(messages, _):
                        if len(task_model.requests) == 1:
                            response = reply(call('mine','collect_blocks',args))
                            if evict:
                                response['message']['reasoning_content'] = 'x' * 12000
                            return response
                        tools = [json.loads(m['content']) for m in messages if m['role']=='tool']
                        if evict:
                            self.assertFalse(tools)
                            observation = json.loads(messages[-1]['content'])
                            memory = observation['memory']
                            content = (memory['confirmed_operations'][0]['result'] if outcome=='success'
                                       else memory['past_failures'][0]['error']['details'])
                        else:
                            content = tools[0]['data']['result'] if outcome=='success' else tools[0]['error']['details']
                        self.assertEqual(content['warnings'],[warning])
                        return reply()
                    task_model = ModelDouble(model)
                    config = options(task=task_model)
                    task = config.modes[Mode.TASK]
                    task.tools = [next(t for t in TOOLS if t['name']=='collect_blocks')]
                    task.execute, task.observe = execute, AsyncMock(return_value={})
                    config.max_context_chars = 8000
                    await run_harness(config)
                    self.assertEqual(len(task_model.requests),2)

    async def test_game_operations_use_only_standard_http(self):
        from unittest.mock import AsyncMock, Mock
        status = {'ready': True, 'alive': True, 'health': 20, 'pos': [1, 64, 2], 'dimension': 'overworld'}
        inventory = {'items': [], 'armor': {}, 'held': None, 'empty_slots': 36}
        advancement = {'id': 'minecraft:story/root'}
        replies = {
            '/connect': [{'ok': True}], '/disconnect': [{'ok': True}],
            '/status': [status] * 4, '/inventory': [inventory] * 3,
            '/get_entities': [{'entities': []}],
            '/events': [{'last_seq': 2, 'events': []}, {'last_seq': 3, 'events': [
                {'type': 'death', 't': 2000, 'pos': [1, 64, 2]},
            ]}],
            '/advancements': [{'advancements': []}, {'advancements': [advancement]}],
            '/find_blocks': [{'radius': 8, 'scanned': 1, 'blocks': {'oak_log': {
                'count': 1, 'nearest': [2, 64, 2], 'dist': 1}}},
                {'total': 1, 'blocks': [{'pos': [2, 64, 2], 'name': 'oak_log'}]}],
            '/dig': [{'dug': 'oak_log', 'gained': {'oak_log': 1}}],
            '/attack': [{'killed': True}],
            '/shoot': [{'fired': True}, {'fired': True}],
            '/use_item': [{'used': 'bread', 'food_before': 10, 'food': 15, 'health_before': 16, 'health': 16, 'effects': []},
                          {'used': 'ender_pearl', 'thrown': True, 'teleported': False, 'pos': [1, 64, 2]}],
            '/window/act': [{'window': 'chest', 'sections': {'storage': [{'name': 'oak_log', 'count': 1}]}}],
        }

        async def respond(method, url, *, json, timeout):
            path = url.split('/api/v1', 1)[1]
            if path == '/get_block':
                return Mock(status_code=200, json=lambda: {'ok': True, 'result': {'name': 'air', 'pos': json['pos']}})
            if path == '/equip':
                return Mock(status_code=200, json=lambda: {
                    'ok': False, 'error': {'code': 'missing_item', 'message': 'No item'},
                })
            return Mock(status_code=200, json=lambda: {'ok': True, 'result': replies[path].pop(0)})

        client = AsyncMock()
        client.request.side_effect = respond
        process = Mock(returncode=None, wait=AsyncMock(return_value=0))
        stderr = Mock()
        game = GameClient(process, stderr, client, 'http://127.0.0.1:12345/api/v1')
        self.assertNotIn('equip_inventory_item', {spec['name'] for spec in (await game.rpc('spec'))['tools']})
        connected = await game.rpc('connect')
        self.assertEqual(connected['observation']['position'], {'x': 1, 'y': 64, 'z': 2})

        async def step(name, args):
            return await game.execute(call(name + '-1', name, args), args)

        collected = await step('collect_blocks', {'block': 'oak_log', 'count': 1, 'radius': 16})
        self.assertEqual(collected['data']['result']['gained'], {'oak_log': 1})
        self.assertEqual((await step('equip', {'item': 'stone_sword', 'slot': 'hand'}))['error']['code'], 'missing_item')
        self.assertEqual((await step('attack_entity', {'entity_id': 7}))['data']['result'], {'killed': True})
        self.assertEqual((await step('ranged_attack', {'entity_id': 8, 'weapon': 'bow'}))['data']['result'], {'fired': True})
        position = {'x': 2, 'y': 64, 'z': 2}
        transferred = await step('transfer_container_item', {'position': position, 'direction': 'deposit',
                                                                'item': 'oak_log', 'count': 1})
        self.assertEqual(transferred['data']['result']['sections']['storage'][0]['count'], 1)
        target = {'x': 1.5, 'y': 65, 'z': 3.5}
        self.assertEqual((await step('ranged_attack_at', {'position': target, 'weapon': 'crossbow'}))['status'], 'succeeded')
        eaten = await step('use_item', {'item': 'bread'})
        self.assertEqual(eaten['data']['result'], {'used': 'bread', 'food_before': 10, 'food': 15,
                                                  'health_before': 16, 'health': 16, 'effects': []})
        thrown = await step('use_item', {'item': 'ender_pearl', 'position': target})
        self.assertEqual(thrown['data']['result'], {'used': 'ender_pearl', 'thrown': True,
                                                   'teleported': False, 'pos': [1, 64, 2]})
        progress = await game.progress(finalize=True)
        self.assertEqual(progress['deaths'], 1)
        self.assertAlmostEqual(progress['reward'], .95)
        self.assertEqual(progress['completed'], ['crafting_table'])
        await game.close()
        await game.close()
        requests = [(entry.args[1].split('/api/v1', 1)[1], entry.kwargs['json'])
                    for entry in client.request.await_args_list]
        self.assertIn(('/dig', {'pos': [2, 64, 2], 'collect': True, 'collection_target': 'oak_log'}), requests)
        self.assertIn(('/attack', {'entity_id': 7}), requests)
        self.assertIn(('/shoot', {'entity_id': 8, 'weapon': 'bow'}), requests)
        self.assertIn(('/shoot', {'pos': [1.5, 65, 3.5], 'weapon': 'crossbow'}), requests)
        self.assertIn(('/use_item', {'item': 'bread'}), requests)
        self.assertIn(('/use_item', {'item': 'ender_pearl', 'target': {'pos': [1.5, 65, 3.5]}}), requests)
        self.assertIn(('/window/act', {'target': {'pos': [2, 64, 2]},
                                      'ops': [{'op': 'put', 'to': 'storage', 'item': 'oak_log', 'count': 1}]}), requests)
        self.assertIn(('/events', {'since': 2, 'limit': 500}), requests)
        self.assertTrue(all(not values for values in replies.values()))
        self.assertTrue(game.closed)
        process.terminate.assert_called_once()
        client.aclose.assert_awaited_once()
        stderr.close.assert_called_once()

    async def test_remote_backend_uses_bearer_and_skips_local_process(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, Mock, patch
        remote_url = 'https://game.test/api/v1'
        client = AsyncMock()
        client.request.return_value = Mock(status_code=200, json=lambda: {'ok': True, 'result': {'ok': True}})
        make_client = Mock(return_value=client)
        with (patch.dict('os.environ', AIMC_GAME_API_URL=remote_url + '/', AIMC_GAME_API_TOKEN='test-token'),
              patch.dict('sys.modules', httpx=SimpleNamespace(AsyncClient=make_client)),
              patch('harness.game.asyncio.create_subprocess_exec') as spawn):
            game = await GameClient.start(None, None)
        self.assertIsNone(game.process)
        spawn.assert_not_called()
        self.assertEqual(make_client.call_args.kwargs['headers'], {'Authorization': 'Bearer test-token'})
        game.connected = True
        await game.close()
        client.request.assert_awaited_once_with('POST', remote_url + '/disconnect', json={}, timeout=310)
        client.aclose.assert_awaited_once()

    async def test_service_error_poison_closes_transport(self):
        from unittest.mock import AsyncMock, Mock
        client = AsyncMock()
        client.request.return_value = Mock(status_code=200, json=lambda: {
            'ok': False, 'error': {'code': 'not_connected', 'message': 'Bot is not connected'},
        })
        process = Mock(returncode=None, wait=AsyncMock(return_value=0))
        game = GameClient(process, Mock(), client, 'http://127.0.0.1:12345/api/v1')
        with self.assertRaises(TransportError) as error:
            await game.observe()
        self.assertEqual(error.exception.code, 'not_connected')
        self.assertTrue(game.closed)
        process.terminate.assert_called_once()

    async def test_http_timeout_reaps_service_but_cancelled_observation_keeps_it_for_final_reads(self):
        from unittest.mock import AsyncMock
        for cancelled in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                stderr = (Path(directory)/'stderr').open('x')
                process = await asyncio.create_subprocess_exec(sys.executable, '-c', 'import time; time.sleep(60)', stderr=stderr)
                client = AsyncMock()
                requested = asyncio.Event()

                async def hanging_request(*args, **kwargs):
                    requested.set()
                    await asyncio.Future()

                client.request.side_effect = hanging_request
                game = GameClient(process, stderr, client, 'http://127.0.0.1:12345/api/v1', timeout=5 if cancelled else .02)
                running = asyncio.create_task(game.observe())
                await requested.wait()
                if cancelled:
                    running.cancel()
                with self.assertRaises(asyncio.CancelledError if cancelled else TransportError):
                    await running
                if cancelled:
                    self.assertFalse(game.closed)
                    self.assertIsNone(process.returncode)
                    self.assertFalse(stderr.closed)
                    client.aclose.assert_not_awaited()
                    game.connected = False
                    await game.close()
                self.assertTrue(game.closed)
                self.assertIsNotNone(process.returncode)
                self.assertTrue(stderr.closed)
                client.aclose.assert_awaited_once()


@unittest.skipUnless(importlib.util.find_spec('httpx'), 'Install environments/harness-requirements.lock for HTTP transport tests')
class HttpModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_activate_think_overrides_http_template_for_one_request(self):
        import httpx
        seen = []
        def handle(request):
            body = json.loads(request.content)
            seen.append(body['chat_template_kwargs']['enable_thinking'])
            response = reply(call('start', 'activate_think', {})) if len(seen) == 1 else reply()
            return httpx.Response(200, json={'choices': [{'message': response['message']}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model = ChatModel(dict(endpoint_env='E', model_env='M', api_key_env='K', cancellation='client',
                                   timeout_ms=500, max_completion_tokens=64, enable_thinking=True), {'E': 'http://local.test', 'M': 'qwen'}, client)
            settings = options(thinking=model)
            settings.initial_mode = Mode.THINKING
            settings.max_turns = 3
            await run_harness(settings)
        self.assertEqual(seen, [False, True, False])

    async def test_token_budget_drops_oldest_complete_turn_before_generation(self):
        import httpx
        from harness.game_tools import BY_NAME
        from harness.model_coordinates import WorldCoordinateModel

        tokenized, sent, events = [], [], []

        def handle(request):
            body = json.loads(request.content)
            if request.url.path == '/tokenize':
                tokenized.append(body)
                results = sum(msg['role'] == 'tool' for msg in body['messages'])
                return httpx.Response(200, json=dict(count=65 if results > 1 else 64, max_model_len=128))
            sent.append(body)
            answer = reply(call(f'look-{len(sent)}', 'inspect_block', {'position': {'x': 0, 'y': 63, 'z': 0}})) if len(sent) <= 2 else reply()
            return httpx.Response(200, json={'choices': [{'message': answer['message']}]})

        async def execute(tool_call, _):
            return dict(call_id=tool_call['id'], tool='inspect_block', status='succeeded',
                        data={'result': {'count': len(sent)}})

        async def observe():
            return dict(position={'x': 0, 'y': 64, 'z': 0}, dimension='overworld', alive=True)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model = ChatModel(dict(endpoint_env='E', model_env='M', api_key_env='K', timeout_ms=500,
                                   max_completion_tokens=64, enable_thinking=False, fit_context_tokens=True),
                              {'E': 'http://test/v1/chat/completions', 'M': 'task'}, client)
            settings = options(task=WorldCoordinateModel(model, mode='task', log=lambda *row: events.append(row)))
            settings.max_context_chars = None
            settings.modes[Mode.TASK].tools = [BY_NAME['inspect_block']]
            settings.modes[Mode.TASK].execute = execute
            settings.modes[Mode.TASK].observe = observe
            await run_harness(settings, 'keep this goal')
        self.assertEqual(len(sent), 3)
        self.assertEqual(len(tokenized), 4)
        self.assertEqual(sent[-1]['messages'], tokenized[-1]['messages'])
        self.assertEqual(sent[-1]['tools'], tokenized[-1]['tools'])
        self.assertEqual(sent[-1]['chat_template_kwargs'], tokenized[-1]['chat_template_kwargs'])
        final = sent[-1]['messages']
        self.assertIn('keep this goal', json.dumps(final))
        self.assertEqual([msg['role'] for msg in final if msg['role'] in ('assistant', 'tool')],
                         ['assistant', 'tool'])
        assistant, result = [msg for msg in final if msg['role'] in ('assistant', 'tool')]
        self.assertEqual(assistant['tool_calls'][0]['id'], result['tool_call_id'])
        self.assertEqual(json.loads(result['content'])['data']['result']['count'], 2)
        self.assertEqual([event['dropped_turns'] for kind, event in events if kind == 'harness_context_trim'], [1])

    async def test_three_http_profiles_receive_only_their_mode_context(self):
        import httpx
        config, _, _, _, _ = read_config(ROOT/'configs/harness/example.json')
        settings = options(); urls = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(self.handle)) as client:
            self.urls = urls
            for mode in Mode:
                profile = config['modes'][mode.value]['model']
                settings.modes[mode].model = ChatModel(profile, {profile['endpoint_env']: 'http://'+mode.value+'.test/chat/completions',
                    profile['model_env']: mode.value+'-model', profile['api_key_env']: 'test-only-secret'}, client)
            result = await run_harness(settings, 'private-task-goal')
        self.assertEqual(result['mode'], 'interrupt'); self.assertEqual(len(set(urls)), 3)

    def handle(self, request):
        import httpx
        self.urls.append(str(request.url)); mode = request.url.host.split('.')[0]
        body = json.loads(request.content)
        self.assertEqual(body['model'], mode+'-model')
        self.assertEqual(body['messages'][0]['content'], mode+'-private-prompt')
        self.assertNotIn('test-only-secret', request.content.decode())
        self.assertEqual(request.headers['Authorization'], 'Bearer test-only-secret')
        self.assertFalse(body['parallel_tool_calls'])
        if mode != 'task': self.assertNotIn('private-task-goal', json.dumps(body['messages']))
        answer = switch('http-'+mode, 'thinking' if mode == 'task' else 'interrupt') if mode != 'interrupt' else reply()
        return httpx.Response(200, json={'choices': [{'message': answer['message']}]})

    async def test_http_total_timeout_and_no_automatic_retry(self):
        import httpx
        count = 0
        async def slow(_):
            nonlocal count
            count += 1
            await asyncio.sleep(1)
        async with httpx.AsyncClient(transport=httpx.MockTransport(slow)) as client:
            model = ChatModel(dict(endpoint_env='E', model_env='M', api_key_env='K', timeout_ms=20, max_completion_tokens=64),
                              {'E': 'http://test/chat/completions', 'M': 'test'}, client)
            with self.assertRaisesRegex(HarnessError, 'timed out'):
                await model.complete([], [])
        self.assertEqual(count, 1)


class BugfixRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_task_tool_deadline_is_checked_after_generation_before_admission(self):
        from harness.runner import HarnessState
        from harness.task_controller import TaskBudgetController, TaskBudgetModel
        from unittest.mock import patch

        for expired in (False, True):
            with self.subTest(expired=expired):
                now = [0.]
                executed, events = [], []
                async def generate(*_):
                    now[0] = 1. if expired else .9
                    return reply(call('gather', 'local_tool', {}))
                async def execute(tool_call, args):
                    executed.append(tool_call['id'])
                    now[0] = 3.
                    return dict(call_id=tool_call['id'], tool='local_tool', status='succeeded')
                controller = TaskBudgetController(default_max_decisions=1, default_max_seconds=1)
                model = TaskBudgetModel(ModelDouble(generate), controller)
                config = options(task=model)
                config.max_turns = 1
                config.prepare_entry = controller.prepare_entry
                config.modes[Mode.TASK].tools = [TOOL]
                config.modes[Mode.TASK].execute = execute
                config.task_time_expired = controller.time_expired
                config.log = lambda kind, data: events.append((kind, data))
                state = HarnessState()
                with patch('harness.task_controller.time', type('Clock', (), {'monotonic': lambda: now[0]})):
                    task = controller.start_task('{}')
                    await run_harness(config, state=state)
                self.assertEqual(executed, [] if expired else ['gather'])
                self.assertEqual(task['decisions'], int(not expired))
                self.assertEqual(state.mode, Mode.THINKING if expired else Mode.TASK)
                if expired:
                    transitions = [d for k, d in events if k == 'harness_transition']
                    self.assertEqual(transitions[-1]['reason'], 'task_budget_expired')
                    self.assertFalse(any(k == 'harness_tool_result' for k, d in events))
                else:
                    self.assertTrue(any(k == 'harness_tool_result' for k, d in events))

    async def test_plain_thinking_reply_is_accepted_before_retry_feedback(self):
        events = []
        responses = iter((reply(), reply(call('next', 'activate_think', {}))))

        async def planner(*_):
            return next(responses)

        class RecordedPlanner(ModelDouble):
            def accept(self):
                events.append(('accepted', len(self.requests)))

        model = RecordedPlanner(planner)
        config = options(thinking=model)
        config.initial_mode, config.max_turns = Mode.THINKING, 2
        def log(kind, data):
            if kind == 'harness_model_output_error':
                events.append((data['error']['code'], data['turn']))
        config.log = log
        await run_harness(config)
        self.assertEqual(events, [('accepted', 1), ('mode_action_required', 0), ('accepted', 2)])

    def test_recording_requires_checkpoint_version_and_accepts_explicit_zero(self):
        settings = dict(endpoint_env='E', model_env='M', api_key_env='K', timeout_ms=500,
                        max_completion_tokens=64)
        env = {'E': 'http://test/completions', 'M': 'test'}
        model = ChatModel(settings, env)
        with self.assertRaisesRegex(ValueError, 'BEHAVIOR_VERSION'):
            model.ppo_trace = Path('task')
        self.assertIsNone(model.ppo_trace)
        with tempfile.TemporaryDirectory() as directory:
            model = ChatModel(settings, {**env, 'BEHAVIOR_VERSION': '0'})
            model.ppo_trace = Path(directory)/'task'
            model._record_behavior(dict(id='base', prompt_token_ids=[4], choices=[dict(token_ids=[7],
                logprobs=dict(content=[dict(token='token_id:7', logprob=-.4)]), finish_reason='stop')]))
            self.assertEqual(json.loads(model.ppo_trace.with_suffix('.behavior.jsonl').read_text())['policy_version'], 0)

    @unittest.skipUnless(importlib.util.find_spec('httpx'), 'HTTP client tests require httpx')
    async def test_recorded_model_accepts_each_admitted_response_once(self):
        import httpx
        requests = []
        async def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=dict(id=f'r{len(requests)}', prompt_token_ids=[4, 5],
                choices=[dict(message=reply()['message'], finish_reason='stop', token_ids=[7],
                              logprobs=dict(content=[dict(token='token_id:7', logprob=-0.4)]))]))
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory)/'task'
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                model = ChatModel(dict(endpoint_env='E', model_env='M', api_key_env='K', timeout_ms=500,
                                       max_completion_tokens=64), {'E':'http://test/completions', 'M':'test', 'BEHAVIOR_VERSION':'17'}, client)
                model.ppo_trace = trace
                await model.complete([], [])
                model.discard()
                await model.complete([], [])
                model.accept()
                model.accept()
            self.assertTrue(all(body['return_token_ids'] and body['logprobs'] for body in requests))
            behavior = [json.loads(line) for line in trace.with_suffix('.behavior.jsonl').read_text().splitlines()]
            self.assertEqual([row['response_id'] for row in behavior], ['r1', 'r2'])
            self.assertEqual([row['policy_version'] for row in behavior], [17, 17])
            self.assertEqual(behavior[1]['behavior_logprobs'], [-0.4])
            self.assertEqual(json.loads(trace.with_suffix('.accepted.jsonl').read_text())['response_id'], 'r2')

    @unittest.skipUnless(importlib.util.find_spec('httpx'), 'HTTP client tests require httpx')
    async def test_transient_retries_recovers_while_default_still_fails(self):
        import httpx
        attempts = 0
        async def flaky(_):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ConnectError('reset')
            if attempts == 2:
                return httpx.Response(503, json={'error': 'busy'})
            return httpx.Response(200, json={'choices': [{'message': reply()['message'], 'finish_reason': 'stop'}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(flaky)) as client:
            no_retry = ChatModel(dict(endpoint_env='E', model_env='M', api_key_env='K', timeout_ms=500, max_completion_tokens=64),
                                 {'E': 'http://test/chat/completions', 'M': 'test'}, client)
            with self.assertRaises(HarnessError):
                await no_retry.complete([], [])
            attempts = 0
            with_retry = ChatModel(dict(endpoint_env='E', model_env='M', api_key_env='K', timeout_ms=500, max_completion_tokens=64,
                                        transient_retries=2, retry_backoff_ms=0),
                                   {'E': 'http://test/chat/completions', 'M': 'test'}, client)
            out = await with_retry.complete([], [])
            self.assertEqual(attempts, 3)
            self.assertEqual(out['finish_reason'], 'stop')

    async def test_runner_trims_tool_name_and_lists_allowed_tools_on_unknown(self):
        seen = []
        turns = 0
        async def thinking(messages, _):
            nonlocal turns
            turns += 1
            if turns == 1:
                return reply(call('c1', 'navigate', {'position': {'x': 1, 'y': 64, 'z': 1}}))
            seen.append(messages[-1]['content'])
            return switch('s1', 'task', 'go')
        task_calls = 0
        async def task(messages, _):
            nonlocal task_calls
            task_calls += 1
            if task_calls == 1:
                return reply(call('c2', ' observe ', {}))
            return reply()
        opts = options(task=ModelDouble(task), thinking=ModelDouble(thinking))
        opts.initial_mode = Mode.THINKING
        opts.modes[Mode.TASK].tools = [{'name': 'observe'}]
        executed = []
        async def execute(c, args):
            executed.append(c['function']['name'])
            return {'tool': 'observe', 'status': 'succeeded', 'data': {}}
        opts.modes[Mode.TASK].execute = execute
        res = await run_harness(opts)
        self.assertEqual(res['reason'], 'model_finished')
        self.assertEqual(executed, ['observe'])
        self.assertTrue(any('Available tools:' in item and 'switch_mode' in item for item in seen))

    @unittest.skipUnless(importlib.util.find_spec('httpx'), 'HTTP client tests require httpx')
    async def test_openai_enable_thinking_passes_chat_template_kwargs(self):
        import httpx
        seen_bodies = []
        async def handler(request):
            seen_bodies.append(json.loads(request.content.decode()))
            return httpx.Response(200, json={'choices': [{'message': reply()['message'], 'finish_reason': 'stop'}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            m = ChatModel(dict(endpoint_env='E', model_env='M', api_key_env='K', timeout_ms=500,
                               max_completion_tokens=256, enable_thinking=False),
                          {'E': 'http://test/chat/completions', 'M': 'test'}, client)
            await m.complete([], [])
        self.assertEqual(seen_bodies[0].get('chat_template_kwargs'), {'enable_thinking': False})

    def test_reenter_session_caps_historical_mode_entries(self):
        from harness.runner import Session, reenter_session, default_entry
        sess = Session(default_entry(Entry(None, Mode.THINKING, 'init')), entry_payload='init')
        sess.history.append([{'role': 'user', 'content': 'obs'}, {'role': 'assistant', 'content': 'ok'}])
        for i in range(6):
            reenter_session(sess, default_entry(Entry(Mode.INTERRUPT, Mode.THINKING, f'p{i}')), f'p{i}')
        hist_entries = [m for m in sess.history[-1] if 'historical_mode_entry' in str(m.get('content', ''))]
        self.assertEqual([json.loads(m["content"])["payload"] for m in hist_entries], ["p4", "p3", "p2"])

class ConfigTests(unittest.TestCase):
    def test_example_is_offline_and_resolves_all_mode_prompts(self):
        config, environment, _, prompts, specs = read_config(ROOT/'configs/harness/example.json')
        self.assertEqual(set(prompts), set(Mode))
        self.assertTrue(set(config['modes']['task']['tools']) <= {tool['name'] for tool in specs})
        self.assertEqual(environment, ROOT/'configs/text-smoke.json')
        self.assertEqual(config['modes']['thinking']['tools'], ['read_skill', 'query_recipe'])
        self.assertIn('query_recipe', config['modes']['task']['tools'])
        for mode in ('task', 'interrupt'):
            self.assertIn('use_item', config['modes'][mode]['tools'])
        self.assertIn('dig_block', config['modes']['task']['tools'])


if __name__ == '__main__':
    unittest.main()


class MemoryIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_mode_memory_is_private_and_container_facts_are_stale_on_return(self):
        count = 0
        position = {'x': 1, 'y': 100, 'z': 2}
        async def task(messages, _):
            nonlocal count
            count += 1
            if count == 1: return reply(call('inspect-own', 'inspect_container', {'position': position}))
            if count == 2: return switch('to-thinking', 'thinking', 'explicit-help')
            observation = json.loads(messages[-1]['content'])
            fact = observation['memory']['containers'][0]
            self.assertTrue(fact['requires_inspection'])
            self.assertNotIn('slots', fact)
            self.assertNotIn('thinking-only-data', json.dumps(messages))
            return reply()
        async def thinking(messages, _):
            self.assertNotIn('private-item-key', json.dumps(messages))
            return switch('return', 'task', 'explicit-return')
        async def execute(call_, args):
            return {'tool': 'inspect_container', 'status': 'succeeded', 'data': {'result': {
                'position': position, 'slots': [{'slot': 0, 'item': {'name': 'iron_ingot', 'count': 1,
                    'item_key': 'private-item-key'}}]}}}
        opts = options(task=ModelDouble(task), thinking=ModelDouble(thinking))
        opts.modes[Mode.TASK].tools = [{'name': 'inspect_container'}]
        opts.modes[Mode.TASK].execute = execute
        opts.modes[Mode.TASK].observe = lambda: asyncio.sleep(0, result={'health': 20})
        result = await run_harness(opts)
        self.assertEqual(result['switches'], 2)


    async def test_interrupt_return_observation_slimmed_under_tight_context_budget(self):
        seen_initial = []
        async def task(messages, _):
            seen_initial.append(messages[1]['content'])
            return reply()
        heavy_obs = {
            'health': 20,
            'local_map': 'X' * 3500,
            'nearby_blocks': [{'name': 'stone', 'pos': [i, 16, 0]} for i in range(80)],
            'nearby_entities': [{'name': 'zombie', 'id': i} for i in range(20)],
        }
        interrupt_return = json.dumps({
            'kind': 'interrupt_return',
            'interrupt_id': 1,
            'reason': 'requested_return',
            'source': 'task',
            'task': {'contract': 'smelt iron gear'},
            'observation': heavy_obs,
        })
        opts = options(task=ModelDouble(task), initial=Mode.TASK, payload=interrupt_return)
        opts.max_context_chars = 2600
        opts.modes[Mode.TASK].observe = lambda: asyncio.sleep(0, result={'health': 18, 'local_map': 'Y' * 2000})
        result = await run_harness(opts)
        self.assertEqual(result['turns'], 1)
        self.assertEqual(len(seen_initial), 1)
        self.assertNotIn('X' * 100, seen_initial[0])

if __name__ == '__main__': unittest.main()
