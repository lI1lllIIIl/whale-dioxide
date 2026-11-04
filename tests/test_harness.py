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
                raise ValueError('payload rejected')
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
    async def test_real_node_spec_rpc_has_canonical_tools_without_connecting(self):
        with tempfile.TemporaryDirectory() as directory:
            game = await GameClient.start(ROOT/'configs/text-smoke.json', Path(directory)/'events.jsonl')
            try:
                specs = await game.rpc('spec')
                self.assertEqual(len(specs['tools']), 19)
                self.assertIn('collect_blocks', [t['name'] for t in specs['tools']])
                self.assertEqual((await game.rpc('close')), {'closed': True})
            finally:
                await game.close()
            self.assertTrue(game.closed); self.assertIsNotNone(game.process.returncode)

    async def test_rpc_error_poison_closes_real_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            game = await GameClient.start(ROOT/'configs/text-smoke.json', Path(directory)/'events.jsonl')
            with self.assertRaises(TransportError):
                await game.rpc('observe')  # No connect was issued.
            self.assertTrue(game.closed); self.assertIsNotNone(game.process.returncode)

    async def test_rpc_timeout_and_cancellation_reap_worker(self):
        for cancelled in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                stderr = (Path(directory)/'stderr').open('x')
                # Test-only worker deliberately ignores all RPC messages.
                process = await asyncio.create_subprocess_exec(sys.executable, '-c', 'import time; time.sleep(60)',
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=stderr)
                game = GameClient(process, stderr, timeout=5 if cancelled else .02)
                running = asyncio.create_task(game.rpc('spec'))
                if cancelled:
                    await asyncio.sleep(.02); running.cancel()
                with self.assertRaises(asyncio.CancelledError if cancelled else TransportError):
                    await running
                self.assertTrue(game.closed); self.assertIsNotNone(process.returncode); self.assertTrue(stderr.closed)


@unittest.skipUnless(importlib.util.find_spec('httpx'), 'Install environments/harness-requirements.lock for HTTP transport tests')
class HttpModelTests(unittest.IsolatedAsyncioTestCase):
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


class ConfigTests(unittest.TestCase):
    def test_example_is_offline_and_resolves_all_mode_prompts(self):
        config, environment, _, prompts, specs = read_config(ROOT/'configs/harness/example.json')
        self.assertEqual(set(prompts), set(Mode)); self.assertEqual(len(specs), 19)
        self.assertEqual(environment, ROOT/'configs/text-smoke.json')
        self.assertEqual(config['modes']['thinking']['tools'], [])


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

if __name__ == '__main__': unittest.main()
