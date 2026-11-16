"""Offline native HTTP protocol and frozen-harness checks, never a live API call."""
import asyncio
import copy
import importlib.util
import json
import unittest

from harness.context import compact_turn
from harness.model_coordinates import WorldCoordinateModel
from harness.model import ChatModel, validate_model_options
from harness.runner import HarnessError, Mode, run_harness
from tests.test_harness import ModelDouble, call, options, reply, switch
from training.api_policy import APIPolicy
from training.vllm_policy import inference_settings


SETTINGS = dict(provider='deepseek', endpoint_env='ENDPOINT', model_env='MODEL', api_key_env='KEY',
                timeout_ms=1000, max_completion_tokens=512, thinking='enabled', reasoning_effort='high')
ENV = dict(ENDPOINT='https://deepseek.invalid/chat/completions', MODEL='configured-model', KEY='offline-test-secret')


def response(message, *, reason='tool_calls', usage=None):
    return dict(id='offline-response', model='resolved-model', usage=usage or dict(completion_tokens=42),
                choices=[dict(message=message, finish_reason=reason)])


def native(message, reasoning):
    return dict(message, reasoning_content=reasoning)


@unittest.skipUnless(importlib.util.find_spec('httpx'), 'Requires the locked harness httpx dependency')
class DeepSeekHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_request_preserves_optional_schema_and_all_reasoning_history(self):
        import httpx
        messages = [dict(role='user', content='goal'),
                    dict(role='assistant', content='previous answer', reasoning_content='plain-turn reasoning'),
                    native(reply(call('old', 'inspect', {}))['message'], 'tool-turn reasoning'),
                    dict(role='tool', tool_call_id='old', content='observed')]
        original = copy.deepcopy(messages)
        tools = [dict(name='inspect', description='optional argument', strict=True,
                      parameters=dict(type='object', properties=dict(radius=dict(type='integer')), required=[]))]
        sent = []
        async def serve(request):
            sent.append(request)
            return httpx.Response(200, json=response(native(reply(call('new', 'inspect', {}))['message'], 'new reasoning')))
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            model = ChatModel(dict(SETTINGS, max_completion_tokens=16384), ENV, client)
            result = await model.complete(messages, tools)
        body = json.loads(sent[0].content)
        self.assertEqual(body['messages'], original)
        self.assertEqual(messages, original)
        self.assertEqual(body['thinking'], {'type': 'enabled'})
        self.assertEqual(body['reasoning_effort'], 'high')
        self.assertEqual(body['max_tokens'], 16384)
        self.assertNotIn('max_completion_tokens', body)
        self.assertNotIn('parallel_tool_calls', body)
        self.assertNotIn('strict', body['tools'][0]['function'])
        self.assertEqual(body['tools'][0]['function']['parameters'], tools[0]['parameters'])
        self.assertEqual(sent[0].headers['Authorization'], 'Bearer '+ENV['KEY'])
        self.assertEqual(result['message']['reasoning_content'], 'new reasoning')
        self.assertEqual(result['finish_reason'], 'tool_calls')

    async def test_explicit_non_thinking_and_default_openai_wire_are_independent(self):
        import httpx
        sent = []
        async def serve(request):
            sent.append(json.loads(request.content))
            return httpx.Response(200, json=response(reply()['message'], reason='stop'))
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            await ChatModel(dict(SETTINGS, thinking='disabled', reasoning_effort='none'), ENV, client).complete([], [])
            local = {k:v for k,v in SETTINGS.items() if k not in ('provider', 'thinking', 'reasoning_effort')}
            await ChatModel(local, ENV, client).complete([], [])
        self.assertEqual(sent[0]['thinking'], {'type':'disabled'})
        self.assertEqual(sent[0]['reasoning_effort'], 'none')
        self.assertEqual(sent[1]['max_completion_tokens'], 512)
        self.assertIs(sent[1]['parallel_tool_calls'], False)
        self.assertNotIn('thinking', sent[1])

    async def test_private_role_reentry_keeps_plain_and_tool_reasoning(self):
        import httpx
        requests = []
        sequence = [native(dict(reply()['message'], tool_calls=None), 'plain reasoning'),
                    native(switch('think-1', 'task', 'first assignment')['message'], 'assignment reasoning'),
                    native(switch('think-2', 'task', 'second assignment')['message'], 'second reasoning')]
        async def serve(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=response(sequence[len(requests)-1]))
        task_turns = 0
        async def task(*_):
            nonlocal task_turns
            task_turns += 1
            return switch('task-return', 'thinking', 'task report') if task_turns == 1 else reply()
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            model = ChatModel(SETTINGS, ENV, client)
            opts = options(task=ModelDouble(task), thinking=model)
            opts.initial_mode = Mode.THINKING
            ending = await run_harness(opts, 'initial goal')
        self.assertEqual(ending['switches'], 3)
        assistants = [m for m in requests[2]['messages'] if m['role'] == 'assistant']
        self.assertEqual([m['reasoning_content'] for m in assistants], ['plain reasoning', 'assignment reasoning'])
        self.assertEqual(assistants[0]['content'], 'finished')
        self.assertEqual(assistants[1]['content'], 'source-only explanation')
        self.assertNotIn('task-return', json.dumps(requests[2]['messages']))
        self.assertEqual(compact_turn([sequence[1]])[0], sequence[1])

    async def test_rejected_coordinate_output_keeps_native_reasoning_and_paired_feedback(self):
        import httpx
        requests = []
        invalid = native(reply(call('broken', 'switch_mode', {}))['message'], 'rejected reasoning')
        invalid['tool_calls'][0]['function']['arguments'] = '{'
        async def serve(request):
            requests.append(json.loads(request.content))
            value = invalid if len(requests) == 1 else native(switch('valid', 'task', None)['message'], 'next reasoning')
            return httpx.Response(200, json=response(value))
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            model = WorldCoordinateModel(ChatModel(SETTINGS, ENV, client), mode='interrupt', log=lambda *_: None)
            opts = options(interrupt=model)
            opts.initial_mode = Mode.INTERRUPT
            opts.modes[Mode.INTERRUPT].observe = lambda: asyncio.sleep(0, result=dict(
                position=dict(x=0, y=64, z=0), dimension='overworld'))
            await run_harness(opts)
        historical = [m for m in requests[1]['messages'] if m['role'] == 'assistant'][0]
        identity = historical['tool_calls'][0]['id']
        self.assertRegex(identity, r'^call[1-9][0-9]*$')
        expected = copy.deepcopy(invalid)
        expected['tool_calls'][0]['id'] = identity
        self.assertEqual(historical, expected)
        self.assertTrue(any(m.get('tool_call_id') == identity for m in requests[1]['messages']))
        self.assertNotIn('_coordinate_frame', json.dumps(requests[1]['messages']))

    async def test_cloud_default_refuses_unacknowledged_interrupt_cancellation_without_network(self):
        import httpx
        requests = []
        async def serve(request):
            requests.append(request)
            raise AssertionError('No cancellation endpoint exists in the DeepSeek contract')
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            with self.assertRaises(HarnessError) as caught:
                await ChatModel(SETTINGS, ENV, client).prepare_cancellation()
        self.assertEqual(caught.exception.code, 'model_cancellation_unsupported')
        self.assertEqual(requests, [])
        model = ChatModel(dict(SETTINGS, cancellation='client'), ENV)
        await model.prepare_cancellation()
        self.assertIsNone(model.client)
        self.assertEqual(model.cancellation_metadata(), dict(mode='client', remote_stop_confirmation_required=False,
            remote_compute_or_billing_may_continue=True))

    async def test_provider_finish_failures_never_dispatch_partial_tools(self):
        import httpx
        codes = {'length':'generation_token_limit', 'aborted':'model_generation_aborted',
                 'content_filter':'model_content_filtered', 'insufficient_system_resource':'model_resource_exhausted',
                 None:'invalid_model_response', 'unexpected':'invalid_model_response'}
        for reason, code in codes.items():
            with self.subTest(reason=reason):
                async def serve(request):
                    return httpx.Response(200, json=response(native(reply(call('partial', 'effect', {}))['message'], 'partial'), reason=reason))
                async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
                    with self.assertRaises(HarnessError) as caught:
                        await ChatModel(SETTINGS, ENV, client).complete([], [])
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(caught.exception.details['engine_finish_reason'], reason)

    async def test_both_http_timeout_and_outer_sampling_deadline_are_generation_time_limits(self):
        import httpx
        for kind in ('httpx', 'client_total', 'sampling'):
            with self.subTest(kind=kind):
                settled = asyncio.Event()
                async def serve(request):
                    try:
                        if kind == 'httpx': raise httpx.ReadTimeout('offline fixture', request=request)
                        await asyncio.Event().wait()
                    finally: settled.set()
                async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
                    settings = dict(SETTINGS, timeout_ms=10 if kind == 'client_total' else 1000)
                    policy = APIPolicy(settings, env=ENV, client=client)
                    sample = await policy.sample_async([], [], 1, max_time=.01 if kind == 'sampling' else 1)
                self.assertEqual(sample['finish_reason'], 'time_limit')
                self.assertIsNone(sample['usage'])
                self.assertTrue(settled.is_set())

    async def test_http_errors_and_connection_errors_do_not_echo_secrets_or_retry(self):
        import httpx
        for status in (401, 429, 500, None):
            with self.subTest(status=status):
                requests = []
                async def serve(request):
                    requests.append(request)
                    if status is None: raise httpx.ConnectError(ENV['KEY'], request=request)
                    return httpx.Response(status, text=ENV['KEY'])
                async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
                    with self.assertRaises(HarnessError) as caught:
                        await ChatModel(SETTINGS, ENV, client).complete([], [])
                self.assertEqual(len(requests), 1)
                self.assertNotIn(ENV['KEY'], str(caught.exception))

    async def test_cancellation_joins_and_discards_a_late_native_tool_response(self):
        import httpx
        started, settled = asyncio.Event(), asyncio.Event()
        executed = []
        async def serve(request):
            started.set()
            try: await asyncio.Event().wait()
            except asyncio.CancelledError:
                settled.set()
                return httpx.Response(200, json=response(native(reply(call('late', 'effect', {}))['message'], 'late reasoning')))
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            opts = options(task=ChatModel(SETTINGS, ENV, client))
            opts.modes[Mode.TASK].tools = [dict(name='effect', parameters=dict(type='object', properties={}, required=[]))]
            async def execute(*args): executed.append(args)
            opts.modes[Mode.TASK].execute = execute
            run = asyncio.create_task(run_harness(opts))
            await started.wait()
            run.cancel()
            with self.assertRaises(asyncio.CancelledError): await run
        self.assertTrue(settled.is_set())
        self.assertEqual(executed, [])

    async def test_frozen_evaluation_uses_native_api_and_the_same_task_lifecycle(self):
        import httpx
        from tests.test_survival_eval import FrozenPolicy, rollout
        from tests.test_survival_fragments import GameDouble
        game = GameDouble()
        contract = FrozenPolicy(Mode.THINKING, game).contract
        requests = []
        task_turn = 0
        async def serve(request):
            nonlocal task_turn
            body = json.loads(request.content); requests.append(body)
            if body['model'] == 'thinking':
                turn = sum(r['model'] == 'thinking' for r in requests)
                message = (reply()['message'] if turn == 1 else
                    switch('assign', 'task', json.dumps(contract))['message'])
                return httpx.Response(200, json=response(native(message, 'thinking-'+str(turn)), reason='stop' if turn == 1 else 'tool_calls'))
            task_turn += 1
            message = native(reply(call('gather-'+str(task_turn), 'gather', {}))['message'], 'task-'+str(task_turn))
            return httpx.Response(200, json=response(message, reason='length' if task_turn == 1 else 'tool_calls'))
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            policies = {Mode.INTERRUPT: FrozenPolicy(Mode.INTERRUPT, game)}
            for mode in (Mode.TASK, Mode.THINKING):
                policies[mode] = APIPolicy(SETTINGS, env=dict(ENV, MODEL=mode.value), client=client)
            session = rollout(game, policies)
            session.c['max_turns'] = 4; session.options.max_turns = 5
            session.options.coordinate_binding = True
            ending = await session.evaluate()
        self.assertEqual(ending['reason'], 'world_turn_budget')
        self.assertEqual(game.gathers, 1)
        errors = [d['error'] for k,d in game.events if k == 'harness_generation_limit']
        self.assertEqual(errors[0]['code'], 'generation_token_limit')
        self.assertEqual(errors[0]['completion_tokens'], 42)
        self.assertIn('thinking-1', json.dumps(requests[1]['messages']))
        self.assertNotIn('thinking-1', json.dumps(requests[2]['messages']))
        self.assertIn('task-1', json.dumps(requests[3]['messages']))
        self.assertNotIn('strict', json.dumps(requests[0]['tools']))
        self.assertTrue(session.metrics()['logical_tasks'])
        samples = [d['sample'] for k,d in game.events if k == 'generation']
        self.assertTrue(all(s['backend'] == 'api' and 'prompt_ids' not in s and s['seed_supported'] is False for s in samples))

    async def test_automatic_interrupt_drains_api_and_discards_late_tools_before_local_policy(self):
        import httpx
        from harness.interrupts import combat_manager
        from tests.test_survival_eval import FrozenPolicy, rollout
        from tests.test_survival_fragments import GameDouble
        game = GameDouble()
        begun, settled = asyncio.Event(), asyncio.Event()
        contract = FrozenPolicy(Mode.THINKING, game).contract
        requests = []
        async def serve(request):
            body = json.loads(request.content); requests.append(body)
            if body['model'] == 'thinking':
                message = native(switch('assign', 'task', json.dumps(contract))['message'], 'planning')
            elif not begun.is_set():
                begun.set()
                try: await asyncio.Event().wait()
                except asyncio.CancelledError:
                    settled.set()
                    message = native(reply(call('late-old', 'gather', {}))['message'], 'discarded reasoning')
            else:
                message = native(reply(call('after-interrupt', 'gather', {}))['message'], 'resumed task')
            return httpx.Response(200, json=response(message))
        class Interrupt(FrozenPolicy):
            async def sample_async(self, *args, **kwargs):
                self.assert_drained = settled.is_set()
                return await super().sample_async(*args, **kwargs)
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            interrupt = Interrupt(Mode.INTERRUPT, game)
            policies = {Mode.INTERRUPT:interrupt}
            for mode in (Mode.TASK, Mode.THINKING):
                policies[mode] = APIPolicy(dict(SETTINGS, cancellation='client'), env=dict(ENV, MODEL=mode.value), client=client)
            session = rollout(game, policies)
            session.c['max_turns'] = 4; session.options.max_turns = 5
            manager = combat_manager(quiet_seconds=0, context=lambda:session.tasks.current)
            session.options.interrupts = manager
            async def publish():
                await begun.wait()
                manager.feed(dict(seq=1, type='hurt', monster_damage=True))
            publisher = asyncio.create_task(publish())
            await session.evaluate(); await publisher
        self.assertTrue(interrupt.assert_drained)
        self.assertEqual(session.metrics()['automatic_interrupts'], 1)
        self.assertEqual(session.metrics()['interrupt_returns'], 1)
        self.assertFalse(any(m.get('tool_call_id') == 'late-old' for r in requests for m in r['messages']))
        results = [d['result'] for k,d in game.events if k == 'harness_tool_result']
        self.assertFalse(any(r.get('call_id') == 'late-old' for r in results))
        self.assertFalse(any('discarded reasoning' in json.dumps(r['messages']) for r in requests))


class APIConfigurationTests(unittest.TestCase):
    def test_key_file_is_read_at_runtime_without_entering_options(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        settings = {k:v for k,v in SETTINGS.items() if k != 'api_key_env'}
        settings['api_key_file'] = '~/.dsapi'
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, '.dsapi').write_text(ENV['KEY']+'\n')
            with patch.dict('os.environ', HOME=directory):
                model = ChatModel(settings, ENV)
        self.assertEqual(model._headers(), {'Authorization':'Bearer '+ENV['KEY']})
        self.assertEqual(model.options, settings)
        self.assertNotIn(ENV['KEY'], json.dumps(model.options))

    def test_key_file_validation_and_sanitized_read_errors(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        settings = {k:v for k,v in SETTINGS.items() if k != 'api_key_env'}
        for invalid in (settings, dict(SETTINGS, api_key_file='key'), dict(settings, api_key_file='')):
            with self.assertRaises(ValueError): validate_model_options(invalid)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'key'
            configured = dict(settings, api_key_file=str(path))
            with patch.object(Path, 'read_text', side_effect=AssertionError('Validation must not read keys')):
                validate_model_options(configured)
            for contents in (None, b' \n', b'\xff'):
                if contents is not None: path.write_bytes(contents)
                with self.assertRaises(HarnessError) as caught: ChatModel(configured, ENV)
                self.assertEqual(caught.exception.code, 'model_not_configured')
                self.assertNotIn(str(path), str(caught.exception))
            with patch.object(Path, 'read_text', side_effect=PermissionError(ENV['KEY'])):
                with self.assertRaises(HarnessError) as caught: ChatModel(configured, ENV)
            self.assertNotIn(ENV['KEY'], str(caught.exception))
            self.assertTrue(caught.exception.__suppress_context__)

    def test_api_roles_can_leave_interrupt_on_the_existing_local_policy(self):
        settings = inference_settings(dict(backend='api', api_models=dict(task=SETTINGS, thinking=SETTINGS)))
        self.assertEqual(set(settings['api_models']), {'task', 'thinking'})
        for invalid in (dict(backend='api'), dict(backend='hf', api_models=dict(task=SETTINGS)),
                        dict(backend='api', api_models=dict(unknown=SETTINGS))):
            with self.assertRaises(ValueError): inference_settings(invalid)

    def test_invalid_provider_controls_fail_without_reading_keys(self):
        for invalid in (dict(SETTINGS, provider='unknown'), dict(SETTINGS, thinking=False),
                        dict(SETTINGS, reasoning_effort='none'), dict(SETTINGS, provider='openai')):
            with self.assertRaises(ValueError): validate_model_options(invalid)
        with self.assertRaises(HarnessError) as caught:
            ChatModel(SETTINGS, dict(ENV, KEY=''))
        self.assertEqual(caught.exception.code, 'model_not_configured')

    def test_explicit_deepseek_output_budget_keeps_local_provider_limit(self):
        validate_model_options(dict(SETTINGS, max_completion_tokens=16384))
        with self.assertRaises(ValueError):
            validate_model_options(dict(SETTINGS, max_completion_tokens=16385))
        local = {k:v for k,v in SETTINGS.items() if k not in ('provider', 'thinking', 'reasoning_effort')}
        validate_model_options(dict(local, max_completion_tokens=8192))
        with self.assertRaises(ValueError):
            validate_model_options(dict(local, max_completion_tokens=16384))

    def test_evaluation_context_budget_requires_an_explicit_valid_override(self):
        from training.survival_eval import validate_evaluation
        base = dict(seed=1, world_seeds=[1], max_run_seconds=600, episode_seconds=600, max_turns=60)
        validate_evaluation(copy.deepcopy(base))
        validate_evaluation(dict(base, max_context_chars=131072))
        for invalid in (True, 0, -1, 1000001, 131072.0, '131072'):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                validate_evaluation(dict(base, max_context_chars=invalid))

    def test_examples_validate_offline_and_keep_automatic_interrupts(self):
        from harness.config import read_config
        from tests.world_contract_fixtures import load_fresh_alternating as load_config
        from training.config import ROOT
        cli, _, _, _, _ = read_config(ROOT/'configs/harness/deepseek.json')
        evaluation = load_config(ROOT/'configs/rl/survival-deepseek-eval.json', for_evaluation=True)
        self.assertTrue(cli['interrupts']['enabled'])
        self.assertTrue(evaluation['training']['interrupts']['enabled'])
        self.assertEqual(cli['modes']['task']['model']['cancellation'], 'client')
        self.assertNotIn('provider', cli['modes']['interrupt']['model'])
        self.assertEqual(set(evaluation['evaluation']['inference']['api_models']), {'task', 'thinking'})

    @unittest.skipUnless(importlib.util.find_spec('httpx'), 'Requires the locked harness httpx dependency')
    def test_real_evaluation_loader_constructs_only_the_local_interrupt_policy(self):
        from contextlib import nullcontext
        from pathlib import Path
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch
        from tests.world_contract_fixtures import load_fresh_alternating as load_config
        from training.config import ROOT
        from training.survival_eval import evaluation_config, run
        shared = load_config(ROOT/'configs/rl/survival-deepseek-eval.json', for_evaluation=True)
        c = evaluation_config(shared, {r:entry['checkpoint'] for r,entry in shared['roles'].items()})
        def make_local(config, seed, **kwargs):
            return SimpleNamespace(config=copy.deepcopy(config), model=SimpleNamespace(parameters=lambda:[]),
                                   metadata={}, version=7)
        def make_api(options):
            env = {'DEEPSEEK_ENDPOINT':ENV['ENDPOINT'], 'DEEPSEEK_API_KEY':ENV['KEY'],
                   'AIMC_TASK_MODEL':'task', 'AIMC_THINKING_MODEL':'thinking'}
            return APIPolicy(dict(options, api_key_file=str(key_path)), env=env, client=object())
        evaluate = AsyncMock()
        with tempfile.TemporaryDirectory(dir=ROOT/'runs', prefix='offline-api-loader-') as directory:
            key_path = Path(directory)/'offline-key'
            key_path.write_text(ENV['KEY']+'\n')
            with (patch('scripts.server_control.server_lock', return_value=nullcontext(None)),
                  patch('scripts.workspace.archive_sources', return_value={}),
                  patch('scripts.workspace.source_files', return_value=[]),
                  patch('training.api_policy.APIPolicy', side_effect=make_api),
                  patch('training.survival_eval.HFPolicy', side_effect=make_local) as local,
                  patch('training.survival_eval.evaluate_worlds', evaluate)):
                manifest = run(c, Path(directory)/'evaluation')
            text = json.dumps(manifest)
        self.assertEqual(local.call_count, 1)
        self.assertEqual(local.call_args.args[0], c['interrupt_policy'])
        self.assertEqual(evaluate.await_count, 1)
        self.assertEqual(set(evaluate.call_args.args[1]), set(Mode))
        self.assertEqual(manifest['policies']['task']['backend'], 'api')
        self.assertEqual(manifest['policy_versions']['interrupt'], 7)
        self.assertNotIn(ENV['KEY'], text)


if __name__ == '__main__': unittest.main()
