import importlib.util
import asyncio
from pathlib import Path
import threading
import time
import unittest

spec = importlib.util.spec_from_file_location('local_model_server', Path(__file__).resolve().parents[1] / 'scripts/local_model_server.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class NativeToolParsing(unittest.TestCase):
    def test_chat_eos_preserves_qwen3_and_adds_qwen35_turn_end(self):
        self.assertEqual(module.eos_ids([151645, 151643], 151645, 151645), [151645, 151643])
        self.assertEqual(module.eos_ids(248044, 248046, 248046), [248044, 248046])

    def test_qwen3(self):
        result = module.parse_tools('<tool_call>{"name":"observe","arguments":{}}</tool_call>', 'qwen3', [])
        self.assertEqual(result['tool_calls'][0]['function']['name'], 'observe')

    def test_qwen35_typed_parameters(self):
        tools = [{'function': {'name': 'craft', 'parameters': {'properties': {
            'item': {'type': 'string'}, 'count': {'type': 'integer'},
            'table_position': {'type': ['object', 'null']}}}}}]
        result = module.parse_tools('<tool_call><function=craft><parameter=item>oak_planks</parameter>'
            '<parameter=count>4</parameter><parameter=table_position>null</parameter></function></tool_call>', 'qwen35', tools)
        self.assertEqual(__import__('json').loads(result['tool_calls'][0]['function']['arguments']),
                         {'item': 'oak_planks', 'count': 4, 'table_position': None})


    def test_model_label_must_match_registered_family_and_revision(self):
        with self.assertRaisesRegex(ValueError, 'identity'):
            module.verify_model('Qwen/Qwen3.5-0.8B', 'unregistered', 'qwen35', Path('/tmp/unregistered'))

    def test_modified_registered_weight_is_rejected_before_gpu_load(self):
        import json
        import tempfile
        catalogue = json.loads((Path(__file__).resolve().parents[1] / 'environments/training-models.json').read_text())
        model = next(entry for entry in catalogue['models'] if entry['id'] == 'Qwen/Qwen3.5-0.8B')
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / model['revision']
            directory.mkdir()
            for name in model['weight_sha256']:
                (directory / name).write_bytes(b'not the pinned checkpoint')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                module.verify_model(model['id'], model['revision'], model['family'], directory)

    def test_incomplete_call_is_not_repaired(self):
        with self.assertRaises(ValueError):
            module.parse_tools('<tool_call>{"name":"observe"', 'qwen3', [])

    def test_qwen35_native_template_none(self):
        tools = [{'function': {'name': 'craft', 'parameters': {'properties': {
            'table_position': {'type': ['object', 'null']}}}}}]
        result = module.parse_tools('<tool_call><function=craft><parameter=table_position>\nNone\n'
            '</parameter></function></tool_call>', 'qwen35', tools)
        self.assertEqual(__import__('json').loads(result['tool_calls'][0]['function']['arguments']),
                         {'table_position': None})

    def test_duplicate_parameter_is_rejected(self):
        with self.assertRaises(ValueError):
            module.parse_tools('<tool_call><function=x><parameter=a>1</parameter>'
                '<parameter=a>2</parameter></function></tool_call>', 'qwen35', [])


@unittest.skipUnless(importlib.util.find_spec('httpx'), 'HTTP transport dependency unavailable')
class GenerationCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_repeated_client_cancel_waits_for_server_cleanup(self):
        from harness.model import ChatModel
        begun, cancelling, release, ended = (threading.Event() for _ in range(4))
        def complete(body, cancelled):
            begun.set()
            if not cancelled.wait(2): raise AssertionError('Cancellation did not reach the server')
            cancelling.set()
            if not release.wait(2): raise AssertionError('Cleanup was not released')
            ended.set()
            return dict(choices=[dict(message=dict(role='assistant', content='cancelled'))])
        server = module.create_server(('127.0.0.1', 0), complete, lambda seed: None,
                                      dict(model='test'), lambda event: None)
        thread = threading.Thread(target=server.serve_forever); thread.start()
        model = ChatModel(dict(endpoint_env='E', model_env='M', api_key_env='K', timeout_ms=3000,
            max_completion_tokens=64), dict(E='http://127.0.0.1:'+str(server.server_port)+'/v1/chat/completions', M='test'))
        operation = None
        try:
            await model.prepare_cancellation()
            operation = asyncio.create_task(model.complete([dict(role='user', content='gather')], []))
            for _ in range(2000):
                if begun.is_set(): break
                await asyncio.sleep(.001)
            self.assertTrue(begun.is_set()); operation.cancel()
            for _ in range(2000):
                if cancelling.is_set(): break
                await asyncio.sleep(.001)
            self.assertTrue(cancelling.is_set()); operation.cancel()
            await asyncio.sleep(.01)
            self.assertFalse(operation.done())
            release.set()
            with self.assertRaises(asyncio.CancelledError): await operation
            self.assertTrue(ended.is_set())
        finally:
            release.set()
            if operation is not None and not operation.done():
                operation.cancel()
                try: await operation
                except asyncio.CancelledError: pass
            await model.close()
            await asyncio.to_thread(server.shutdown)
            await asyncio.to_thread(server.server_close)
            thread.join()

    async def test_native_http_cancellation_stops_generation_before_interrupt_handoff(self):
        from harness.model import ChatModel
        from harness.runner import Mode, run_harness
        from harness.interrupts import combat_manager
        from tests.test_harness import options, reply, switch
        begun, ended = threading.Event(), threading.Event()
        active, overlap, task_calls = 0, [], 0
        def complete(body, cancelled):
            nonlocal active, task_calls
            if active: overlap.append(True)
            active += 1
            try:
                mode = body['messages'][0]['content'].split('-')[0]
                if mode == 'task':
                    task_calls += 1
                    if task_calls == 1:
                        begun.set()
                        if not cancelled.wait(2): raise AssertionError('Server generation was not cancelled')
                        time.sleep(.02)  # Cancellation acknowledgement must wait for cleanup.
                        ended.set()
                    answer = reply()
                else:
                    if not ended.is_set(): raise AssertionError('Interrupt arrived before old generation stopped')
                    answer = switch('return', 'task')
                return dict(model='test', choices=[dict(message=answer['message'])])
            finally: active -= 1
        server = module.create_server(('127.0.0.1', 0), complete, lambda seed: None,
                                      dict(model='test'), lambda event: None)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        endpoint = 'http://127.0.0.1:'+str(server.server_port)+'/v1/chat/completions'
        models = {mode: ChatModel(dict(endpoint_env='E', model_env='M', api_key_env='K',
            timeout_ms=3000, max_completion_tokens=64), dict(E=endpoint, M='test')) for mode in Mode}
        config = options(**{mode.value: model for mode, model in models.items()})
        config.interrupts = combat_manager(quiet_seconds=0)
        async def publish():
            while not begun.is_set(): await asyncio.sleep(.001)
            config.interrupts.feed(dict(seq=1, type='hurt', monster_damage=True))
        publisher = asyncio.create_task(publish())
        try:
            result = await run_harness(config, 'gather')
            await publisher
            self.assertEqual(result['switches'], 2)
            self.assertTrue(ended.is_set()); self.assertEqual(overlap, [])
            self.assertEqual(task_calls, 2)
            # The ordinary Chat Completions interface still works without the
            # optional managed-cancellation handshake.
            plain = ChatModel(models[Mode.TASK].options, dict(E=endpoint, M='test'))
            try: self.assertEqual((await plain.complete([dict(role='system', content='task-private-prompt')], []))['message']['content'], 'finished')
            finally: await plain.close()
        finally:
            publisher.cancel()
            try: await publisher
            except asyncio.CancelledError: pass
            for model in models.values(): await model.close()
            await asyncio.to_thread(server.shutdown)
            await asyncio.to_thread(server.server_close)
            thread.join()


if __name__ == '__main__':
    unittest.main()
