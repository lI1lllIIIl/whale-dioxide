import importlib.util
from pathlib import Path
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


if __name__ == '__main__':
    unittest.main()
