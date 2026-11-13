"""Offline checks for the task harness used with trained HF policies."""
import asyncio
import json
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.trained import read_config, run_task
from training.config import read_config as read_training_config
from training.cli import validate as validate_training


ROOT = Path(__file__).resolve().parents[1]
SPECS = [{'type': 'function', 'function': {'name': 'observe', 'description': 'Read',
          'parameters': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}},
         {'type': 'function', 'function': {'name': 'switch_mode', 'description': 'Switch',
          'parameters': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}}]


def sample(message, *, parse_error=None, eos_reached=True):
    return {'messages': [{'role': 'system', 'content': 'policy'}, {'role': 'user', 'content': 'goal'}],
            'sample': {'message': message, 'parse_error': parse_error, 'eos_reached': eos_reached}}


def call(identifier, name, arguments):
    return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': identifier, 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments)}}]}


class GameDouble:
    def __init__(self):
        self.actions = []

    async def observe(self):
        return {'health': 20, 'actions': len(self.actions)}

    async def execute(self, invocation, arguments):
        self.actions.append((invocation['function']['name'], arguments))
        return {'call_id': invocation['id'], 'tool': invocation['function']['name'], 'status': 'succeeded'}


class TrainedHarnessTests(unittest.IsolatedAsyncioTestCase):
    async def drive(self, answers, max_turns=5):
        game = GameDouble()
        policy = SimpleNamespace(config={'history_turns': 3})
        recorded = []
        decisions = iter(answers)
        with patch('harness.trained.sample_decision', side_effect=lambda *args, **kwargs: next(decisions)):
            result = await run_task(policy, game, 'read state', SPECS, seed=101, max_turns=max_turns,
                                    deadline=time.monotonic()+10, log=lambda kind, data: recorded.append((kind, data)))
        return result, game, recorded

    async def test_tool_then_final_response(self):
        result, game, events = await self.drive([sample(call('one', 'observe', {})),
            sample({'role': 'assistant', 'content': 'Done'})])
        self.assertEqual(result['reason'], 'model_finished')
        self.assertEqual(result['final_observation']['actions'], 1)
        self.assertEqual(game.actions, [('observe', {})])
        self.assertEqual([kind for kind, _ in events], ['model_decision', 'tool_result', 'model_decision'])

    async def test_thinking_request_is_terminal_and_never_executes(self):
        result, game, _ = await self.drive([sample(call('one', 'switch_mode', {'mode': 'thinking', 'payload': 'Need a plan'}))])
        self.assertEqual(result['reason'], 'thinking_requested')
        self.assertEqual(result['payload'], 'Need a plan')
        self.assertEqual(game.actions, [])

    async def test_parse_error_and_duplicate_call_do_not_execute(self):
        malformed = sample({'role': 'assistant', 'content': '<tool_call>'}, parse_error='Incomplete native tool call')
        result, game, events = await self.drive([malformed, sample(call('same', 'observe', {})),
            sample(call('same', 'observe', {}))], max_turns=3)
        self.assertEqual(result['reason'], 'turn_budget')
        self.assertEqual(game.actions, [('observe', {})])
        self.assertEqual(events[-1][1]['result']['error']['code'], 'duplicate_call_id')

    async def test_multiple_calls_are_rejected_as_a_complete_batch(self):
        reply = call('first', 'observe', {})
        reply['tool_calls'].extend(call('second', 'observe', {})['tool_calls'])
        result, game, _ = await self.drive([sample(reply)], max_turns=1)
        self.assertEqual(result['reason'], 'turn_budget')
        self.assertEqual(game.actions, [])

    async def test_safety_is_rechecked_after_model_decision_before_action(self):
        from harness.overworld import safety_reason
        class ChangingGame(GameDouble):
            def __init__(self):
                super().__init__()
                self.reads = 0

            async def observe(self):
                self.reads += 1
                return {'connected': True, 'dimension': 'overworld',
                        'position': {'x': 0, 'y': 70, 'z': 0}, 'health': 20 if self.reads == 1 else 5,
                        'food': 20, 'inventory': {}, 'nearby_entities': []}
        game = ChangingGame()
        policy = SimpleNamespace(config={'history_turns': 3})
        with patch('harness.trained.sample_decision', return_value=sample(call('one', 'observe', {}))):
            result = await run_task(policy, game, 'read state', SPECS, seed=101, max_turns=2,
                                    deadline=time.monotonic()+10, log=lambda *_: None,
                                    stop_check=safety_reason)
        self.assertEqual(result['reason'], 'safety_low_health')
        self.assertEqual(game.actions, [])

    async def test_async_stop_check_stops_before_a_second_model_decision(self):
        game = GameDouble()
        policy = SimpleNamespace(config={'history_turns': 3})
        decisions = 0
        async def stop_check(_state):
            return 'in_water' if game.actions else None
        def decide(*_args, **_kwargs):
            nonlocal decisions
            decisions += 1
            return sample(call('one', 'observe', {}))
        with patch('harness.trained.sample_decision', side_effect=decide):
            result = await run_task(policy, game, 'read state', SPECS, seed=101, max_turns=3,
                                    deadline=time.monotonic()+10, log=lambda *_: None,
                                    stop_check=stop_check)
        self.assertEqual(result['reason'], 'safety_in_water')
        self.assertEqual(decisions, 1)


class TrainedConfigTests(unittest.TestCase):
    def test_standard_http_tools_have_a_distinct_checkpoint_interface(self):
        config, _, _, policy, specs, contract = read_config(ROOT/'configs/harness/trained-task.json')
        self.assertEqual(policy['model'], 'Qwen/Qwen3.5-4B')
        self.assertEqual(config['max_turns'], 24)
        training = read_training_config(ROOT/'configs/rl/eval-stage1-qwen35.json')
        self.assertNotEqual(contract['sha256'], validate_training(training)['sha256'])
        tools = {spec['function']['name']: spec['function'] for spec in specs}
        self.assertNotIn('equip_inventory_item', tools)
        self.assertEqual(tools['attack_entity']['parameters']['required'], ['entity_id'])
        self.assertEqual(specs[-1]['function']['name'], 'switch_mode')


if __name__ == '__main__':
    unittest.main()
