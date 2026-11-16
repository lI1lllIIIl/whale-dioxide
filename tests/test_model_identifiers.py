"""Model aliases round-trip real references without changing action targets."""
import copy
import json
import unittest

from harness.identifiers import ModelIdentifiers
from harness.model_coordinates import DecisionCoordinates, WorldCoordinateModel
from harness.runner import HarnessState


def observation(task_id):
    return [dict(role='user', content=json.dumps(dict(kind='observation',
        state=dict(position=dict(x=0, y=64, z=0), dimension='overworld'),
        logical_task=dict(task_id=task_id))))]


class ModelIdentifierTests(unittest.TestCase):
    def test_world_references_survive_history_eviction_mode_changes_and_snapshot_restore(self):
        runtime = HarnessState()
        first, second = 'a'*32, 'b'*32
        for raw, mode, expected in [(first, 'task', 't1'), (second, 'thinking', 't2'),
                                    (first, 'interrupt', 't1')]:
            raw_messages = observation(raw)
            rendered = DecisionCoordinates(raw_messages, mode, identifiers=runtime.identifiers).messages()
            self.assertEqual(json.loads(rendered[0]['content'])['logical_task']['task_id'], expected)
            self.assertEqual(raw_messages, observation(raw))
            runtime = HarnessState.restore(runtime.snapshot())
        # A raw ID which resembles an earlier alias still identifies a new task.
        self.assertEqual(runtime.identifiers.data(dict(task_id='t1')), dict(task_id='t3'))
        self.assertEqual(runtime.identifiers.data(dict(task_ids=['t3', 't1']), decode=True),
                         dict(task_ids=['t1', first]))

    def test_nested_references_and_native_call_pairing_preserve_entity_keys_and_reasoning(self):
        identifiers = ModelIdentifiers()
        raw_id, call_id = 'a'*32, 'b'*32
        contract = dict(task_id=raw_id, entity_id=17, item_key='opaque-item-key',
                        position=dict(x=1.234567, y=64, z=0))
        messages = [dict(role='assistant', content='native content', reasoning_content='native reasoning',
            tool_calls=[dict(id=call_id, function=dict(name='switch_mode',
                arguments=json.dumps(dict(mode='thinking', payload=json.dumps(contract)))))]),
            dict(role='tool', tool_call_id=call_id, content=json.dumps(dict(call_id=call_id,
                data=dict(result=dict(task_id=raw_id, entity_id=17, item_key='opaque-item-key')))))]
        original = copy.deepcopy(messages)
        rendered = identifiers.messages(messages)
        self.assertNotIn(raw_id, json.dumps(rendered)); self.assertNotIn(call_id, json.dumps(rendered))
        self.assertEqual(rendered[0]['tool_calls'][0]['id'], rendered[1]['tool_call_id'])
        self.assertEqual(json.loads(rendered[1]['content'])['call_id'], rendered[1]['tool_call_id'])
        self.assertEqual(rendered[0]['reasoning_content'], messages[0]['reasoning_content'])
        self.assertEqual(rendered[0]['content'], messages[0]['content'])
        nested = json.loads(json.loads(rendered[0]['tool_calls'][0]['function']['arguments'])['payload'])
        self.assertEqual(nested['task_id'], 't1')
        self.assertEqual(nested['entity_id'], 17); self.assertEqual(nested['item_key'], 'opaque-item-key')
        self.assertEqual(nested['position']['x'], 1.234567)
        restored = identifiers.resolve_message(rendered[0])
        returned = json.loads(json.loads(restored['tool_calls'][0]['function']['arguments'])['payload'])
        self.assertEqual(returned, contract)
        self.assertEqual(messages, original)

    def test_reward_identifiers_are_bijective_and_unknown_aliases_are_rejected(self):
        identifiers = ModelIdentifiers()
        raw = dict(episode_id='a'*32, task_id='b'*32, decision_id='b'*32,
            facts={'fact-'+'c'*64: dict(entity_id=27)},
            evidence_ids=['d'*32, 'e'*32], contribution_id='recorded-fact:'+'f'*64,
            fact_id='fact-'+'c'*64)
        rendered = identifiers.data(raw)
        self.assertEqual(rendered['task_id'], 't1'); self.assertEqual(rendered['decision_id'], 'd1')
        self.assertIn(rendered['fact_id'], rendered['facts'])
        self.assertEqual(identifiers.data(rendered, decode=True, strict=True), raw)
        with self.assertRaisesRegex(ValueError, 'Unknown model identifier'):
            identifiers.data(dict(evidence_id='e999'), decode=True, strict=True)
        other = ModelIdentifiers()
        with self.assertRaisesRegex(ValueError, 'Unknown model identifier'):
            other.data(dict(episode_id=rendered['episode_id']), decode=True, strict=True)


class NativeModelIdentifierTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_model_receives_short_ids_and_dispatch_restores_nested_handoff(self):
        test = self
        task_id = 'a'*32
        class Native:
            async def complete(self, messages, tools):
                task = json.loads(messages[-1]['content'])['logical_task']['task_id']
                test.assertEqual(task, 't1'); test.assertNotIn(task_id, json.dumps(messages))
                return dict(message=dict(role='assistant', content=None,
                    tool_calls=[dict(id='new-native-call', function=dict(name='switch_mode',
                        arguments=json.dumps(dict(mode='thinking', payload=json.dumps(dict(task_id=task))))))]))
        model = WorldCoordinateModel(Native(), mode='task', log=lambda *_: None)
        result = await model.complete(observation(task_id), [])
        call = result['message']['tool_calls'][0]
        self.assertEqual(call['id'], 'new-native-call')
        self.assertEqual(json.loads(json.loads(call['function']['arguments'])['payload'])['task_id'], task_id)


if __name__ == '__main__': unittest.main()
