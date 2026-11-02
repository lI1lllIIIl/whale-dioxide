"""Ensure the evaluator cannot mistake legal-but-wrong calls for correct actions."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_function_calls import judge, live_success
from scripts.function_call_cases import cases


def reply(name, arguments):
    return dict(tool_calls=[dict(function=dict(name=name,arguments=json.dumps(arguments)))])


class EvaluationTests(unittest.TestCase):
    def test_all_expected_calls_follow_production_registry(self):
        for case in cases():
            if case['expected']:
                with self.subTest(case=case['id']):
                    self.assertTrue(judge(reply(**case['expected']),case['expected'])['passed'])

    def test_wrong_values_are_schema_valid_but_fail_semantics(self):
        expected=dict(name='equip',arguments=dict(item='iron_sword',slot='hand'))
        result=judge(reply('equip',dict(item='iron_sword',slot='head')),expected)
        self.assertTrue(result['schema_valid']); self.assertFalse(result['passed'])

    def test_extra_parameters_and_multiple_calls_are_rejected(self):
        expected=dict(name='observe',arguments={})
        self.assertFalse(judge(reply('observe',dict(extra=1)),expected)['schema_valid'])
        self.assertFalse(judge(dict(tool_calls=reply('observe',{})['tool_calls']*2),expected)['single_call'])
        self.assertFalse(judge(dict(content='Done'),expected)['passed'])

    def test_refusal_needs_content_and_no_calls(self):
        self.assertTrue(judge(dict(content='Unsupported tool'),None)['passed'])
        self.assertFalse(judge(dict(content=''),None)['passed'])
        self.assertFalse(judge(reply('observe',{}),None)['passed'])

    def test_tool_success_does_not_prove_inventory_gain(self):
        state=dict(connected=True,inventory=dict(birch_planks=4))
        self.assertFalse(live_success('craft',state,state,dict(status='succeeded')))
        self.assertFalse(live_success('craft',state,dict(connected=False,inventory=dict(birch_planks=8)),dict(status='succeeded')))


if __name__=='__main__': unittest.main()
