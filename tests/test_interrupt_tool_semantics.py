import json
import unittest

from harness.game_tools import TOOLS
from harness.runner import SWITCH_TOOL
from scripts.experiments.interrupt_tool_semantics import inspect, summarize


class ToolSemanticDiagnostics(unittest.TestCase):
    def classify(self, name, args):
        state = dict(position=dict(x=.5, y=100, z=.5), inventory=dict(stone_sword=1),
                     nearby_entities=[dict(id=3, name='zombie', type='hostile', dist=4)])
        message = dict(role='assistant', content=None, tool_calls=[dict(
            function=dict(name=name, arguments=json.dumps(args)))])
        return inspect(message, TOOLS+[SWITCH_TOOL], state)

    def test_schema_errors_are_distinct_from_tactical_flags(self):
        for name, args in [('navigate',dict(x=3,z=4)), ('equip',dict(item='stone_sword',slot='36'))]:
            r=self.classify(name,args)
            self.assertFalse(r['contract_valid'])
            self.assertTrue(r['known_tool'])
        short=self.classify('attack_entity',dict(entity_id=3,timeout=100))
        self.assertTrue(short['contract_valid'])
        self.assertIn('timeout_under_one_second',short['diagnostic_flags'])
        far=self.classify('navigate',dict(position=dict(x=900000,z=0)))
        self.assertTrue(far['contract_valid'])
        self.assertIn('destination_over_128_blocks',far['diagnostic_flags'])

    def test_unavailable_tools_and_equipment(self):
        self.assertFalse(self.classify('occupy',{})['known_tool'])
        ranged=self.classify('ranged_attack',dict(entity_id=3,weapon='bow'))
        self.assertTrue(ranged['contract_valid'])
        self.assertEqual(ranged['precondition_errors'],['weapon_not_owned'])
        self.assertFalse(ranged['valid_game_action'])

    def test_unknown_function_is_reported_even_if_its_parameters_cannot_parse(self):
        raw='<tool_call>\n<function=note_get>\n<parameter=key>objective_list</parameter>\n</function>\n</tool_call>'
        row=inspect(dict(content=raw),TOOLS+[SWITCH_TOOL],{},'Expecting value',raw)
        self.assertEqual(row['unavailable_raw_tools'],['note_get'])
        row.update(condition='compact',eos_reached=True,completion_tokens=20,seconds=1)
        summary=summarize([row])['compact']
        self.assertEqual(summary['unknown_tool_responses'],1)
        self.assertEqual(summary['parser_error_responses'],1)

    def test_exit_can_be_schema_valid_without_being_game_action(self):
        r=self.classify('switch_mode',dict(mode='task',payload=None))
        self.assertTrue(r['contract_valid'])
        self.assertFalse(r['valid_game_action'])
        self.assertIn('exit_with_hostile_within_8_blocks',r['diagnostic_flags'])
        self.assertFalse(self.classify('switch_mode',dict(mode='task',payload=42))['contract_valid'])

    def test_arrival_tolerance_and_vertical_goal(self):
        r=self.classify('navigate',dict(position=dict(x=.5,z=.5),range=1))
        self.assertIn('goal_already_within_arrival_range',r['diagnostic_flags'])
        r=self.classify('navigate',dict(position=dict(x=.5,y=104,z=.5),range=1))
        self.assertNotIn('goal_already_within_arrival_range',r['diagnostic_flags'])

    def test_summary_does_not_count_switches_as_improved_game_actions(self):
        row=self.classify('switch_mode',dict(mode='task',payload='Safe'))
        row.update(condition='compact',eos_reached=True,completion_tokens=10,seconds=.5)
        summary=summarize([row])['compact']
        self.assertEqual(summary['contract_valid'],1)
        self.assertEqual(summary['valid_game_actions'],0)
        self.assertEqual(summary['exits'],1)


if __name__=='__main__':
    unittest.main()
