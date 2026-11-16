"""Model presentation contracts; raw observations and actions remain exact."""
import copy
import json
import unittest

from harness.context import clean
from harness.presentation import compact_data, compact_messages
from harness.identifiers import ModelIdentifiers
from harness.model_coordinates import DecisionCoordinates
from training.reward_evidence import model_evidence


class PresentationTests(unittest.TestCase):
    def test_display_rounding_does_not_rewrite_a_generated_action(self):
        messages=[dict(role='user',content=json.dumps(dict(kind='observation',state=dict(
            position=dict(x=0,y=64,z=0),dimension='overworld'))))]
        message=dict(role='assistant',content=None,tool_calls=[dict(id='action',type='function',
            function=dict(name='ranged_attack_at',arguments=json.dumps(dict(weapon='bow',
                position=dict(x=1.234567,y=65.123456,z=-2.345678)))))])
        original=copy.deepcopy(message)
        action=DecisionCoordinates(messages).resolve_message(message)
        arguments=json.loads(action['tool_calls'][0]['function']['arguments'])
        self.assertEqual(arguments['position'],dict(x=1.234567,y=65.123456,z=-2.345678))
        self.assertEqual(message,original)

    def test_rounding_in_nested_contracts_preserves_raw_values_and_distinct_fields(self):
        raw = dict(health=18.333333, yaw=3.141592653589793, oxygen=20., tiny=-.00001,
            position=dict(x=1.23456, y=64., z=-2.34567), pos=[1.23456, 64., -2.34567],
            held='shield', held_item='shield', offhand=None, offhand_item=None,
            contract=json.dumps(dict(budget=dict(max_seconds=91.123456), target_position=dict(x=1.23456,z=2.34567))),
            event_id='f'*32, item_key='opaque-tool-key')
        original = copy.deepcopy(raw)
        view = compact_data(raw)
        self.assertEqual(view['position'], dict(x=1.23,y=64,z=-2.35))
        self.assertEqual((view['health'],view['yaw'],view['oxygen'],view['tiny']), (18.33,3.14,20,0))
        self.assertNotIn('pos',view); self.assertNotIn('held',view); self.assertNotIn('offhand',view)
        self.assertEqual(json.loads(view['contract'])['budget']['max_seconds'],91.12)
        self.assertEqual(view['event_id'],raw['event_id']);self.assertEqual(view['item_key'],raw['item_key'])
        self.assertEqual(raw,original)
        self.assertEqual(compact_data(view),view)
        # Separate targets and distinct held-item details carry real information.
        distinct = compact_data(dict(position=dict(x=1,y=2,z=3),pos=[4,5,6],
            held=dict(name='shield',durability=12),held_item='shield'))
        self.assertIn('pos',distinct);self.assertIn('held',distinct)

    def test_duplicate_entity_record_is_removed_without_merging_distinct_entities(self):
        first = dict(id=7,name='zombie',type='hostile',position=dict(x=1.001,y=64,z=0),attackable=True)
        second = dict(first,id=8,position=dict(x=1.002,y=64,z=0))
        raw = dict(position=dict(x=0,y=64,z=0),nearby_entities=[first,copy.deepcopy(first),second],
            nearest_hostile=dict(id=7,name='zombie',dist=1.))
        view = clean(raw)
        group = view['nearby_entities']['sectors']['E']['zombie']
        self.assertEqual(view['nearby_entities']['count'],2)
        self.assertEqual([item['id'] for item in group['nearest']],[7,8])
        self.assertEqual([item['position']['x'] for item in group['nearest']],[1,1])
        self.assertNotIn('nearest_hostile',view)
        self.assertEqual(len(raw['nearby_entities']),3)

    def test_repeated_contract_and_current_progress_are_removed_but_native_history_is_kept(self):
        contract=json.dumps(dict(subgoal='stone',budget=dict(max_seconds=20.123456)))
        assistant=dict(role='assistant',reasoning_content='native 0.123456',content=None,
            tool_calls=[dict(id='native-call',function=dict(name='navigate',arguments='{"position":{"x":1.23456,"z":0}}'))])
        messages=[dict(role='user',content=json.dumps(dict(kind='mode_entry',to='task',payload=contract))),
            assistant,dict(role='tool',tool_call_id='native-call',content='{"elapsed_ms":1.234567}'),
            dict(role='user',content=json.dumps(dict(kind='observation',state=dict(health=20,inventory={'stone':1}),
                logical_task=dict(task_id='unchanged-id',contract=contract,progress=dict(inventory={'stone':1}),
                                  seconds_remaining=19.876543))))]
        original=copy.deepcopy(messages);view=compact_messages(messages)
        current=json.loads(view[-1]['content'])['logical_task']
        self.assertNotIn('contract',current);self.assertNotIn('progress',current)
        self.assertEqual(current['seconds_remaining'],19.88)
        self.assertEqual(view[1],assistant);self.assertEqual(view[2]['tool_call_id'],'native-call')
        self.assertEqual(json.loads(view[2]['content'])['elapsed_ms'],1.23)
        self.assertEqual(messages,original)
        single=compact_messages([messages[-1]])
        self.assertIn('contract',json.loads(single[-1]['content'])['logical_task'])

    def test_reward_outcomes_are_inline_and_share_large_sections_without_losing_maps_or_identity(self):
        local_map=dict(origin=[100,64,200],radius=4,layers=[dict(dy=i,rows=['石 '*9]*9) for i in (-1,0,1)])
        position=dict(x=100.123456,y=64,z=200.123456)
        first=dict(position=position,pos=list(position.values()),health=20.12345,
            local_map=local_map,nearby_entities=[dict(id=1,name='cow',type='animal',position=dict(x=101.12345,y=64,z=200.12345))])
        second=copy.deepcopy(first);second['health']=19.12345
        owners=[dict(task_id='raw-task',assigned_by_decision_id='raw-decision',
            contract=json.dumps(dict(subgoal='stone',budget=dict(max_seconds=60))),
            environment_evidence=[],initial_observation=first,final_observation=second,
            environment_results=[])]
        request=dict(schema_version='fixture',episode_id='raw-episode-id',goal='stone',milestone_rewards={},
            available_milestones={},process_pool=.5,tasks=owners,
            thinking_decisions=[dict(decision_id='raw-decision')],process_evidence=[
                dict(evidence_id='raw-evidence-id',contribution_id='raw-contribution-id',task_id='raw-task',source='observation',
                     fact=dict(first,observed_at='a-timestamp')),
                dict(evidence_id='another-evidence',contribution_id='another-contribution',task_id='raw-task',source='observation',
                     fact=second)],raw_progress_events=[])
        original=copy.deepcopy(request);identifiers=ModelIdentifiers()
        payload=model_evidence(request, identifiers=identifiers)
        task=payload['trajectory'][0]['tasks'][0]
        evidence=task['result']['evidence']
        before,after=[item['fact'] for item in evidence]
        self.assertEqual((before['health'],after['health']),(20.12,19.12))
        self.assertNotIn('pos',before)
        self.assertEqual(before['local_map']['value'],local_map)
        self.assertEqual(before['local_map']['section_id'],after['local_map']['same_as'])
        restored=identifiers.data(evidence[0],decode=True,strict=True)
        self.assertEqual(restored['evidence_id'],'raw-evidence-id')
        self.assertEqual(restored['contribution_id'],'raw-contribution-id')
        self.assertEqual(task['content'],dict(subgoal='stone'))
        self.assertNotIn('facts',payload);self.assertNotIn('process_evidence',payload)
        self.assertEqual(request,original)
        # Identical map symbols at another origin still identify another place.
        changed=copy.deepcopy(request);changed['process_evidence'][1]['fact']['local_map']['origin'][0]=101
        distinct=model_evidence(changed)
        end=distinct['trajectory'][0]['tasks'][0]['result']['evidence'][1]['fact']
        self.assertEqual(end['local_map']['origin'][0],101)


if __name__ == '__main__': unittest.main()
