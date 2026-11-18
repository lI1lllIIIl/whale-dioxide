"""Context regressions using saved-feedback-shaped fixtures, without model/game execution."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from harness.context import ContextMemory, clean
from training.interface import sample_decision
from training.policy import ContextBudgetError

POSITION={'x':1,'y':100,'z':2}
KEY='1234567890123456'

def container(count=1, tool='inspect_container', key=KEY):
    return {'tool':tool,'status':'succeeded','data':{'result':{'position':POSITION,'slot_count':27,
        'slots':[{'slot':0,'item':{'name':'iron_ingot','count':count,'item_key':key,'durability':None}},
                 {'slot':1,'item':None}]}}}

class MemoryTests(unittest.TestCase):
    def test_large_collection_warning_list_retains_each_hazard_in_compact_memory(self):
        warnings = [dict(message='Adjacent lava', position=dict(x=x,y=65,z=0)) for x in range(32)]
        warnings.append(dict(message='Unsupported gravel can fall', position=POSITION))
        memory = ContextMemory()
        memory.record(dict(tool='collect_blocks', status='failed',
                           error=dict(code='insufficient_drops', details=dict(warnings=warnings))))
        summary = next(memory.views())['past_failures'][0]['error']['details']
        self.assertEqual(summary['warnings'], [warnings[0], warnings[-1]])
        self.assertEqual(summary['other_warning_locations'],31)

    def test_container_fact_survives_history_eviction_and_is_replaced_after_transfer(self):
        memory=ContextMemory(); memory.record(container())
        for i in range(20): memory.record({'tool':'inspect_inventory','status':'succeeded'}, {})
        latest=list(memory.views())[0]['containers'][0]
        self.assertEqual(latest['slots'][0]['item']['item_key'],KEY)
        self.assertEqual(len(latest['slots']),1)
        memory.record(container(2,'transfer_container_item'))
        self.assertEqual(list(memory.views())[0]['containers'][0]['slots'][0]['item']['count'],2)
        self.assertEqual(len(memory.containers),1)

    def test_unknown_mutation_stale_keys_mode_return_and_dimension_invalidate_facts(self):
        for invalidate in ['failure','return','dimension','dig_block','smelt']:
            memory=ContextMemory();memory.observe({'dimension':'overworld'})
            fact=container()
            if invalidate=='smelt':
                fact['data']['result']={'position':POSITION,'window':'furnace','sections':dict(input=[],fuel=[],output=[])}
            memory.record(fact)
            if invalidate=='failure':
                memory.record({'tool':'transfer_container_item','status':'failed','error':{'code':'partial_transfer'}},{'position':POSITION})
            elif invalidate=='return':memory.invalidate('mode_reentry')
            elif invalidate in ('dig_block','smelt'):
                memory.record({'tool':invalidate,'status':'succeeded','data':{'result':{}}},
                              {'furnace_position' if invalidate=='smelt' else 'position':POSITION})
            else:memory.observe({'dimension':'nether'})
            text=json.dumps(list(memory.views())[0])
            self.assertNotIn(KEY,text)
            if memory.containers:
                latest=next(iter(memory.containers.values()))
                self.assertTrue(latest['requires_inspection'])
                self.assertNotIn('sections',latest)
        memory.record(container());self.assertIn(KEY,json.dumps(list(memory.views())[0]))

    def test_facts_have_priority_over_old_messages_and_omissions_are_explicit(self):
        memory=ContextMemory();memory.record(container())
        for i in range(20):
            memory.record({'tool':'craft','status':'failed','error':{'code':'missing_requirements'}},{'item':str(i)})
        received=[]
        def encode(messages, tools):
            payload=json.loads(messages[-1]['content'])
            if len(messages)>2 or 'past_failures' in payload.get('memory',{}): raise ContextBudgetError('fixture budget')
            received.append(payload);return [1]
        policy=SimpleNamespace(config={'history_turns':3},encode=encode,
            sample=lambda *a,**k:{'message':{'role':'assistant','content':'done'}})
        sample_decision(policy,'goal',{'health':20},[],0,history=[[{'role':'assistant','content':'old'}]],memory=memory)
        self.assertEqual(received[0]['memory']['containers'][0]['slots'][0]['item']['item_key'],KEY)
        self.assertGreater(received[0]['memory']['omitted_for_budget']['failures'],0)
        self.assertEqual(len(memory.failures),8)

    def test_runtime_noise_and_random_history_call_ids_do_not_change_policy_input(self):
        requests=[]
        policy=SimpleNamespace(config={'history_turns':3},encode=lambda m,t:requests.append(copy.deepcopy(m)) or [1],
            sample=lambda *a,**k:{'message':{'role':'assistant','content':'done'}})
        for identity,stamp in [('random-a','yesterday'),('random-b','today')]:
            history=[[{'role':'assistant','content':None,'tool_calls':[{'id':identity,'type':'function',
                'function':{'name':'observe','arguments':'{}'}}]},
                {'role':'tool','tool_call_id':identity,'content':json.dumps({'call_id':identity,'tool':'observe',
                    'status':'succeeded','started_at':stamp,'elapsed_ms':42,'data':{'result':{}}})}]]
            sample_decision(policy,'goal',{'health':20,'tick':42,'observed_at':stamp},[],0,history=history)
        self.assertEqual(requests[0],requests[1])
        self.assertEqual(requests[0][1]['tool_calls'][0]['id'],requests[0][2]['tool_call_id'])

if __name__=='__main__':unittest.main()
