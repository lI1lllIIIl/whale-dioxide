"""Offline contract tests; the policy doubles below do not run actual inference."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.config import read_config, read_policy
from training.interface import INSTRUCTIONS, interface_manifest, model_tools, sample_decision
from training.policy import ContextBudgetError
from training.rollout import collect_episode
from scripts.evaluate_function_calls import generate
from tests.world_contract_fixtures import load_fresh_survival


class RecordingPolicy:
    def __init__(self):
        self.config=read_policy('configs/policy/qwen35.json'); self.version=0; self.received=[]
    def encode(self,messages,tools):
        self.received.append(copy.deepcopy((messages,tools)))
        return [1,2]
    def sample(self,prompt_ids,tools,seed,reference=False,max_time=110):
        self.sample_options=(seed,reference,max_time)
        return dict(policy_version=0,prompt_ids=prompt_ids,completion_ids=[3],completion_mask=[1],
                    old_logprobs=[-.5],reference_logprobs=None,raw='test-only native output',
                    message={'role':'assistant','content':None,'tool_calls':[{'id':'test-call','type':'function',
                        'function':{'name':'observe','arguments':'{}'}}]},
                    parse_error=None,sampling_seed=seed,eos_reached=True,inference_seconds=.01)


class PolicyInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.tools=json.loads(subprocess.check_output(['node','scripts/tool_contract.ts','spec'],cwd=ROOT,text=True))

    def test_evaluation_and_rollout_send_identical_policy_inputs(self):
        state={'health':20}; goal='Read the latest bot state.'
        evaluation=RecordingPolicy(); training=RecordingPolicy()
        evaluated=generate(evaluation,self.tools,goal,state,101)
        transition=dict(reason='goal_satisfied',observation=state,reward=1.,terminated=True,
                        truncated=False,success=True,tool_result={'status':'succeeded'})
        initial=dict(episode_id='e',fixture_id='f',fixture_sha256='hash',split='train',
                     task={'goal':goal},observation=state,tools=[x['function'] for x in self.tools])
        env=SimpleNamespace(reset=lambda *args:initial,step=lambda *args:transition)
        episode=collect_episode(env,training,'task','train',101,time.monotonic()+300)
        self.assertEqual(evaluation.received,training.received)
        self.assertEqual(json.loads(evaluated['request']['messages'][-1]['content']),{'goal':goal,'state':state})
        self.assertEqual(evaluated['sample'],episode['steps'][0]['sample'])
        self.assertEqual(evaluation.sample_options,training.sample_options)
        self.assertEqual(episode['interface_sha256'],interface_manifest(evaluation.config,self.tools)['sha256'])

    def test_legacy_configs_use_their_role_and_precision_profiles(self):
        profiles={name:read_policy(f'configs/policy/{name}.json')
                  for name in ('qwen35','qwen35-bf16','qwen35-thinking')}
        # read_config checks adapter file existence. Supply an isolated fixture;
        # profile validation must not depend on a historical training run.
        with tempfile.TemporaryDirectory(prefix='.test-policy-profile-',dir=ROOT) as temporary:
            fixture=Path(temporary); adapter=fixture/'adapter'; adapter.mkdir()
            (adapter/'adapter_model.safetensors').write_bytes(b'offline existence fixture')
            (fixture/'checkpoint.json').write_text('{}')
            for path in sorted((ROOT/'configs/rl').glob('*.json')):
                if not path.name.startswith(('train-','eval-')):
                    continue
                source=json.loads(path.read_text())
                if source.get('role') == 'survival-thinking':
                    continue  # Validated by the survival entrypoint below.
                with self.subTest(config=path.name):
                    self.assertIn(source.get('role'),(None,'thinking'))
                    profile='qwen35'
                    if source.get('role') == 'thinking':
                        profile='qwen35-thinking'
                        source['task_adapter']=str(adapter.relative_to(ROOT))
                        selected=fixture/'thinking.json'
                        selected.write_text(json.dumps(source))
                    else:
                        selected=path
                        if path.name == 'train-qwen35-bf16.json': profile='qwen35-bf16'
                    config=read_config(selected)
                    self.assertEqual(config['policy'],profiles[profile])
                    if source.get('role') == 'thinking':
                        self.assertEqual(config['task_policy'],profiles['qwen35'])
        for name,quantization,tokens in [('qwen35','nf4',512),('qwen35-bf16','none',512),
                                        ('qwen35-thinking','nf4',1024)]:
            with self.subTest(profile=name):
                policy=profiles[name]
                self.assertEqual((policy['quantization'],policy['max_context_tokens'],policy['max_new_tokens']),
                                 (quantization,8192,tokens))
                self.assertEqual((policy['temperature'],policy['top_p'],policy['top_k']),(1.,1.,0))

    def test_survival_config_uses_the_survival_parser_and_thinking_profile(self):
        config=load_fresh_survival(ROOT/'configs/rl/train-survival-thinking-ppo-qwen35.json')
        self.assertEqual(config['role'],'survival-thinking')
        self.assertEqual(config['policy'],read_policy('configs/policy/qwen35-thinking.json'))
        self.assertEqual(config['task_policy'],read_policy('configs/policy/qwen35.json'))
        self.assertEqual(config['algorithm']['name'],'ppo')

    def test_fingerprint_detects_prompt_tools_or_policy_changes(self):
        config=read_policy('configs/policy/qwen35.json')
        original=interface_manifest(config,self.tools)['sha256']
        changed=copy.deepcopy(self.tools); changed[0]['function']['description']+=' changed'
        self.assertNotEqual(original,interface_manifest(config,changed)['sha256'])
        changed=copy.deepcopy(config); changed['max_new_tokens']=256
        self.assertNotEqual(original,interface_manifest(changed,self.tools)['sha256'])
        from unittest.mock import patch
        with patch('training.interface.INSTRUCTIONS',INSTRUCTIONS+' changed'):
            self.assertNotEqual(original,interface_manifest(config,self.tools)['sha256'])
        policy=RecordingPolicy(); policy.metadata={'checkpoint_interface_sha256':'wrong'}
        with self.assertRaisesRegex(ValueError,'Checkpoint'): sample_decision(policy,'goal',{},self.tools,1)
        self.assertFalse(policy.received)

    def test_context_trimming_preserves_complete_history_turns(self):
        policy=RecordingPolicy(); encode=policy.encode
        def bounded(messages,tools):
            if len(messages)>4: raise ContextBudgetError('test budget')
            return encode(messages,tools)
        policy.encode=bounded
        history=[[{'role':'assistant','content':'old'},{'role':'tool','content':'old result'}],
                 [{'role':'assistant','content':'new'},{'role':'tool','content':'new result'}]]
        decision=sample_decision(policy,'goal',{},self.tools,1,history=history)
        self.assertEqual(decision['messages'][1:3],history[1])
        self.assertEqual(history[0][0]['content'],'old')
        self.assertEqual(model_tools(self.tools),model_tools(model_tools(self.tools)))

    def test_validate_does_not_load_torch_or_create_run_directory(self):
        code="""import sys
from unittest.mock import patch
from scripts.evaluate_function_calls import main
with patch('sys.argv',['evaluate','--model','qwen35','--validate']), patch('scripts.evaluate_function_calls.HFPolicy',side_effect=AssertionError('model loaded')):
    main()
assert 'torch' not in sys.modules
"""
        result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,check=True)
        self.assertFalse(json.loads(result.stdout)['model_loaded'])
        self.assertEqual(INSTRUCTIONS,(ROOT/'configs/policy/system-prompt.txt').read_text().strip())

    def test_repeated_observation_is_removed_but_container_keys_are_retained(self):
        policy=RecordingPolicy()
        previous={'role':'user','content':json.dumps({'goal':'test','state':{'large_inventory':'x'*1000}})}
        feedback={'role':'tool','tool_call_id':'container','content':json.dumps({'tool':'inspect_container','status':'succeeded',
            'data':{'before':{'large_inventory':'x'*1000},'after':{'large_inventory':'x'*1000},
                    'result':{'slots':[{'slot':0,'item':{'item_key':'1234567890123456'}}]}}})}
        assistant={'role':'assistant','content':'explanation '*500,'tool_calls':[{'id':'container','function':{'name':'inspect_container','arguments':'{}'}}]}
        decision=sample_decision(policy,'test',{'health':20},self.tools,0,history=[[previous,assistant,feedback]])
        self.assertEqual(json.loads(decision['messages'][1]['content']),{'goal':'test'})
        self.assertIsNone(decision['messages'][2]['content'])
        data=json.loads(decision['messages'][3]['content'])['data']
        self.assertNotIn('before',data);self.assertNotIn('after',data)
        self.assertEqual(data['result']['slots'][0]['item']['item_key'],'1234567890123456')
        self.assertIn('state',json.loads(previous['content']))


if __name__=='__main__': unittest.main()
