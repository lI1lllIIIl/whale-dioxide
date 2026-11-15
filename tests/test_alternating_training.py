"""Offline scheduling fixtures; no model, Minecraft, or learning acceptance."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from training.alternating import launch_stage, run, stage_config, stage_plan
from tests.world_contract_fixtures import load_fresh_alternating as load_config
from training.survival_eval import evaluation_config
from training.checkpoint import digest, save_checkpoint, world_model_interface_sha256
from harness.coordinates import coordinate_contract
from training.config import ROOT
from training.survival import interface, initialize_stage, stage_checkpoint, validate_config


PRESET = ROOT/'configs/rl/survival-alternating-9b.json'


class AlternatingTests(unittest.TestCase):
    def test_preset_overrides_expand_both_9b_roles_and_stage_budgets_offline(self):
        c = load_config(PRESET,['rounds=3','stages.task.max_groups=12',
                               'stages.task.max_worlds=12','max_run_seconds=36000',
                               'evaluation.inference.backend=vllm',
                               'evaluation.inference.gpu_memory_utilization.task=0.55'])
        self.assertEqual(len(stage_plan(c)),9)
        self.assertEqual(stage_plan(c)[0]['max_groups'],12)
        checkpoints = {r:None for r in c['roles']}
        evaluation = evaluation_config(c,checkpoints)
        self.assertEqual(evaluation['inference']['backend'],'vllm')
        self.assertEqual(evaluation['inference']['gpu_memory_utilization']['task'],0.55)
        for role in ('task','thinking'):
            stage = validate_config(stage_config(c,role,checkpoints,0,c['world_seed_start']))
            self.assertEqual(stage['policy']['model'],'Qwen/Qwen3.5-9B')
            self.assertEqual(stage['policy']['quantization'],'none')
            peer = 'thinking' if role == 'task' else 'task'
            self.assertEqual(stage['policy']['max_new_tokens'],2048 if role=='thinking' else 512)
            self.assertEqual(stage[peer+'_policy']['max_new_tokens'],2048 if peer=='thinking' else 512)
            self.assertEqual({k:v for k,v in stage[peer+'_policy'].items() if k!='max_new_tokens'},
                             {k:v for k,v in stage['policy'].items() if k!='max_new_tokens'})
            self.assertEqual(stage['interrupt_policy']['model'],'Qwen/Qwen3.5-4B')
            self.assertIsNone(stage['initial_checkpoint'])
        with self.assertRaisesRegex(ValueError,'Unknown configuration field'):
            load_config(PRESET,['stages.task.max_group=12'])

    def schedule(self, *, incomplete=False, incomplete_evaluation=False, failed_evaluation=False):
        c = load_config(PRESET)
        requests = []
        # Only the child training process is replaced. The scheduler, JSON
        # configs, checkpoint hashes, stage handoff, and manifest are real.
        def child(command, **kwargs):
            stage = json.loads(Path(command[command.index('--config')+1]).read_text())
            evaluating = 'training.survival_eval' in command
            if evaluating:
                stage = evaluation_config(stage,{r:e['checkpoint'] for r,e in stage['roles'].items()})
            requests.append(stage)
            directory = Path(command[command.index('--output')+1]); directory.mkdir()
            if evaluating:
                versions = {r:json.loads((ROOT/p/'checkpoint.json').read_text())['policy_version']
                            if p else 0 for r,p in stage['checkpoints'].items()}
                (directory/'manifest.json').write_text(json.dumps(dict(
                    status='failed' if failed_evaluation else 'incomplete' if incomplete_evaluation else 'completed',
                    summary=dict(worlds=len(stage['world_seeds'])),policy_versions=versions)))
                if incomplete_evaluation or failed_evaluation:
                    # Use the real evaluation CLI and process launcher. Only
                    # GPU/game execution is replaced by the saved fixture result.
                    entry='''import json,sys
from pathlib import Path
from unittest.mock import patch
from training.survival_eval import main
output=Path(sys.argv[sys.argv.index('--output')+1])
result=json.loads((output/'manifest.json').read_text())
with patch('training.survival_eval.run',return_value=result): main()
'''
                    launch_stage([*command[:2],'-c',entry,*command[4:]],**kwargs)
                return
            version = 1 if not stage['initial_checkpoint'] else 2
            count = 0 if incomplete else stage['max_groups']
            if count:
                checkpoint = directory/f'group-{count-1:04d}'; (checkpoint/'adapter').mkdir(parents=True)
                weights = checkpoint/'adapter/adapter_model.safetensors'
                weights.write_bytes(b'offline scheduling fixture, not model weights')
                record = dict(coordinates=coordinate_contract(),model_interface_sha256=world_model_interface_sha256(),config=stage,policy_version=version,
                    artifacts_sha256={'adapter/adapter_model.safetensors':digest(weights)})
                (checkpoint/'checkpoint.json').write_text(json.dumps(record))
            result = dict(status='completed',policy_version_final=version,
                          groups=[dict(checkpoint_status='complete') for _ in range(count)])
            (directory/'manifest.json').write_text(json.dumps(result))
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-alternating-') as directory:
            out = Path(directory)/'schedule'
            # Explicit capability fixture: no production reward model exists.
            with patch('training.alternating.configured_scorer'):
                result = run(c,out,launch=child)
            saved = json.loads((out/'manifest.json').read_text())
            resolved = json.loads((out/'resolved-config.json').read_text())
            self.assertEqual(resolved,c)
            self.assertEqual(saved['status'],result['status'])
            contracts = [interface(stage) for stage in requests]
        return requests,result,contracts

    def test_two_rounds_handoff_latest_own_and_peer_checkpoints(self):
        stages,result,contracts = self.schedule()
        self.assertEqual(result['status'],'completed')
        self.assertEqual([s['role'] for s in stages],
                         ['survival-task','survival-thinking','survival-evaluation',
                          'survival-task','survival-thinking','survival-evaluation'])
        first_task = result['stages'][0]['checkpoint']
        first_thinking = result['stages'][1]['checkpoint']
        second_task = result['stages'][3]['checkpoint']
        self.assertEqual(stages[1]['task_adapter'],first_task+'/adapter')
        self.assertEqual(stages[3]['initial_checkpoint'],first_task)
        self.assertEqual(stages[3]['thinking_adapter'],first_thinking+'/adapter')
        self.assertEqual(stages[4]['initial_checkpoint'],first_thinking)
        self.assertEqual(stages[4]['task_adapter'],second_task+'/adapter')
        self.assertEqual([s['world_seed_start'] for s in stages if s['split']=='train'],
                         [2026111200,2026111202,2026111204,2026111206])
        self.assertTrue(all(s['interrupt_adapter'] is None for s in stages))
        self.assertTrue(all(s['interrupt_policy']==stages[0]['interrupt_policy'] for s in stages))
        self.assertEqual(contracts[0]['role_sha256'],contracts[3]['role_sha256'])
        self.assertNotEqual(contracts[0]['sha256'],contracts[3]['sha256'])
        self.assertEqual(stages[2]['checkpoints']['task'],first_task)
        self.assertEqual(stages[2]['checkpoints']['thinking'],first_thinking)
        self.assertEqual(stages[2]['world_seeds'],stages[5]['world_seeds'])
        self.assertEqual(result['stages'][2]['policy_versions'],dict(task=1,thinking=1,interrupt=0))
        self.assertEqual(result['stages'][5]['policy_versions'],dict(task=2,thinking=2,interrupt=0))

    def test_world_budget_without_a_complete_stage_stops_before_next_role(self):
        stages,result,_ = self.schedule(incomplete=True)
        self.assertEqual(len(stages),1)
        self.assertEqual(result['status'],'incomplete')
        self.assertIsNone(result['checkpoints']['task'])

    def test_evaluation_budget_stops_the_schedule_and_retains_trained_checkpoints(self):
        stages,result,_ = self.schedule(incomplete_evaluation=True)
        self.assertEqual([s['split'] for s in stages],['train','train','eval'])
        self.assertEqual(result['status'],'incomplete')
        self.assertIsNotNone(result['checkpoints']['task'])
        self.assertIsNotNone(result['checkpoints']['thinking'])

    def test_evaluation_process_failure_is_not_treated_as_budget_exhaustion(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.schedule(failed_evaluation=True)


@unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch required for real CPU training-state restore')
class StageStateTests(unittest.TestCase):
    def test_stage_initialization_restores_actor_critic_optimizer_and_version_with_new_peer(self):
        import torch
        class CpuPolicy:
            def __init__(self):
                self.actor = torch.nn.Linear(1,1)
                self.critic = torch.nn.Linear(1,1)
                self.version = 0; self.metadata = {}
            def save(self,directory):
                directory.mkdir()
                torch.save(self.actor.state_dict(),directory/'adapter_model.safetensors')
                torch.save(self.critic.state_dict(),directory/'value_head.pt')
            def load_training_adapter(self,directory):
                self.actor.load_state_dict(torch.load(directory/'adapter_model.safetensors',weights_only=True))
                self.critic.load_state_dict(torch.load(directory/'value_head.pt',weights_only=True))
                self.version = json.loads((directory.parent/'checkpoint.json').read_text())['policy_version']
        c = load_config(PRESET)
        stage = validate_config(stage_config(c,'task',{r:None for r in c['roles']},0,c['world_seed_start']))
        contract = interface(stage)
        stage['role_interface_sha256'] = contract['role_sha256']
        policy = CpuPolicy()
        parameters = list(policy.actor.parameters())+list(policy.critic.parameters())
        optimizer = torch.optim.AdamW(parameters,lr=stage['optimizer']['learning_rate'])
        (policy.actor(torch.ones(1,1))+policy.critic(torch.ones(1,1))).sum().backward()
        optimizer.step(); optimizer.zero_grad(set_to_none=True); policy.version = 7
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='offline-stage-state-') as directory:
            root = Path(directory); checkpoint = root/'checkpoint'; checkpoint.mkdir()
            save_checkpoint(checkpoint,policy,optimizer,stage,contract['sha256'],2)
            next_stage = copy.deepcopy(stage)
            peer = root/'new-thinking'; peer.mkdir()
            (peer/'adapter_model.safetensors').write_bytes(b'new frozen peer')
            next_stage['thinking_adapter'] = str(peer.relative_to(ROOT))
            next_contract = interface(next_stage)
            restored = CpuPolicy()
            restored_optimizer = torch.optim.AdamW(list(restored.actor.parameters())+
                list(restored.critic.parameters()),lr=stage['optimizer']['learning_rate'])
            initialize_stage(checkpoint,restored,restored_optimizer,next_stage,next_contract)
            bad = copy.deepcopy(next_stage); bad['role']='survival-thinking'
            with self.assertRaisesRegex(ValueError,'different role'):
                stage_checkpoint(checkpoint,bad,next_contract)
            self.assertEqual(restored.version,7)
            for before,after in zip(parameters,list(restored.actor.parameters())+list(restored.critic.parameters())):
                self.assertTrue(torch.equal(before,after))
            for before,after in zip(optimizer.state.values(),restored_optimizer.state.values()):
                for key in before: self.assertTrue(torch.equal(before[key],after[key]))


if __name__ == '__main__': unittest.main()
