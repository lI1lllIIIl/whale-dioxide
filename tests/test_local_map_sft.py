"""CPU regression tests, not evidence of trained-model or Minecraft capability."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.experiments import local_map_sft as sft

HAS_TORCH=importlib.util.find_spec('torch') is not None


class ScriptContractTests(unittest.TestCase):
    def test_generation_default_and_recorded_policy_use_2048(self):
        args=sft.make_parser().parse_args(['train','--output','unused','--data','train.jsonl'])
        self.assertEqual(args.max_new_tokens,2048)
        self.assertEqual(sft.policy_config()['max_new_tokens'],2048)
        self.assertEqual((args.eval_every,sft.KEEP_CHECKPOINTS),(5,5))
        with self.assertRaises(ValueError):sft.policy_config(8192)

    def test_training_validation_overlap_is_rejected_by_id_and_input(self):
        train=[dict(id='train-1',split='train',messages=[dict(role='user',content='A')])]
        dev=[dict(id='dev-1',split='dev',messages=[dict(role='user',content='B')])]
        sft.check_eval_split(train,dev)
        for changed in [dict(dev[0],id='train-1'),dict(dev[0],messages=train[0]['messages']),dict(dev[0],split='train')]:
            with self.subTest(changed=changed),self.assertRaises(ValueError):sft.check_eval_split(train,[changed])
        for a,b in [(train,[]),([],dev)]:
            with self.assertRaises(ValueError):sft.check_eval_split(a,b)

    def test_retention_uses_numeric_versions_and_leaves_partial_foreign_and_symlink_paths(self):
        with tempfile.TemporaryDirectory() as folder,tempfile.TemporaryDirectory() as external:
            root=Path(folder)
            for step in [1,2,3,4,10,10000,10001]:
                path=root/f'checkpoint-{step:04d}';path.mkdir()
                sft.dump(path/'checkpoint.json',dict(experiment='local-map-sft',
                    credit_assignment='supervised-completion-v1',policy_version=step))
            partial=root/'checkpoint-10002';partial.mkdir()
            foreign=root/'checkpoint-10003';foreign.mkdir()
            sft.dump(foreign/'checkpoint.json',dict(experiment='other',policy_version=10003))
            malformed=root/'checkpoint-10004';malformed.mkdir();(malformed/'checkpoint.json').write_text('{')
            link=root/'checkpoint-10005';link.symlink_to(external,target_is_directory=True)
            wrong_type=root/'checkpoint-10006';wrong_type.mkdir();(wrong_type/'checkpoint.json').write_text('[]')
            retained=sft.prune_checkpoints(root)
            self.assertEqual([Path(p).name for p in retained],
                ['checkpoint-0003','checkpoint-0004','checkpoint-0010','checkpoint-10000','checkpoint-10001'])
            self.assertFalse((root/'checkpoint-0001').exists())
            self.assertFalse((root/'checkpoint-0002').exists())
            for path in [partial,foreign,malformed,link,wrong_type]:self.assertTrue(path.exists())


@unittest.skipUnless(HAS_TORCH,'requires torch; these tests run on CPU only')
class TensorAndCheckpointTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch=torch
        torch.set_num_threads(1)

        class NextTokenModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_B=torch.nn.Parameter(torch.zeros(()))
                self.dropout=torch.nn.Dropout(.75)
                self.calls=[]
                self.fail=False

            def forward(self,input_ids,attention_mask,use_cache,logits_to_keep):
                self.calls.append((torch.is_grad_enabled(),self.training,attention_mask.clone()))
                if self.fail:raise RuntimeError('injected forward failure')
                logits=torch.nn.functional.one_hot((input_ids+1)%16,16).float()*2.5
                logits=self.dropout(logits)+self.lora_B*torch.arange(16,dtype=torch.float32)
                # Returning full logits also tests suffix alignment independently
                # of the HF implementation of logits_to_keep.
                return SimpleNamespace(logits=logits)

        class TinyPolicy:
            def __init__(self):
                self.model=NextTokenModel()
                self.tokenizer=SimpleNamespace(pad_token_id=0,eos_token_id=15)
                self.config=sft.policy_config();self.version=0
                self.metadata=dict(test_fixture=True)

            def save(self,directory):
                directory=Path(directory);directory.mkdir()
                torch.save(self.model.state_dict(),directory/'cpu-test-model.pt')

        self.policy=TinyPolicy()
        self.samples=[([8,7],[8]),([3],[4,9,10])]
        self.cases=[dict(family='short'),dict(family='long')]

    def test_eval_masks_prompt_and_padding_and_uses_token_weighted_next_token_ce(self):
        torch=self.torch
        self.policy.model.train()
        self.policy.model.lora_B.grad=torch.tensor(7.)
        before=copy.deepcopy(self.policy.model.state_dict())
        rng=torch.get_rng_state().clone()
        result=sft.eval_loss(self.policy,self.samples,self.cases,batch_size=2)
        log_denominator=math.log(math.exp(2.5)+15)
        # Three correct successor tokens and one incorrect token; the
        # deliberately incorrect prompt transition 8 -> 7 must not count.
        self.assertAlmostEqual(result['eval_loss'],log_denominator-3*2.5/4,places=6)
        self.assertEqual(result['completion_tokens'],4)
        self.assertAlmostEqual(result['by_family']['short']['eval_loss'],log_denominator-2.5,places=6)
        self.assertAlmostEqual(result['by_family']['long']['eval_loss'],log_denominator-2*2.5/3,places=6)
        self.assertTrue(self.policy.model.training)
        self.assertEqual(self.policy.model.lora_B.grad.item(),7.)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for name,value in before.items():self.assertTrue(torch.equal(value,self.policy.model.state_dict()[name]))
        self.assertTrue(all(not grad and not training for grad,training,_ in self.policy.model.calls))
        self.assertEqual(self.policy.model.calls[0][2][0].tolist(),[0,1,1,1])
        single=sft.eval_loss(self.policy,self.samples,self.cases,batch_size=1)
        self.assertAlmostEqual(single['eval_loss'],result['eval_loss'],places=6)

    def test_eval_restores_previous_mode_on_success_and_failure(self):
        for previous in [False,True]:
            self.policy.model.train(previous)
            sft.eval_loss(self.policy,self.samples,self.cases)
            self.assertEqual(self.policy.model.training,previous)
            self.policy.model.fail=True
            with self.assertRaisesRegex(RuntimeError,'injected forward failure'):
                sft.eval_loss(self.policy,self.samples,self.cases)
            self.assertEqual(self.policy.model.training,previous)
            self.policy.model.fail=False

    def test_checkpoint_contains_state_and_hashes_and_failed_save_keeps_previous_five(self):
        torch=self.torch
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)
            optimizer=torch.optim.AdamW(self.policy.model.parameters())
            for step in range(7):
                self.policy.version=step
                checkpoint,retained=sft.save_sft_checkpoint(output,self.policy,optimizer,
                    self.policy.config,'train-hash','dev-hash')
            self.assertEqual([Path(p).name for p in retained],['checkpoint-0002','checkpoint-0003',
                'checkpoint-0004','checkpoint-0005','checkpoint-0006'])
            manifest=json.loads((checkpoint/'checkpoint.json').read_text())
            self.assertEqual(manifest['eval_data_sha256'],'dev-hash')
            self.assertTrue({'optimizer.pt','rng.pt'}<=set(manifest['artifacts_sha256']))
            for name,digest in manifest['artifacts_sha256'].items():
                self.assertEqual(hashlib.sha256((checkpoint/name).read_bytes()).hexdigest(),digest)
            self.policy.version=7
            with patch.object(self.policy,'save',side_effect=OSError('injected disk failure')):
                with self.assertRaises(OSError):sft.save_sft_checkpoint(output,self.policy,optimizer,
                    self.policy.config,'train-hash','dev-hash')
            self.assertEqual(sft.prune_checkpoints(output),retained)
            self.assertFalse((output/'checkpoint-0007').exists())
            self.assertFalse((output/'.checkpoint-0007.tmp').exists())

    def run_cpu_training_fixture(self,folder,steps,eval_every,fail_step=None):
        """Exercise scheduling/IO with a tiny CPU module, never an LLM run."""
        root=Path(folder)
        for split in ['train','dev']:
            cases=[dict(id=split,split=split,family=split,messages=[dict(role='user',content=split)])]
            (root/f'{split}.jsonl').write_text(json.dumps(cases[0])+'\n')
        args=sft.make_parser().parse_args(['train','--data',str(root/'train.jsonl'),
            '--output',str(root/'output'),'--steps',str(steps),'--eval-every',str(eval_every)])
        self.policy.model.dropout.p=0
        real_eval=sft.eval_loss

        def evaluate(*args,**kwargs):
            if self.policy.version==fail_step:raise RuntimeError('injected eval failure')
            return real_eval(*args,**kwargs)

        with patch('training.policy.HFPolicy',return_value=self.policy), \
                patch.object(sft,'encode_cases',return_value=[self.samples[1]]), \
                patch.object(sft,'eval_loss',side_effect=evaluate), \
                patch.object(self.torch.cuda,'max_memory_allocated',return_value=0), \
                contextlib.redirect_stdout(io.StringIO()):
            sft.train(args)

    def test_training_evaluates_baseline_periodically_and_final_and_retains_five(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_cpu_training_fixture(folder,steps=11,eval_every=2)
            output=Path(folder)/'output'
            evals=[json.loads(line) for line in (output/'eval_steps.jsonl').read_text().splitlines()]
            self.assertEqual([r['step'] for r in evals],[0,2,4,6,8,10,11])
            self.assertEqual([p.name for p in sorted(output.glob('checkpoint-*'))],
                ['checkpoint-0004','checkpoint-0006','checkpoint-0008','checkpoint-0010','checkpoint-0011'])
            report=json.loads((output/'training.json').read_text())
            self.assertEqual((report['status'],report['steps'],report['eval_step']),('completed',11,11))
            self.assertTrue(report['adapter_changed'])
            self.assertEqual(report['policy']['max_new_tokens'],2048)
            for checkpoint in output.glob('checkpoint-*'):
                manifest=json.loads((checkpoint/'checkpoint.json').read_text())
                self.assertEqual(manifest['artifacts_sha256']['eval.json'],hashlib.sha256((checkpoint/'eval.json').read_bytes()).hexdigest())

    def test_final_periodic_step_is_not_saved_or_evaluated_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_cpu_training_fixture(folder,steps=2,eval_every=2)
            output=Path(folder)/'output'
            self.assertEqual([json.loads(line)['step'] for line in (output/'eval_steps.jsonl').read_text().splitlines()],[0,2])

    def test_validation_failure_leaves_new_checkpoint_and_stops_updates(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError,'injected eval failure'):
                self.run_cpu_training_fixture(folder,steps=11,eval_every=2,fail_step=2)
            output=Path(folder)/'output'
            self.assertTrue((output/'checkpoint-0002/checkpoint.json').is_file())
            self.assertFalse((output/'checkpoint-0002/eval.json').exists())
            report=json.loads((output/'training.json').read_text())
            self.assertEqual((report['status'],report['steps']),('failed',2))


if __name__=='__main__':unittest.main()
