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

HAS_TOKENIZERS=importlib.util.find_spec('tokenizers') is not None
HAS_TORCH=importlib.util.find_spec('torch') is not None
HAS_TRANSFORMERS=importlib.util.find_spec('transformers') is not None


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


class CoordinateMetricsTests(unittest.TestCase):
    def setUp(self):
        self.point=dict(x=-2,y=0,z=3)
        self.case=dict(id='coordinate',family='index',expected=dict(name='inspect_block',arguments=dict(position=self.point)))

    def raw(self,name='inspect_block',**args):
        return '<tool_call>\n<function='+name+'>\n'+''.join(
            '<parameter='+k+'>'+(v if isinstance(v,str) else json.dumps(v))+'</parameter>\n' for k,v in args.items())+'</function>\n</tool_call>'

    def score(self,raw,case=None):
        return sft.evaluate_output(case or self.case,raw,'stop',1)

    def test_exact_coordinate_ignores_function_name_but_preserves_full_tool_checks(self):
        correct=self.score(self.raw(position=self.point))
        self.assertTrue(correct['correct']);self.assertTrue(correct['valid'])
        wrong_function=self.score(self.raw('navigate',position=self.point))
        self.assertFalse(wrong_function['correct']);self.assertTrue(wrong_function['valid'])
        self.assertEqual(wrong_function['coordinates']['tp'],1)
        self.assertEqual(wrong_function['coordinates']['exact_coordinate_samples'],1)
        bad_tool=self.score(self.raw('unknown_tool',position=self.point))
        self.assertFalse(bad_tool['valid']);self.assertEqual(bad_tool['coordinates']['tp'],1)

    def test_wrong_missing_partial_parse_failure_and_extra_coordinates(self):
        for raw,expected in [
            (self.raw(position=dict(self.point,x=1)),(0,1,1)),
            (self.raw('collect_blocks',block='oak_log',count=1),(0,0,1)),
            (self.raw(position=dict(x=-2,y=0)),(0,0,1)),
            (self.raw(position=dict(x=True,y=0,z=3)),(0,0,1)),
            ('<tool_call><function=inspect_block>',(0,0,1)),
            (self.raw(position=self.point,reference_position=self.point),(1,1,0)),
            (self.raw(position=self.point)+self.raw(position=self.point),(1,1,0)),
            (self.raw(reference_position=self.point),(0,1,1))]:
            with self.subTest(raw=raw):
                result=self.score(raw);c=result['coordinates']
                self.assertEqual((c['tp'],c['fp'],c['fn']),expected)
                self.assertEqual(c['exact_coordinate_samples'],0)
        self.assertEqual(self.score(self.raw(position=dict(x=-2,y=0)))['coordinates']['invalid_coordinate_fields'],1)
        self.assertEqual(self.score('broken')['coordinates']['fn'],1)

    def test_counts_and_zero_denominators_include_unexpected_no_coordinate_output(self):
        empty=dict(self.case,expected=dict(name='collect_blocks',arguments=dict(block='oak_log',count=1)))
        none=self.score(self.raw('collect_blocks',block='oak_log',count=1),empty)
        zero=sft.summarize_coordinates([none])
        self.assertEqual((zero['accuracy'],zero['precision'],zero['recall']),(None,None,None))
        extra=self.score(self.raw(position=self.point),empty)
        right=self.score(self.raw(position=self.point))
        wrong=self.score(self.raw(position=dict(self.point,z=-3)))
        missing=self.score('bad')
        report=sft.summarize_coordinates([right,wrong,missing,extra,none])
        self.assertEqual((report['tp'],report['fp'],report['fn']),(1,2,2))
        self.assertEqual((report['accuracy_denominator'],report['precision_denominator'],report['recall_denominator']),(3,3,3))
        self.assertEqual((report['accuracy'],report['precision'],report['recall']),(1/3,1/3,1/3))
        self.assertEqual(report['total_samples'],5)


class CoordinateSpanTests(unittest.TestCase):
    def test_structured_fields_only_negative_multidigit_decimal_and_non_numeric_rejection(self):
        point=dict(z=-123.5,x=20,y=0.25)
        raw=CoordinateMetricsTests.raw(self,'inspect_block',position=point,count=20,
            payload='{"position":{"x":99,"y":99,"z":99}}',radius=4)
        spans=sft.native_coordinate_spans(raw,sft.call('inspect_block',dict(position=point,count=20)))
        self.assertEqual([raw[a:b] for a,b in spans],['-123.5','20','0.25'])
        for value in ['{"x":1,"x":2,"y":3,"z":4}', '{"x":true,"y":2,"z":3}',
                      '{"x":1,"y":2}', '{"x":1,"y":2,"z":NaN}']:
            with self.subTest(value=value),self.assertRaises(ValueError):sft.position_number_spans(value)
        no_position=CoordinateMetricsTests.raw(self,'collect_blocks',count=12,radius=4)
        self.assertEqual(sft.native_coordinate_spans(no_position,sft.call('collect_blocks',dict(count=12,radius=4))),[])

    @unittest.skipUnless(HAS_TOKENIZERS,'requires existing tokenizers package, never downloads')
    def test_real_local_bpe_offsets_cover_numbers_only_and_reject_mixed_punctuation(self):
        # A real local tokenizer exercises offset behavior. This is deliberately
        # not presented as validation of the unavailable pinned Qwen tokenizer.
        from tokenizers import Tokenizer, models
        raw='中文 prompt 12 <parameter=position>{"x":-12.5,"y":20,"z":0}</parameter>'
        start=raw.index('{');end=raw.index('}')+1
        spans=[(start+a,start+b) for a,b in sft.position_number_spans(raw[start:end])]
        vocab={c:i for i,c in enumerate(sorted(set(raw)))}
        backend=Tokenizer(models.BPE(vocab=vocab,merges=[]))

        class LocalFastTokenizer:
            is_fast=True
            def __call__(self,text,**kwargs):
                encoded=backend.encode(text,add_special_tokens=False)
                return dict(input_ids=encoded.ids,offset_mapping=encoded.offsets)

        tokenizer=LocalFastTokenizer();encoded=tokenizer(raw)
        mask=sft.coordinate_token_mask(tokenizer,raw,encoded['input_ids'],spans)
        selected=''.join(raw[a:b] for choose,(a,b) in zip(mask,encoded['offset_mapping']) if choose)
        self.assertEqual(selected,'-12.5200')
        self.assertEqual(sum(mask),8)
        self.assertFalse(any(mask[:raw.index('<parameter')]))
        with self.assertRaisesRegex(ValueError,'differs from native'):
            sft.coordinate_token_mask(tokenizer,raw,encoded['input_ids']+[0],spans)
        # Qwen-style pretokenization may attach a space to a minus sign.
        # The standalone whitespace before positive/zero values must also be
        # supervised, or only negative examples train the sign decision.
        spaced=raw.replace(':-12.5',': -12.5').replace(':20',': 20').replace(':0',': 0')
        spaced_start=spaced.index('{');spaced_end=spaced.index('}')+1
        spaced_spans=[(spaced_start+a,spaced_start+b) for a,b in
                      sft.position_number_spans(spaced[spaced_start:spaced_end])]
        spaced_vocab=dict(vocab);spaced_vocab[' -']=len(spaced_vocab)
        backend=Tokenizer(models.BPE(vocab=spaced_vocab,merges=[(' ','-')]))
        spaced_encoded=tokenizer(spaced)
        spaced_mask=sft.coordinate_token_mask(tokenizer,spaced,spaced_encoded['input_ids'],spaced_spans)
        selected_tokens=[spaced[a:b] for choose,(a,b) in zip(spaced_mask,spaced_encoded['offset_mapping']) if choose]
        self.assertEqual(selected_tokens,[' -','1','2','.','5',' ','2','0',' ','0'])
        for start,end in spaced_spans:
            prefix_token=next(i for i,(a,b) in enumerate(spaced_encoded['offset_mapping']) if a<=start-1<b)
            self.assertTrue(spaced_mask[prefix_token])
        # All JSON whitespace immediately before a value is included; spaces
        # elsewhere in the prompt/structure remain excluded.
        multiline=spaced.replace(': 20',': \t\n20')
        multiline_vocab={c:i for i,c in enumerate(sorted(set(multiline)))}
        backend=Tokenizer(models.BPE(vocab=multiline_vocab,merges=[]))
        a=multiline.index('{');b=multiline.index('}')+1
        multiline_spans=[(a+x,a+y) for x,y in sft.position_number_spans(multiline[a:b])]
        encoded_multiline=tokenizer(multiline)
        multiline_mask=sft.coordinate_token_mask(tokenizer,multiline,encoded_multiline['input_ids'],multiline_spans)
        self.assertEqual(''.join(multiline[a:b] for choose,(a,b) in
            zip(multiline_mask,encoded_multiline['offset_mapping']) if choose),' -12.5 \t\n20 0')
        # Merge comma punctuation with the following numeric token: exact-only
        # supervision must reject it, rather than supervising the comma as well.
        mixed='0}'
        mixed_vocab=dict(vocab);mixed_vocab[mixed]=len(mixed_vocab)
        backend=Tokenizer(models.BPE(vocab=mixed_vocab,merges=[('0','}')]))
        with self.assertRaisesRegex(ValueError,'mixed token'):
            sft.coordinate_token_mask(tokenizer,raw,tokenizer(raw)['input_ids'],spans)


    @unittest.skipUnless(HAS_TOKENIZERS,'requires existing tokenizers package, never downloads')
    def test_encode_pipeline_uses_rendered_native_ids_and_never_falls_back_for_no_coordinates(self):
        from tokenizers import Tokenizer, models
        prefix='用户 prompt 123\nassistant\n'
        point=dict(x=-2,y=0,z=2)
        cases=[dict(id='position',family='index',messages=[dict(role='user',content='prompt 123')],
                    answer=sft.call('inspect_block',dict(position=point)),
                    expected=dict(name='inspect_block',arguments=dict(position=point))),
               dict(id='no-position',family='registry',messages=[dict(role='user',content='prompt 123')],
                    answer=sft.call('collect_blocks',dict(block='oak_log',count=1,radius=4)),
                    expected=dict(name='collect_blocks',arguments=dict(block='oak_log',count=1,radius=4)))]
        def completion(answer):
            function=answer['tool_calls'][0]['function']
            return CoordinateMetricsTests.raw(self,function['name'],**function['arguments'])
        alphabet=set(prefix+''.join(completion(case['answer']) for case in cases))
        backend=Tokenizer(models.BPE(vocab={c:i for i,c in enumerate(sorted(alphabet))},merges=[]))

        class TemplateFixture:
            # Native-shaped fixture only. Exact Qwen template remains a separate
            # preflight requirement and is not established by this test.
            is_fast=True
            def __call__(self,text,**kwargs):
                encoded=backend.encode(text,add_special_tokens=False)
                return dict(input_ids=encoded.ids,offset_mapping=encoded.offsets)
            def apply_chat_template(self,messages,*,tokenize,add_generation_prompt,**kwargs):
                rendered=prefix if add_generation_prompt else prefix+completion(messages[-1])
                return self(rendered)['input_ids'] if tokenize else rendered
            def decode(self,ids,**kwargs):return ''.join(backend.id_to_token(i) for i in ids)

        tokenizer=TemplateFixture()
        policy=SimpleNamespace(tokenizer=tokenizer,config=dict(max_context_tokens=10000),
            encode=lambda messages,tools:tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True))
        samples=sft.encode_cases(policy,cases)
        prompt,answer,mask=samples[0]
        self.assertEqual(tokenizer.decode([i for i,choose in zip(answer,mask) if choose]),' -2 0 2')
        self.assertEqual(len(prompt),len(prefix))
        self.assertFalse(any(samples[1][2]))
        coverage=sft.supervision_counts(samples,cases)
        self.assertEqual((coverage['supervised_examples'],coverage['excluded_no_coordinate_examples']),(1,1))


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
                self.stop_ids=[15]
                self.metadata=dict(test_fixture=True)

            def save(self,directory):
                directory=Path(directory);directory.mkdir()
                torch.save(self.model.state_dict(),directory/'cpu-test-model.pt')

            def load_training_adapter(self,directory):
                directory=Path(directory)
                self.model.load_state_dict(torch.load(directory/'cpu-test-model.pt',weights_only=True))
                self.version=json.loads((directory.parent/'checkpoint.json').read_text())['policy_version']

        self.policy=TinyPolicy()
        self.samples=[([8,7],[8],[True]),([3],[4,9,10],[True,True,True])]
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
        self.assertEqual(result['coordinate_tokens'],4)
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

    def test_sparse_coordinate_labels_control_logits_gradients_and_token_normalization(self):
        torch=self.torch
        self.policy.model.dropout.p=0
        captured=[]
        def retain(module,inputs,output):
            output.logits.retain_grad();captured.append(output.logits)
        hook=self.policy.model.register_forward_hook(retain)
        sparse=[([8,7],[8],[False]),([3],[4,9,10],[True,False,True])]
        losses,counts=sft.completion_losses(self.policy,sparse)
        self.assertEqual(counts,[0,2])
        self.assertEqual(losses[0].item(),0)
        (losses.sum()/sum(counts)).backward()
        gradient=captured[0].grad.abs().sum(dim=-1)
        self.assertEqual(gradient.ne(0).tolist(),[[False,False,False,False],[True,False,True,False]])
        hook.remove()
        result=sft.eval_loss(self.policy,sparse,self.cases,batch_size=1)
        expected=math.log(math.exp(2.5)+15)-2.5
        self.assertAlmostEqual(result['eval_loss'],expected,places=6)
        self.assertEqual(result['coordinate_tokens'],2)
        self.assertEqual(result['coverage']['excluded_no_coordinate_examples'],1)
        self.assertIsNone(result['by_family']['short']['eval_loss'])
        with self.assertRaisesRegex(ValueError,'no coordinate supervision'):
            sft.eval_loss(self.policy,[sparse[0]],[self.cases[0]])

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
            self.assertEqual(manifest['credit_assignment'],sft.COORDINATE_SFT_CREDIT_VERSION)
            self.assertEqual(manifest['supervision'],sft.SUPERVISION)
            self.assertEqual(manifest['interface']['supervision'],sft.SUPERVISION)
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

    def run_cpu_training_fixture(self,folder,steps,eval_every,fail_step=None,sample=None,resume=None,prior_seconds=0,samples=None):
        """Exercise scheduling/IO with a tiny CPU module, never an LLM run."""
        if not HAS_TRANSFORMERS:self.skipTest('requires existing transformers package')
        root=Path(folder)
        encoded=samples if samples is not None else [self.samples[1] if sample is None else sample]
        for split in ['train','dev']:
            cases=[dict(coordinate_version=sft.COORDINATE_VERSION,id=f'{split}-{i}',split=split,family=split,messages=[dict(role='user',content=f'{split}-{i}')],
                expected=dict(name='inspect_block',arguments=dict(position=dict(x=-2,y=0,z=3)))) for i in range(len(encoded))]
            (root/f'{split}.jsonl').write_text(''.join(json.dumps(case)+'\n' for case in cases))
        args=sft.make_parser().parse_args(['train','--data',str(root/'train.jsonl'),
            '--output',str(root/'output'),'--steps',str(steps),'--eval-every',str(eval_every)])
        args.resume=resume;args.resume_elapsed_seconds=prior_seconds
        self.policy.model.dropout.p=0
        real_eval=sft.eval_loss

        def evaluate(*args,**kwargs):
            if self.policy.version==fail_step:raise RuntimeError('injected eval failure')
            return real_eval(*args,**kwargs)

        with patch('training.policy.HFPolicy',return_value=self.policy), \
                patch.object(sft,'encode_cases',return_value=encoded), \
                patch.object(sft,'eval_loss',side_effect=evaluate), \
                patch.object(self.torch.cuda,'max_memory_allocated',return_value=0), \
                contextlib.redirect_stdout(io.StringIO()):
            sft.train_segment(args)

    def test_training_rejects_empty_coordinate_supervision_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'no coordinate supervision'):
                self.run_cpu_training_fixture(folder,steps=1,eval_every=1,sample=([3],[4],[False]))
            self.assertEqual(list((Path(folder)/'output').glob('checkpoint-*')),[])

    def test_training_evaluates_baseline_periodically_and_final_and_retains_five(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_cpu_training_fixture(folder,steps=26,eval_every=5)
            output=Path(folder)/'output'
            evals=[json.loads(line) for line in (output/'eval_steps.jsonl').read_text().splitlines()]
            self.assertEqual([r['step'] for r in evals],[0,5,10,15,20,25,26])
            self.assertEqual([p.name for p in sorted(output.glob('checkpoint-*'))],
                ['checkpoint-0010','checkpoint-0015','checkpoint-0020','checkpoint-0025','checkpoint-0026'])
            report=json.loads((output/'training.json').read_text())
            self.assertEqual((report['status'],report['steps'],report['eval_step']),('completed',26,26))
            self.assertTrue(report['adapter_changed'])
            self.assertEqual(report['policy']['max_new_tokens'],2048)
            for checkpoint in output.glob('checkpoint-*'):
                manifest=json.loads((checkpoint/'checkpoint.json').read_text())
                self.assertEqual(manifest['artifacts_sha256']['eval.json'],hashlib.sha256((checkpoint/'eval.json').read_bytes()).hexdigest())
            for result in evals:self.assertTrue(result['generation_pending'])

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

    def test_resume_skips_starting_eval_and_matches_uninterrupted_adam_updates(self):
        torch=self.torch
        samples=[self.samples[1],([7],[8,5],[True,True]),([2],[3],[True])]
        with tempfile.TemporaryDirectory() as first,tempfile.TemporaryDirectory() as second,tempfile.TemporaryDirectory() as full:
            self.run_cpu_training_fixture(first,steps=10,eval_every=5,samples=samples)
            checkpoint=Path(first)/'output/checkpoint-0010'
            source_hash=hashlib.sha256((checkpoint/'checkpoint.json').read_bytes()).hexdigest()
            self.policy.model.lora_B.data.fill_(99)
            self.run_cpu_training_fixture(second,steps=12,eval_every=5,resume=checkpoint,prior_seconds=123,samples=samples)
            output=Path(second)/'output'
            evaluations=[json.loads(line) for line in (output/'eval_steps.jsonl').read_text().splitlines()]
            updates=[json.loads(line) for line in (output/'steps.jsonl').read_text().splitlines()]
            self.assertEqual([r['step'] for r in evaluations],[12])
            self.assertEqual([r['step'] for r in updates],[11,12])
            self.assertGreater(evaluations[0]['elapsed'],123)
            report=json.loads((output/'training.json').read_text())
            self.assertEqual(report['resumed_from']['step'],10)
            self.assertTrue(report['resumed_from']['optimizer_restored'])
            self.assertTrue(report['resumed_from']['rng_restored'])
            self.assertEqual(hashlib.sha256((checkpoint/'checkpoint.json').read_bytes()).hexdigest(),source_hash)
            resumed=self.policy.model.lora_B.detach().clone()
            resumed_opt=torch.load(output/'checkpoint-0012/optimizer.pt',weights_only=True)
            self.policy.model.lora_B.data.zero_();self.policy.version=0
            self.run_cpu_training_fixture(full,steps=12,eval_every=5,samples=samples)
            self.assertTrue(torch.equal(resumed,self.policy.model.lora_B))
            full_opt=torch.load(Path(full)/'output/checkpoint-0012/optimizer.pt',weights_only=True)
            for key,value in resumed_opt['state'][0].items():
                self.assertTrue(torch.equal(value,full_opt['state'][0][key]))

    def test_resume_rejects_changed_data_and_corrupt_optimizer_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            opt=self.torch.optim.AdamW(self.policy.model.parameters())
            checkpoint,_=sft.save_sft_checkpoint(Path(folder),self.policy,opt,self.policy.config,'train-hash','dev-hash')
            with self.assertRaisesRegex(ValueError,'contract differs'):
                sft.restore_sft_checkpoint(checkpoint,self.policy,opt,self.policy.config,'wrong-data','dev-hash')
            with (checkpoint/'optimizer.pt').open('ab') as stream:stream.write(b'corrupt')
            with self.assertRaisesRegex(ValueError,'artifact mismatch: optimizer.pt'):
                sft.restore_sft_checkpoint(checkpoint,self.policy,opt,self.policy.config,'train-hash','dev-hash')


if __name__=='__main__':unittest.main()
