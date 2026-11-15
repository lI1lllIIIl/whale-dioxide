"""CPU scheduling/identity tests; no trained-model quality claims."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.experiments import local_map_sft as sft
from scripts.experiments import local_map_sft_flow as flow
from training.checkpoint import digest


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.case=dict(coordinate_version=sft.COORDINATE_VERSION,id='dev',split='dev',family='index',messages=[dict(role='user',content='dev')],
            expected=dict(name='inspect_block',arguments=dict(position=dict(x=-2,y=0,z=3))))
        for split in ('train','dev','eval'):
            case=dict(self.case,id=split,split=split,messages=[dict(role='user',content=split)])
            (self.root/f'{split}.jsonl').write_text(json.dumps(case)+'\n')
        self.args=sft.make_parser().parse_args(['train','--output',str(self.root/'flow'),
            '--data',str(self.root/'train.jsonl'),'--steps','20','--vllm-python',sys.executable])
        self.config=sft.policy_config();self.events=[];self.clock=0
        self.checkpoint(self.root/'source',10)
        self.predictions(self.root/'reused',self.root/'dev.jsonl',self.root/'source')
        self.args.resume=self.root/'source';self.args.reuse_evaluation=self.root/'reused'

    def checkpoint(self,path,step,loss=False):
        path.mkdir(parents=True);(path/'adapter').mkdir()
        for name in ('optimizer.pt','rng.pt','adapter/adapter_model.safetensors'):
            (path/name).write_bytes(f'cpu-contract-fixture-{step}-{name}'.encode())
        interface=sft.sft_interface()
        record=dict(coordinates=sft.coordinate_contract(),model_interface_sha256=sft.world_model_interface_sha256(),
            schema_version=2,experiment='local-map-sft',credit_assignment=sft.COORDINATE_SFT_CREDIT_VERSION,
            config=dict(role='survival-task',policy=self.config,algorithm=dict(name='sft')),
            training_data_sha256=digest(self.root/'train.jsonl'),eval_data_sha256=digest(self.root/'dev.jsonl'),
            interface=interface,interface_sha256=hashlib.sha256(sft.compact(interface).encode()).hexdigest(),policy_version=step,
            artifacts_sha256={str(p.relative_to(path)):digest(p) for p in path.rglob('*') if p.is_file()})
        if loss:
            metric=dict(step=step,eval_loss=1/(step+1),total=1,coordinate_tokens=3,
                loss_aggregation='coordinate_token_mean',source_data_sha256=record['eval_data_sha256'],generation_pending=True)
            sft.dump(path/'eval.json',metric);record['artifacts_sha256']['eval.json']=digest(path/'eval.json')
        sft.dump(path/'checkpoint.json',record)

    def predictions(self,path,data,checkpoint=None):
        path.mkdir(parents=True)
        cases=sft.load_cases(data);records=[]
        for case in cases:
            expected=case['expected'];raw='<tool_call>\n<function='+expected['name']+'>\n'+''.join(
                '<parameter='+k+'>'+json.dumps(v)+'</parameter>\n' for k,v in expected['arguments'].items())+'</function>\n</tool_call>'
            records.append(sft.evaluate_output(case,raw,'stop',16))
        (path/'predictions.jsonl').write_text(''.join(sft.compact(r)+'\n' for r in records))
        summary=dict(backend='vllm',temperature=0,enable_thinking=False,policy=self.config,
            max_new_tokens=self.config['max_new_tokens'],total=len(cases),correct=len(cases),
            coordinates=sft.summarize_coordinates(records),truncated=0,source_data_sha256=digest(data),
            adapter=str(checkpoint/'adapter') if checkpoint else None,
            adapter_sha256=digest(checkpoint/'adapter/adapter_model.safetensors') if checkpoint else None,
            policy_version=flow.read(checkpoint/'checkpoint.json')['policy_version'] if checkpoint else None)
        sft.dump(path/'summary.json',summary)

    def runner(self,phase,python,command,log,timeout,**details):
        self.events.append((phase,details.get('target_step')))
        def value(flag):return command[command.index(flag)+1]
        if phase=='train':
            segment=Path(value('--output'));segment.mkdir(parents=True)
            initial='--initial-only' in command;target=0 if initial else int(value('--steps'))
            previous=flow.read(Path(value('--resume'))/'checkpoint.json')['policy_version'] if '--resume' in command else 0
            checkpoint=Path(value('--checkpoint-output'))/f'checkpoint-{target:04d}'
            self.checkpoint(checkpoint,target,loss=True)
            (segment/'steps.jsonl').write_text(''.join(sft.compact(dict(step=i))+'\n' for i in range(previous+1,target+1)))
            sft.dump(segment/'training.json',dict(status='completed',steps=target,checkpoint=str(checkpoint),
                resumed_from=dict(step=previous)))
            self.clock+=10
        else:
            self.predictions(Path(value('--output')),Path(value('--data')),
                Path(value('--adapter')).parent if '--adapter' in command else None)
            self.clock+=100

    def execute(self):
        result=flow.Flow(self.args)
        with patch.object(result,'launch',side_effect=self.runner),patch.object(result,'elapsed',side_effect=lambda:self.clock):
            result.execute()
        return result

    def test_reuses_step10_then_runs_15_and_20_with_vllm_between_trainers(self):
        original=digest(self.root/'source/checkpoint.json');result=self.execute()
        self.assertEqual(self.events,[('train',15),('dev-generation',None),('train',20),
            ('dev-generation',None),('baseline-generation',None),('post-generation',None)])
        self.assertEqual([r['step'] for r in flow.rows(result.output/'generation_steps.jsonl')],[10,15,20])
        self.assertEqual([r['step'] for r in flow.rows(result.output/'eval_steps.jsonl')],[15,20])
        self.assertEqual([r['step'] for r in flow.rows(result.output/'steps.jsonl')],list(range(11,21)))
        self.assertEqual(digest(self.root/'source/checkpoint.json'),original)
        self.assertEqual(flow.read(result.output/'selected-checkpoint.json')['selected']['step'],20)
        for step in (15,20):
            directory=result.output/'checkpoints'/f'checkpoint-{step:04d}'
            record=flow.read(directory/'checkpoint.json')
            self.assertEqual(record['artifacts_sha256']['eval.json'],digest(directory/'eval.json'))
            self.assertEqual(record['artifacts_sha256']['eval-predictions.jsonl'],digest(directory/'eval-predictions.jsonl'))
            self.assertEqual(flow.read(directory/'eval.json')['generation']['backend'],'vllm')

    def test_generation_failure_cannot_advance_training(self):
        def failed(phase,*args,**kwargs):
            if phase=='dev-generation':raise RuntimeError('evaluation failed')
            return self.runner(phase,*args,**kwargs)
        result=flow.Flow(self.args)
        with patch.object(result,'launch',side_effect=failed):
            with self.assertRaisesRegex(RuntimeError,'evaluation failed'):result.execute()
        self.assertEqual(self.events,[('train',15)])
        self.assertFalse((result.output/'eval_steps.jsonl').exists())
        self.assertTrue(flow.read(result.output/'checkpoints/checkpoint-0015/eval.json')['generation_pending'])

    def test_rejects_incomplete_or_wrong_checkpoint_reuse(self):
        (self.root/'reused/predictions.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError,'completeness'):
            flow.validate_generation(self.root/'reused',[self.case],digest(self.root/'dev.jsonl'),self.config,self.root/'source')
        (self.root/'reused/predictions.jsonl').unlink();(self.root/'reused/summary.json').unlink()
        (self.root/'reused').rmdir();self.predictions(self.root/'reused',self.root/'dev.jsonl',self.root/'source')
        self.checkpoint(self.root/'other',11)
        with self.assertRaisesRegex(ValueError,'checkpoint differs'):
            flow.validate_generation(self.root/'reused',[self.case],digest(self.root/'dev.jsonl'),self.config,self.root/'other')

    def test_budget_exhaustion_finishes_current_evaluation_and_prevents_next_update(self):
        self.args.max_seconds=100;result=self.execute()
        self.assertEqual([e for e in self.events if e[0]=='train'],[('train',15)])
        self.assertEqual(result.step,15);self.assertTrue(result.state['bounded_cutoff'])

    def test_fresh_training_evaluates_step0_once(self):
        self.args.resume=None;self.args.reuse_evaluation=None;self.args.steps=5
        result=self.execute()
        self.assertEqual([r['step'] for r in flow.rows(result.output/'generation_steps.jsonl')],[0,5])
        self.assertEqual([e for e in self.events if e[0]=='train'],[('train',0),('train',5)])

    def test_run_process_joins_interrupted_worker(self):
        pids=[]
        def started(pid):pids.append(pid);raise RuntimeError('parent interrupted')
        with (self.root/'lock').open('w') as lock:
            with self.assertRaisesRegex(RuntimeError,'parent interrupted'):
                flow.run_process([sys.executable,'-c','import time;time.sleep(30)'],
                    self.root/'worker.log',30,started,lock.fileno())
        with self.assertRaises(ProcessLookupError):os.kill(pids[0],0)

    def test_legacy_metadata_is_accepted_only_for_explicit_reuse(self):
        path=self.root/'reused/summary.json';summary=flow.read(path)
        for key in ('source_data_sha256','adapter_sha256','policy_version'):summary.pop(key)
        sft.dump(path,summary)
        with self.assertRaisesRegex(ValueError,'policy differs'):
            flow.validate_generation(path.parent,[self.case],digest(self.root/'dev.jsonl'),self.config,self.root/'source')
        result=self.execute()
        self.assertTrue(flow.rows(result.output/'generation_steps.jsonl')[0]['reused'])

    def test_shared_gpu_admits_busy_device_with_sufficient_free_memory(self):
        gpu=dict(gpu_busy_percent=100,mem_info_vram_used=9*2**30,mem_info_vram_total=48*2**30)
        with patch.object(flow,'gpu_state',return_value=gpu):
            self.assertEqual(flow.gpu_ready(shared=True)['free_bytes'],39*2**30)

    def test_shared_gpu_rejects_insufficient_headroom(self):
        gpu=dict(gpu_busy_percent=0,mem_info_vram_used=20*2**30,mem_info_vram_total=48*2**30)
        with patch.object(flow,'gpu_state',return_value=gpu),patch.object(flow.time,'monotonic',side_effect=[0,61]):
            with self.assertRaisesRegex(RuntimeError,'admission condition'):flow.gpu_ready(shared=True)

    def test_default_gpu_mode_still_requires_exclusive_device(self):
        gpu=dict(gpu_busy_percent=0,mem_info_vram_used=9*2**30,mem_info_vram_total=48*2**30)
        with patch.object(flow,'gpu_state',return_value=gpu),patch.object(flow.time,'monotonic',side_effect=[0,61]):
            with self.assertRaisesRegex(RuntimeError,'admission condition'):flow.gpu_ready()


if __name__=='__main__':unittest.main()
