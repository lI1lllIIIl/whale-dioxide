"""Alternate bounded HF update workers with isolated vLLM generation workers."""
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

from scripts.experiments import local_map_sft as sft
from training.checkpoint import digest


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def append(path, value):
    with Path(path).open('a') as stream:
        stream.write(sft.compact(value)+'\n')


def gpu_state():
    device=Path('/sys/class/drm/card1/device')
    return {n:int((device/n).read_text()) for n in ('gpu_busy_percent','mem_info_vram_used','mem_info_vram_total')}


def gpu_ready(shared=False):
    """Wait for the previous process's allocations to disappear before loading."""
    deadline=time.monotonic()+60
    while True:
        state=gpu_state()
        state['free_bytes']=state['mem_info_vram_total']-state['mem_info_vram_used']
        # 34 GiB leaves margin over this run's observed roughly 31--33 GiB
        # total worker allocations. This is an admission estimate, not a cap.
        ready=(state['free_bytes']>=34*2**30 if shared else
            state['gpu_busy_percent']<=2 and state['mem_info_vram_used']<256*2**20)
        if ready:
            return state
        if time.monotonic()>=deadline:raise RuntimeError('GPU admission condition not met: '+str(state))
        time.sleep(1)


def run_process(command, log, timeout, on_start, lock_fd):
    """Join one worker, including cancellation, before a different engine starts."""
    with Path(log).open('xb') as stream:
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
            start_new_session=True,pass_fds=(lock_fd,))
        try:
            on_start(child.pid)
            code=child.wait(timeout=timeout)
            if code:raise RuntimeError(f'Worker exited {code}; see {log}')
        finally:
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGINT)
                except ProcessLookupError:pass
                try:child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait()


def validate_generation(directory, cases, data_hash, config, checkpoint=None, *, legacy=False):
    """Accept complete predictions only; recompute all scores from saved outputs."""
    directory=Path(directory)
    summary=read(directory/'summary.json');records=rows(directory/'predictions.jsonl')
    if (summary.get('backend')!='vllm' or summary.get('temperature')!=0 or
            summary.get('enable_thinking') is not False or summary.get('policy')!=config or
            summary.get('max_new_tokens')!=config['max_new_tokens'] or
            summary.get('total')!=len(cases) or len(records)!=len(cases) or
            summary.get('source_data_sha256',data_hash if legacy else None)!=data_hash):
        raise ValueError('Generation data, completeness or policy differs')
    if checkpoint is not None:
        weights=Path(checkpoint)/'adapter/adapter_model.safetensors'
        original=Path(summary.get('adapter') or '')/'adapter_model.safetensors'
        if not original.is_file() or digest(original)!=digest(weights):
            raise ValueError('Generation checkpoint differs')
        if summary.get('adapter_sha256',digest(weights) if legacy else None)!=digest(weights):
            raise ValueError('Generation adapter checksum differs')
        version=read(Path(checkpoint)/'checkpoint.json')['policy_version']
        if summary.get('policy_version',version if legacy else None)!=version:
            raise ValueError('Generation step differs')
    elif summary.get('adapter') is not None:
        raise ValueError('Baseline unexpectedly uses an adapter')
    checked=[]
    for case,record in zip(cases,records):
        if (case['id']!=record.get('id') or case['family']!=record.get('family') or
                case['expected']!=record.get('expected')):
            raise ValueError('Generation prediction dataset differs')
        actual=sft.evaluate_output(case,record['raw'],record['finish_reason'],record['completion_tokens'])
        if any(actual[key]!=record[key] for key in ('correct','valid','coordinates')):
            raise ValueError('Saved prediction scores differ from outputs')
        checked.append(actual)
    if (summary.get('coordinates')!=sft.summarize_coordinates(checked) or
            summary.get('correct')!=sum(r['correct'] for r in checked) or
            summary.get('truncated')!=sum(r['finish_reason']=='length' for r in checked)):
        raise ValueError('Generation aggregate differs from predictions')
    return dict(summary,source_data_sha256=data_hash,tool_accuracy=summary['correct']/len(cases),
        predictions_sha256=digest(directory/'predictions.jsonl'),summary_sha256=digest(directory/'summary.json'))


class Flow:
    def __init__(self,args):
        self.args=args;self.output=args.output.resolve();self.started=time.monotonic()
        self.config=sft.policy_config(args.max_new_tokens)
        self.dev=args.eval_data or args.data.with_name('dev.jsonl')
        self.test=args.test_data or args.data.with_name('eval.jsonl')
        self.train_cases=sft.load_cases(args.data);self.dev_cases=sft.load_cases(self.dev)
        sft.check_eval_split(self.train_cases,self.dev_cases)
        self.train_hash=digest(args.data);self.dev_hash=digest(self.dev)
        self.train_python=str(args.train_python or os.environ.get('AIMC_PYTHON') or sys.executable)
        self.vllm_python=str(args.vllm_python or os.environ.get('AIMC_VLLM_PYTHON') or '')
        if not self.vllm_python:raise ValueError('A vLLM interpreter is required')
        if not math.isfinite(args.resume_elapsed_seconds) or args.resume_elapsed_seconds<0 or args.max_seconds<=0:
            raise ValueError('Invalid cumulative time budget')
        if args.resume_elapsed_seconds and not args.resume:raise ValueError('Prior time requires --resume')
        if args.reuse_evaluation and not args.resume:raise ValueError('Reuse requires a resume checkpoint')
        self.step=0;self.checkpoint=None;self.evaluations=[];self.lock_fd=None
        self.owns_output=False
        self.state=dict(status='running',phase='preflight',steps=0,requested_steps=args.steps,
            max_seconds=args.max_seconds,prior_elapsed_seconds=args.resume_elapsed_seconds,
            source_data_sha256=self.train_hash,eval_data_sha256=self.dev_hash,
            eval_examples=len(self.dev_cases),eval_every=args.eval_every,policy=self.config,
            synthetic=True,game_connected=False,dev_generation_backend='vllm',shared_gpu=args.shared_gpu)

    def elapsed(self):
        return self.args.resume_elapsed_seconds+time.monotonic()-self.started

    def publish(self,phase,**details):
        self.state.update(phase=phase,steps=self.step,seconds=self.elapsed(),**details)
        sft.dump(self.output/'training.json',self.state)
        sft.dump(self.output/'phase.json',dict(phase=phase,step=self.step,
            time=datetime.now(timezone.utc).isoformat(),**details))

    def launch(self,phase,python,command,log,timeout,**details):
        self.publish(phase,child_pid=None,**details)
        idle=gpu_ready(self.args.shared_gpu);append(self.output/'preflight.jsonl',dict(phase=phase,**idle))
        if phase=='train' and '--resume' in command:
            command[command.index('--resume-elapsed-seconds')+1]=str(self.elapsed())
        run_process([python,'-B','-m','scripts.experiments.local_map_sft',*command],
            log,timeout,lambda pid:self.publish(phase,child_pid=pid,**details),self.lock_fd)
        self.publish(phase,child_pid=None,**details)

    def adopt(self,source):
        record=sft.sft_checkpoint_record(source,self.config,self.train_hash,self.dev_hash)
        self.step=record['policy_version']
        if self.step>=self.args.steps:raise ValueError('No remaining SFT steps')
        destination=self.output/'checkpoints'/f'checkpoint-{self.step:04d}'
        # Preserve the source evidence, including its manifest, independently.
        shutil.copytree(source,destination)
        self.checkpoint=destination
        self.state['resumed_from']=dict(checkpoint=str(Path(source).resolve()),step=self.step,
            manifest_sha256=digest(Path(source)/'checkpoint.json'))

    def publish_generation(self,directory, *, reused=False):
        generation=validate_generation(directory,self.dev_cases,self.dev_hash,self.config,self.checkpoint,legacy=reused)
        generation.update(step=self.step,elapsed=self.elapsed(),source=str(Path(directory).resolve()))
        generation['reused']=reused
        append(self.output/'generation_steps.jsonl',generation)
        # Reused step10 has no finished loss. Do not invent or rerun one.
        loss_path=self.checkpoint/'eval.json'
        if loss_path.exists():
            loss=read(loss_path)
            if (loss.get('step')!=self.step or loss.get('total')!=len(self.dev_cases) or
                    loss.get('source_data_sha256')!=self.dev_hash or
                    loss.get('loss_aggregation')!='coordinate_token_mean' or
                    not isinstance(loss.get('coordinate_tokens'),int) or loss['coordinate_tokens']<=0 or
                    not isinstance(loss.get('eval_loss'),(int,float)) or not math.isfinite(loss['eval_loss'])):
                raise ValueError('Incomplete or mismatched coordinate loss')
            loss.update(generation_pending=False,coordinates=generation['coordinates'],
                generation=generation,tool_accuracy=generation['tool_accuracy'],elapsed=self.elapsed())
            predictions=self.checkpoint/'eval-predictions.jsonl'
            shutil.copyfile(Path(directory)/'predictions.jsonl',predictions)
            sft.dump(loss_path,loss)
            manifest=read(self.checkpoint/'checkpoint.json')
            manifest['artifacts_sha256'].update({'eval.json':digest(loss_path),
                'eval-predictions.jsonl':digest(predictions)})
            sft.dump(self.checkpoint/'checkpoint.json',manifest)
            append(self.output/'eval_steps.jsonl',loss);self.evaluations.append(loss)
            self.state.update(eval_loss=loss['eval_loss'],eval_step=self.step)
        self.state.update(eval_coordinates=generation['coordinates'],eval_tool_accuracy=generation['tool_accuracy'],
            generation_step=self.step,retained_checkpoints=sft.prune_checkpoints(self.output/'checkpoints'))
        self.publish('dev-evaluated')

    def generate_dev(self):
        directory=self.output/'dev'/f'step-{self.step:04d}'
        self.launch('dev-generation',self.vllm_python,['evaluate','--data',str(self.dev),
            '--output',str(directory),'--adapter',str(self.checkpoint/'adapter'),
            '--max-new-tokens',str(self.args.max_new_tokens),'--temperature','0'],
            self.output/f'dev-{self.step:04d}.log',3600,generation_output=str(directory))
        self.publish_generation(directory)

    def train_to(self,target,initial=False):
        segment=self.output/'segments'/f'to-{target:04d}'
        command=['train-segment','--data',str(self.args.data),'--eval-data',str(self.dev),
            '--output',str(segment),'--checkpoint-output',str(self.output/'checkpoints'),
            '--steps',str(target if not initial else self.args.steps),
            '--max-seconds',str(self.args.max_seconds),'--resume-elapsed-seconds',str(self.elapsed() if self.checkpoint else 0),
            '--lr',str(self.args.lr),'--eval-every',str(self.args.eval_every),
            '--eval-batch-size',str(self.args.eval_batch_size),'--max-new-tokens',str(self.args.max_new_tokens)]
        if self.checkpoint:command+=['--resume',str(self.checkpoint)]
        if initial:command+=['--initial-only']
        self.launch('train',self.train_python,command,self.output/f'train-to-{target:04d}.log',
            max(1,self.args.max_seconds-self.elapsed())+900,active_segment=str(segment),target_step=target)
        report=read(segment/'training.json')
        if report['status']!='completed':raise RuntimeError('Training worker incomplete')
        previous=self.step;self.step=report['steps'];self.checkpoint=Path(report['checkpoint']).resolve()
        for row in rows(segment/'steps.jsonl'):append(self.output/'steps.jsonl',row)
        self.state['resumed_worker']=report.get('resumed_from')
        self.publish('train-finished',active_segment=None)
        return self.step>previous or initial

    def finish(self):
        retained=sft.prune_checkpoints(self.output/'checkpoints');candidates=[]
        for name in retained:
            checkpoint=Path(name);manifest=read(checkpoint/'checkpoint.json');path=checkpoint/'eval.json'
            if not path.exists():continue
            metric=read(path)
            if metric.get('generation_pending',True):continue
            if digest(path)!=manifest['artifacts_sha256']['eval.json']:raise ValueError('Retained eval checksum differs')
            candidates.append(dict(checkpoint=name,adapter=str(checkpoint/'adapter'),
                step=metric['step'],eval_loss=metric['eval_loss']))
        if not candidates:raise RuntimeError('No retained checkpoint has complete dev loss and generation')
        selected=min(candidates,key=lambda x:(x['eval_loss'],-x['step']))
        best=min(self.evaluations,key=lambda x:(x['eval_loss'],-x['step']))
        sft.dump(self.output/'selected-checkpoint.json',dict(selected=selected,candidates=candidates,
            criterion='Lowest dev coordinate loss among retained checkpoints; ties latest',test_scores_used=False,
            global_best_step=best['step'],global_best_eval_loss=best['eval_loss']))
        final_cases=sft.load_cases(self.test);test_hash=digest(self.test)
        for phase,adapter in [('baseline-generation',None),('post-generation',selected['adapter'])]:
            directory=self.output/phase
            command=['evaluate','--data',str(self.test),'--output',str(directory),
                '--max-new-tokens',str(self.args.max_new_tokens),'--temperature','0']
            if adapter:command+=['--adapter',adapter]
            self.launch(phase,self.vllm_python,command,self.output/(phase+'.log'),3600)
            validate_generation(directory,final_cases,test_hash,self.config,Path(adapter).parent if adapter else None)
        self.state['status']='completed';self.publish('complete')

    def execute(self):
        self.output.mkdir(parents=True,exist_ok=False)
        self.owns_output=True
        (self.output/'checkpoints').mkdir();(self.output/'dev').mkdir();(self.output/'segments').mkdir()
        self.publish('preflight')
        if self.args.resume:
            self.adopt(self.args.resume)
            if self.args.reuse_evaluation:
                self.publish_generation(self.args.reuse_evaluation,reused=True)
            else:self.generate_dev()
        else:
            self.train_to(0,initial=True);self.generate_dev()
        while self.step<self.args.steps and self.elapsed()<self.args.max_seconds:
            target=min(self.args.steps,(self.step//self.args.eval_every+1)*self.args.eval_every)
            if not self.train_to(target):break
            self.generate_dev()
        self.state['bounded_cutoff']=self.step<self.args.steps
        self.finish()


def run(args):
    flow=Flow(args)
    lock_path=args.gpu_lock or sft.ROOT/'.runtime/local-map-gpu0.lock'
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    def interrupted(signum,frame):raise KeyboardInterrupt('SFT flow interrupted')
    previous={s:signal.signal(s,interrupted) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        with lock_path.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);flow.lock_fd=lock.fileno()
            flow.execute()
    except BaseException as error:
        if flow.owns_output:
            flow.state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=repr(error))
            flow.publish(flow.state['phase'])
            sft.dump(flow.output/'exit-status.json',dict(status=flow.state['status'],phase=flow.state['phase'],
                error=repr(error),finished_at_utc=datetime.now(timezone.utc).isoformat()))
        raise
    else:
        sft.dump(flow.output/'exit-status.json',dict(status='completed',phase='complete',exit_code=0,
            finished_at_utc=datetime.now(timezone.utc).isoformat()))
    finally:
        for signum,handler in previous.items():signal.signal(signum,handler)
