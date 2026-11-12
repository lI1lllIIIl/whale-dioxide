"""Bounded two-replica BF16 speed comparison on identical real input messages.

Fixed-length output is a timing workload only, never a game action or RL sample.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import signal
import statistics
import time
import traceback

from training.config import ROOT, read_policy
from training.interrupt_grpo import gpu_idle
from training.interrupt_metrics import atomic_json


class TokenClock:
    def __init__(self):
        self.prompt=True
        self.times=[]

    def put(self,value):
        if self.prompt:
            self.prompt=False
        else:
            self.times.extend([time.monotonic()]*value.numel())

    def end(self):
        pass


def timing(started,ended,times,tokens):
    if len(times)!=tokens or tokens<2 or times[-1]<=times[0]:
        raise ValueError('Incomplete token timestamps or fixed-length output')
    return dict(tokens=tokens,first_token_seconds=times[0]-started,
        decode_tokens_per_second=(tokens-1)/(times[-1]-times[0]),
        generation_seconds=ended-started,end_to_end_tokens_per_second=tokens/(ended-started))


def worker(connection,policy_path,index,cases):
    try:
        import torch
        from transformers import GenerationConfig,set_seed
        from training.policy import HFPolicy
        torch.set_num_threads(2)
        policy=HFPolicy(read_policy(policy_path),20261111,trainable=False)
        encoded=[policy.encode(c['messages'],[dict(type='function',function=t) for t in c['tools']]) for c in cases]
        def generate(case_index,seed,n,record):
            set_seed(seed)
            inputs=torch.tensor([encoded[case_index]],device=next(policy.model.parameters()).device)
            options=GenerationConfig(do_sample=True,temperature=1.,top_p=1.,top_k=0,
                repetition_penalty=1.,eos_token_id=policy.stop_ids,pad_token_id=policy.tokenizer.eos_token_id,
                min_new_tokens=n,max_new_tokens=n,use_cache=True,max_time=60)
            clock=TokenClock();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            started=time.monotonic()
            with torch.no_grad():result=policy.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                generation_config=options,streamer=clock if record else None)
            torch.cuda.synchronize();ended=time.monotonic()
            ids=result[0,len(encoded[case_index]):].tolist()
            if not record:return None
            if len(ids)!=n:raise ValueError('Fixed-length timing workload exceeded per-request limit')
            return dict(worker=index,case=case_index,seed=seed,prompt_tokens=len(encoded[case_index]),
                output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),**timing(started,ended,clock.times,n))
        generate(0,20261110+index,32,False)
        connection.send(dict(status='ready',metadata=policy.metadata))
        while True:
            command=connection.recv()
            if command['command']=='quit':break
            row=generate(command['case'],command['seed']+index,128,True)
            connection.send(dict(status='sample',row=row))
    except BaseException:
        connection.send(dict(status='failed',error=traceback.format_exc()))
        raise
    finally:
        connection.close()


def receive(connection,process,deadline):
    while time.monotonic()<deadline:
        if connection.poll(.1):
            response=connection.recv()
            if response['status']=='failed':raise RuntimeError(response['error'])
            return response
        if not process.is_alive():raise RuntimeError('Speed worker exited before its response')
    raise TimeoutError('Speed comparison hard deadline')


def run(output,report,deadline):
    source=ROOT/'runs/interrupt-simple-ppo-20261111-v1'
    cases=[]
    for scene in ('combat','escape'):
        path=source/f'before-{scene}-train/worker-00/member-00/model-requests.jsonl'
        request=json.loads(path.read_text().splitlines()[0])
        cases.append(dict(scene=scene,messages=request['messages'],tools=request['tools'],source=str(path.relative_to(ROOT))))
    atomic_json(output/'inputs.json',cases)
    report['input_sha256']=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest()
    context=multiprocessing.get_context('spawn')
    for label,path in [('08b','configs/policy/qwen35-08b-bf16.json'),('4b','configs/policy/qwen35-4b-interrupt-bf16.json')]:
        children=[]
        try:
            for index in range(2):
                parent,child=context.Pipe();process=context.Process(target=worker,args=(child,path,index,cases))
                process.start();child.close();children.append((parent,process))
            metadata=[receive(c,p,deadline)['metadata'] for c,p in children]
            report['models'][label]=dict(metadata=metadata[0],rows=[])
            for case_index,seed in [(0,20261111),(1,20261111),(1,20261113),(0,20261113)]:
                for c,p in children:c.send(dict(command='generate',case=case_index,seed=seed))
                for c,p in children:
                    row=receive(c,p,deadline)['row'];report['models'][label]['rows'].append(row)
                    print(json.dumps(dict(event='speed_sample',model=label,**row)),flush=True)
                atomic_json(output/'summary.json',report)
            rows=report['models'][label]['rows']
            report['models'][label]['summary']=dict(streams=len(rows),tokens_per_stream=128,
                median_first_token_seconds=statistics.median(r['first_token_seconds'] for r in rows),
                median_decode_tokens_per_second=statistics.median(r['decode_tokens_per_second'] for r in rows),
                median_end_to_end_tokens_per_second=statistics.median(r['end_to_end_tokens_per_second'] for r in rows))
        finally:
            for c,p in children:
                if p.is_alive():
                    try:c.send(dict(command='quit'))
                    except (OSError,EOFError):pass
            for c,p in children:
                p.join(timeout=10)
                if p.is_alive():p.terminate();p.join(timeout=10)
                c.close()
        atomic_json(output/'summary.json',report)
    report['status']='complete'
    report['decode_rate_ratio_4b_over_08b']=report['models']['4b']['summary']['median_decode_tokens_per_second']/report['models']['08b']['summary']['median_decode_tokens_per_second']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-seconds',type=int,default=900);args=parser.parse_args();output=args.output.resolve()
    if output.parent!=ROOT/'runs' or not 300<=args.max_seconds<=900:parser.error('Fresh run and <=900 seconds required')
    before=gpu_idle();output.mkdir(exist_ok=False)
    report=dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),gpu_preflight=before,
        models={},concurrent_generators=2,training=False,game_actions=False,fixed_completion_tokens=128,
        method='Same two saved real message/tool inputs; native tokenizer per model; two frozen replicas; 32-token warmup; fixed 128-token output with EOS suppressed before the limit; both models use identical token timing callbacks',
        limitations=['Frozen two-replica timing workload excludes the dormant training coordinator and optimizer',
                    'Model order 0.8B then 4B; warmed measurements, not randomized hardware order',
                    'Fixed-length outputs are not model behavior or RL samples'])
    atomic_json(output/'summary.json',report)
    def stop(signum,frame):raise TimeoutError('Speed comparison cancelled or at hard deadline')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(args.max_seconds)
    try:run(output,report,time.monotonic()+args.max_seconds)
    except BaseException:report.update(status='failed',error=traceback.format_exc())
    finally:
        signal.alarm(0);report['finished_at']=datetime.now(timezone.utc).isoformat();atomic_json(output/'summary.json',report)
    return 0 if report['status']=='complete' else 1


if __name__=='__main__':raise SystemExit(main())
