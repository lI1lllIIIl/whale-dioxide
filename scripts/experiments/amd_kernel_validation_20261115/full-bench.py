import argparse,fcntl,inspect,json,random,statistics,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['baseline','fast'],required=True);a=p.parse_args()
r=Path('/workspace/aimc/.runtime/kernel-validation-20261115');out=r/'evidence';locks=[]
for name in ['/workspace/aimc/.runtime/local-map-gpu0.lock','/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/control/flow.lock']:
 f=open(name,'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from training.policy import HFPolicy
from scripts.experiments.local_map_sft import policy_config,load_cases,encode_cases,completion_losses,SEED
torch.set_num_threads(4)
assert torch.cuda.device_count()==1
free,total=torch.cuda.mem_get_info();assert free>total*.9,(free,total)
def implementation(fn):
 return str(inspect.getclosurevars(fn).nonlocals.get('implementation',fn))
paths={k:implementation(getattr(hf,k)) for k in ['torch_chunk_gated_delta_rule','causal_conv1d_fn']}
print(json.dumps(dict(event='paths',mode=a.mode,implementations=paths)),flush=True)
if a.mode=='fast':
 assert 'chunk_gated_delta_rule' in paths['torch_chunk_gated_delta_rule']
 assert 'CausalConv1d' in paths['causal_conv1d_fn'] or 'causal_conv1d_fn' in paths['causal_conv1d_fn']
policy=HFPolicy(policy_config(2048),SEED,trainable=True,enable_thinking=False)
policy.model.train()
assert policy.model.training and policy.model.is_gradient_checkpointing
data=Path('/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/data/train.jsonl')
tokens=[x for x in encode_cases(policy,load_cases(data)) if any(x[2])]
order=list(range(len(tokens)));random.Random(SEED).shuffle(order);samples=[tokens[i] for i in order[:2]]
params={n:p for n,p in policy.model.named_parameters() if p.requires_grad}
stats=[]
for i in range(3):
 policy.model.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
 losses,counts=completion_losses(policy,samples);loss=losses.sum()/sum(counts);loss.backward();torch.cuda.synchronize()
 row=dict(iteration=i,warmup=i==0,seconds=time.monotonic()-start,loss=float(loss.detach()),peak_bytes=torch.cuda.max_memory_allocated(),finite_gradients=all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params.values()))
 stats.append(row);print(json.dumps(row),flush=True)
 assert row['finite_gradients']
torch.save({n:p.grad.cpu() for n,p in params.items()},out/(a.mode+'-gradients.pt'))
assert not any(p.grad is not None for n,p in policy.model.named_parameters() if 'lora_' not in n)
result=dict(mode=a.mode,policy=policy.config,seed=SEED,input_lengths=[len(p)+len(c) for p,c,_ in samples],coordinate_tokens=sum(counts),implementations=paths,iterations=stats,median_seconds=statistics.median(x['seconds'] for x in stats[1:]),optimizer_steps=0,base_has_no_gradients=True)
(out/(a.mode+'-full.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
