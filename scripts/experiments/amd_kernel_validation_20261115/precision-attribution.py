import fcntl,hashlib,inspect,json,random,time,sys
from pathlib import Path
r=Path('/workspace/aimc/.runtime/kernel-validation-20261115');out=r/'evidence';locks=[]
for name in ['/workspace/aimc/.runtime/local-map-gpu0.lock','/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/control/flow.lock']:
 f=open(name,'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from training.policy import HFPolicy
from scripts.experiments.local_map_sft import policy_config,load_cases,encode_cases,completion_losses,SEED
torch.set_num_threads(4)
assert torch.cuda.device_count()==1
free,total=torch.cuda.mem_get_info();assert free>total*.9
fast_delta,fast_conv=hf.torch_chunk_gated_delta_rule,hf.causal_conv1d_fn
ref_delta,ref_conv=inspect.unwrap(fast_delta),inspect.unwrap(fast_conv)
def path(fn):
 impl=inspect.getclosurevars(fn).nonlocals.get('implementation',fn)
 return impl.__module__+'.'+impl.__qualname__
assert path(fast_delta).startswith('fla.') and path(fast_conv).startswith('causal_conv1d.')
policy=HFPolicy(policy_config(2048),SEED,trainable=True,enable_thinking=False);policy.model.train()
tokens=[x for x in encode_cases(policy,load_cases(Path('/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/data/train.jsonl'))) if any(x[2])]
order=list(range(len(tokens)));random.Random(SEED).shuffle(order);samples=[tokens[i] for i in order[:2]]
params={n:p for n,p in policy.model.named_parameters() if p.requires_grad}
def param_hash():
 h=hashlib.sha256()
 for n,p in params.items():h.update(n.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
initial_hash=param_hash();baseline_grads=None;rows=[]
precision='--precision' in sys.argv
from causal_conv1d import causal_conv1d_fn as native_conv
def unfused_conv(x,weight,bias=None,activation=None,**kwargs):
 y=native_conv(x,weight,bias,activation=None)
 return torch.nn.functional.silu(y) if activation in ('silu','swish') else y
def fp32_delta(q,k,v,g,beta,**kwargs):
 output,state=fast_delta(q.float(),k.float(),v.float(),g.float(),beta.float(),**kwargs)
 return output.to(q.dtype),state
def gradient_error(reference,current):
 aa=bb=dd=ab=0.
 for n,a in reference.items():
  a=a.float();b=current[n].float();assert torch.isfinite(b).all()
  aa+=float(a.square().sum());bb+=float(b.square().sum());dd+=float((a-b).square().sum());ab+=float((a*b).sum())
 return dict(relative_l2=(dd/aa)**.5,cosine=ab/(aa*bb)**.5)
modes=[('paired-baseline',ref_delta,ref_conv),('conv-only',ref_delta,fast_conv),('fla-only',fast_delta,ref_conv),('both',fast_delta,fast_conv),('baseline-repeat',ref_delta,ref_conv)]
if precision:modes=[('paired-baseline',ref_delta,ref_conv),('conv-unfused',ref_delta,unfused_conv),('delta-fp32',fp32_delta,ref_conv)]
filename='precision-attribution.json' if precision else 'attribution.json'
for mode,delta,conv in modes:
 hf.torch_chunk_gated_delta_rule=delta;hf.causal_conv1d_fn=conv
 print(json.dumps(dict(event='start',mode=mode,delta=path(delta),conv=path(conv))),flush=True)
 policy.model.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
 losses,counts=completion_losses(policy,samples);loss=losses.sum()/sum(counts);loss.backward();torch.cuda.synchronize()
 row=dict(mode=mode,seconds=time.monotonic()-start,loss=float(loss.detach()),peak_bytes=torch.cuda.max_memory_allocated(),delta=path(delta),conv=path(conv))
 gradients={n:p.grad.detach().cpu().clone() for n,p in params.items()}
 if baseline_grads is None:
  baseline_grads=gradients
  for previous in ['baseline','fast']:
   prior=torch.load(out/(previous+'-gradients.pt'),weights_only=True,map_location='cpu')
   row['gradient_error_vs_previous_'+previous]=gradient_error(prior,gradients)
   del prior
 else:row['gradient_error']=gradient_error(baseline_grads,gradients)
 row['finite_gradients']=all(bool(torch.isfinite(g).all()) for g in gradients.values())
 del gradients,losses,loss
 rows.append(row);(out/filename).write_text(json.dumps(dict(initial_lora_sha256=initial_hash,rows=rows),indent=2));print(json.dumps(row),flush=True)
final_hash=param_hash();assert final_hash==initial_hash
(out/filename).write_text(json.dumps(dict(initial_lora_sha256=initial_hash,final_lora_sha256=final_hash,optimizer_steps=0,rows=rows),indent=2))
