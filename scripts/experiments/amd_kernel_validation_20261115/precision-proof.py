import fcntl,inspect,json,random,re,time,math,sys
from pathlib import Path
r=Path('/workspace/aimc/.runtime/kernel-validation-20261115/root-cause');locks=[]
for name in ['/workspace/aimc/.runtime/local-map-gpu0.lock','/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/control/flow.lock']:
 f=open(name,'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from causal_conv1d import causal_conv1d_fn as native_conv
from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_delta
from training.policy import HFPolicy
from scripts.experiments.local_map_sft import policy_config,load_cases,encode_cases,completion_losses,SEED
torch.set_num_threads(4);assert torch.cuda.device_count()==1
free,total=torch.cuda.mem_get_info();assert free>total*.9
ref_delta=inspect.unwrap(hf.torch_chunk_gated_delta_rule);ref_conv=inspect.unwrap(hf.causal_conv1d_fn)
def conv_contiguous(x,w,bias=None,activation=None,**kwargs):
 assert bias is None and activation=='silu'
 return torch.nn.functional.silu(native_conv(x,w,activation=None)).contiguous()
class ConvBridge(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w):
  ctx.save_for_backward(x,w);return ref_conv(x,w,activation='silu')
 @staticmethod
 def backward(ctx,dy):
  x,w=ctx.saved_tensors
  with torch.enable_grad():
   x=x.detach().requires_grad_(True);y=torch.nn.functional.silu(native_conv(x,w.detach(),activation=None));dx,=torch.autograd.grad(y,x,dy)
  return dx,None
def conv_bridge(x,w,bias=None,activation=None,**kwargs):
 assert bias is None and activation=='silu' and not w.requires_grad
 return ConvBridge.apply(x,w)
class DeltaBridge(torch.autograd.Function):
 @staticmethod
 def forward(ctx,q,k,v,g,beta):
  ctx.save_for_backward(q,k,v,g,beta);return ref_delta(q,k,v,g,beta,use_qk_l2norm_in_kernel=True)[0]
 @staticmethod
 def backward(ctx,dy):
  with torch.enable_grad():
   xs=[x.detach().requires_grad_(True) for x in ctx.saved_tensors]
   y=fla_delta(*xs,use_qk_l2norm_in_kernel=True)[0];grads=torch.autograd.grad(y,xs,dy)
  return grads
def delta_bridge(q,k,v,g,beta,**kwargs):
 assert kwargs.get('initial_state') is None and not kwargs.get('output_final_state') and kwargs.get('use_qk_l2norm_in_kernel')
 return DeltaBridge.apply(q,k,v,g,beta),None
class ConvFusedBridge(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w):
  ctx.save_for_backward(x,w);return ref_conv(x,w,activation='silu')
 @staticmethod
 def backward(ctx,dy):
  x,w=ctx.saved_tensors
  with torch.enable_grad():
   x=x.detach().requires_grad_(True);y=native_conv(x,w.detach(),activation='silu');dx,=torch.autograd.grad(y,x,dy)
  return dx,None
def conv_fused_bridge(x,w,bias=None,activation=None,**kwargs):
 assert bias is None and activation=='silu' and not w.requires_grad
 return ConvFusedBridge.apply(x,w)
policy=HFPolicy(policy_config(2048),SEED,trainable=True,enable_thinking=False);policy.model.train()
tokens=[x for x in encode_cases(policy,load_cases(Path('/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/data/train.jsonl'))) if any(x[2])]
order=list(range(len(tokens)));random.Random(SEED).shuffle(order);samples=[tokens[i] for i in order[:2]]
params={n:p for n,p in policy.model.named_parameters() if p.requires_grad}
reference_hidden={};hidden_rows={};seen=set();current_mode='baseline'
def metric(a,b):
 a=a.float();b=b.float();aa=float(a.square().sum());bb=float(b.square().sum());dd=float((a-b).square().sum());ab=float((a*b).sum())
 return dict(relative_l2=math.sqrt(dd/max(aa,1e-30)),cosine=ab/max(math.sqrt(aa*bb),1e-30),max_abs=float((a-b).abs().max()))
def hook_for(i):
 def hook(module,inputs,output):
  if i in seen:return
  seen.add(i);x=output if isinstance(output,torch.Tensor) else output[0];x=x[:,-256:].detach().cpu()
  if current_mode=='baseline':reference_hidden[i]=x
  else:hidden_rows[i]=metric(reference_hidden[i],x)
 return hook
for name,module in policy.model.named_modules():
 m=re.search(r'\.language_model\.layers\.(\d+)$',name)
 if m:module.register_forward_hook(hook_for(int(m.group(1))))
def compare_gradients(a,b):
 aa=bb=dd=ab=0.;per_layer={}
 for n,x in a.items():
  x=x.float();y=b[n].float();parts=[float(x.square().sum()),float(y.square().sum()),float((x-y).square().sum()),float((x*y).sum())]
  aa+=parts[0];bb+=parts[1];dd+=parts[2];ab+=parts[3]
  idx=int(re.search(r'\.layers\.(\d+)\.',n).group(1));v=per_layer.setdefault(idx,[0.,0.,0.,0.])
  for j,t in enumerate(parts):v[j]+=t
 return dict(relative_l2=math.sqrt(dd/aa),cosine=ab/math.sqrt(aa*bb),layers=[dict(layer=i,relative_l2=math.sqrt(v[2]/v[0]),cosine=v[3]/math.sqrt(v[0]*v[1])) for i,v in sorted(per_layer.items())])
proof='--proof' in sys.argv
filename='proof-bridge.json' if proof else 'bridge.json'
rows=[];base_grads=None
modes=[('baseline',ref_delta,ref_conv),('conv-unfused-contiguous',ref_delta,conv_contiguous),('reference-forward-native-conv-backward',ref_delta,conv_bridge),('reference-forward-fla-backward',delta_bridge,ref_conv)]
if proof:modes=[('baseline',ref_delta,ref_conv),('reference-forward-both-fast-backward',delta_bridge,conv_fused_bridge)]
for mode,delta,conv in modes:
 current_mode=mode;hidden_rows={};seen=set();hf.torch_chunk_gated_delta_rule=delta;hf.causal_conv1d_fn=conv
 print(json.dumps(dict(event='start',mode=mode)),flush=True);policy.model.zero_grad(set_to_none=True)
 torch.cuda.synchronize();start=time.monotonic();losses,counts=completion_losses(policy,samples);loss=losses.sum()/sum(counts);loss.backward();torch.cuda.synchronize()
 row=dict(mode=mode,seconds=time.monotonic()-start,loss=float(loss.detach()),forward_layers=hidden_rows)
 grads={n:p.grad.detach().cpu().clone() for n,p in params.items()}
 if base_grads is None:base_grads=grads
 else:row['gradients']=compare_gradients(base_grads,grads)
 del grads,losses,loss
 rows.append(row);(r/filename).write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
if proof:
 policy.model.zero_grad(set_to_none=True);policy.model.eval();hf.torch_chunk_gated_delta_rule=ref_delta
 forward_rows=[]
 for precision in ['bf16','fp32']:
  if precision=='fp32':
   torch.cuda.empty_cache();policy.model.float();torch.cuda.empty_cache();torch.set_float32_matmul_precision('highest')
  for variant,conv in [('reference',ref_conv),('unfused-conv',conv_contiguous)]:
   current_mode='baseline' if variant=='reference' else variant;reference_hidden={} if variant=='reference' else reference_hidden
   hidden_rows={};seen=set();hf.causal_conv1d_fn=conv
   print(json.dumps(dict(event='forward_start',precision=precision,variant=variant)),flush=True)
   torch.cuda.synchronize();start=time.monotonic()
   with torch.no_grad():losses,counts=completion_losses(policy,samples);value=float(losses.sum()/sum(counts))
   torch.cuda.synchronize();row=dict(precision=precision,variant=variant,loss=value,seconds=time.monotonic()-start,forward_layers=hidden_rows)
   forward_rows.append(row);(r/'forward-precision.json').write_text(json.dumps(forward_rows,indent=2));print(json.dumps(row),flush=True)
