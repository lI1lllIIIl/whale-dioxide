import fcntl,inspect,json,time,traceback
from pathlib import Path
r=Path('/workspace/aimc/.runtime/kernel-validation-20261115/root-cause');locks=[]
for name in ['/workspace/aimc/.runtime/local-map-gpu0.lock','/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/control/flow.lock']:
 f=open(name,'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from causal_conv1d import causal_conv1d_fn as native_conv
from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_delta
torch.set_num_threads(4);assert torch.cuda.device_count()==1
ref_delta=inspect.unwrap(hf.torch_chunk_gated_delta_rule);ref_conv=inspect.unwrap(hf.causal_conv1d_fn)
log=open(r/'replay.jsonl','a',buffering=1)
def emit(d):
 line=json.dumps(d);print(line,flush=True);log.write(line+'\n')
def metric(a,b):
 a=a.float();b=b.float();aa=a.square().sum();bb=b.square().sum();dd=(a-b).square().sum()
 return dict(relative_l2=float((dd/aa.clamp_min(1e-30)).sqrt()),cosine=float((a*b).sum()/(aa*bb).sqrt().clamp_min(1e-30)),max_abs=float((a-b).abs().max()),reference_norm=float(aa.sqrt()),candidate_norm=float(bb.sqrt()),finite=bool(torch.isfinite(b).all()))
def unpack(d,requires=False):
 x=torch.empty_strided(d['shape'],d['stride'],dtype=d['data'].dtype,device='cuda');x.copy_(d['data']);return x.requires_grad_(requires)
for key in ['0-conv','30-conv','0-delta','30-delta']:
 data=torch.load(r/(key+'.pt'),map_location='cpu',weights_only=True)
 xs={n:unpack(d,n!='w') for n,d in data['inputs'].items()};dy=unpack(data['upstream']);saved_y=unpack(data['output'])
 def conv_reference():return ref_conv(xs['x'],xs['w'],activation='silu')
 def conv_native():return native_conv(xs['x'],xs['w'],activation='silu')
 def conv_unfused():return torch.nn.functional.silu(native_conv(xs['x'],xs['w'],activation=None))
 def conv_contiguous():return native_conv(xs['x'].contiguous(),xs['w'],activation='silu')
 def conv_contiguous_unfused():return torch.nn.functional.silu(native_conv(xs['x'].contiguous(),xs['w'],activation=None))
 def delta_reference():return ref_delta(**{'query':xs['q'],'key':xs['k'],'value':xs['v'],'g':xs['g'],'beta':xs['beta']},use_qk_l2norm_in_kernel=True)[0]
 def delta_native():return fla_delta(**xs,use_qk_l2norm_in_kernel=True)[0]
 funcs=[('reference',conv_reference),('native_fused',conv_native),('native_unfused',conv_unfused),('native_contiguous',conv_contiguous),('native_contiguous_unfused',conv_contiguous_unfused)] if data['kind']=='conv' else [('reference',delta_reference),('fla',delta_native)]
 reference_y=None;reference_grad=None;grad_names=[n for n,x in xs.items() if x.requires_grad]
 emit(dict(event='case',key=key,inputs={n:dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),min=float(x.min()),max=float(x.max()),rms=float(x.float().square().mean().sqrt())) for n,x in xs.items()},upstream_rms=float(dy.float().square().mean().sqrt()),upstream_stride=list(dy.stride())))
 for name,fn in funcs:
  try:
   torch.cuda.synchronize();start=time.monotonic();y=fn();grads=torch.autograd.grad(y,[xs[n] for n in grad_names],dy);torch.cuda.synchronize()
   y=y.detach();grads={n:g.detach() for n,g in zip(grad_names,grads)}
   if reference_y is None:
    reference_y=y;reference_grad=grads;emit(dict(event='reference',key=key,seconds=time.monotonic()-start,output_vs_capture=metric(saved_y,y)))
   else:emit(dict(event='result',key=key,variant=name,seconds=time.monotonic()-start,output=metric(reference_y,y),gradients={n:metric(reference_grad[n],g) for n,g in grads.items()}))
  except Exception as e:emit(dict(event='error',key=key,variant=name,error=str(e),traceback=traceback.format_exc()))
 del xs,dy,saved_y,reference_y,reference_grad,data,grads,y
 torch.cuda.empty_cache()
emit(dict(event='complete'))
