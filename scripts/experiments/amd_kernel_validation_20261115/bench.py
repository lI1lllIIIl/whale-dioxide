import argparse, fcntl, inspect, json, os, statistics, time, traceback
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--conv-official',action='store_true');args=p.parse_args()
out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
locks=[]
for name in ['/workspace/aimc/.runtime/local-map-gpu0.lock','/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/control/flow.lock']:
    f=open(name,'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
import torch, triton
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.modules.causal_conv1d import causal_conv1d

log=open(out/('official-conv.jsonl' if args.conv_official else 'operators.jsonl'),'a',buffering=1)
def emit(d):
    line=json.dumps(d);print(line,flush=True);log.write(line+'\n')
emit(dict(kind='environment',torch=torch.__version__,hip=torch.version.hip,triton=triton.__version__,target=str(triton.runtime.driver.active.get_current_target()),gpu=torch.cuda.get_device_name(0),count=torch.cuda.device_count()))
assert torch.cuda.device_count()==1
free,total=torch.cuda.mem_get_info();assert free>total*.9,(free,total)
torch.manual_seed(82)

def errors(a,b):
    a=a.float();b=b.float();d=a-b
    return dict(relative_rms=(d.square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-12)).item(),max_abs=d.abs().max().item(),finite=bool(torch.isfinite(b).all()))

def evaluate(fn,base,grad):
    xs=[x.detach().clone().requires_grad_(True) for x in base]
    y=fn(*xs);y.backward(grad)
    return y.detach(),[x.grad.detach() for x in xs]

def timing(fn,base,grad):
    xs=[x.detach().requires_grad_(True) for x in base]
    def run():
        for x in xs:x.grad=None
        fn(*xs).backward(grad)
    start=time.monotonic();run();torch.cuda.synchronize();warm=time.monotonic()-start
    values=[]
    for _ in range(3):
        torch.cuda.synchronize();start=time.monotonic();run();torch.cuda.synchronize();values.append(time.monotonic()-start)
    return dict(warmup_seconds=warm,median_seconds=statistics.median(values),samples_seconds=values)

def run_case(name,shape,base,reference,fast):
    emit(dict(kind='case_start',operator=name,shape=shape))
    try:
        with torch.no_grad():grad=torch.randn_like(reference(*base))
        yr,gr=evaluate(reference,base,grad);yf,gf=evaluate(fast,base,grad)
        forward=errors(yr,yf);backward=[errors(a,b) for a,b in zip(gr,gf)]
        ok=forward['finite'] and forward['relative_rms']<.02 and all(x['finite'] and x['relative_rms']<.05 for x in backward)
        del yr,yf,gr,gf
        result=dict(kind='result',operator=name,shape=shape,forward=forward,backward=backward,passed=ok)
        if ok:
            result['reference']=timing(reference,base,grad);result['fast']=timing(fast,base,grad)
            result['speedup']=result['reference']['median_seconds']/result['fast']['median_seconds']
        emit(result)
    except Exception as e:
        emit(dict(kind='error',operator=name,shape=shape,error=str(e),traceback=traceback.format_exc()))
    torch.cuda.empty_cache()

ref=inspect.unwrap(hf.torch_chunk_gated_delta_rule)
def delta_ref(q,k,v,g,b):return ref(q,k,v,g,b,use_qk_l2norm_in_kernel=True)[0]
def delta_fast(q,k,v,g,b):return chunk_gated_delta_rule(q,k,v,g,b,use_qk_l2norm_in_kernel=True)[0]
def conv_ref(x,w):return torch.nn.functional.silu(torch.nn.functional.conv1d(x,w.unsqueeze(1),padding=3,groups=x.shape[1])[:,:,:x.shape[-1]])
def conv_fast(x,w):return causal_conv1d(x.transpose(1,2),w,activation='silu')[0].transpose(1,2)
if args.conv_official:
    from causal_conv1d import causal_conv1d_fn
    def conv_fast(x,w):return causal_conv1d_fn(x,w,activation='silu')
for t in [128,513,5120]:
    shape=(2,t,32,128)
    base=[torch.randn(shape,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
    base += [-torch.nn.functional.softplus(torch.randn(shape[:-1],device='cuda'))*.3,torch.randn(shape[:-1],device='cuda',dtype=torch.bfloat16).sigmoid()]
    if not args.conv_official:run_case('gated_delta',shape,base,delta_ref,delta_fast)
    del base
    x=torch.randn((2,8192,t),device='cuda',dtype=torch.bfloat16);w=torch.randn((8192,4),device='cuda',dtype=torch.bfloat16)*.1
    run_case('causal_conv_official' if args.conv_official else 'causal_conv_triton_alternative',tuple(x.shape),[x,w],conv_ref,conv_fast)
    del x,w
emit(dict(kind='complete'))
