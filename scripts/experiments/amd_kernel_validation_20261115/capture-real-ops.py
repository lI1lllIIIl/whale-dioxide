import fcntl,inspect,json,random,time,hashlib
from pathlib import Path
r=Path('/workspace/aimc/.runtime/kernel-validation-20261115/root-cause');r.mkdir(exist_ok=True);locks=[]
for name in ['/workspace/aimc/.runtime/local-map-gpu0.lock','/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/control/flow.lock']:
 f=open(name,'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from training.policy import HFPolicy
from scripts.experiments.local_map_sft import policy_config,load_cases,encode_cases,completion_losses,SEED
torch.set_num_threads(4);assert torch.cuda.device_count()==1
free,total=torch.cuda.mem_get_info();assert free>total*.9
ref_delta=inspect.unwrap(hf.torch_chunk_gated_delta_rule);ref_conv=inspect.unwrap(hf.causal_conv1d_fn)
original_forward=hf.Qwen3_5GatedDeltaNet.forward
active_layer=None;captured={};targets={0,30}
def pack(t):
 return dict(data=t.detach().cpu(),shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype))
def capture_forward(self,*args,**kwargs):
 global active_layer
 prior=active_layer;active_layer=self.layer_idx
 try:return original_forward(self,*args,**kwargs)
 finally:active_layer=prior
def record(kind,inputs,output):
 if active_layer not in targets:return
 key=f'{active_layer}-{kind}'
 if key not in captured:
  captured[key]=dict(layer=active_layer,kind=kind,inputs={n:pack(t) for n,t in inputs.items()},output=pack(output))
  print(json.dumps(dict(event='captured_input',key=key,shape=list(output.shape),stride=list(output.stride()))),flush=True)
 if output.requires_grad:
  def hook(gradient):
   if 'upstream' not in captured[key]:
    captured[key]['upstream']=pack(gradient)
    print(json.dumps(dict(event='captured_upstream',key=key,stride=list(gradient.stride()))),flush=True)
  output.register_hook(hook)
def conv(x,w,bias=None,activation=None,**kwargs):
 y=ref_conv(x,w,bias,activation=activation);record('conv',dict(x=x,w=w),y);return y
def delta(q,k,v,g,beta,**kwargs):
 y,state=ref_delta(q,k,v,g,beta,**kwargs);record('delta',dict(q=q,k=k,v=v,g=g,beta=beta),y);return y,state
hf.Qwen3_5GatedDeltaNet.forward=capture_forward;hf.causal_conv1d_fn=conv;hf.torch_chunk_gated_delta_rule=delta
policy=HFPolicy(policy_config(2048),SEED,trainable=True,enable_thinking=False);policy.model.train()
tokens=[x for x in encode_cases(policy,load_cases(Path('/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/data/train.jsonl'))) if any(x[2])]
order=list(range(len(tokens)));random.Random(SEED).shuffle(order);samples=[tokens[i] for i in order[:2]]
losses,counts=completion_losses(policy,samples);loss=losses.sum()/sum(counts);print('LOSS',float(loss),flush=True);loss.backward();torch.cuda.synchronize()
for key,data in captured.items():
 assert 'upstream' in data,key
 torch.save(data,r/(key+'.pt'))
 print('SAVED',key,flush=True)
(r/'capture.json').write_text(json.dumps(dict(loss=float(loss.detach()),seed=SEED,input_lengths=[len(p)+len(c) for p,c,_ in samples],operators=list(captured),optimizer_steps=0),indent=2))
