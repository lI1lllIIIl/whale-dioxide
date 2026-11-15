from pathlib import Path
import json,math,torch
torch.set_num_threads(4)
r=Path('/workspace/aimc/.runtime/kernel-validation-20261115/evidence')
baseline=json.loads((r/'baseline-full.json').read_text());fast=json.loads((r/'fast-full.json').read_text())
assert baseline['policy']==fast['policy'] and baseline['seed']==fast['seed'] and baseline['input_lengths']==fast['input_lengths']
bg=torch.load(r/'baseline-gradients.pt',map_location='cpu',weights_only=True);fg=torch.load(r/'fast-gradients.pt',map_location='cpu',weights_only=True)
assert bg.keys()==fg.keys()
norm=diff=dot=fnorm=0.;worst=[]
for k in bg:
 a=bg[k].float();b=fg[k].float();assert torch.isfinite(a).all() and torch.isfinite(b).all()
 aa=float(a.square().sum());bb=float(b.square().sum());dd=float((a-b).square().sum());ab=float((a*b).sum())
 norm+=aa;fnorm+=bb;diff+=dd;dot+=ab
 if aa>0:worst.append(dict(name=k,relative_l2=math.sqrt(dd/aa),reference_squared_norm=aa))
relative=math.sqrt(diff/norm);cosine=dot/math.sqrt(norm*fnorm)
loss0=baseline['iterations'][-1]['loss'];loss1=fast['iterations'][-1]['loss'];lossdiff=abs(loss0-loss1)
result=dict(scope='same two real SFT examples, full Qwen3.5-9B LoRA forward and backward, no optimizer step, gradient checkpointing enabled',baseline_seconds=baseline['median_seconds'],fast_seconds=fast['median_seconds'],speedup=baseline['median_seconds']/fast['median_seconds'],baseline_loss=loss0,fast_loss=loss1,loss_absolute_difference=lossdiff,gradient_relative_l2=relative,gradient_cosine=cosine,gradient_parameters=len(bg),input_lengths=baseline['input_lengths'],coordinate_tokens=baseline['coordinate_tokens'],baseline_peak_bytes=max(x['peak_bytes'] for x in baseline['iterations']),fast_peak_bytes=max(x['peak_bytes'] for x in fast['iterations']),thresholds=dict(max_gradient_relative_l2=.05,max_loss_absolute_difference=.02),passed=relative<.05 and lossdiff<.02,worst_gradient_errors=sorted(worst,key=lambda x:x['relative_l2'],reverse=True)[:10])
(r/'comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
