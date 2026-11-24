"""Single-frame action policy and a bounded on-policy PPO update."""
import math
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from peft import LoraConfig, inject_adapter_in_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from training.objective import generalized_advantages, token_loss, clipped_value_loss

ROOT=Path(__file__).resolve().parents[3]
BENCH=ROOT/'runs/interrupt-action-ttft-5080-20261119-v1'
sys.path.insert(0,str(BENCH))
from bench import ACTIONS as OLD_ACTIONS, MODEL, REV, frame
from fused import install

FIRST_BLOCK=OLD_ACTIONS.index('<挖东-1>')
ATTACK=OLD_ACTIONS.index('<攻击A>')
COMBAT_ACTIONS=[*OLD_ACTIONS[:ATTACK], *(f'<攻击{i:02d}>' for i in range(1,25)), '<nop>']
NOP=len(COMBAT_ACTIONS)-1
FOOD_ACTIONS=[*COMBAT_ACTIONS,'<吃>']
ACTIONS=[*FOOD_ACTIONS,'<举盾>','<收盾>']
BOW_ACTIONS=[*ACTIONS,*(f'<射{i:02d}>' for i in range(1,25))]
SHOTS=len(ACTIONS)
SHOT_SHIFT=27
EAT=NOP+1
FOOD_BIT=1 << 24
RAISE_BIT=1 << 25
LOWER_BIT=1 << 26


def mask_words(mask):
    # Older trajectories stored only combat legality and sampled every block token.
    if isinstance(mask,int):
        return [mask,(1 << (ATTACK-FIRST_BLOCK))-1]
    return mask


class TickPolicy(nn.Module):
    def __init__(self, actions=ACTIONS):
        super().__init__()
        self.actions=actions
        self.tok=AutoTokenizer.from_pretrained(MODEL)
        names=[self.tok.encode(t[1:-1],add_special_tokens=False) for t in self.actions]
        base=Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
                      device_map='cuda:0',attn_implementation='sdpa').eval()
        self.net=base.model.language_model.requires_grad_(False)
        weight=self.net.embed_tokens.weight
        assert self.tok.add_tokens(self.actions,special_tokens=True)==len(self.actions)
        ids=[self.tok.convert_tokens_to_ids(t) for t in self.actions]
        self.first=ids[0]
        assert ids==list(range(self.first,self.first+len(ids))) and all(
            self.tok.encode(t,add_special_tokens=False)==[i] for t,i in zip(self.actions,ids))
        initial=torch.stack([weight[parts].float().mean(0) for parts in names])
        self.rows=nn.Parameter(initial)
        self.head=nn.Parameter(initial.clone()*.1)
        self.value=nn.Linear(initial.shape[1],1,device='cuda',dtype=torch.float32)
        nn.init.zeros_(self.value.weight);nn.init.zeros_(self.value.bias)
        # Adapt the last MLP for this bounded first update; all earlier base weights stay frozen.
        name=f'layers.{len(self.net.layers)-1}.mlp.down_proj'
        self.net=inject_adapter_in_model(LoraConfig(r=8,lora_alpha=16,lora_dropout=0,
            target_modules=[name],bias='none'),self.net)
        with torch.no_grad():install(self.net)
        self.register_buffer('action_indices',torch.arange(len(self.actions),device='cuda'),persistent=False)
        self.graphs={}
        self.eval()

    def encode(self,obs,history):
        assert len(history)==10
        text,_=frame({**obs,'nearby_entities':[]})
        rows=[text.removesuffix('\n动作')]
        origin=obs['local_map']['origin']
        slots=0
        for mob in obs['nearby_entities']:
            slot=mob['slot']
            if mob.get('can_melee', True):
                slots |= 1 << (slot-1)
            offset=[math.floor(mob['position'][axis])-o for axis,o in zip('xyz',origin)]
            rows.append(f'{slot:02d} {mob["name"]} '+' '.join(f'{v:+d}' for v in offset))
            if 'can_melee' in mob:
                rows[-1]+=f" 可攻击{int(mob['can_melee'])}"
            if '<射01>' in self.actions:
                if 'primed' in mob:rows[-1]+=f" 引信{int(mob['primed'])}"
                rows[-1]+=f" 可射{int(mob['can_shoot'])}"
                if mob['can_shoot']:slots |= 1 << (SHOT_SHIFT+slot-1)
            if '<举盾>' in self.actions and 'archery' in mob:
                archer=mob['archery']
                rows[-1]+=f" 持弓{int(archer['bow'])} 视线{int(archer['line_of_sight'])} 拉弓{int(archer['drawing'])}"
        equipment=obs.get('equipment')
        if equipment is not None:
            swords={'wooden_sword':'木剑','stone_sword':'石剑','iron_sword':'铁剑',None:'空手'}
            best=equipment['best_sword']
            rows.append(f"最强剑 {swords.get(best,best)} 有盾{int(equipment['has_shield'])} 有弓{int(equipment['has_bow'])} 箭矢{equipment['arrows']}")
        if '<举盾>' in self.actions:
            shield=obs['shield_state']
            rows.append(f"副手盾{int(shield['equipped'])} 举盾{int(shield['raised'])} 副手使用{int(shield['using_offhand'])} 冷却{shield['cooldown']}")
            if shield['raised']:slots |= LOWER_BIT
            elif shield['equipped'] and not shield['cooldown']:slots |= RAISE_BIT
        if '<吃>' in self.actions:
            food=obs['food_state']
            rows.append(f"生命 {food['health']:.1f} 饥饿 {food['hunger']} 有食物 {int(bool(food['available']))} 进食中 {int(food['eating'])}")
            if food['can_eat']:slots |= FOOD_BIT
        if '<射01>' in self.actions:
            bow=obs['bow_state']
            state=f"目标{bow['target_slot'] or 0:02d} 蓄力{bow['draw_ticks']}"
            if equipment is None:state=f"有弓{int(bow['equipped'])} 箭{bow['arrows']} "+state
            rows.append(state)
        rows.extend(['最近10个动作 '+''.join(history),'动作'])
        text='\n'.join(rows)
        ids=self.tok.encode(text,add_special_tokens=False)
        assert [i-self.first for i in ids if self.first<=i<self.first+len(self.actions)]==[self.actions.index(a) for a in history]
        return ids,([slots,obs['block_mask']] if 'block_mask' in obs else slots)

    def forward(self,x,last,mask):
        slots,block_mask=mask.unbind()
        expanded=x-self.first
        use=(expanded>=0)&(expanded<len(self.actions))
        source=self.net.embed_tokens(x.masked_fill(use,0))
        emb=torch.where(use[...,None],F.embedding(expanded.clamp(0,len(self.actions)-1),self.rows).to(source.dtype),source)
        # Graph capture otherwise materializes a causal mask while eager PPO skips it.
        # Match the sampled path for this single right-padded observation.
        width=x.shape[1]
        causal=torch.ones((width,width),dtype=torch.bool,device=x.device).tril()[None,None]
        masks={'linear_attention':None,'full_attention':causal}
        hidden=self.net(inputs_embeds=emb,attention_mask=masks,use_cache=False).last_hidden_state[0].index_select(0,last)[0].float()
        bit=(self.action_indices-ATTACK).clamp(0,23)
        attack=(self.action_indices>=ATTACK)&(self.action_indices<NOP)&(((slots >> bit) & 1).bool())
        eat=(self.action_indices==EAT)&((slots & FOOD_BIT)!=0)
        raise_shield=(self.action_indices==EAT+1)&((slots & RAISE_BIT)!=0)
        lower_shield=(self.action_indices==EAT+2)&((slots & LOWER_BIT)!=0)
        block_bit=(self.action_indices-FIRST_BLOCK).clamp(0,ATTACK-FIRST_BLOCK-1)
        block=(self.action_indices>=FIRST_BLOCK)&(self.action_indices<ATTACK)&(((block_mask >> block_bit)&1).bool())
        valid=(self.action_indices<FIRST_BLOCK)|block|(self.action_indices==NOP)|attack|eat|raise_shield|lower_shield
        if len(self.actions)>SHOTS:
            shot_slot=(self.action_indices-SHOTS).clamp(0,23)
            shoot=(self.action_indices>=SHOTS)&(((slots >> (SHOT_SHIFT+shot_slot)) & 1).bool())
            valid=valid|shoot
        return F.log_softmax(F.linear(hidden,self.head).masked_fill(~valid,-torch.inf),dim=0),self.value(hidden)[0]

    @staticmethod
    def width(n):
        return math.ceil(n/64)*64

    def inputs(self,ids,count):
        width=self.width(len(ids))
        return (torch.tensor(ids+[0]*(width-len(ids)),device='cuda').view(1,-1),
                torch.tensor([len(ids)-1],device='cuda'),torch.tensor(mask_words(count),device='cuda'))

    @torch.no_grad()
    def warm(self,width):
        x=torch.zeros((1,width),device='cuda',dtype=torch.long)
        last=torch.tensor([width-1],device='cuda');slots=torch.tensor(mask_words(1),device='cuda')
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self(x,last,slots)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): logp,v=self(x,last,slots)
        self.graphs[width]=(graph,x,last,slots,logp,v)

    @torch.no_grad()
    def decide(self,ids,count,rng=None):
        """Sample at T=1 with a rollout RNG, otherwise take the best legal action."""
        w=self.width(len(ids))
        if w not in self.graphs:self.warm(w)
        graph,x,last,slots,lp,v=self.graphs[w]
        data=torch.tensor(ids+[0]*(w-len(ids))+[len(ids)-1,*mask_words(count)],dtype=torch.long).to('cuda',non_blocking=True)
        x.copy_(data[:w].view(1,-1));last.copy_(data[w:w+1]);slots.copy_(data[w+1:])
        graph.replay()
        result=torch.cat([lp,v.view(1)]).tolist()
        if rng is None:
            action=max(range(len(self.actions)),key=result.__getitem__)
        else:
            action=rng.choices(range(len(self.actions)),weights=[math.exp(x) for x in result[:-1]])[0]
        return dict(a=action,lp=result[action],v=result[-1])

    def learned(self):
        return {n:p for n,p in self.named_parameters() if p.requires_grad}


def update(policy,episodes,output,optimizer=None,version=1):
    params=policy.learned()
    before={n:p.detach().cpu().clone() for n,p in params.items()}
    if optimizer is None:
        optimizer=torch.optim.AdamW(list(params.values()),lr=1e-5,weight_decay=0)
    samples=[]
    for steps,bootstrap in episodes:
        adv,returns=generalized_advantages([s['reward'] for s in steps],[s['v'] for s in steps],1.,.99,bootstrap)
        for s,a,r in zip(steps,adv,returns):
            if not s['forced']: samples.append((s,a,r))
    assert samples and any(abs(a)>1e-6 for _,a,_ in samples)
    random.Random(19122).shuffle(samples)
    errors=[]; losses=[]
    # Verify unchanged-policy likelihood and critic before the first optimizer step.
    with torch.no_grad():
        for s,_,_ in samples[::max(1,len(samples)//32)]:
            lp,v=policy(*policy.inputs(s['ids'],s['slots']))
            errors.append(max(abs(lp[s['a']].item()-s['lp']),abs(v.item()-s['v'])))
    assert max(errors)<.02,errors
    for offset in range(0,len(samples),32):
        batch=samples[offset:offset+32];optimizer.zero_grad(set_to_none=True)
        total=0.
        for s,adv,ret in batch:
            lp,v=policy(*policy.inputs(s['ids'],s['slots']))
            def t(x):return torch.tensor([x],device='cuda')
            loss=token_loss(lp[s['a']].view(1),t(s['lp']),adv,.2).mean()+.5*clipped_value_loss(
                v.view(1),t(s['v']),t(ret),.2).mean()
            (loss/len(batch)).backward()
            total+=loss.detach().item()/len(batch)
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        optimizer.step();losses.append(total)
        print('PPO',len(losses),len(batch),round(total,6),flush=True)
    delta={n:(p.detach().float().cpu()-before[n].float()).norm().item() for n,p in params.items()}
    assert delta['rows']>0 and delta['head']>0 and delta['value.weight']>0 and any(
        v>0 for n,v in delta.items() if 'lora_' in n)
    target=output/'checkpoint.pt'
    torch.save(dict(version=version,revision=REV,actions=policy.actions,first_action_id=policy.first,
                    params={n:p.detach().cpu() for n,p in params.items()},optimizer=optimizer.state_dict()),target)
    return dict(samples=len(samples),steps=len(losses),losses=losses,delta_norm=delta,
                max_replay_error=max(errors),checkpoint=str(target),gamma=1.,gae_lambda=.99)

