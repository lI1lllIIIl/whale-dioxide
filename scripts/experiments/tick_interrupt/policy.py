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

from .action_scope import NO_BLOCKS, placement_bits, project, stamp
from training.objective import generalized_advantages, token_loss, clipped_value_loss

COLLECTION_WIDTHS = range(320, 961, 64)
PPO_BATCH_SIZE = 128
PPO_MICROBATCH = 16
NOGRAD_BATCH = 32
PPO_KL_BETA = .04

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
HANDOFF_ACTION = '<交回>'
HANDOFF_ACTIONS = [*BOW_ACTIONS, HANDOFF_ACTION]
SHOTS=len(ACTIONS)
SHOT_END=len(BOW_ACTIONS)
SHOT_SHIFT=27
HANDOFF_LOCK_BIT = 1 << (SHOT_SHIFT + 24)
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
    def __init__(self, actions=ACTIONS, *, contextual_value=False, lora_layers=1):
        super().__init__()
        self.actions=actions
        self.contextual_value=contextual_value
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
        self.value=nn.Linear(initial.shape[1]+(2 if contextual_value else 0),1,device='cuda',dtype=torch.float32)
        nn.init.zeros_(self.value.weight);nn.init.zeros_(self.value.bias)
        depth = len(self.net.layers)
        if not 1 <= lora_layers <= depth:
            raise ValueError(f'LoRA layer count must be between 1 and {depth}')
        self.lora_layers = lora_layers
        targets = [f'layers.{i}.mlp.down_proj' for i in range(depth-lora_layers, depth)]
        self.net=inject_adapter_in_model(LoraConfig(r=8,lora_alpha=16,lora_dropout=0,
            target_modules=targets,bias='none'),self.net)
        with torch.no_grad():install(self.net)
        self.register_buffer('action_indices',torch.arange(len(self.actions),device='cuda'),persistent=False)
        self.graphs={}
        self.eval()

    def encode(self,obs,history):
        assert len(history)==10
        text,_=frame({**obs,'nearby_entities':[]})
        rows=[text.removesuffix('\n动作')]
        origin=obs['local_map']['origin']
        if 'drop_map' in obs:
            rows.append('落差图 .为无落差 数字为到下方地面的格数 ?为未加载')
            rows.extend(obs['drop_map']['rows'])
            state=obs['environment_state']
            oxygen=state['oxygen']
            rows.append(f"着火 {int(state['on_fire'])} 氧气 {oxygen if oxygen is not None else '未知'} 水中 {int(state['in_water'])} 岩浆中 {int(state['in_lava'])}")

        # Historical trajectories carry raw health, but did not encode it.
        show_hostile_health = obs.get('combat_observation_schema') == 'hostile_health_v1'
        slots=0
        for mob in obs['nearby_entities']:
            slot=mob['slot']
            if mob.get('can_melee', True) and mob.get('slot_owner', True):
                slots |= 1 << (slot-1)
            offset=[math.floor(mob['position'][axis])-o for axis,o in zip('xyz',origin)]
            rows.append(f'{slot:02d} {mob["name"]} '+' '.join(f'{v:+d}' for v in offset))
            if show_hostile_health and mob.get('type') == 'hostile' and mob.get('health') is not None:
                rows[-1] += f" 生命{mob['health']:.1f}"
            if mob.get('requested') and 'line_of_sight' in mob:
                rows[-1] += f" 指定目标 视线{int(mob['line_of_sight'])}"
            if 'can_melee' in mob:
                rows[-1]+=f" 可攻击{int(mob['can_melee'])}"
            if '<射01>' in self.actions:
                if 'primed' in mob:rows[-1]+=f" 引信{int(mob['primed'])}"
                rows[-1]+=f" 可射{int(mob['can_shoot'])}"
                if mob['can_shoot']:slots |= 1 << (SHOT_SHIFT+slot-1)
            if '<举盾>' in self.actions and 'archery' in mob:
                archer=mob['archery']
                rows[-1]+=f" 持弓{int(archer['bow'])} 视线{int(archer['line_of_sight'])} 拉弓{int(archer['drawing'])}"
        if HANDOFF_ACTION in self.actions:
            if obs.get('handoff_locked'):
                slots |= HANDOFF_LOCK_BIT
            target_slots = ' '.join(f"{mob['slot']:02d}:{mob['name']}" for mob in obs['nearby_entities']
                                    if mob.get('requested') and mob.get('slot_owner', True))
            rows.append(f"指定击杀 {target_slots or '无可见目标'} 剩余{obs.get('requested_remaining', 0)}")
        if 'survival_food' in obs:
            objective = obs['survival_food']
            goals = {'hunt_animal':'狩猎取肉', 'kill_hostile':'击杀指定怪物',
                     'survive':'遇敌生存，可选择击杀' if 'item_drops' in objective else '遇敌生存'}
            rows.append('任务 ' + goals[objective['objective']])
            if 'armor' in objective:
                rows.append('护甲 ' + ' '.join(item or '无' for item in objective['armor']))
            tracks_sources = 'target_picked' in objective
            if 'meat_picked' in objective:
                label = '已拾同种肉' if tracks_sources else '已拾肉'
                rows.append(f"{label} {int(objective['meat_picked'])}")
            if tracks_sources:
                picked = objective['target_picked']
                text_picked = '未知' if picked is None else ' '.join(f'{k}×{v}' for k,v in sorted(picked.items())) or '无'
                rows.append('已拾指定目标战利品 ' + text_picked)
            def describe(drop):
                position = f"{drop['name']} {drop['dx']:+d} {drop['dy']:+d} {drop['dz']:+d}"
                if not tracks_sources:
                    return position
                source = {True:'指定目标', False:'其他来源', None:'来源未知'}[drop.get('target_source')]
                return f"{position} {source}"
            if 'food_drops' in objective:
                drops = [describe(d) for d in objective['food_drops']]
                rows.append('地上肉 ' + (' '.join(drops) if drops else '无'))
            if 'item_drops' in objective:
                meat = {item['name'] for item in objective.get('food_drops', [])}
                other = [describe(d) for d in objective['item_drops'] if d['name'] not in meat]
                label = '其他掉落物 ' if 'food_drops' in objective else '附近掉落物 '
                rows.append(label + (' '.join(other) if other else '无'))
        equipment=obs.get('equipment')
        if equipment is not None:
            swords={'wooden_sword':'木剑','stone_sword':'石剑','iron_sword':'铁剑',None:'空手'}
            best=equipment['best_sword']
            rows.append(f"最强剑 {swords.get(best,best)} 有盾{int(equipment['has_shield'])} 有弓{int(equipment['has_bow'])} 箭矢{equipment['arrows']}")
        melee=obs.get('melee_state')
        if melee is not None:
            rows.append(f"近战冷却 距上次攻击{melee['ticks_since_attack']}/{melee['cooldown_ticks']} 就绪{int(melee['ready'])}")
        if '<举盾>' in self.actions:
            shield=obs['shield_state']
            rows.append(f"副手盾{int(shield['equipped'])} 举盾{int(shield['raised'])} 副手使用{int(shield['using_offhand'])} 冷却{shield['cooldown']}")
            if shield['raised'] or shield.get('equipping'):slots |= LOWER_BIT
            elif shield.get('can_raise', shield['equipped'] and not shield['cooldown']):slots |= RAISE_BIT
        if '<吃>' in self.actions:
            food=obs['food_state']
            rows.append(f"生命 {food['health']:.1f} 饥饿 {food['hunger']} 有食物 {int(bool(food['available']))} 进食中 {int(food['eating'])}")
            if food['can_eat']:slots |= FOOD_BIT
        if '<射01>' in self.actions:
            bow=obs['bow_state']
            state=f"目标{bow['target_slot'] or 0:02d} 蓄力{bow['draw_ticks']}"
            if equipment is None:state=f"有弓{int(bow.get('available', bow['equipped']))} 箭{bow['arrows']} "+state
            rows.append(state)
        rows.extend(['最近10个动作 '+''.join(history),'动作'])
        text='\n'.join(rows)
        ids=self.tok.encode(text,add_special_tokens=False)
        assert [i-self.first for i in ids if self.first<=i<self.first+len(self.actions)]==[self.actions.index(a) for a in history]
        physical=[slots,obs['block_mask']] if 'block_mask' in obs else slots
        return ids,project(obs,physical,getattr(self,'action_scope',None))

    def forward(self,x,last,mask,critic_features=None,*,return_hidden=False):
        slots,block_mask=mask.unbind()
        scope=getattr(self,'action_scope',None)
        if scope is not None:
            block_mask=block_mask & (0 if scope==NO_BLOCKS else placement_bits())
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
            shoot=(self.action_indices>=SHOTS)&(self.action_indices<SHOT_END)&(((slots >> (SHOT_SHIFT+shot_slot)) & 1).bool())
            valid=valid|shoot
        if HANDOFF_ACTION in self.actions:
            handoff = self.action_indices == self.actions.index(HANDOFF_ACTION)
            valid = valid | (handoff & ((slots & HANDOFF_LOCK_BIT) == 0))
        logp = F.log_softmax(F.linear(hidden,self.head).masked_fill(~valid,-torch.inf),dim=0)
        if return_hidden:
            return logp, hidden
        if self.contextual_value:
            context = hidden.new_zeros(2) if critic_features is None else critic_features
            return logp, self.value(torch.cat((hidden,context)))[0]
        return logp, self.value(hidden)[0]

    @staticmethod
    def width(n):
        return math.ceil(n/64)*64

    def inputs(self,ids,count,critic_features=None):
        width=self.width(len(ids))
        inputs=(torch.tensor(ids+[0]*(width-len(ids)),device=self.head.device).view(1,-1),
                torch.tensor([len(ids)-1],device=self.head.device),torch.tensor(mask_words(count),device=self.head.device))
        if self.contextual_value and critic_features is not None:
            return (*inputs,torch.tensor(critic_features,device=self.head.device,dtype=torch.float32))
        return inputs

    def batch_inputs(self,items):
        """Pack [(ids, slots, critic_features), ...] into right-padded GPU tensors."""
        device = self.head.device
        width = self.width(max(len(ids) for ids, _, _ in items))
        x = torch.zeros((len(items), width), device=device, dtype=torch.long)
        last = torch.empty(len(items), device=device, dtype=torch.long)
        masks = []
        for row, (ids, count, _) in enumerate(items):
            n = len(ids)
            x[row, :n] = torch.tensor(ids, device=device, dtype=torch.long)
            last[row] = n - 1
            masks.append(mask_words(count))
        mask = torch.tensor(masks, device=device, dtype=torch.long)
        if self.contextual_value and any(cf is not None for _, _, cf in items):
            features = torch.tensor(
                [[0., 0.] if cf is None else list(cf) for _, _, cf in items],
                device=device, dtype=torch.float32)
            return x, last, mask, features
        return x, last, mask, None

    def forward_batch(self,x,last,mask,critic_features=None,*,return_hidden=False):
        bsz, width = x.shape
        slots, block_mask = mask[:, 0], mask[:, 1]
        scope = getattr(self, 'action_scope', None)
        if scope is not None:
            block_mask = block_mask & (0 if scope == NO_BLOCKS else placement_bits())
        expanded = x - self.first
        use = (expanded >= 0) & (expanded < len(self.actions))
        source = self.net.embed_tokens(x.masked_fill(use, 0))
        emb = torch.where(use[..., None], F.embedding(expanded.clamp(0, len(self.actions) - 1), self.rows).to(source.dtype), source)
        causal = torch.ones((width, width), dtype=torch.bool, device=x.device).tril()[None, None]
        masks = {'linear_attention': None, 'full_attention': causal}
        out = self.net(inputs_embeds=emb, attention_mask=masks, use_cache=False).last_hidden_state
        hidden = out[torch.arange(bsz, device=x.device), last].float()
        idx = self.action_indices[None, :]
        slots_col = slots[:, None]
        block_col = block_mask[:, None]
        bit = (idx - ATTACK).clamp(0, 23)
        attack = (idx >= ATTACK) & (idx < NOP) & (((slots_col >> bit) & 1).bool())
        eat = (idx == EAT) & ((slots_col & FOOD_BIT) != 0)
        raise_shield = (idx == EAT + 1) & ((slots_col & RAISE_BIT) != 0)
        lower_shield = (idx == EAT + 2) & ((slots_col & LOWER_BIT) != 0)
        block_bit = (idx - FIRST_BLOCK).clamp(0, ATTACK - FIRST_BLOCK - 1)
        block = (idx >= FIRST_BLOCK) & (idx < ATTACK) & (((block_col >> block_bit) & 1).bool())
        valid = (idx < FIRST_BLOCK) | block | (idx == NOP) | attack | eat | raise_shield | lower_shield
        if len(self.actions) > SHOTS:
            shot_slot = (idx - SHOTS).clamp(0, 23)
            shoot = (idx >= SHOTS) & (idx < SHOT_END) & (((slots_col >> (SHOT_SHIFT + shot_slot)) & 1).bool())
            valid = valid | shoot
        if HANDOFF_ACTION in self.actions:
            handoff = idx == self.actions.index(HANDOFF_ACTION)
            valid = valid | (handoff & ((slots_col & HANDOFF_LOCK_BIT) == 0))
        logp = F.log_softmax(F.linear(hidden, self.head).masked_fill(~valid, -torch.inf), dim=-1)
        if return_hidden:
            return logp, hidden
        if self.contextual_value:
            context = hidden.new_zeros((bsz, 2)) if critic_features is None else critic_features
            return logp, self.value(torch.cat((hidden, context), dim=-1)).squeeze(-1)
        return logp, self.value(hidden).squeeze(-1)

    @torch.no_grad()
    def warm(self,width):
        x=torch.zeros((1,width),device='cuda',dtype=torch.long)
        last=torch.tensor([width-1],device='cuda');slots=torch.tensor(mask_words(1),device='cuda')
        context=torch.zeros(2,device='cuda') if self.contextual_value else None
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self(x,last,slots,context)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): logp,v=self(x,last,slots,context)
        self.graphs[width]=(graph,x,last,slots,context,logp,v)

    @torch.no_grad()
    def decide(self,ids,count,rng=None,critic_features=None,*,temperature=1.0,top_k=0,top_p=1.0):
        """Sample with optional temperature/top_k/top_p when rng is set, otherwise greedy argmax."""
        w=self.width(len(ids))
        if w not in self.graphs:self.warm(w)
        graph,x,last,slots,context,lp,v=self.graphs[w]
        data=torch.tensor(ids+[0]*(w-len(ids))+[len(ids)-1,*mask_words(count)],dtype=torch.long).to('cuda',non_blocking=True)
        x.copy_(data[:w].view(1,-1));last.copy_(data[w:w+1]);slots.copy_(data[w+1:])
        if context is not None:
            if critic_features is None:
                context.zero_()
            else:
                context.copy_(torch.as_tensor(critic_features,dtype=torch.float32),non_blocking=True)
        graph.replay()
        result=torch.cat([lp,v.view(1)]).tolist()
        if rng is None:
            action=max(range(len(self.actions)),key=result.__getitem__)
        else:
            logps=result[:-1]
            if temperature==1.0 and (not top_k or top_k<=0) and top_p>=1.0:
                action=rng.choices(range(len(self.actions)),weights=[math.exp(x) for x in logps])[0]
            else:
                inv_t=1.0/max(1e-6,float(temperature))
                legal=[(i,x*inv_t) for i,x in enumerate(logps) if math.isfinite(x)]
                legal.sort(key=lambda item:-item[1])
                if top_k and top_k>0:
                    legal=legal[:int(top_k)]
                m=legal[0][1]
                probs=[(i,math.exp(s-m)) for i,s in legal]
                total=sum(p for _,p in probs)
                probs=[(i,p/total) for i,p in probs]
                if 0.0<top_p<1.0:
                    kept,acc=[],0.0
                    for i,p in probs:
                        kept.append((i,p))
                        acc+=p
                        if acc>=top_p:
                            break
                    probs=kept
                action=rng.choices([i for i,_ in probs],weights=[p for _,p in probs])[0]
        return dict(a=action,lp=result[action],v=result[-1])

    def learned(self):
        return {n:p for n,p in self.named_parameters() if p.requires_grad}

    def save_checkpoint(self,target,optimizer,version):
        from .training_reward import reward_fields
        protocol = getattr(self, "protocol", None)
        metadata = dict(protocol=protocol, **reward_fields(protocol, getattr(self, "reward_variant", None))) if protocol else {}
        metadata.update(stamp(getattr(self,"action_scope",None)))
        if getattr(self, "objective_hostile_reward", False):
            metadata["objective_hostile_reward"] = self.objective_hostile_reward
        decision_ticks = getattr(self, "decision_ticks", None)
        if decision_ticks and decision_ticks != 1:
            metadata["decision_ticks"] = decision_ticks
        replay_optimizer = getattr(self, 'critic_replay_optimizer', None)
        replay_state = (replay_optimizer.state_dict() if replay_optimizer is not None
                        else getattr(self, 'critic_replay_optimizer_state', None))
        if replay_state is not None:
            metadata['critic_replay_optimizer'] = replay_state
        torch.save(dict(version=version,revision=REV,actions=self.actions,first_action_id=self.first,
                        contextual_value=self.contextual_value,lora_layers=self.lora_layers,
                        **metadata,
                        params={n:p.detach().cpu() for n,p in self.learned().items()},
                        optimizer=optimizer.state_dict()),target)


@torch.no_grad()
def fit_replay_ridge(hidden, targets, weights, value_head, strength):
    # A separate unpenalized intercept calibrates the mean on the same
    # weighted pool as the replay loss. Regularize changes in the slope.
    x = hidden.detach().cpu().double()
    y = targets.detach().cpu().double().flatten()
    w = weights.detach().cpu().double().flatten()
    w = w/w.sum()
    center = w@x
    target_mean = w@y
    x = x-center
    prior = value_head.weight.detach().cpu().double().flatten()
    gram = x.T@(w[:,None]*x)
    gram.diagonal().add_(strength)
    slope = torch.linalg.solve(gram, x.T@(w*(y-target_mean))+strength*prior)
    bias = target_mean-center@slope
    value_head.weight.copy_(slope.reshape_as(value_head.weight))
    value_head.bias.copy_(bias.reshape_as(value_head.bias))


class BatchPolicyReference(nn.Module):
    def __init__(self, policy, fixed_actor):
        super().__init__()
        self.policy = policy
        params = policy.learned()
        expected = {name for name in params if not name.startswith('value.')}
        if set(fixed_actor) != expected:
            raise ValueError('The frozen SFT reference differs from the learned actor parameters')
        self.fixed = {'policy.' + name: fixed_actor[name].detach().to(params[name], copy=True) for name in expected}

    def forward(self, *inputs):
        return self.policy.forward_batch(*inputs)[0]

    @torch.no_grad()
    def logits(self, inputs):
        return torch.func.functional_call(self, self.fixed, inputs)


def update(policy,episodes,output,optimizer=None,version=1,*,gae_lambda=.99,episode_balanced=False,epochs=1,
           microbatch=PPO_MICROBATCH,sil_samples=None,sil_coef=.1,critic_replay=None,critic_replay_epochs=None,
           gamma=1.,min_episode_decisions=1,sft_reference=None,sft_anchors=None,sft_coef=0.,
           critic_replay_batch_size=None,critic_replay_bias_limit=None,episode_advantages=None,value_coef=.5,kl_beta=None,critic_replay_current=False):
    if type(epochs) is not int or epochs < 1:
        raise ValueError('epochs must be a positive integer')
    if type(microbatch) is not int or microbatch < 1:
        raise ValueError('microbatch must be a positive integer')
    if type(min_episode_decisions) is not int or min_episode_decisions < 1:
        raise ValueError('min_episode_decisions must be a positive integer')
    if critic_replay_epochs is None:
        critic_replay_epochs = 32 if getattr(policy, 'protocol', None) == 'survival_food_v4' else 4
    if type(critic_replay_epochs) is not int or critic_replay_epochs < 1:
        raise ValueError('critic_replay_epochs must be a positive integer')
    if critic_replay_batch_size is not None and (type(critic_replay_batch_size) is not int or critic_replay_batch_size < 1):
        raise ValueError('critic_replay_batch_size must be a positive integer')
    if episode_advantages is not None and len(episode_advantages)!=len(episodes):
        raise ValueError('Need one group-relative advantage per episode')
    if value_coef < 0:
        raise ValueError('Value loss coefficient must be nonnegative')
    if sft_coef < 0 or (sft_coef and (not sft_anchors or not (
            sft_anchors.get('samples') or (sft_anchors.get('pairs') and sft_anchors.get('food'))))):
        raise ValueError('Positive SFT coefficient requires sealed contrast pairs and food frames')
    params=policy.learned()
    before={n:p.detach().cpu().clone() for n,p in params.items()}
    if optimizer is None:
        optimizer=torch.optim.AdamW(list(params.values()),lr=1e-5,weight_decay=0)
    samples=[]
    current_value_rows=[]
    for episode_index,(steps,bootstrap) in enumerate(episodes):
        adv,returns=generalized_advantages([s['reward'] for s in steps],[s['v'] for s in steps],gamma,gae_lambda,bootstrap)
        if episode_advantages is not None:
            adv=[episode_advantages[episode_index]]*len(steps)
        eligible = max(min_episode_decisions, sum(not step['forced'] for step in steps))
        for s,a,r in zip(steps,adv,returns):
            if not s['forced']:
                samples.append((s,a,r,eligible))
                current_value_rows.append((s,r,eligible))
    assert samples and (episode_advantages is not None or any(abs(a)>1e-6 for _,a,_,_ in samples))
    random.Random(19122 + version if episode_balanced else 19122).shuffle(samples)
    if episode_balanced and episode_advantages is None:
        total_weight = sum(1 / eligible for _, _, _, eligible in samples)
        mean = sum(adv / eligible for _, adv, _, eligible in samples) / total_weight
        variance = sum((adv - mean)**2 / eligible for _, adv, _, eligible in samples) / total_weight
        if variance > 0:
            scale = math.sqrt(variance) + 1.e-8
            samples = [(step, (adv - mean) / scale, ret, eligible) for step, adv, ret, eligible in samples]
    batch_size = PPO_BATCH_SIZE if episode_balanced else 32
    if kl_beta is None:
        kl_beta = PPO_KL_BETA if episode_balanced else 0.
    errors, losses, reference_kl, anchor_nll = [], [], [], []
    ratio_count=clip_count=0
    fixed_reference = BatchPolicyReference(policy,sft_reference) if kl_beta and sft_reference is not None else None
    # The recorded values were produced by the single-frame rollout path.
    max_batched_logp_error = 0.
    replay_count = min(32, len(samples))
    with torch.no_grad():
        for i in range(replay_count):
            s = samples[i * len(samples) // replay_count][0]
            lp, value = policy(*policy.inputs(s['ids'], s['slots'], s.get('critic_features')))
            errors.append(max(abs(lp[s['a']].item() - s['lp']), abs(value.item() - s['v'])))
    assert max(errors) < .02, errors
    # Freeze the KL reference and clipping baseline in the geometry of each update.
    # Epoch shuffling changes chunk membership and potentially its padded width.
    epoch_batches = []
    with torch.no_grad():
        for epoch in range(epochs):
            order = list(range(len(samples)))
            if epoch:
                random.Random(19122 + version * 100 + epoch).shuffle(order)
            batches = []
            for offset in range(0, len(order), batch_size):
                batch = order[offset:offset + batch_size]
                indices = sorted(batch, key=lambda i: len(samples[i][0]['ids']))
                chunks = []
                for start in range(0, len(indices), microbatch):
                    chunk = indices[start:start + microbatch]
                    items = [(samples[i][0]['ids'], samples[i][0]['slots'],
                              samples[i][0].get('critic_features')) for i in chunk]
                    inputs = policy.batch_inputs(items)
                    lps, old_v_batch = policy.forward_batch(*inputs)
                    reference_lps = fixed_reference.logits(inputs) if fixed_reference is not None else lps
                    actions = torch.tensor([samples[i][0]['a'] for i in chunk], device=lps.device)
                    recorded = torch.tensor([samples[i][0]['lp'] for i in chunk], device=lps.device, dtype=lps.dtype)
                    logp_error = (lps.gather(1, actions[:, None]).squeeze(1) - recorded).abs().max().item()
                    max_batched_logp_error = max(max_batched_logp_error, logp_error)
                    chunks.append((chunk, old_v_batch.cpu(), reference_lps.cpu() if kl_beta else None))
                batches.append((batch, chunks))
            epoch_batches.append(batches)
    sil_indexed = []
    if sil_samples and sil_coef > 0:
        sil_refs = [None] * len(sil_samples)
        if kl_beta:
            sil_order = sorted(range(len(sil_samples)), key=lambda idx: len(sil_samples[idx]['ids']))
            with torch.no_grad():
                for start in range(0, len(sil_order), NOGRAD_BATCH):
                    chunk = sil_order[start:start + NOGRAD_BATCH]
                    items = [(sil_samples[i]['ids'], sil_samples[i]['slots'], sil_samples[i].get('critic_features')) for i in chunk]
                    inputs = policy.batch_inputs(items)
                    if fixed_reference is not None:
                        lps = fixed_reference.logits(inputs)
                    else:
                        lps, _ = policy.forward_batch(*inputs)
                    for row, idx in enumerate(chunk):
                        sil_refs[idx] = lps[row].cpu()
        sil_indexed = [(sil_samples[i], sil_refs[i]) for i in range(len(sil_samples))]
    sil_losses = []
    anchor_rng = random.Random(88122 + version)
    for epoch, batches in enumerate(epoch_batches):
        for batch, chunks in batches:
            optimizer.zero_grad(set_to_none=True)
            total_weight = sum(1 / samples[i][3] for i in batch) if episode_balanced else len(batch)
            total = divergence = 0.
            for chunk_indices, old_v_batch, reference in chunks:
                chunk = [samples[i] for i in chunk_indices]
                items = [(s['ids'], s['slots'], s.get('critic_features')) for s, _, _, _ in chunk]
                lps, vs = policy.forward_batch(*policy.batch_inputs(items))
                device = lps.device
                act = torch.tensor([s['a'] for s, _, _, _ in chunk], device=device, dtype=torch.long)
                old_lp = torch.tensor([s['lp'] for s, _, _, _ in chunk], device=device, dtype=torch.float32)
                adv_t = torch.tensor([adv for _, adv, _, _ in chunk], device=device, dtype=torch.float32)
                ret_t = torch.tensor([ret for _, _, ret, _ in chunk], device=device, dtype=torch.float32)
                weights = torch.tensor(
                    [(1 / eligible if episode_balanced else 1.) / total_weight for _, _, _, eligible in chunk],
                    device=device, dtype=torch.float32)
                chosen_lp = lps[torch.arange(len(chunk), device=device), act]
                ratio = (chosen_lp - old_lp).exp()
                ratio_count += ratio.numel()
                clip_count += int(((ratio.detach()<.8)|(ratio.detach()>1.2)).sum())
                actor_per = -torch.minimum(ratio * adv_t, ratio.clamp(0.8, 1.2) * adv_t)
                per_sample = actor_per
                if value_coef:
                    value_per = clipped_value_loss(vs, old_v_batch.to(device), ret_t, .2)
                    per_sample = per_sample + value_coef * value_per
                if kl_beta:
                    old_full = reference.to(device)
                    legal = old_full.isfinite()
                    safe_old = torch.where(legal, old_full, torch.zeros_like(old_full))
                    safe_new = torch.where(legal, lps, torch.zeros_like(lps))
                    kl_per = (torch.where(legal, safe_old.exp(), torch.zeros_like(safe_old)) * (safe_old - safe_new)).sum(dim=-1)
                    divergence += float((kl_per.detach() * weights).sum())
                    per_sample = per_sample + kl_beta * kl_per
                chunk_loss = (per_sample * weights).sum()
                chunk_loss.backward()
                total += float(chunk_loss.detach())
            if sft_coef:
                if sft_anchors.get('samples'):
                    ordered=sorted([(anchor_rng.choice(sft_anchors['samples']),1/3) for _ in range(3)],
                                   key=lambda item:len(item[0]['ids']))
                else:
                    pair = anchor_rng.choice(sft_anchors['pairs'])
                    food = anchor_rng.choice(sft_anchors['food'])
                    ordered = sorted([(row,.25) for row in pair]+[(food,.50)],key=lambda item:len(item[0]['ids']))
                nll = 0.
                for offset in range(0,len(ordered),microbatch):
                    anchor_chunk = ordered[offset:offset+microbatch]
                    inputs = policy.batch_inputs([(r['ids'],r['slots'],None) for r,_ in anchor_chunk])
                    lp,_ = policy.forward_batch(*inputs)
                    a = torch.tensor([r['a'] for r,_ in anchor_chunk],device=lp.device)
                    weights = torch.tensor([w for _,w in anchor_chunk],device=lp.device)
                    term = -(lp.gather(1,a[:,None]).squeeze(1)*weights).sum()
                    if not torch.isfinite(term):
                        raise ValueError('Illegal label in sealed SFT anchors')
                    (sft_coef*term).backward()
                    nll += float(term.detach())
                anchor_nll.append(nll)
                total += sft_coef*nll
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            optimizer.step();losses.append(total)
            if kl_beta:
                reference_kl.append(divergence)
            print('PPO',len(losses),len(batch),round(total,6),flush=True)
        if sil_indexed:
            sil_order = list(sil_indexed)
            random.Random(29122 + version * 100 + epoch).shuffle(sil_order)
            for offset in range(0, len(sil_order), batch_size):
                chunk_batch = sil_order[offset:offset + batch_size]
                optimizer.zero_grad(set_to_none=True)
                total_w = sum(item['weight'] for item, _ in chunk_batch)
                packed = sorted(chunk_batch, key=lambda entry: len(entry[0]['ids']))
                sil_total = 0.
                for sub in range(0, len(packed), microbatch):
                    chunk = packed[sub:sub + microbatch]
                    items = [(s['ids'], s['slots'], s.get('critic_features')) for s, _ in chunk]
                    lps, _ = policy.forward_batch(*policy.batch_inputs(items))
                    device = lps.device
                    act = torch.tensor([s['a'] for s, _ in chunk], device=device, dtype=torch.long)
                    weights = torch.tensor([s['weight'] / total_w for s, _ in chunk], device=device, dtype=torch.float32)
                    nll = -lps[torch.arange(len(chunk), device=device), act]
                    per_sample = sil_coef * nll
                    if kl_beta:
                        old_full = torch.stack([ref for _, ref in chunk]).to(device)
                        legal = old_full.isfinite()
                        safe_old = torch.where(legal, old_full, torch.zeros_like(old_full))
                        safe_new = torch.where(legal, lps, torch.zeros_like(lps))
                        kl_per = (torch.where(legal, safe_old.exp(), torch.zeros_like(safe_old)) * (safe_old - safe_new)).sum(dim=-1)
                        per_sample = per_sample + kl_beta * kl_per
                    chunk_loss = (per_sample * weights).sum()
                    chunk_loss.backward()
                    sil_total += float(chunk_loss.detach())
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
                optimizer.step()
                sil_losses.append(sil_total)
                print('SIL', len(sil_losses), len(chunk_batch), round(sil_total, 6), flush=True)
    critic_replay_metrics = None
    if critic_replay or critic_replay_current:
        value_rows = list(current_value_rows)
        for steps, bootstrap in (critic_replay or []):
            _, returns = generalized_advantages([s['reward'] for s in steps], [s['v'] for s in steps], gamma, gae_lambda, bootstrap)
            eligible = max(min_episode_decisions, sum(not step['forced'] for step in steps))
            for s, r in zip(steps, returns):
                if not s['forced']:
                    value_rows.append((s, r, eligible))
        value_rows.sort(key=lambda entry: len(entry[0]['ids']))
        hiddens, targets, vweights = [], [], []
        with torch.no_grad():
            for start in range(0, len(value_rows), NOGRAD_BATCH):
                chunk = value_rows[start:start + NOGRAD_BATCH]
                items = [(s['ids'], s['slots'], s.get('critic_features')) for s, _, _ in chunk]
                _, hidden = policy.forward_batch(*policy.batch_inputs(items), return_hidden=True)
                if policy.contextual_value:
                    cf = torch.tensor([[0., 0.] if s.get('critic_features') is None else list(s['critic_features'])
                                       for s, _, _ in chunk], device=hidden.device, dtype=torch.float32)
                    hidden = torch.cat((hidden, cf), dim=-1)
                hiddens.append(hidden.detach())
                targets.extend(r for _, r, _ in chunk)
                vweights.extend(1. / eligible for _, _, eligible in chunk)
        H = torch.cat(hiddens, dim=0)
        Y = torch.tensor(targets, device=H.device, dtype=torch.float32)
        W = torch.tensor(vweights, device=H.device, dtype=torch.float32)
        W = W / W.sum()
        with torch.no_grad():
            residual = policy.value(H).squeeze(-1) - Y
            mse_before = float((W * residual.square()).sum())
            bias_before = float((W * residual).sum())
        vopt = getattr(policy, 'critic_replay_optimizer', None)
        if vopt is None:
            vopt = torch.optim.AdamW(policy.value.parameters(), lr=3e-4, weight_decay=0)
            saved_state = getattr(policy, 'critic_replay_optimizer_state', None)
            if saved_state is not None:
                vopt.load_state_dict(saved_state)
                policy.critic_replay_optimizer_state = None
            policy.critic_replay_optimizer = vopt
        count = len(Y)
        batch = min(critic_replay_batch_size or count,count)
        gen = torch.Generator().manual_seed(29123+version)
        indices = None
        cursor = count
        for _ in range(critic_replay_epochs):
            vopt.zero_grad(set_to_none=True)
            if batch == count:
                x,target,weights = H,Y,W
            else:
                if cursor >= count:
                    indices = torch.randperm(count,generator=gen,device='cpu').to(H.device)
                    cursor = 0
                idx = indices[cursor:cursor+batch]
                cursor += batch
                x,target,weights = H[idx],Y[idx],W[idx]*(count/len(idx))
            pred = policy.value(x).squeeze(-1)
            vloss = (weights * (pred - target).square()).sum()
            vloss.backward()
            torch.nn.utils.clip_grad_norm_(policy.value.parameters(), 1., error_if_nonfinite=True)
            vopt.step()
        with torch.no_grad():
            residual = policy.value(H).squeeze(-1) - Y
            mse_after = float((W * residual.square()).sum())
            bias_after = float((W * residual).sum())
        smallbatch_bias = bias_after
        if critic_replay_bias_limit is not None and abs(bias_after)>critic_replay_bias_limit:
            fit_replay_ridge(H,Y,W,policy.value,.03)
            # Moments computed against the previous linear head are stale.
            vopt.state.clear()
            for parameter in policy.value.parameters():
                optimizer.state.pop(parameter,None)
            with torch.no_grad():
                residual = policy.value(H).squeeze(-1)-Y
                mse_after = float((W*residual.square()).sum())
                bias_after = float((W*residual).sum())
            if abs(bias_after)>critic_replay_bias_limit:
                raise RuntimeError(f'Ridge replay bias {bias_after} exceeds {critic_replay_bias_limit}')
        critic_replay_metrics = dict(frames=len(value_rows), past_episodes=len(critic_replay),
                                     epochs=critic_replay_epochs, mse_before=mse_before, mse_after=mse_after,
                                     bias_before=bias_before, bias_after=bias_after)
        if critic_replay_bias_limit is not None:
            critic_replay_metrics.update(smallbatch_bias=smallbatch_bias,
                ridge_applied=abs(smallbatch_bias)>critic_replay_bias_limit,bias_limit=critic_replay_bias_limit)
        if critic_replay_batch_size is not None:
            critic_replay_metrics.pop('epochs')
            critic_replay_metrics.update(steps=critic_replay_epochs,batch_size=batch)
        print('CRITIC_REPLAY', critic_replay_metrics, flush=True)
    delta={n:(p.detach().float().cpu()-before[n].float()).norm().item() for n,p in params.items()}
    assert delta['rows']>0 and delta['head']>0 and (delta['value.weight']>0 if value_coef else delta['value.weight']==0) and any(
        v>0 for n,v in delta.items() if 'lora_' in n)
    target=output/'checkpoint.pt'
    policy.save_checkpoint(target,optimizer,version)
    metrics = dict(samples=len(samples),steps=len(losses),losses=losses,delta_norm=delta,
                max_replay_error=max(errors),max_batched_logp_error=max_batched_logp_error,checkpoint=str(target),gamma=gamma,gae_lambda=gae_lambda,min_episode_decisions=min_episode_decisions)
    metrics['clip_fraction']=clip_count/ratio_count
    if episode_advantages is not None:
        metrics.update(algorithm='grpo',episode_advantages=episode_advantages,value_coef=value_coef)
    if kl_beta or epochs > 1:
        metrics.update(epochs=epochs, minibatch_frames=batch_size, microbatch_frames=microbatch,
                       kl_beta=kl_beta, reference_kl=reference_kl,
                       kl_reference='fixed_sft' if fixed_reference is not None else 'round_start')
    if anchor_nll:
        metrics.update(sft_coef=sft_coef,sft_nll=anchor_nll,sft_pair_pool=len(sft_anchors.get('pairs',[])),
                       sft_food_pool=len(sft_anchors.get('food',[])))
        if sft_anchors.get('samples'):
            metrics['sft_sample_pool']=len(sft_anchors['samples'])
    if sil_losses:
        metrics.update(sil_samples=len(sil_indexed), sil_coef=sil_coef, sil_losses=sil_losses)
    if critic_replay_metrics is not None:
        metrics['critic_replay'] = critic_replay_metrics
    return metrics

