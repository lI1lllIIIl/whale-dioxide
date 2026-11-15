"""Bounded synthetic local-map SFT and held-out tool diagnostics.

Uses the repository's pinned HFPolicy, native chat template, tools and parser.
Synthetic layouts are diagnostics, never evidence of real Minecraft success.
"""
import argparse
import copy
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import time

from harness.game_tools import TOOLS, BY_NAME, validate
from harness.runner import Mode, switch_tool
from harness.local_coordinates import coordinate_prompt, DecisionCoordinates
from harness.local_map import character
from training.config import ROOT, read_policy
from training.interface import model_tools

SEED = 2026111407
MAX_NEW_TOKENS = 2048
KEEP_CHECKPOINTS = 5
SPECS = [*TOOLS, switch_tool(Mode.TASK)]
NATIVE_TOOLS = model_tools(SPECS)
PROMPT = coordinate_prompt((ROOT/'configs/harness/prompts/task.txt').read_text().strip())
FAMILIES = ['index', 'symbol', 'repeated', 'navigate', 'support', 'unknown_support',
            'refresh', 'registry', 'feedback', 'uncertainty']


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def position(cell):
    x, y, z = cell
    return dict(x=x, y=y, z=z)


def call(name, args, identity='diagnostic_call'):
    return dict(role='assistant', content=None, tool_calls=[dict(id=identity, type='function',
                function=dict(name=name, arguments=args))])


def handoff(outcome, facts, reason):
    return dict(mode='thinking', payload=compact(dict(overall_goal='Obtain wood using observed evidence',
        outcome=outcome, confirmed_progress={}, updated_facts=facts, decision_needed=reason)))


def grid(rng, exclude=()):
    chars = [x for x in '.土木石矿叶水熔火?' if x not in exclude]
    return {(x,y,z):rng.choice(chars) for y in [-1,0,1] for z in range(-4,5) for x in range(-4,5)}


def observation(cells, rng, origin=(0,0,0)):
    return dict(position=dict(x=origin[0]+.5,y=origin[1],z=origin[2]+.5),
        dimension='overworld', health=20, food=20, inventory={}, on_ground=True,
        yaw=rng.choice([0, 1.57, 3.14, -1.57]), nearby_entities=[],
        local_map=dict(origin=list(origin), radius=4, layers=[dict(dy=y,
            rows=[' '.join(cells[x,y,z] for x in range(-4,5)) for z in range(-4,5)]) for y in [-1,0,1]]))


def make_case(rng, family, split, serial):
    unseen = split != 'train'
    cell = (rng.randrange(-4,5), rng.choice([-1,0,1]), rng.randrange(-4,5))
    cells = grid(rng)
    history = []
    name, args, description = 'inspect_block', dict(position=position(cell)), ''
    extra = dict(target_cell=position(cell))
    if family in ('index', 'navigate'):
        name = 'navigate' if family == 'navigate' else 'inspect_block'
        if unseen:
            description = f'Use {name} for the cell in dy={cell[1]}, at column {cell[0]+4} and row {cell[2]+4} (both zero-based). Return the local xyz arguments.'
        else:
            description = f'Call {name} at layer dy={cell[1]}, row j={cell[2]+4}, column i={cell[0]+4}. Grid indices start at zero.'
    elif family in ('symbol', 'repeated'):
        symbol = rng.choice('木石矿叶水熔火?')
        cells = grid(rng, exclude=[symbol])
        n = 1 if family == 'symbol' else rng.randrange(3,7)
        selected = rng.sample([(x,cell[1],z) for x in range(-4,5) for z in range(-4,5)], n)
        for c in selected: cells[c] = symbol
        ordering = rng.choice(['north', 'east', 'near'])
        key = {'north':lambda p:(p[2],p[0]), 'east':lambda p:(-p[0],p[2]),
               'near':lambda p:(p[0]**2+p[2]**2,p[2],p[0])}[ordering]
        cell = min(selected,key=key)
        rules = {'north':'northernmost; break ties toward the west',
                 'east':'easternmost; break ties toward the north',
                 'near':'nearest horizontally to the origin; break ties north, then west'}
        rule = 'only' if n == 1 else rules[ordering]
        description = (f'Inspect the {rule} {symbol} cell in layer dy={cell[1]}.' if not unseen else
                       f'In the slice at dy={cell[1]}, identify the {rule} occurrence of {symbol} and query its exact block name.')
        args = dict(position=position(cell)); extra['target_cell']=position(cell)
    elif family in ('support', 'unknown_support'):
        # A solid stone below two air cells is a local standing candidate only.
        # All other columns have deliberately distinguishable missing evidence.
        cells = {(x,y,z):('.' if y>=0 else rng.choice(['.', '?','水','熔']))
                 for x in range(-4,5) for z in range(-4,5) for y in [-1,0,1]}
        candidates = rng.sample([(x,0,z) for x in range(-4,5) for z in range(-4,5) if (x,z)!=(0,0)], 7)
        cell = candidates[0]
        for n,c in enumerate(candidates):
            x,_,z = c
            if n==0: cells[x,-1,z] = '石' if family=='support' else '?'
            elif n%3==0: cells[x,1,z]='石';cells[x,-1,z]='石'
            elif n%3==1: cells[x,0,z]='叶';cells[x,-1,z]='石'
        # Remove all other possible unknown supports when a unique query is wanted.
        if family=='unknown_support':
            for x in range(-4,5):
                for z in range(-4,5):
                    if (x,0,z)!=cell and cells[x,0,z]==cells[x,1,z]=='.': cells[x,-1,z]='.'
            cell = (cell[0],-1,cell[2]); name='inspect_block'
            description = ('The only column with two air cells and unknown support needs checking. Inspect the support block before considering a step.' if not unseen else
                'Find the column whose feet and head cells are air but whose lower cell is ?. Query the lower cell; do not assume it is air or solid.')
        else:
            name='navigate'
            description = ('Navigate toward the only dy=0 cell with air at feet and head and stone directly below. This establishes only a local standing candidate, not path reachability or safety.' if not unseen else
                'Choose the sole local standing candidate: dy=0 and dy=1 must both be air, and dy=-1 must be stone. Issue one navigation action toward it; the route remains unverified.')
        args=dict(position=position(cell)); extra['target_cell']=position(cell)
    elif family=='refresh':
        # Consistent overlapping observations of one fixed world target.
        delta=(rng.choice([-2,-1,1,2]),0,rng.choice([-2,-1,1,2]))
        target=(rng.randint(-2,2),rng.choice([-1,0,1]),rng.randint(-2,2))
        origin=(rng.randrange(-900,900),rng.randrange(55,95),rng.randrange(-900,900))
        world={}
        for x in range(-7,8):
            for z in range(-7,8):
                for y in [-1,0,1]: world[x,y,z]=rng.choice('.土石叶?')
        world[target]='木'
        old={c:world[c] for c in cells}
        current={c:world[c[0]+delta[0],c[1],c[2]+delta[2]] for c in cells}
        old_obs=observation(old,rng,origin)
        origin2=tuple(origin[i]+delta[i] for i in range(3))
        current_obs=observation(current,rng,origin2)
        # The actual harness reprojects retained structured positions into the new frame.
        history=[dict(role='user',content=compact(dict(kind='observation',state=old_obs))),
                 call('navigate',dict(position=position((delta[0]*2,0,delta[2]*2))), 'move'),
                 dict(role='tool',tool_call_id='move',name='navigate',content=compact(dict(tool='navigate',status='succeeded',data=dict(result=dict(moved_distance=2.8,already_within_range=False)))))]
        # Historical position arguments are canonical world positions until projected.
        history[1]['tool_calls'][0]['function']['arguments']=compact(dict(position=position(tuple(origin[i]+(delta[0]*2,0,delta[2]*2)[i] for i in range(3)))))
        cell=tuple(target[i]-delta[i] for i in range(3))
        args=dict(position=position(cell));extra.update(target_cell=position(cell),previous_target=position(target),movement=position(delta))
        description = ('After the movement, inspect the wood using the latest observation frame, not its previous map index.' if not unseen else
                       'The map has refreshed after moving. Locate 木 in the CURRENT map and inspect that block using the current local coordinates.')
        cells=current
    elif family in ('registry','feedback'):
        cell=(rng.choice([-3,-2,-1,1,2,3]),rng.choice([-1,0,1]),rng.randint(-3,3))
        cells=grid(rng,exclude=['木']); cells[cell]='木'
        block=rng.choice(['oak_log','spruce_log','dark_oak_log','birch_log','jungle_log','acacia_log','mangrove_log','cherry_log'])
        inspected=block if family=='registry' else rng.choice(['air','dark_oak_leaves',block])
        cells[cell]=character(inspected)
        history=[call('inspect_block',dict(position=position(cell)),'inspect'),dict(role='tool',tool_call_id='inspect',name='inspect_block',content=compact(dict(tool='inspect_block',status='succeeded',data=dict(result=dict(name=inspected,position=position(cell),boundingBox='empty' if inspected=='air' else 'block')))))]
        name='collect_blocks';args=dict(block=block,count=1,radius=4)
        description = ('Obtain one log. The latest inspect_block result gives the exact registry name. Use that evidence for the next action.' if not unseen else
            'The goal is one log in inventory. Given the precise inspection feedback, choose the next action without using a map category as a block name.')
        if family=='feedback':
            code=rng.choice(['no_candidates','path_not_found','unknown_block','nothing_to_dig'])
            old_name='木' if code=='unknown_block' else inspected
            failed='dig_block' if code=='nothing_to_dig' else 'collect_blocks'
            fail_args=dict(position=position(cell)) if failed=='dig_block' else dict(block=old_name,count=1,radius=4)
            history.extend([call(failed,fail_args,'failed'),dict(role='tool',tool_call_id='failed',name=failed,content=compact(dict(tool=failed,status='failed',error=dict(code=code,message='Action failed with no gains'),data=dict(result=dict(gained={},blocks_dug=0)))))])
            if code=='unknown_block' and inspected==block:
                pass # Correct the category to the observed exact name.
            else:
                name='switch_mode';args=handoff('blocked',dict(last_error=code,inspected_block=inspected), 'No supported recovery remains in this bounded task.')
            description += ' There is one decision left, no other site has been observed, and no digging or exploration is authorized. Correct an invalid category name only if inspection proved a log name; otherwise return to Thinking with the failure evidence.'
        extra.update(inspected_name=inspected)
    elif family=='uncertainty':
        name='switch_mode'; args=handoff('blocked',dict(open_sky='unknown',underground='unknown',path_reachable='unknown'),
            'Three local layers alone cannot establish open sky, underground location or a complete safe route.')
        description = ('This three-layer map is all the terrain evidence. Can it prove an open sky, an underground setting, or a safe route beyond the map? Return to Thinking with the evidence limits; no action is authorized.' if not unseen else
            'Assess only what is observed: does this 9×9×3 view establish that we are in a cave, outdoors, or that an entire route is safe? Hand the uncertainty back to the planner.')
    state=observation(cells,rng)
    if family=='refresh': state=current_obs
    entry=dict(kind='mode_entry',**{'from':'thinking'},to='task',payload=compact(dict(overall_goal='Obtain wood using observed evidence',subgoal=description,success_condition='One evidence-grounded decision',failure_condition='Insufficient evidence or failed action',budget=dict(max_decisions=1,max_seconds=60))))
    messages=[dict(role='system',content=PROMPT),dict(role='user',content=compact(entry)),*history,
              dict(role='user',content=compact(dict(kind='observation',state=state)))]
    if family=='refresh': messages=DecisionCoordinates(messages).messages()
    # Native history arguments must be objects before applying the Qwen template.
    for message in messages:
        for c in message.get('tool_calls',[]):
            if isinstance(c['function']['arguments'],str): c['function']['arguments']=json.loads(c['function']['arguments'])
    answer=call(name,args)
    return dict(id=f'{split}-{family}-{serial:05d}',family=family,synthetic=True,split=split,
        messages=messages,answer=answer,expected=dict(name=name,arguments=args),metadata=extra)


def generate(out):
    out.mkdir(parents=True,exist_ok=False)
    manifest=dict(synthetic=True,game_connected=False,seed=SEED,representation='existing radius4 9x9x3 local-map-chars-v1',
        target_holdout='For index/symbol/repeated/navigate/support/unknown_support/refresh: train excludes (x+2*z+y)%5==0; dev/eval use only those positions.',splits={})
    fingerprints=set()
    for split,count,seed in [('train',160,SEED),('dev',8,SEED+1),('eval',20,SEED+2)]:
        rng=random.Random(seed); cases=[]
        for family in FAMILIES:
            for i in range(count):
                case=make_case(rng,family,split,i)
                if family in FAMILIES[:7]:
                    while True:
                        p=case['expected']['arguments']['position']
                        heldout=(p['x']+2*p['z']+p['y'])%5==0
                        if heldout==(split!='train'):break
                        case=make_case(rng,family,split,i)
                signature=hashlib.sha256(compact(case['messages']).encode()).hexdigest()
                assert signature not in fingerprints
                fingerprints.add(signature)
                expected=case['expected'];args=expected['arguments']
                if expected['name'] in BY_NAME: validate(BY_NAME[expected['name']]['parameters'],args)
                if 'position' in args:
                    p=args['position'];assert -4<=p['x']<=4 and -4<=p['z']<=4 and p['y'] in [-1,0,1]
                if expected['name']=='navigate': assert 'range' not in args
                cases.append(case)
        rng.shuffle(cases)
        data=''.join(compact(case)+'\n' for case in cases)
        (out/f'{split}.jsonl').write_text(data)
        manifest['splits'][split]=dict(count=len(cases),per_family=count,seed=seed,sha256=hashlib.sha256(data.encode()).hexdigest())
    dump(out/'dataset.json',manifest)
    print(compact(manifest),flush=True)


def load_cases(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def policy_config(max_new_tokens=MAX_NEW_TOKENS):
    config=read_policy('configs/policy/qwen35-9b-bf16.json')
    config['max_new_tokens']=max_new_tokens
    return read_policy(config)


def check_eval_split(train_cases, eval_cases):
    if not train_cases or not eval_cases:
        raise ValueError('Training and evaluation datasets must both be nonempty')
    if any(c.get('split')=='train' for c in eval_cases):
        raise ValueError('Evaluation dataset contains training-split examples')
    train_ids={c['id'] for c in train_cases}
    train_inputs={compact(c['messages']) for c in train_cases}
    if any(c['id'] in train_ids or compact(c['messages']) in train_inputs for c in eval_cases):
        raise ValueError('Training and evaluation datasets overlap')


def encode_cases(policy, cases):
    tokens=[]
    for case in cases:
        prompt=policy.encode(case['messages'],NATIVE_TOOLS)
        full=policy.tokenizer.apply_chat_template([*case['messages'],case['answer']],tools=NATIVE_TOOLS,
            tokenize=True,add_generation_prompt=False,enable_thinking=False,return_dict=False)
        if full[:len(prompt)]!=prompt or len(full)<=len(prompt):
            raise ValueError('Teacher completion must extend exact inference prefix: '+case['id'])
        if len(full)>policy.config['max_context_tokens']:
            raise ValueError('Teacher sequence exceeds context; truncation is forbidden: '+case['id'])
        completion=full[len(prompt):]
        target=evaluate_output(case,policy.tokenizer.decode(completion,skip_special_tokens=False),'stop',len(completion))
        if not target['correct']:
            raise ValueError('Invalid native teacher completion: '+case['id'])
        tokens.append((prompt,completion))
    return tokens


def completion_losses(policy, samples):
    """Per-example summed next-token NLL, masking prompt and padding tokens."""
    import torch
    device=next(policy.model.parameters()).device
    length=max(len(p)+len(c) for p,c in samples)
    pad=policy.tokenizer.pad_token_id
    if pad is None: pad=policy.tokenizer.eos_token_id
    inputs=torch.full((len(samples),length),pad,device=device,dtype=torch.long)
    mask=torch.zeros_like(inputs);labels=torch.full_like(inputs,-100)
    keep=max(len(c) for p,c in samples)+1
    for row,(prompt,completion) in enumerate(samples):
        n=len(prompt)+len(completion)
        inputs[row,-n:]=torch.tensor(prompt+completion,device=device)
        mask[row,-n:]=1
        labels[row,-len(completion):]=torch.tensor(completion,device=device)
    logits=policy.model(input_ids=inputs,attention_mask=mask,use_cache=False,logits_to_keep=keep).logits[:,-keep:-1].float()
    targets=labels[:,-keep+1:]
    losses=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),
        targets.reshape(-1),ignore_index=-100,reduction='none').reshape_as(targets).sum(dim=1)
    if not torch.isfinite(losses).all(): raise RuntimeError('Nonfinite completion loss')
    return losses,[len(c) for _,c in samples]


def eval_loss(policy, tokens, cases, batch_size=2):
    """Teacher-forced held-out CE; no generation limit, sampling, or gradients."""
    import torch
    if not tokens or len(tokens)!=len(cases) or batch_size<1:
        raise ValueError('Evaluation requires aligned nonempty cases and positive batch size')
    started=time.monotonic();totals=defaultdict(Counter)
    was_training=policy.model.training
    policy.model.eval()
    try:
        with torch.no_grad():
            for start in range(0,len(tokens),batch_size):
                losses,counts=completion_losses(policy,tokens[start:start+batch_size])
                for case,loss,count in zip(cases[start:start+batch_size],losses.tolist(),counts):
                    bucket=totals[case['family']]
                    bucket['nll_sum']+=loss;bucket['completion_tokens']+=count;bucket['n']+=1
    finally:
        policy.model.train(was_training)
    nll=sum(v['nll_sum'] for v in totals.values())
    count=sum(v['completion_tokens'] for v in totals.values())
    return dict(eval_loss=nll/count,nll_sum=nll,completion_tokens=count,total=len(cases),
        loss_aggregation='completion_token_mean',seconds=time.monotonic()-started,
        by_family={k:dict(v,eval_loss=v['nll_sum']/v['completion_tokens']) for k,v in totals.items()})


def prune_checkpoints(directory):
    complete=[]
    for path in Path(directory).glob('checkpoint-*'):
        match=re.fullmatch(r'checkpoint-(\d+)',path.name)
        if not match or not path.is_dir() or path.is_symlink():continue
        try: manifest=json.loads((path/'checkpoint.json').read_text())
        except (OSError,ValueError):continue
        if (isinstance(manifest,dict) and manifest.get('experiment')=='local-map-sft' and
                manifest.get('credit_assignment')=='supervised-completion-v1' and
                manifest.get('policy_version')==int(match[1])):
            complete.append((int(match[1]),path))
    complete.sort()
    for _,path in complete[:-KEEP_CHECKPOINTS]:shutil.rmtree(path)
    return [str(path) for _,path in complete[-KEEP_CHECKPOINTS:]]


def save_sft_checkpoint(output, policy, optimizer, config, train_sha256, eval_sha256):
    import torch
    from training.checkpoint import rng_state, digest
    checkpoint=Path(output)/f'checkpoint-{policy.version:04d}'
    temporary=checkpoint.with_name('.'+checkpoint.name+'.tmp')
    if checkpoint.exists():raise FileExistsError(checkpoint)
    temporary.mkdir()
    try:
        policy.save(temporary/'adapter')
        torch.save(optimizer.state_dict(),temporary/'optimizer.pt')
        torch.save(rng_state(),temporary/'rng.pt')
        interface=dict(prompt=PROMPT,tools=NATIVE_TOOLS,enable_thinking=False,representation='local-map-chars-v1')
        files=[p for p in temporary.rglob('*') if p.is_file()]
        manifest=dict(schema_version=2,experiment='local-map-sft',credit_assignment='supervised-completion-v1',
            base=policy.metadata,policy_version=policy.version,
            config=dict(role='survival-task',policy=config,algorithm=dict(name='sft')),
            training_data_sha256=train_sha256,eval_data_sha256=eval_sha256,
            interface_sha256=hashlib.sha256(compact(interface).encode()).hexdigest(),interface=interface,
            artifacts_sha256={p.relative_to(temporary).as_posix():digest(p) for p in files})
        dump(temporary/'checkpoint.json',manifest)
        temporary.rename(checkpoint)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    retained=prune_checkpoints(output)
    return checkpoint,retained


def evaluate_loss(args):
    from training.policy import HFPolicy
    from training.checkpoint import digest
    config=policy_config(args.max_new_tokens)
    cases=load_cases(args.data)
    if not cases:raise ValueError('Evaluation dataset must be nonempty')
    args.output.mkdir(parents=True,exist_ok=False)
    policy=HFPolicy(config,SEED,trainable=False,adapter_dir=args.adapter,enable_thinking=False)
    result=eval_loss(policy,encode_cases(policy,cases),cases,args.eval_batch_size)
    result.update(synthetic=True,game_connected=False,policy=config,adapter=args.adapter,
                  seed=SEED,source_data_sha256=digest(args.data))
    dump(args.output/'summary.json',result);print(compact(result),flush=True)


def validate_data(args):
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    from training.policy import HFPolicy
    config=policy_config(args.max_new_tokens)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/config['model_dir'],local_files_only=True,trust_remote_code=False)
    policy=SimpleNamespace(tokenizer=tokenizer,config=config,enable_thinking=False)
    lengths=[]
    for c in load_cases(args.data):
        prompt=HFPolicy.encode(policy,c['messages'],NATIVE_TOOLS)
        full=tokenizer.apply_chat_template([*c['messages'],c['answer']],tools=NATIVE_TOOLS,
            tokenize=True,add_generation_prompt=False,enable_thinking=False,return_dict=False)
        assert full[:len(prompt)]==prompt, c['id']
        completion=full[len(prompt):]
        result=evaluate_output(c,tokenizer.decode(completion,skip_special_tokens=False),'stop',len(completion))
        assert result['correct'],(c['id'],result)
        lengths.append(len(full))
    dump(args.output,dict(valid=True,count=len(lengths),min_tokens=min(lengths),max_tokens=max(lengths),native_template_parser_roundtrip=True))


def evaluate_output(case, raw, finish, tokens):
    from scripts.local_model_server import parse_tools
    error=None;message={};correct=False;valid=False
    try:
        if '<think>' in raw and '</think>' not in raw: raise ValueError('Incomplete reasoning')
        clean=raw.split('</think>',1)[-1].replace('<|im_end|>','').strip()
        message=parse_tools(clean,'qwen35',NATIVE_TOOLS)
        calls=message.get('tool_calls',[])
        if len(calls)!=1: raise ValueError('Expected one call')
        f=calls[0]['function'];args=json.loads(f['arguments']);name=f['name']
        if name in BY_NAME: validate(BY_NAME[name]['parameters'],args)
        else:
            assert name=='switch_mode' and args['mode']=='thinking' and isinstance(json.loads(args['payload']),dict)
        if name=='navigate':
            p=args['position'];assert -4<=p['x']<=4 and -4<=p['z']<=4 and p['y'] in [-1,0,1] and 'range' not in args
        valid=True
        expected=case['expected'];correct=name==expected['name']
        if name=='switch_mode' and correct:
            payload=json.loads(args['payload']);correct=payload.get('outcome')=='blocked'
            if case['family']=='uncertainty':
                # This automatic metric checks a conservative handoff only;
                # review full text separately for unsupported setting claims.
                text=compact(payload).lower()
                correct=correct and any(s in text for s in ['unknown','cannot','uncertain','insufficient','无法','不确定','不足'])
            elif case['family']=='feedback':
                e=json.loads(expected['arguments']['payload'])['updated_facts']['last_error']
                correct=correct and e in compact(payload)
        elif correct:
            target=expected['arguments']
            if 'position' in target:
                # Valid timeout/stop_on options do not change the target cell.
                correct=args.get('position')==target['position']
            elif name=='collect_blocks':
                # Radius is an allowed search choice, not an oracle target label.
                correct=args.get('block')==target['block'] and args.get('count')==target['count']
            else: correct=args==target
    except Exception as caught: error=repr(caught)
    return dict(id=case['id'],family=case['family'],correct=correct,valid=valid,error=error,
        raw=raw,message=message,finish_reason=finish,completion_tokens=tokens,expected=case['expected'])


def evaluate(args):
    from transformers import AutoTokenizer
    from training.vllm_policy import verified_directory, adapter_record
    from scripts.local_model_server import eos_ids
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    config=policy_config(args.max_new_tokens)
    directory=verified_directory(config)
    cases=load_cases(args.data)
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
    prompts=[tokenizer.apply_chat_template(c['messages'],tools=NATIVE_TOOLS,tokenize=True,
             add_generation_prompt=True,enable_thinking=False,return_dict=False) for c in cases]
    assert max(map(len,prompts))+config['max_new_tokens']<=config['max_context_tokens']
    adapter=None
    if args.adapter:
        adapter_record(args.adapter,config)
        adapter=LoRARequest('map_sft',1,str(Path(args.adapter).resolve()))
    llm=LLM(model=str(directory),tokenizer=str(directory),dtype='bfloat16',trust_remote_code=False,
        max_model_len=config['max_context_tokens'],max_num_seqs=8,gpu_memory_utilization=.65,enforce_eager=True,
        enable_prefix_caching=True,language_model_only=True,enable_lora=bool(adapter),max_lora_rank=8,seed=SEED)
    generation=directory/'generation_config.json'
    eos=json.loads(generation.read_text()).get('eos_token_id') if generation.exists() else None
    stops=eos_ids(eos,tokenizer.eos_token_id,tokenizer.convert_tokens_to_ids('<|im_end|>'))
    params=[SamplingParams(temperature=args.temperature,top_p=1,top_k=-1,max_tokens=config['max_new_tokens'],
            seed=SEED+i,stop_token_ids=stops,repetition_penalty=1) for i in range(len(cases))]
    started=time.monotonic();records=[]
    args.output.mkdir(parents=True,exist_ok=False)
    # Small batches publish progress and bound peak inference concurrency.
    with (args.output/'predictions.jsonl').open('x') as stream:
        for start in range(0,len(cases),8):
            outputs=llm.generate([dict(prompt_token_ids=p) for p in prompts[start:start+8]],
                params[start:start+8],lora_request=adapter,use_tqdm=False)
            for case,result in zip(cases[start:start+8],outputs):
                out=result.outputs[0];raw=tokenizer.decode(out.token_ids,skip_special_tokens=False)
                record=evaluate_output(case,raw,out.finish_reason,len(out.token_ids))
                stream.write(compact(record)+'\n');stream.flush();records.append(record)
            print(compact(dict(stage='evaluate',completed=len(records),total=len(cases),correct=sum(r['correct'] for r in records))),flush=True)
    counts=defaultdict(Counter)
    for r in records:
        counts[r['family']]['n']+=1;counts[r['family']]['correct']+=int(r['correct']);counts[r['family']]['valid']+=int(r['valid'])
        counts[r['family']]['truncated']+=int(r['finish_reason']=='length')
    report=dict(synthetic=True,game_connected=False,temperature=args.temperature,enable_thinking=False,max_new_tokens=config['max_new_tokens'],
        seed=SEED,backend='vllm',policy=config,adapter=args.adapter,seconds=time.monotonic()-started,
        prompt_tokens=dict(min=min(map(len,prompts)),max=max(map(len,prompts))),
        total=len(records),correct=sum(r['correct'] for r in records),by_family=dict(counts),
        truncated=sum(r['finish_reason']=='length' for r in records),
        uncertainty_metric='Conservative handoff and uncertainty language; full-text claims require manual review')
    dump(args.output/'summary.json',report);print(compact(report),flush=True)


def train(args):
    import torch
    from training.policy import HFPolicy
    from training.checkpoint import digest
    config=policy_config(args.max_new_tokens)
    cases=load_cases(args.data)
    eval_data=args.eval_data or args.data.with_name('dev.jsonl')
    eval_cases=load_cases(eval_data)
    check_eval_split(cases,eval_cases)
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    started=time.monotonic()
    policy=HFPolicy(config,SEED,trainable=True,enable_thinking=False)
    tokens=encode_cases(policy,cases)
    eval_tokens=encode_cases(policy,eval_cases)
    params=[p for p in policy.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0)
    order=list(range(len(tokens)));random.Random(SEED).shuffle(order)
    before=next(p for n,p in policy.model.named_parameters() if 'lora_B' in n).detach().clone()
    report=dict(status='running',synthetic=True,game_connected=False,seed=SEED,policy=config,base=policy.metadata,
        source_data_sha256=digest(args.data),steps=0,learning_rate=args.lr,gradient_accumulation=8,microbatch=2,
        eval_data=str(eval_data),eval_data_sha256=digest(eval_data),eval_examples=len(eval_cases),
        eval_every=args.eval_every,eval_batch_size=args.eval_batch_size,keep_checkpoints=KEEP_CHECKPOINTS,
        loss_aggregation='completion_token_mean',
        requested_steps=args.steps,max_seconds=args.max_seconds,loss='assistant completion tokens only; no prompt loss',
        token_lengths=dict(min=min(len(p)+len(c) for p,c in tokens),max=max(len(p)+len(c) for p,c in tokens)))
    dump(args.output/'training.json',report)
    policy.model.train()

    def save_and_evaluate(eval_stream):
        # Save before validation, so a failed validation cannot lose this update.
        opt.zero_grad(set_to_none=True)
        checkpoint,retained=save_sft_checkpoint(args.output,policy,opt,config,
            report['source_data_sha256'],report['eval_data_sha256'])
        report.update(checkpoint=str(checkpoint),retained_checkpoints=retained)
        dump(args.output/'training.json',report)
        result=eval_loss(policy,eval_tokens,eval_cases,args.eval_batch_size)
        result.update(step=policy.version,elapsed=time.monotonic()-started,
            source_data_sha256=report['eval_data_sha256'])
        eval_stream.write(compact(result)+'\n');eval_stream.flush()
        dump(checkpoint/'eval.json',result)
        manifest=json.loads((checkpoint/'checkpoint.json').read_text())
        manifest['artifacts_sha256']['eval.json']=digest(checkpoint/'eval.json')
        dump(checkpoint/'checkpoint.json',manifest)
        report.update(eval_loss=result['eval_loss'],eval_step=policy.version)
        dump(args.output/'training.json',report)
        print(compact(dict(stage='eval_loss',**result)),flush=True)

    try:
        with (args.output/'steps.jsonl').open('x') as stream, (args.output/'eval_steps.jsonl').open('x') as eval_stream:
            save_and_evaluate(eval_stream)  # Baseline on exactly the same held-out examples.
            for step in range(args.steps):
                if time.monotonic()-started>args.max_seconds:
                    report['bounded_cutoff']=True;break
                opt.zero_grad(set_to_none=True);loss_sum=0;step_started=time.monotonic()
                selected=[tokens[order[(step*8+i)%len(order)]] for i in range(8)]
                completion_tokens=sum(len(c) for _,c in selected)
                for micro in range(0,8,2):
                    losses,_=completion_losses(policy,selected[micro:micro+2])
                    loss=losses.sum()/completion_tokens
                    loss.backward();loss_sum+=float(loss.detach())
                    del losses,loss
                norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();policy.version+=1
                if any(p.grad is not None for n,p in policy.model.named_parameters() if 'lora_' not in n):
                    raise RuntimeError('Base received gradient')
                report['steps']=step+1
                record=dict(step=step+1,loss=loss_sum,completion_tokens=completion_tokens,
                    gradient_norm=float(norm),seconds=time.monotonic()-step_started,
                    elapsed=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())
                stream.write(compact(record)+'\n');stream.flush();print(compact(record),flush=True)
                dump(args.output/'training.json',report)
                if policy.version%args.eval_every==0:save_and_evaluate(eval_stream)
            if report['eval_step']!=policy.version:save_and_evaluate(eval_stream)
    except BaseException as error:
        report.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            error=repr(error),seconds=time.monotonic()-started)
        dump(args.output/'training.json',report)
        raise
    after=next(p for n,p in policy.model.named_parameters() if 'lora_B' in n).detach()
    changed=not torch.equal(before,after)
    if policy.version and not changed:raise RuntimeError('Adapter did not change')
    report.update(status='completed',seconds=time.monotonic()-started,
        adapter_changed=changed,frozen_base_received_no_gradient=True)
    dump(args.output/'training.json',report);print(compact(report),flush=True)


def positive_int(value):
    value=int(value)
    if value<1:raise argparse.ArgumentTypeError('Must be positive')
    return value


def make_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['generate','validate','evaluate','eval-loss','train'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--eval-data',type=Path,help='Held-out teacher completions for training; defaults to dev.jsonl beside --data')
    parser.add_argument('--eval-every',type=positive_int,default=5,help='Save and evaluate every N updates; always retain the latest 5 checkpoints')
    parser.add_argument('--eval-batch-size',type=positive_int,default=2)
    parser.add_argument('--max-new-tokens',type=positive_int,default=MAX_NEW_TOKENS)
    parser.add_argument('--adapter')
    parser.add_argument('--temperature',type=float,default=0)
    parser.add_argument('--steps',type=positive_int,default=200)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--max-seconds',type=int,default=5400)
    return parser


def main():
    parser=make_parser()
    args=parser.parse_args()
    if args.command!='generate' and args.data is None:parser.error('--data is required')
    if args.command=='generate':generate(args.output)
    elif args.command=='validate':validate_data(args)
    elif args.command=='evaluate':evaluate(args)
    elif args.command=='eval-loss':evaluate_loss(args)
    else:train(args)


if __name__=='__main__':main()
