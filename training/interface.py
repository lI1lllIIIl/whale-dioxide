"""Shared research policy interface. Importing this module loads no model or game."""
import copy
import hashlib
import json
from .config import ROOT
from .policy import ContextBudgetError

INSTRUCTIONS = (ROOT/'configs/policy/system-prompt.txt').read_text().strip()
MAX_GENERATION_SECONDS = 110


def instructions(specs):
    if any(spec.get('function', spec).get('name') == 'switch_mode' for spec in specs):
        return (ROOT/'configs/policy/stage1-system-prompt.txt').read_text().strip()
    return INSTRUCTIONS


def model_tools(specs):
    tools=[]
    for spec in specs:
        function=copy.deepcopy(spec['function'] if spec.get('type')=='function' else spec)
        function['strict']=True
        tools.append({'type':'function','function':function})
    return tools


def interface_manifest(policy_config, specs):
    contract={'version':1,'policy':copy.deepcopy(policy_config),'system_prompt':instructions(specs),
              'tools':model_tools(specs),'enable_thinking':False,'repetition_penalty':1.0,
              'max_generation_seconds':MAX_GENERATION_SECONDS,'observation_encoding':'json-compact-v1',
              'history_encoding':'goal-and-tool-results-v1'}
    payload=json.dumps(contract,sort_keys=True,separators=(',',':')).encode()
    return {**contract,'sha256':hashlib.sha256(payload).hexdigest()}


def policy_interface(policy, specs):
    contract=interface_manifest(policy.config,specs)
    expected=getattr(policy,'metadata',{}).get('checkpoint_interface_sha256')
    if expected and expected!=contract['sha256']:
        raise ValueError('Checkpoint prompt, tools or policy interface differs')
    return contract


def compact_turn(turn):
    result=copy.deepcopy(turn)
    for message in result:
        if message.get('role')=='assistant' and message.get('tool_calls'):
            message['content']=None
            continue
        if message.get('role') not in ['user','tool']: continue
        try: payload=json.loads(message.get('content') or '')
        except (ValueError,TypeError): continue
        if not isinstance(payload,dict): continue
        if message['role']=='user' and 'goal' in payload and 'state' in payload:
            payload={'goal':payload['goal']}
        elif message['role']=='tool' and 'tool' in payload and 'status' in payload and isinstance(payload.get('data'),dict):
            payload['data']={'result':payload['data'].get('result')}
            if payload['tool'] in ['observe','inspect_inventory']:
                payload['data']={'observation_in_current_state':True}
        message['content']=json.dumps(payload,ensure_ascii=False,separators=(',',':'))
    return result


def sample_decision(policy, goal, state, specs, seed, history=(), reference=False,
                    max_time=MAX_GENERATION_SECONDS):
    tools=model_tools(specs)
    policy_interface(policy,tools)
    current={'role':'user','content':json.dumps({'goal':goal,'state':state},ensure_ascii=False,separators=(',',':'))}
    retained=[compact_turn(turn) for turn in history[-policy.config['history_turns']:]]
    while True:
        messages=[{'role':'system','content':instructions(specs)},
                  *[message for turn in retained for message in turn],current]
        try:
            prompt_ids=policy.encode(messages,tools)
            break
        except ContextBudgetError:
            if not retained: raise
            retained=retained[1:]
    sample=policy.sample(prompt_ids,tools,seed,reference,max_time=min(MAX_GENERATION_SECONDS,max_time))
    return {'messages':messages,'sample':sample}
