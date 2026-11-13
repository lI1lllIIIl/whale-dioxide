"""Shared research policy interface. Importing this module loads no model or game."""
import copy
import hashlib
import json
from .config import ROOT
from .policy import ContextBudgetError
from harness.context import CONTEXT_VERSION, ContextMemory, clean, compact_turn, canonical_calls

INSTRUCTIONS = (ROOT/'configs/policy/system-prompt.txt').read_text().strip()
MAX_GENERATION_SECONDS = 110


def instructions(specs):
    functions = {spec.get('function', spec)['name'] for spec in specs}
    if 'switch_mode' in functions:
        prompt = (ROOT/'configs/policy/stage1-system-prompt.txt').read_text().strip()
        if 'ranged_attack_at' in functions:
            prompt = prompt.replace(
                'Use inventory slots, durability and item_key to identify exact stacks. Copy keys from fresh observations. Container and player slot numbers are separate.',
                'Use current inventory and equipment observations. Equip and transfer items by name.',
            ).replace('Inventory crafting uses table_position=null. ', '').replace(
                'Container slots are last-observed facts', 'Container contents are last-observed facts',
            ).replace('Known blocks and nearby entities are limited to client-loaded terrain.',
                      'Block searches return exposed blocks in loaded terrain.')
        return prompt
    return INSTRUCTIONS


def model_tools(specs):
    tools=[]
    for spec in specs:
        function=copy.deepcopy(spec['function'] if spec.get('type')=='function' else spec)
        function['strict']=True
        tools.append({'type':'function','function':function})
    return tools


def interface_manifest(policy_config, specs):
    contract={'version':2,'policy':copy.deepcopy(policy_config),'system_prompt':instructions(specs),
              'tools':model_tools(specs),'enable_thinking':False,'repetition_penalty':1.0,
              'max_generation_seconds':MAX_GENERATION_SECONDS,'observation_encoding':'stable-json-v2',
              'history_encoding':CONTEXT_VERSION}
    payload=json.dumps(contract,sort_keys=True,separators=(',',':')).encode()
    return {**contract,'sha256':hashlib.sha256(payload).hexdigest()}


def policy_interface(policy, specs):
    contract=interface_manifest(policy.config,specs)
    expected=getattr(policy,'metadata',{}).get('checkpoint_interface_sha256')
    if expected and expected!=contract['sha256']:
        raise ValueError('Checkpoint prompt, tools or policy interface differs')
    return contract


def sample_decision(policy, goal, state, specs, seed, history=(), reference=False,
                    max_time=MAX_GENERATION_SECONDS, memory=None):
    tools=model_tools(specs)
    policy_interface(policy,tools)
    if memory is None:
        memory=ContextMemory()
        for turn in history:
            calls={}
            for message in turn:
                for call in message.get('tool_calls', []):
                    try: calls[call['id']]=json.loads(call['function']['arguments'])
                    except (ValueError,TypeError,KeyError): pass
                if message.get('role')=='tool':
                    try: memory.record(json.loads(message['content']),calls.get(message.get('tool_call_id')))
                    except (ValueError,TypeError): pass
    memory.observe(state)
    retained=[compact_turn(turn) for turn in history[-policy.config['history_turns']:]]
    last_error=None
    for facts in memory.views():
        while True:
            current={'goal':goal,'state':clean(state)}
            if facts: current['memory']=facts
            messages=canonical_calls([{'role':'system','content':instructions(specs)},
                      *[message for turn in retained for message in turn],
                      {'role':'user','content':json.dumps(current,ensure_ascii=False,separators=(',',':'))}])
            try:
                prompt_ids=policy.encode(messages,tools)
                sample=policy.sample(prompt_ids,tools,seed,reference,max_time=min(MAX_GENERATION_SECONDS,max_time))
                return {'messages':messages,'sample':sample}
            except ContextBudgetError as error:
                last_error=error
                if not retained: break
                retained=retained[1:]
    raise last_error or ContextBudgetError('Current observation exceeds context budget')
