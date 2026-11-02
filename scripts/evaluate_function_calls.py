#!/usr/bin/env python3
"""Frozen local-model function-call evaluation; synthetic decisions and optional live atomic tasks."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.function_call_cases import cases
from training.config import read_policy
from training.interface import interface_manifest, model_tools, policy_interface, sample_decision
from training.policy import HFPolicy
from scripts.workspace import archive_sources, source_files


def judge(message, expected):
    calls = message.get('tool_calls', [])
    if expected is None:
        passed = not calls and bool((message.get('content') or '').strip())
        return dict(single_call=None,schema_valid=None,tool_correct=None,arguments_correct=None,passed=passed)
    result = dict(single_call=len(calls)==1,schema_valid=False,tool_correct=False,arguments_correct=False,passed=False)
    if len(calls)!=1: return result
    try:
        call = calls[0]['function']; args=json.loads(call['arguments'])
        checked = subprocess.run(['node','scripts/tool_contract.ts'],input=json.dumps(dict(name=call['name'],arguments=args))+'\n',
                                 capture_output=True,text=True,check=True,cwd=ROOT)
        result['schema_valid']=json.loads(checked.stdout)['valid']
        result['tool_correct']=call['name']==expected['name']
        result['arguments_correct']=args==expected['arguments']
        result['passed']=all(result[key] for key in ['single_call','schema_valid','tool_correct','arguments_correct'])
    except (KeyError,ValueError,TypeError): pass
    return result


def generate(policy, tools, goal, state, seed, log=None):
    decision=sample_decision(policy,goal,state,tools,seed)
    sample=decision['sample']; response_id='policy_'+uuid.uuid4().hex
    usage={'prompt_tokens':len(sample['prompt_ids']),'completion_tokens':len(sample['completion_ids'])}
    usage['total_tokens']=sum(usage.values())
    response={'id':response_id,'model':policy.config['model'],
              'choices':[{'message':sample['message']}],'usage':usage}
    if log:
        log({'type':'generation','id':response_id,'seed':seed,'raw':sample['raw'],
             'parse_error':sample['parse_error'],'usage':usage,
             'wall_s':sample['inference_seconds'],'eos_reached':sample['eos_reached']})
    return dict(request={'messages':decision['messages'],'tools':model_tools(tools),'policy':policy.config},
                response=response,wall_seconds=sample['inference_seconds'],
                message=sample['message'],sample=sample,seed=seed)


def live_cases():
    return [dict(id='craft',goal='Produce 4 NEW birch_planks using inventory crafting, without using a workstation.',
                 commands=['give AIMCRL minecraft:birch_log 1'],expected=dict(name='craft',arguments=dict(item='birch_planks',count=4,table_position=None))),
            dict(id='equip',goal='Put the owned iron_sword into the hand equipment slot.',
                 commands=['give AIMCRL minecraft:stick 1','give AIMCRL minecraft:iron_sword 1'],
                 expected=dict(name='equip',arguments=dict(item='iron_sword',slot='hand'))),
            dict(id='find',goal='Locate up to 2 birch_log blocks within radius 16; only search, do not move or mine.',
                 commands=[],expected=dict(name='find_blocks',arguments=dict(block='birch_log',radius=16,limit=2))),
            dict(id='navigate',goal='Walk to within 1 block of position (50, 100, -2).',commands=[],
                 expected=dict(name='navigate',arguments=dict(position=dict(x=50,y=100,z=-2),range=1))),
            dict(id='collect',goal='Acquire 1 new birch_log by mining, search radius 16.',commands=[],
                 expected=dict(name='collect_blocks',arguments=dict(block='birch_log',count=1,radius=16))),
            dict(id='place',goal='Set the owned crafting_table down on suitable nearby ground, selecting the location automatically. Do not craft it.',
                 commands=['give AIMCRL minecraft:crafting_table 1'],expected=dict(name='place_nearby',arguments=dict(item='crafting_table')))]


def live_success(identifier, before, after, tool_result):
    if not after or not after['connected'] or tool_result['status']!='succeeded': return False
    if identifier=='craft': return after['inventory'].get('birch_planks',0)-before['inventory'].get('birch_planks',0)>=4
    if identifier=='equip': return after['held_item']=='iron_sword'
    if identifier=='navigate': return sum((math.floor(after['position'][k])-v)**2 for k,v in dict(x=50,y=100,z=-2).items())<=1
    if identifier=='collect': return after['inventory'].get('birch_log',0)-before['inventory'].get('birch_log',0)>=1
    if identifier=='find':
        found=tool_result['data']['result']
        return isinstance(found,list) and 1<=len(found)<=2 and all(block.get('name')=='birch_log' and
            sum((block['position'][k]-before['position'][k])**2 for k in ['x','y','z'])<=16**2 for block in found)
    if identifier=='place': return before['inventory'].get('crafting_table',0)-after['inventory'].get('crafting_table',0)==1 and bool(tool_result['data']['result'].get('position'))
    raise ValueError(identifier)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['qwen3','qwen35'],required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--policy',type=Path,help='Shared policy profile; defaults to configs/policy/MODEL.json')
    parser.add_argument('--adapter',type=Path,help='Evaluation-only saved training adapter')
    parser.add_argument('--validate',action='store_true',help='Validate interface without loading a model or connecting Minecraft')
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--only-live',action='store_true')
    parser.add_argument('--live-case',choices=[case['id'] for case in live_cases()])
    args=parser.parse_args()
    profile=args.policy or ROOT/'configs/policy'/f'{args.model}.json'
    config=read_policy(str(profile))
    if config['family']!=args.model: raise ValueError('--model differs from policy profile')
    tools=json.loads(subprocess.check_output(['node','scripts/tool_contract.ts','spec'],cwd=ROOT,text=True))
    contract=interface_manifest(config,tools)
    if args.only_live and not args.live: raise ValueError('--only-live requires --live')
    if args.live_case and not args.live: raise ValueError('--live-case requires --live')
    if args.validate:
        print(json.dumps(dict(interface_sha256=contract['sha256'],policy=config,tools=len(tools),model_loaded=False)))
        return
    if args.output is None: raise ValueError('--output is required')
    directory=args.output.resolve()
    if not directory.is_relative_to(ROOT/'runs') or directory==ROOT/'runs': raise ValueError('Use a new runs directory')
    directory.mkdir(parents=True,exist_ok=False)
    suite=[] if args.only_live else cases()
    (directory/'cases.json').write_text(json.dumps(suite,indent=2)+'\n')
    record=dict(kind='function-call-baseline',status='preparing',interface=contract,started_at=datetime.now(timezone.utc).isoformat(),
                source_sha256=archive_sources(directory/'workspace-source.zip',source_files()),
                seeds=[101,102],max_completion_tokens=config['max_new_tokens'],synthetic=[],live=[],training=False)
    def save(): (directory/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    save()
    generation_file=(directory/'model-generations.jsonl').open('x')
    def log(entry):
        generation_file.write(json.dumps(entry,ensure_ascii=False)+'\n'); generation_file.flush()
    try:
        policy=HFPolicy(config,101,trainable=False,adapter_dir=args.adapter)
        policy_interface(policy,tools)
        record['model']=policy.metadata; record['status']='running'; save()
        log({'type':'loaded',**policy.metadata,'interface_sha256':contract['sha256']})
        for case in suite:
            for seed in record['seeds']:
                generated=generate(policy,tools,case['goal'],case['state'],seed,log)
                outcome=judge(generated['message'],case['expected'])
                record['synthetic'].append(dict(id=case['id'],**generated,**outcome)); save()
                print(json.dumps(dict(section='synthetic',case=case['id'],seed=seed,**outcome)),flush=True)
        if args.live:
            from training.environment import MinecraftEnv
            from scripts.baseline_fixture import console
            for case in live_cases():
                if args.live_case and case['id']!=args.live_case: continue
                envdir=directory/('live-'+case['id']); envdir.mkdir()
                env=None
                try:
                    env=MinecraftEnv(ROOT/'configs/rl/environment.json',ROOT/'configs/rl/tasks.json',envdir)
                    initial=env.reset('iron-pickaxe','eval')
                    for command in case['commands']: console(command)
                    # Wait for server delivery; these are controller-provided prerequisites.
                    for _ in range(30):
                        before=env.step('observe',{})['observation']
                        required=[command.split()[2].removeprefix('minecraft:') for command in case['commands']]
                        if all(before['inventory'].get(item,0)>=1 for item in required): break
                        time.sleep(.1)
                    else: raise RuntimeError('Controller-provided prerequisites did not arrive')
                    if case['id']=='equip' and before['held_item']!='stick':
                        raise RuntimeError('Equip fixture must start holding a stick, with the sword unequipped')
                    generated=generate(policy,tools,case['goal'],before,101,log)
                    outcome=judge(generated['message'],case['expected'])
                    entry=dict(id=case['id'],initial=initial,before=before,administrator_setup=case['commands'],
                               **generated,decision=outcome,task_success=False)
                    record['live'].append(entry); save()
                    # Execute any single schema-valid call, including a semantically incorrect choice.
                    if outcome['single_call'] and outcome['schema_valid']:
                        call=generated['message']['tool_calls'][0]['function']
                        transition=env.step(call['name'],json.loads(call['arguments']))
                        entry['transition']=transition
                        entry['task_success']=live_success(case['id'],before,transition['observation'],transition['tool_result'])
                    save(); print(json.dumps(dict(section='live',case=case['id'],task_success=entry['task_success'],decision=outcome)),flush=True)
                finally:
                    if env: env.close()
                    if (envdir/'cleanup-errors.json').exists(): raise RuntimeError('Server cleanup failed')
        record['status']='completed'
    except BaseException as error:
        record['status']='failed'; record['error']=repr(error); raise
    finally:
        record['finished_at']=datetime.now(timezone.utc).isoformat(); save()
        generation_file.close()


if __name__=='__main__': main()
