#!/usr/bin/env python3
"""Tokenizer-only budget check on real scenario observations; never loads model weights."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.config import read_policy
from training.interface import interface_manifest, sample_decision
from training.policy import HFPolicy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/'runs') or output.exists(): raise ValueError('Use a new runs/ output file')
    from transformers import AutoTokenizer
    tools=json.loads(subprocess.check_output(['node','scripts/tool_contract.ts','spec'],cwd=ROOT,text=True))
    report={'kind':'real-scenario-tokenizer-budget-check','uses_model':False,'models':{}}
    cases=[]
    for path in sorted(args.run_dir.glob('*/result.json')):
        result=json.loads(path.read_text())
        if result['status']!='succeeded': raise RuntimeError('Scenario not accepted: '+str(path))
        cases.append(result)
    if not cases: raise ValueError('No accepted real scenarios')
    for model in ['qwen3','qwen35']:
        config=read_policy('configs/policy/'+model+'.json')
        tokenizer=AutoTokenizer.from_pretrained(config['model_dir'],local_files_only=True,trust_remote_code=False)
        # Explicit tokenizer probe: use the production encoder and request builder,
        # but return only the token count instead of generating model outputs.
        probe=SimpleNamespace(config=config,tokenizer=tokenizer)
        probe.encode=lambda messages,tools:HFPolicy.encode(probe,messages,tools)
        probe.sample=lambda ids,*args,**kwargs:{'prompt_tokens':len(ids)}
        rows=[]
        for case in cases:
            initial=case['initial']
            decision=sample_decision(probe,initial['task']['goal'],initial['observation'],tools,0)
            largest=decision['sample']['prompt_tokens']; history=[]; checked=1
            state=initial['observation']; goal=initial['task']['goal']
            for index,step in enumerate(case['steps']):
                call_id='budget-'+str(index)
                history.append([{'role':'user','content':json.dumps({'goal':goal,'state':state})},
                    {'role':'assistant','content':None,'tool_calls':[{'id':call_id,'type':'function',
                        'function':{'name':step['tool'],'arguments':json.dumps(step['arguments'])}}]},
                    {'role':'tool','tool_call_id':call_id,'content':json.dumps(step['transition']['tool_result'])}])
                state=step['transition']['observation']
                if step['transition']['terminated'] or step['transition']['truncated']: break
                decision=sample_decision(probe,goal,state,tools,0,history=history)
                if step['tool']=='inspect_container' and not any(message.get('tool_call_id')==call_id for message in decision['messages']):
                    raise RuntimeError('Context budget discarded the latest container inspection')
                largest=max(largest,decision['sample']['prompt_tokens']);checked+=1
            rows.append(dict(id=case['id'],split=case['split'],prompt_tokens=largest,decision_contexts_checked=checked))
        report['models'][model]=dict(interface_sha256=interface_manifest(config,tools)['sha256'],
            max_context_tokens=config['max_context_tokens'],reserved_completion_tokens=config['max_new_tokens'],cases=rows,
            largest_prompt=max(row['prompt_tokens'] for row in rows))
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({model:dict(largest_prompt=value['largest_prompt'],cases=len(value['cases'])) for model,value in report['models'].items()}))


if __name__=='__main__': main()
