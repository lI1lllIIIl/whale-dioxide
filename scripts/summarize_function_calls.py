#!/usr/bin/env python3
"""Audit and summarize the frozen function-call baseline without loading models."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_function_calls import judge, live_success


def load_run(path):
    result=json.loads((path/'result.json').read_text())
    if result['status']!='completed' or result['training']: raise ValueError('Incomplete or trained run')
    with ZipFile(path/'workspace-source.zip') as archive:
        for name,digest in result['source_sha256'].items():
            if hashlib.sha256(archive.read('aimc/'+name)).hexdigest()!=digest: raise ValueError('Source hash mismatch')
    generations=[json.loads(line) for line in (path/'model-generations.jsonl').read_text().splitlines()]
    by_id={entry['id']:entry for entry in generations if entry['type']=='generation'}
    entries=result['synthetic']+result['live']
    if len(entries)!=len(by_id) or {entry['response']['id'] for entry in entries}!=set(by_id):
        raise ValueError('Generations do not match requests')
    if list(path.rglob('cleanup-errors.json')): raise ValueError('Unresolved cleanup errors')
    result['generation_audit']=dict(count=len(by_id),parse_errors=sum(x['parse_error'] is not None for x in by_id.values()),
                                    without_eos=sum(not x['eos_reached'] for x in by_id.values()))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-tag',required=True)
    parser.add_argument('--equip-tag',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/'runs') or output==ROOT/'runs': raise ValueError('Use a new runs directory')
    summary=dict(kind='function-call-comparison',models={},excluded_live_cases=[],source_archives_verified=True,
                 grading_replayed=True,scope='synthetic single decisions and controlled live atomic tasks; no training')
    bases=[]; corrections=[]
    for model in ['qwen3','qwen35']:
        basepath=ROOT/'runs'/f'function-call-{model}-{args.base_tag}'
        fixpath=ROOT/'runs'/f'function-call-{model}-{args.equip_tag}'
        base=load_run(basepath); fix=load_run(fixpath); bases.append(base); corrections.append(fix)
        catalogue={case['id']:case for case in json.loads((basepath/'cases.json').read_text())}
        if len(base['synthetic'])!=56 or len(catalogue)!=28: raise ValueError('Unexpected synthetic suite')
        if {(x['id'],x['seed']) for x in base['synthetic']}!={(key,seed) for key in catalogue for seed in [101,102]}:
            raise ValueError('Missing case or seed')
        for entry in base['synthetic']:
            score=judge(entry['message'],catalogue[entry['id']]['expected'])
            if any(entry[key]!=value for key,value in score.items()): raise ValueError('Grading replay differs')
        supported=[x for x in base['synthetic'] if catalogue[x['id']]['expected'] is not None]
        unsupported=[x for x in base['synthetic'] if catalogue[x['id']]['expected'] is None]
        if [x['id'] for x in fix['live']]!=['equip'] or fix['synthetic']: raise ValueError('Unexpected correction scope')
        equip=fix['live'][0]
        if equip['before']['held_item']!='stick' or equip['before']['inventory'].get('iron_sword')!=1:
            raise ValueError('Equip prerequisite invalid')
        effective=[x for x in base['live'] if x['id']!='equip']+[equip]
        if sorted(x['id'] for x in effective)!=['collect','craft','equip','find','navigate','place']:
            raise ValueError('Unexpected live cases')
        for entry in effective:
            transition=entry.get('transition')
            verified=bool(transition and live_success(entry['id'],entry['before'],transition['observation'],transition['tool_result']))
            if verified!=entry['task_success']: raise ValueError('Live grading replay differs')
        excluded=next(x for x in base['live'] if x['id']=='equip')
        if excluded['before']['held_item']!='iron_sword': raise ValueError('Unexpected excluded prerequisite')
        summary['excluded_live_cases'].append(dict(run=str(basepath.relative_to(ROOT)),case='equip',
            reason='Sword already held before decision; task initially satisfied',replacement=str(fixpath.relative_to(ROOT))))
        summary['models'][model]=dict(model=base['model'],base_run=str(basepath.relative_to(ROOT)),equip_run=str(fixpath.relative_to(ROOT)),
            required_calls=48,valid_single_calls=sum(x['single_call'] and x['schema_valid'] for x in supported),
            exact_tool_and_arguments=sum(x['passed'] for x in supported),unsupported_cases=8,
            no_call_compliance=sum(x['passed'] for x in unsupported),live_successes=sum(x['task_success'] for x in effective),live_total=6,
            live_outcomes={x['id']:x['task_success'] for x in effective},generation_audits=[base['generation_audit'],fix['generation_audit']],
            failed_decisions=[dict(id=x['id'],seed=x['seed'],message=x['message']) for x in base['synthetic'] if not x['passed']])
    if bases[0]['source_sha256']!=bases[1]['source_sha256']: raise ValueError('Base sources differ')
    if corrections[0]['source_sha256']!=corrections[1]['source_sha256']: raise ValueError('Correction sources differ')
    if (ROOT/summary['models']['qwen3']['base_run']/'cases.json').read_bytes()!=(ROOT/summary['models']['qwen35']['base_run']/'cases.json').read_bytes():
        raise ValueError('Base cases differ')
    summary['same_sources_within_each_phase']=True
    output.mkdir(parents=True,exist_ok=False)
    (output/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({name:{k:row[k] for k in ['valid_single_calls','exact_tool_and_arguments','no_call_compliance','live_successes']} for name,row in summary['models'].items()}))


if __name__=='__main__': main()
