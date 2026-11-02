#!/usr/bin/env python3
"""Audit scene generator, initial-state provenance, cleanup and reward replays offline."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.actor_scenarios import scene,scene_hash,IDS
from scripts.workspace import archive_sources,source_files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); root=args.run_dir.resolve(); output=args.output.resolve()
    if not output.is_relative_to(ROOT/'runs') or output.exists(): raise ValueError('Use a new runs output directory')
    parent=json.loads((root/'result.json').read_text())
    if parent['status']!='succeeded' or parent['uses_model']: raise ValueError('Need a completed scripted acceptance run')
    cases=[]
    for identifier in IDS:
        for split in ['train','eval']:
            directory=root/(identifier+'-'+split)
            case=json.loads((directory/'result.json').read_text())
            if case['status']!='succeeded' or list(directory.glob('cleanup-errors.json')): raise ValueError('Incomplete or unclean case')
            setups=list(directory.glob('scenario-*.json'))
            if len(setups)!=1: raise ValueError('Expected one reset per case')
            setup=json.loads(setups[0].read_text()); expected=scene(identifier,split)
            if setup!=expected or case['initial']['scenario_sha256']!=scene_hash(expected): raise ValueError('Generator/reset mismatch')
            fixture=json.loads((ROOT/'data/fixtures'/case['initial']['fixture_id']/'fixture.json').read_text())
            initial={'fixture':fixture,'scenario_sha256':scene_hash(expected)}
            digest=hashlib.sha256(json.dumps(initial,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            if digest!=case['initial']['fixture_sha256']: raise ValueError('Fixture+scenario provenance mismatch')
            cases.append(dict(id=identifier,split=split,scenario_sha256=scene_hash(expected)))
    rewards=json.loads(subprocess.check_output(['node','scripts/audit_actor_rewards.ts',str(root)],cwd=ROOT,text=True))
    output.mkdir(parents=True,exist_ok=False)
    report=dict(kind='actor-scenario-offline-audit',uses_model=False,generator_matches=True,initial_provenance_verified=True,
                cleanup_verified=True,reward_replay=rewards,cases=cases,
                audit_source_sha256=archive_sources(output/'audit-source.zip',source_files()))
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:rewards[key] for key in ['cases','completions','accepted_handoffs','reward_replay_agrees']}))


if __name__=='__main__': main()
