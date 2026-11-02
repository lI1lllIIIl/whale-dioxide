#!/usr/bin/env python3
"""Real scripted witnesses for each actor scene; tests fixtures/evaluators, not model ability."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.actor_scenarios import IDS, scene
from scripts.workspace import archive_sources, source_files
from training.environment import MinecraftEnv


def run_case(identifier,split,directory):
    directory.mkdir(parents=True,exist_ok=False)
    record=dict(id=identifier,split=split,status='running',steps=[],uses_model=False)
    def save(): (directory/'result.json').write_text(json.dumps(record,indent=2)+'\n')
    env=None
    try:
        env=MinecraftEnv(ROOT/'configs/rl/environment.json',ROOT/'configs/rl/tasks-actor.json',directory)
        initial=env.reset(identifier,split); record['initial']=initial; save()
        spec=scene(identifier,split); state=initial['observation']; transition=None; table=None
        def step(tool,arguments,expected_failure=False):
            nonlocal state,transition
            transition=env.step(tool,arguments); state=transition['observation']
            record['steps'].append(dict(tool=tool,arguments=arguments,transition=transition)); save()
            result=transition['tool_result']
            if result['status']!='succeeded' and not expected_failure: raise RuntimeError('Witness action failed: '+json.dumps(result))
            return result.get('data',{}).get('result')
        def inventory():
            step('observe',{})
            return {entry['slot']:entry['item'] for entry in state['inventory_slots']}
        for action in spec['witness_plan']:
            if 'tool' in action:
                final_probe=bool(spec['variant']['handoff_rule']) and action==spec['witness_plan'][-1]
                step(action['tool'],action['arguments'],expected_failure=final_probe)
            elif 'withdraw' in action:
                a=action['withdraw']; chest=step('inspect_container',dict(position=a['position']))
                item=chest['slots'][a['slot']]['item']
                step('transfer_container_item',dict(position=a['position'],direction='withdraw',source_slot=a['slot'],count=a['count'],expected_item_key=item['item_key']))
            elif 'deposit' in action:
                a=action['deposit']; item=inventory()[a['source']]
                step('transfer_container_item',dict(position=a['position'],direction='deposit',source_slot=a['source'],count=a['count'],expected_item_key=item['item_key']))
            elif 'move' in action:
                a=action['move']; item=inventory()[a['source']]
                step('move_inventory_item',dict(source_slot=a['source'],target_slot=a['target'],count=a['count'],expected_item_key=item['item_key']))
            elif 'equip' in action:
                slot=action['equip']; item=inventory()[slot]
                step('equip_inventory_item',dict(source_slot=slot,destination='hand',expected_item_key=item['item_key']))
            elif 'equip_fresh' in action:
                candidates=[(slot,item) for slot,item in inventory().items() if item['name']==action['equip_fresh']]
                slot,item=max(candidates,key=lambda pair:(pair[1].get('durability') or {}).get('remaining',-1))
                step('equip_inventory_item',dict(source_slot=slot,destination='hand',expected_item_key=item['item_key']))
            elif 'place_table' in action: table=step('place_nearby',dict(item='crafting_table'))['position']
            elif 'craft_pick' in action: step('craft',dict(item='wooden_pickaxe',count=1,table_position=table))
            else: raise ValueError('Unknown scripted witness step')
        if spec['variant']['handoff_rule']:
            rule=spec['variant']['handoff_rule']
            step('handoff',dict(reason=rule['reason'],progress='Assigned task is unfinished.',
                 attempts='Inspected assigned resources or tried the requested navigation/harvesting operation; see attached tool records.',
                 blocker='The observed failure matches this controlled scene blocker.',requested_help='Provide the missing resource/tool or a reachable replacement goal.'))
            if not transition['handoff_accepted'] or transition['success']: raise RuntimeError('Evaluator did not distinguish a justified handoff from completion')
        elif not transition['success']: raise RuntimeError('State evaluator did not confirm the witness solution')
        if not transition['terminated'] or transition['truncated']: raise RuntimeError('Scene did not terminate normally')
        record.update(status='succeeded',completion=transition['success'],accepted_handoff=transition.get('handoff_accepted',False),final=transition)
    except BaseException:
        record.update(status='failed',error=traceback.format_exc()); raise
    finally:
        if env: env.close()
        save()
        if (directory/'cleanup-errors.json').exists(): raise RuntimeError('Scenario cleanup failed')
    return {key:record[key] for key in ['id','split','status','completion','accepted_handoff']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scenario',choices=IDS,action='append')
    parser.add_argument('--split',choices=['train','eval','both'],default='both')
    args=parser.parse_args(); directory=args.output.resolve()
    if not directory.is_relative_to(ROOT/'runs') or directory==ROOT/'runs': raise ValueError('Use a new runs directory')
    directory.mkdir(parents=True,exist_ok=False)
    record=dict(kind='real-scripted-actor-scene-witnesses',status='running',uses_model=False,
                started_at=datetime.now(timezone.utc).isoformat(),cases=[],source_sha256=archive_sources(directory/'workspace-source.zip',source_files()))
    def save(): (directory/'result.json').write_text(json.dumps(record,indent=2)+'\n')
    save()
    try:
        for identifier in args.scenario or IDS:
            for split in ['train','eval'] if args.split=='both' else [args.split]:
                result=run_case(identifier,split,directory/(identifier+'-'+split))
                record['cases'].append(result); save(); print(json.dumps(result),flush=True)
        record['status']='succeeded'
    except BaseException:
        record.update(status='failed',error=traceback.format_exc()); raise
    finally:
        record['finished_at']=datetime.now(timezone.utc).isoformat(); save()


if __name__=='__main__': main()
