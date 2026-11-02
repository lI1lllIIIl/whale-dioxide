#!/usr/bin/env python3
"""Controlled real-server inventory/container/handoff acceptance; no model or training."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.environment import MinecraftEnv, InfrastructureError
from scripts.workspace import archive_sources, source_files
from baseline_fixture import console


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); directory=args.output.resolve()
    if not directory.is_relative_to(ROOT/'runs') or directory==ROOT/'runs': raise ValueError('Use a new runs directory')
    directory.mkdir(parents=True,exist_ok=False)
    record=dict(kind='controlled-inventory-container-handoff-acceptance',status='running',uses_model=False,
                started_at=datetime.now(timezone.utc).isoformat(),administrator_setup=[],steps=[],
                source_sha256=archive_sources(directory/'workspace-source.zip',source_files()))
    def save(): (directory/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    env=None
    try:
        env=MinecraftEnv(ROOT/'configs/rl/environment.json',ROOT/'configs/rl/tasks.json',directory)
        # Supplied iron pickaxes must not satisfy the wrapper task during setup.
        record['initial']=env.reset('wooden-pickaxe','eval'); save()
        def admin(command): record['administrator_setup'].append(command); save(); console(command)
        def step(tool, allow_failure=False, **arguments):
            transition=env.step(tool,arguments)
            record['steps'].append(dict(tool=tool,arguments=arguments,transition=transition)); save()
            result=transition['tool_result']
            print(json.dumps(dict(tool=tool,status=result['status'],error=result.get('error'),reason=transition['reason'])),flush=True)
            if not allow_failure and result['status']!='succeeded': raise RuntimeError('Acceptance skill failed')
            return transition
        def slots(state): return {entry['slot']:entry['item'] for entry in state['inventory_slots']}
        admin('item replace entity AIMCRL hotbar.0 with minecraft:iron_pickaxe{Damage:249} 1')
        admin('item replace entity AIMCRL hotbar.1 with minecraft:iron_pickaxe{Damage:0} 1')
        admin('item replace entity AIMCRL hotbar.2 with minecraft:birch_planks 10')
        admin('item replace entity AIMCRL hotbar.3 with minecraft:cobblestone 2')
        position=dict(x=50,y=100,z=2)
        admin('setblock 50 100 2 minecraft:chest{Items:[{Slot:0b,id:"minecraft:iron_pickaxe",Count:1b,tag:{Damage:249}},{Slot:1b,id:"minecraft:iron_pickaxe",Count:1b,tag:{Damage:0}},{Slot:2b,id:"minecraft:coal",Count:5b}]}')
        for _ in range(20):
            before=step('observe')['observation']; items=slots(before)
            if all(slot in items for slot in [36,37,38,39]): break
            time.sleep(.1)
        else: raise RuntimeError('Controller-provided items did not arrive')
        assert items[36]['durability']['remaining']==1 and items[37]['durability']['remaining']==250
        assert before['hotbar_slots'][0]['item']==items[36]
        assert items[38]['durability'] is None and items[36]['item_key']!=items[37]['item_key']
        inspected=step('inspect_inventory')['tool_result']['data']['result']
        assert inspected['hotbar_slots'][1]['item']['durability']['remaining']==250
        chest=step('inspect_container',position=position)['tool_result']['data']['result']
        assert chest['slots'][0]['item']['durability']['remaining']==1
        assert chest['slots'][1]['item']['durability']['remaining']==250
        step('move_inventory_item',source_slot=38,target_slot=9,count=4,expected_item_key=items[38]['item_key'])
        moved=slots(step('observe')['observation']); assert moved[9]['count']==4 and moved[38]['count']==6
        step('swap_inventory_slots',source_slot=9,target_slot=39,source_item_key=moved[9]['item_key'],target_item_key=moved[39]['item_key'])
        step('equip_inventory_item',source_slot=37,destination='hand',expected_item_key=items[37]['item_key'])
        equipped=step('observe')['observation']; assert equipped['held_slot']==37
        assert slots(equipped)[37]['durability']['remaining']==250
        step('transfer_container_item',position=position,direction='deposit',source_slot=39,count=4,expected_item_key=moved[9]['item_key'])
        step('transfer_container_item',position=position,direction='withdraw',source_slot=2,count=2,expected_item_key=chest['slots'][2]['item']['item_key'])
        step('transfer_container_item',position=position,direction='withdraw',source_slot=1,count=1,expected_item_key=chest['slots'][1]['item']['item_key'])
        final_chest=step('inspect_container',position=position)['tool_result']['data']['result']
        assert final_chest['slots'][1]['item'] is None and final_chest['slots'][2]['item']['count']==3
        assert sum(entry['item']['count'] for entry in final_chest['slots'] if entry['item'] and entry['item']['name']=='birch_planks')==4
        state=step('observe')['observation']; assert state['inventory']['coal']==2 and state['inventory']['iron_pickaxe']==3
        assert state['cursor_item'] is None
        failed=step('transfer_container_item',allow_failure=True,position=position,direction='withdraw',source_slot=0,count=1,expected_item_key='0'*16)
        assert failed['tool_result']['error']['code']=='stale_slot' and failed['observation']['connected']
        result=step('handoff',reason='tool_unusable',progress='Transferred items and selected a fresh pickaxe.',
                    attempts='Inspected durability, moved and swapped items; one stale-key attempt was rejected.',
                    blocker='Ending this controlled acceptance subtask.',requested_help='Caller should inspect the attached state before assigning another subtask.')
        assert result['reason']=='handoff_requested' and result['terminated'] and not result['success']
        assert any(entry.get('error',{}).get('code')=='stale_slot' for entry in result['handoff']['recent_tool_results'])
        try: env.step('observe',{})
        except InfrastructureError: record['post_handoff_action_rejected']=True
        else: raise RuntimeError('Actor accepted a new action after terminal handoff')
        record.update(status='succeeded',final_observation=state,handoff=result['handoff'])
    except BaseException:
        record.update(status='failed',error=traceback.format_exc()); raise
    finally:
        if env: env.close()
        record['finished_at']=datetime.now(timezone.utc).isoformat(); save()


if __name__=='__main__': main()
