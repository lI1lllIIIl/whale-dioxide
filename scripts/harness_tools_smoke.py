#!/usr/bin/env python3
"""Real Minecraft witnesses for model tools and death/reconnect recovery.

Uses its own server slot and recorded administrator fixtures. No model, rewards
API or optimizer is started. This validates the harness, not learned gameplay.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.game import GameClient
from harness.runner import HarnessError
from scripts.server_control import server_lock
from scripts.workspace import archive_sources, source_files
from training.survival import prepare_server, controller


async def run(args, out, record, save, lock_fd):
    port = 25565+args.instance
    config = json.loads((ROOT/'configs/harness/survival-thinking-training.json').read_text())
    config['server'].update(port=port, username='AIMCHarnessAudit')
    path = out/'environment.json';path.write_text(json.dumps(config, indent=2)+'\n')
    record['level_name'] = await asyncio.to_thread(prepare_server, 2026111684,
        instance=args.instance, port=port, lock_fd=lock_fd)
    save()
    game = await GameClient.start(path, out/'game-events.jsonl', local_only=True,
                                  local_map=dict(radius=4,y_offsets=[-1,0,1]))
    try:
        await game.rpc('connect')
        # Console access belongs exclusively to this locked, isolated fixture.
        async def admin(command):
            record['administrator_setup'].append(command);save()
            session=f'aimc-server-{args.instance}'
            for tail in [('-l',command),('Enter',)]:
                p=await asyncio.create_subprocess_exec('tmux','send-keys','-t',session+':0',*tail)
                if await p.wait():raise RuntimeError('Fixture console command failed')
            await asyncio.sleep(.15)

        async def tool(name, expected='succeeded', **arguments):
            call=dict(id='audit-'+str(len(record['steps'])),function=dict(name=name))
            result=await game.execute(call,arguments)
            record['steps'].append(dict(tool=name,arguments=arguments,result=result));save()
            print(json.dumps(dict(tool=name,status=result['status'],error=result.get('error')),ensure_ascii=False),flush=True)
            if result['status']!=expected:raise RuntimeError('Unexpected tool outcome: '+name)
            return result.get('data',{}).get('result', result.get('error'))

        for command in ['difficulty peaceful','time set day',
                        'gamemode spectator AIMCHarnessAudit',
                        'tp AIMCHarnessAudit 0.5 110 0.5',
                        'forceload add -16 -16 16 16']:
            await admin(command)
        for _ in range(100):
            try:
                for x,z in [(-12,-12),(-12,12),(12,-12),(12,12)]:
                    await game._post('/get_block',pos=[x,99,z])
                break
            except HarnessError as error:
                if error.code!='not_loaded':raise
                await asyncio.sleep(.2)
        else:raise RuntimeError('Fixture chunks did not load')
        for command in [
            'fill -12 99 -12 12 99 12 minecraft:stone',
            'fill -12 100 -12 12 107 12 minecraft:air',
            'spawnpoint AIMCHarnessAudit 0 100 0',
            'tp AIMCHarnessAudit 0.5 100 0.5','gamemode survival AIMCHarnessAudit','clear AIMCHarnessAudit',
            'fill 3 100 0 3 102 0 minecraft:oak_log',
            'fill 4 100 3 7 101 3 minecraft:stone']:
            await admin(command)
        # Administrative teleport can arrive before destination chunk packets.
        # Wait for the fixture itself, rather than treating an unloaded scan as
        # proof that find_blocks failed.
        for _ in range(100):
            found=await game._post('/find_blocks',types=['oak_log'],radius=8,limit=8)
            if len(found['blocks'])>=3:break
            await asyncio.sleep(.2)
        else:raise RuntimeError('Fixture logs did not become client-visible after teleport')
        await tool('observe');await tool('inspect_inventory')
        blocks=await tool('find_blocks',block='oak_log',radius=8,limit=8)
        assert len(blocks)>=3
        await tool('inspect_block',position=blocks[0]['position'])
        await tool('navigate',position=dict(x=1,z=0),timeout=10000)
        await tool('navigate',position=dict(x=1,y=100,z=0),timeout=10000)
        await tool('collect_blocks',block='oak_log',count=3,radius=8)
        await tool('query_recipe',item='oak_planks',count=12)
        await tool('craft',item='oak_planks',count=12)
        await tool('craft',item='crafting_table',count=1)
        table=await tool('place_nearby',item='crafting_table')
        await tool('craft',item='stick',count=4)
        await tool('query_recipe',item='wooden_pickaxe',count=1)
        await tool('craft',item='wooden_pickaxe',count=1)
        await tool('equip',item='wooden_pickaxe',slot='hand')
        await tool('dig_block',position=dict(x=4,y=100,z=3))
        current=await game.observe();assert current['inventory'].get('cobblestone',0)>=1
        progress=await game.progress()
        assert 'cobblestone' in progress['completed']
        record['stone_age_progress']=progress;save()
        for x,y in [(x,y) for y in (100,101) for x in range(4,8)][1:]:
            await tool('dig_block',position=dict(x=x,y=y,z=3))
        await tool('craft',item='furnace',count=1)
        furnace=await tool('place_nearby',item='furnace')
        for command in ['setblock 0 100 4 minecraft:chest',
                        'setblock -2 100 0 minecraft:lever[face=floor]',
                        'give AIMCHarnessAudit minecraft:raw_iron 1',
                        'give AIMCHarnessAudit minecraft:coal 1']:
            await admin(command)
        chest=dict(x=0,y=100,z=4)
        await tool('inspect_container',position=chest)
        await tool('transfer_container_item',position=chest,direction='deposit',item='oak_planks',count=1)
        await tool('transfer_container_item',position=chest,direction='withdraw',item='oak_planks',count=1)
        await tool('smelt',item='raw_iron',fuel='coal',count=1,furnace_position=furnace['position'])
        await tool('interact',position=dict(x=-2,y=100,z=0))
        for command in ['give AIMCHarnessAudit minecraft:cobblestone 1',
                        'give AIMCHarnessAudit minecraft:shield 1',
                        'give AIMCHarnessAudit minecraft:iron_sword 1',
                        'give AIMCHarnessAudit minecraft:bow 1',
                        'give AIMCHarnessAudit minecraft:arrow 16',
                        'summon minecraft:cow 6 100 -3 {NoAI:1b}']:
            await admin(command)
        await tool('place_block',item='cobblestone',reference_position=dict(x=-3,y=99,z=0),face='up')
        await tool('use_item',item='shield',ms=200)
        await tool('equip',item='iron_sword',slot='hand')
        observed=await game.observe();cow=next(e for e in observed['nearby_entities'] if e['name']=='cow')
        await tool('attack_entity',entity_id=cow['id'])
        killed_id=cow['id']
        await admin('summon minecraft:cow 8 100 -6 {NoAI:1b}')
        for _ in range(30):
            observed=await game.observe()
            cow=next((e for e in observed['nearby_entities'] if e['name']=='cow' and e['id']!=killed_id),None)
            if cow:break
            await asyncio.sleep(.1)
        else:raise RuntimeError('New ranged fixture entity was not observed')
        await tool('ranged_attack',entity_id=cow['id'],weapon='bow')
        await tool('ranged_attack_at',position=dict(x=8.0,y=100.8,z=-6.0),weapon='bow')
        failure=await tool('query_recipe',expected='failed',item='plank',count=1)
        assert failure['code']=='unknown_item'
        failure=await tool('equip',expected='failed',item='diamond_sword',slot='hand')
        assert failure['code']=='missing_item'
        await tool('navigate',position=dict(x=8,z=0),timeout=15000)
        before=await game.observe();await game.progress()
        await admin('kill AIMCHarnessAudit')
        after=await game.observe()
        assert after['alive'] and after['last_death']
        recovered=await tool('recover_drops',timeout=60000)
        recovered_state=await game.observe()
        assert recovered['recovered']
        assert all(recovered_state['inventory'].get(name,0)>=count for name,count in before['inventory'].items())
        record['death_recovery']=dict(before=before,respawn=after,result=recovered,recovered_observation=recovered_state,
                                     all_predeath_inventory_verified=True)
        await admin('kick AIMCHarnessAudit harness_reconnect_acceptance')
        reconnected=await game.observe()
        assert reconnected['ready'] and reconnected['inventory']
        record['reconnect']=dict(observation=reconnected,tracker_deaths=game.tracker.deaths)
        for _ in range(3):
            await admin('kill AIMCHarnessAudit')
            assert (await game.observe())['alive']
        assert not game.closed
        record['repeated_deaths']=await game.progress()
        assert record['repeated_deaths']['deaths']>=4
        reading=asyncio.create_task(game.observe());await asyncio.sleep(.001);reading.cancel()
        try:await reading
        except asyncio.CancelledError:record['observation_cancelled']=True
        assert not game.closed
        record['final_observation']=await game.observe()
        record['final_progress']=await game.progress(finalize=True)
        record['tools_exercised']=sorted({s['tool'] for s in record['steps']})
        save()
    finally:
        await game.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--instance',type=int,default=84)
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'runs') or out==ROOT/'runs':raise ValueError('Use a fresh runs directory')
    out.mkdir(parents=True,exist_ok=False)
    record=dict(kind='real-harness-tools-death-reconnect-acceptance',status='running',uses_model=False,
                minecraft_version='1.21.11',instance=args.instance,administrator_setup=[],steps=[],
                started_at=datetime.now(timezone.utc).isoformat(),
                source_sha256=archive_sources(out/'workspace-source.zip',source_files()))
    def save():(out/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    save()
    with server_lock(lock_path=ROOT/f'.runtime/minecraft-control-{args.instance}.lock') as fd:
        try:
            asyncio.run(run(args,out,record,save,fd));record['status']='succeeded'
        except BaseException:
            record.update(status='failed',error=traceback.format_exc());raise
        finally:
            try:controller('stop',fd,instance=args.instance,port=25565+args.instance)
            except BaseException:record['cleanup_error']=traceback.format_exc()
            record['finished_at']=datetime.now(timezone.utc).isoformat();save()


if __name__=='__main__':main()
