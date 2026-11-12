"""CPU-only real Minecraft acceptance for fractional navigation and combat control.

Creates one owned world, uses public Agent API tools, loads no model, and never
updates weights. Privileged commands only set up/freeze the test fixture.
"""
import argparse
import asyncio
import json
import math
from pathlib import Path
import signal
import socket
import time
import traceback

from scripts.server_control import server_lock
from training.config import ROOT
from training.interrupt_metrics import atomic_json
from training.interrupt_scenarios import generate,read_settings
from training.interrupt_worker import ScenarioRuntime


async def check(output,deadline,result):
    settings=json.loads((ROOT/'configs/interrupt/scenarios-v2.json').read_text())
    settings.update(mobs=['husk'],environments=['open'],mob_count=dict(mode='fixed',value=1),
                    spawn_distance=dict(min=20,max=20),loadouts=['wooden_sword'],health=[20],food=[20],required_probability=0)
    settings=read_settings(settings);spec=generate(settings,20261110,0,'eval')
    runtime=ScenarioRuntime(output,deadline,20,25660,0,settings);game=None
    try:
        await runtime.start_server()
        directory=output/'fixture';directory.mkdir()
        game,initial,observation,baseline,cursor=await runtime.prepare_generated(spec,directory)
        runtime.barrier([f'execute as @e[tag={spec["id"]}] run data merge entity @s {{NoAI:1b}}'])
        result['initial']=initial
        async def step(name,args):
            call=dict(id='api-smoke-'+str(len(result['actions'])),type='function',function=dict(name=name,arguments=json.dumps(args)))
            response=await game.execute(call,args)
            result['actions'].append(dict(name=name,args=args,response=response));atomic_json(output/'result.json',result)
            return response
        fractional=await step('navigate',dict(position=dict(x=2.5,y=100,z=.5),range=.5,timeout=5000))
        assert fractional['status']=='succeeded',fractional
        assert math.dist(fractional['data']['result']['pos'],initial['pos'])>1
        horizontal=await step('navigate',dict(position=dict(x=-2.7,z=.5)))
        assert horizontal['status']=='succeeded',horizontal
        assert horizontal['data']['result']['pos'][0]<0
        large_range=await step('navigate',dict(position=dict(x=-2.7,y=100,z=.5),range=10))
        assert large_range['status']=='succeeded',large_range
        target=next(e for e in (await game._post('/get_entities',radius=64))['entities'] if e['name']=='husk')
        runtime.barrier([f'execute as @e[tag={spec["id"]}] run data merge entity @s {{NoAI:0b}}'])
        attack=await step('attack_entity',dict(entity_id=target['id'],stop_on=['hurt','death'],timeout=10000))
        assert attack['status']=='failed' and attack['error']['code']=='interrupted',attack
        assert attack['error']['details']['interrupted_by']=='hurt',attack
        injured=await game.observe();assert injured['connected'] and injured['alive'] and 0<injured['health']<20,injured
        current=injured['position']
        target=next(e for e in (await game._post('/get_entities',radius=64))['entities'] if e['name']=='husk')
        dx=current['x']-target['pos'][0];dz=current['z']-target['pos'][2];length=math.hypot(dx,dz)
        assert length>.01
        destination=dict(x=max(-29,min(29,current['x']+dx/length*8)),y=current['y'],z=max(-29,min(29,current['z']+dz/length*8)))
        retreat=await step('navigate',dict(position=destination,range=1,stop_on=['death'],timeout=5000))
        assert retreat['status']=='succeeded',retreat
        final=await game.observe();assert final['connected'] and final['alive'] and math.dist(final['pos'],injured['pos'])>4,final
        result.update(status='passed',injured=injured,final=final,
                      fractional_navigation=True,horizontal_navigation=True,range_10_accepted=True,
                      interrupted_on_hurt_while_alive=True,next_navigation_after_combat=True)
    finally:
        if game:await game.close()
        runtime.close();result['cleanup_errors']=runtime.cleanup_errors


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();output=args.output.resolve()
    if output.parent!=ROOT/'runs':raise ValueError('Use a fresh direct child of runs/')
    output.mkdir(exist_ok=False)
    result=dict(status='running',model_loaded=False,training=False,actions=[],cleanup_errors=[])
    atomic_json(output/'result.json',result)
    def stop(signum,frame):raise TimeoutError('CPU acceptance budget expired')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(180)
    try:
        with server_lock(lock_path=ROOT/'.runtime/interrupt-game-port-25660.lock'):
            with socket.socket() as probe:probe.bind(('127.0.0.1',25660))
            asyncio.run(check(output,time.monotonic()+180,result))
    except BaseException:
        result.update(status='failed',error=traceback.format_exc())
    finally:
        signal.alarm(0);atomic_json(output/'result.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0 if result['status']=='passed' and not result['cleanup_errors'] else 1


if __name__=='__main__':raise SystemExit(main())
