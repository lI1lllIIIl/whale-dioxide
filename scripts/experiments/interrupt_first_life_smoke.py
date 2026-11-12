"""Bounded CPU-only Minecraft acceptance; scripted fixture, no model/training."""
import argparse
import asyncio
import json
from pathlib import Path
import signal
import socket
import sys
import time
import traceback

from scripts.experiments.interrupt_screen import case
from scripts.server_control import server_lock
from training.config import ROOT
from training.interrupt_eval import decision_transitions
from training.interrupt_metrics import atomic_json
from training.interrupt_scenarios import generate,read_settings
from training.interrupt_worker import ScenarioRuntime


async def check(output,deadline,result):
    settings=json.loads((ROOT/'configs/interrupt/scenarios-v2.json').read_text())
    settings.update(mobs=['husk'],environments=['open'],mob_count=dict(mode='fixed',value=1),
        spawn_distance=dict(min=20,max=20),loadouts=['diamond_sword'],health=[20],food=[20],required_probability=0)
    settings=read_settings(settings);spec=generate(settings,20261110,0,'eval')
    class FixtureRuntime(ScenarioRuntime):
        async def prepare_generated(self,spec,directory):
            prepared=await super().prepare_generated(spec,directory)
            self.barrier(['execute as @e[type=minecraft:husk] run data merge entity @s {NoAI:1b}'])
            return prepared
    runtime=FixtureRuntime(output,deadline,0,25662,0,settings)
    runtime.episode_seconds=60;runtime.max_turns=2
    class ScriptedFixture:
        def reset_case(self,seed):self.turn=0
        async def complete(self,messages,tools):
            state=json.loads(messages[-1]['content'])['state']
            if self.turn==0:
                target=next(e for e in state['nearby_entities'] if e['name']=='husk')
                name='attack_entity';arguments=dict(entity_id=target['id'],stop_on=['hurt','death'],timeout=20000)
            else:name='switch_mode';arguments=dict(mode='task',payload='Scripted fixture; no learned policy.')
            self.turn+=1
            return dict(message=dict(role='assistant',content=None,tool_calls=[dict(id=f'fixture-{self.turn}',type='function',
                function=dict(name=name,arguments=json.dumps(arguments)))]))
    runtime.sampling_seed=1;game=None
    try:
        await runtime.start_server()
        record=await case(runtime,spec,ScriptedFixture(),output/'scripted-kill',deadline)
        assert record['status']=='finished',record.get('error')
        assert record['score']['success'] and record['score']['kills_by_type']['husk']==1,record['score']
        transitions=decision_transitions(record)
        assert len(transitions)==2 and abs(transitions[0]['reward']-.2)<1e-8 and transitions[1]['reward']==0,transitions
        result['scripted_real_kill_reward']=record['score'];result['transitions']=transitions
        # Test the server latch separately using explicit artificial counter
        # values. These are fixture inputs, never agent kills or training data.
        directory=output/'counter-fixture';directory.mkdir()
        game,*_=await runtime.prepare_generated(spec,directory)
        runtime.barrier([f'scoreboard players set {runtime.username} ik_husk 2'])
        assert runtime.stats()['husk']==2
        runtime.barrier([f'kill {runtime.username}'])
        for _ in range(30):
            events=(await game._post('/events',since=0,limit=500))['events']
            if any(e['type']=='death' for e in events):break
            await asyncio.sleep(.1)
        else:raise AssertionError('Real player death was not observed')
        assert runtime.stats()['husk']==2
        runtime.barrier([f'scoreboard players set {runtime.username} ik_husk 9'])
        assert runtime.stats()['husk']==2,'Counter changed after the first death tick'
        result.update(status='passed',first_death_counter_frozen=True,fixture_raw_counter_after=9,
            fixture_latched_counter_after=2,scripted_only=True,model_loaded=False,training=False)
    finally:
        if game:await game.close()
        runtime.close();result['cleanup_errors']=runtime.cleanup_errors


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();output=args.output.resolve()
    if output.parent!=ROOT/'runs':raise ValueError('Use a fresh direct child of runs/')
    output.mkdir(exist_ok=False)
    result=dict(status='running',scripted_only=True,model_loaded=False,training=False,cleanup_errors=[])
    atomic_json(output/'result.json',result)
    def stop(signum,frame):raise TimeoutError('CPU acceptance hard deadline')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(180)
    try:
        with server_lock(lock_path=ROOT/'.runtime/interrupt-game-port-25662.lock'):
            with socket.socket() as probe:probe.bind(('127.0.0.1',25662))
            asyncio.run(check(output,time.monotonic()+175,result))
    except BaseException:result.update(status='failed',error=traceback.format_exc())
    finally:
        signal.alarm(0)
        result['torch_loaded']='torch' in sys.modules
        if result['cleanup_errors'] or result['torch_loaded']:result['status']='failed'
        atomic_json(output/'result.json',result);print(json.dumps(result,ensure_ascii=False))
    return 0 if result['status']=='passed' else 1


if __name__=='__main__':raise SystemExit(main())
