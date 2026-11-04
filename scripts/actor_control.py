"""Private deterministic scene setup and real-peer lifecycle; no model access."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from scripts.baseline_fixture import console, SERVER, PORT
from scripts.rl_fixture import confirm_setup


def acknowledge():
    marker='AIMC_ACTOR_READY_'+uuid.uuid4().hex
    latest=SERVER/'logs/latest.log'; offset=latest.stat().st_size
    console('say '+marker)
    for _ in range(100):
        with latest.open() as stream: stream.seek(offset); text=stream.read()
        if marker in text: return
        time.sleep(.1)
    raise RuntimeError('Scenario command acknowledgment timed out')


def apply_scene(spec):
    for command in spec['commands']: console(command)
    confirm_setup(spec['commands'])


class Peer:
    def __init__(self, output):
        self.stderr=Path(output).open('x')
        self.process=subprocess.Popen(['node','scripts/scenario_bot.ts'],cwd=ROOT,stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE,stderr=self.stderr,text=True,
                                      env={**os.environ,'AIMC_SERVER_PORT':str(PORT)})
        response=queue.Queue()
        threading.Thread(target=lambda:response.put(self.process.stdout.readline()),daemon=True).start()
        try:
            ready=json.loads(response.get(timeout=30))
            if ready!={'ready':True,'username':'AIMCPeer'} or self.process.poll() is not None: raise RuntimeError('Peer failed to spawn')
        except BaseException: self.close(); raise
    def place(self, position):
        console(f'tp AIMCPeer {position["x"]} {position["y"]} {position["z"]}')
        acknowledge()
        # Entity teleports reach the observing client over later ticks; give the
        # initial observation time to see the peer at its expected position.
        time.sleep(.75)
    def close(self):
        try:
            if self.process.poll() is None:
                self.process.stdin.close()
                try: self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try: self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired: self.process.kill(); self.process.wait()
        finally: self.stderr.close()


def verify_initial(spec, state):
    if not state['connected'] or state['health']!=20 or state['food']!=20: raise RuntimeError('Scenario player not healthy and connected')
    if any(abs(state['position'][key]-value)>.1 for key,value in spec['spawn'].items()): raise RuntimeError('Scenario spawn changed')
    expected={entry['slot']:entry for entry in spec['player']}
    actual={entry['slot']:entry['item'] for entry in state.get('inventory_slots',[])}
    if set(actual)!=set(expected): raise RuntimeError('Scenario initial slot set differs')
    for slot,item in actual.items():
        want=expected[slot]
        if item['name']!=want['item'] or item['count']!=want['count'] or (want['damage'] is not None and (item.get('durability') or {}).get('used')!=want['damage']):
            raise RuntimeError('Scenario slot contents/durability differ')
    if state.get('cursor_item') is not None or state.get('held_slot')!=36: raise RuntimeError('Scenario cursor/selection differs')
    if spec['peer']:
        found=next((entity for entity in state['nearby_entities'] if entity.get('username')=='AIMCPeer'),None)
        if not found or found.get('attackable') or any(abs(found['position'][key]-value)>.2 for key,value in spec['peer']['position'].items()):
            raise RuntimeError('Real peer not present at its expected initial position')
