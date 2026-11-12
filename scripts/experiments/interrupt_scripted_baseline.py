"""Run immediate scripted combat and escape on the real Interrupt game stack."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import signal
import socket
import time

from scripts.experiments.interrupt_screen import case
from scripts.server_control import server_lock
from training.config import ROOT
from training.interrupt_metrics import atomic_json
from training.interrupt_scenarios import generate
from training.interrupt_worker import ScenarioRuntime


SEED = 20261111
SCENES = (
    ('kill', 'husk', 6, 'diamond_sword', 20, 1),
    ('escape', 'creeper', 8, 'empty', 8, 0),
)


def fixtures():
    base = json.loads((ROOT / 'configs/interrupt/scenarios-v2.json').read_text())
    for name, mob, distance, loadout, health, required in SCENES:
        settings = dict(base, mobs=[mob], environments=['open'],
                        mob_count=dict(mode='fixed', value=1),
                        spawn_distance=dict(min=distance, max=distance),
                        loadouts=[loadout], health=[health], food=[20],
                        required_probability=required)
        for index in range(2):
            yield name, settings, generate(settings, SEED, index, 'eval')


class ImmediateScript:
    def __init__(self, scene, mob):
        self.scene = scene
        self.mob = mob

    def reset_case(self, seed):
        self.turn = 0

    async def complete(self, messages, tools):
        state = json.loads(messages[-1]['content'])['state']
        if self.turn == 0:
            target = next(entity for entity in state['nearby_entities'] if entity['name'] == self.mob)
            if self.scene == 'kill':
                name = 'attack_entity'
                args = dict(entity_id=target['id'], timeout=20_000)
            else:
                x = target['position']['x'] - state['position']['x']
                z = target['position']['z'] - state['position']['z']
                position = {'x': 0.5, 'z': 0.5}
                axis, offset = ('x', x) if abs(x) >= abs(z) else ('z', z)
                position[axis] -= math.copysign(28, offset)
                name = 'navigate'
                args = dict(position=position, range=1, timeout=15_000)
        else:
            name = 'switch_mode'
            args = dict(mode='task', payload='Scripted baseline action finished.')
        self.turn += 1
        return dict(message=dict(role='assistant', content=None, tool_calls=[
            dict(id=f'script-{self.turn}', type='function',
                 function=dict(name=name, arguments=json.dumps(args))),
        ]))


def summarize(scene, record):
    score = record.get('score', {})
    hits = displacement = 0
    for action in record['actions']:
        result = action['result']
        if result['status'] != 'succeeded':
            continue
        data = result['data']['result']
        if result['tool'] == 'attack_entity':
            hits = data['hits']
        if result['tool'] == 'navigate':
            origin = record['threat_observation']['position']
            position = data['position']
            displacement = math.hypot(position['x'] - origin['x'], position['z'] - origin['z'])
    evidence = (score.get('kills_by_type', {}).get('husk') == 1 and hits > 0
                if scene == 'kill' else displacement >= 24)
    return dict(scene=scene, fixture_id=record['case']['id'], index=record['case']['index'],
                status=record['status'], ending=record.get('ending'), score=score,
                confirmed_hits=hits, horizontal_displacement=displacement,
                passed=bool(score.get('success') and evidence and not record['cleanup_errors']))


async def run(output, port, deadline, summary):
    runtime = ScenarioRuntime(output, deadline, 0, port, 0, None)
    runtime.episode_seconds = 30
    runtime.max_turns = 2
    try:
        await runtime.start_server()
        for scene, settings, spec in fixtures():
            runtime.settings = settings
            runtime.sampling_seed = SEED + spec['index']
            directory = output / f"{scene}-{spec['index']}"
            controller = ImmediateScript(scene, settings['mobs'][0])
            record = await case(runtime, spec, controller, directory, deadline)
            summary['episodes'].append(summarize(scene, record))
            atomic_json(output / 'summary.json', summary)
            if record['status'] != 'finished' or record['cleanup_errors']:
                raise RuntimeError(f'Inspect {directory / "result.json"}')
    finally:
        runtime.close()
        summary['cleanup_errors'] = runtime.cleanup_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--port', type=int, default=25662)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != ROOT / 'runs':
        parser.error('Use a fresh direct child of runs/')

    def stop(signum, frame):
        raise TimeoutError('Scripted baseline deadline or cancellation')

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    with server_lock(lock_path=ROOT / f'.runtime/interrupt-game-port-{args.port}.lock'):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', args.port))
        output.mkdir(exist_ok=False)
        summary = dict(status='running', mode='immediate_script', seed=SEED, episodes=[])
        atomic_json(output / 'summary.json', summary)
        signal.alarm(360)
        try:
            asyncio.run(run(output, args.port, time.monotonic() + 350, summary))
            passed = all(episode['passed'] for episode in summary['episodes'])
            summary['status'] = 'passed' if passed and not summary['cleanup_errors'] else 'failed'
        except BaseException as error:
            summary.update(status='failed', error=str(error))
            raise
        finally:
            signal.alarm(0)
            atomic_json(output / 'summary.json', summary)
    return 0 if summary['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
