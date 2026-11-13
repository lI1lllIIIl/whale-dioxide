"""One bounded, real-game combat acceptance for a frozen 9B/0.8B harness.

Requires the isolated instance-11 server assets and verified model downloads.
Creates a new world only; does not restore or replace existing worlds. The
administrator supplies an iron sword and one ordinary husk. Models choose all
attack target and mode-switch calls. The existing attack skill auto-equips the
best owned melee weapon and handles pursuit and attack timing. No training or
adapter is used.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import urllib.request

from harness.cli import feedback
from harness.config import read_config
from harness.game import GameClient
from harness.model import ChatModel
from harness.runner import HarnessOptions, Mode, ModeOptions, run_harness

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / 'servers/aimc-1.20.4-11'
CONFIG = ROOT / 'configs/harness/qwen-mixed-combat.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--initial-mode', choices=[m.value for m in Mode], default='interrupt')
    args = parser.parse_args()
    directory = args.output.resolve()
    if directory.parent != ROOT / 'runs':
        raise ValueError('Use a fresh direct child of runs/')
    directory.mkdir(exist_ok=False)
    record = dict(status='running', started_at=utc(), initial_mode=args.initial_mode,
                  training=False, adapter=None, checkpoint_saved=False,
                  fixture='new isolated flat world; iron sword; one normal husk',
                  combat_boundary='model chooses tool and target; existing skill auto-equips, pursues and times hits',
                  budgets=dict(turns=12, episode_seconds=300, total_seconds=600),
                  models=dict(task='Qwen/Qwen3.5-9B', thinking='Qwen/Qwen3.5-9B',
                              interrupt='Qwen/Qwen3.5-0.8B'),
                  administrator_commands=[], cleanup_errors=[])
    processes, streams = [], []
    java = None
    deadline = time.monotonic() + 600

    def save():
        (directory / 'result.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')

    def wait_for(test, seconds, process):
        until = min(deadline, time.monotonic() + seconds)
        while time.monotonic() < until:
            if process.poll() is not None:
                raise RuntimeError('Owned child exited before ready; inspect logs')
            if test():
                return
            time.sleep(.5)
        raise TimeoutError('Readiness deadline exceeded')

    def admin(command):
        record['administrator_commands'].append(command)
        save()
        java.stdin.write(command + '\n')
        java.stdin.flush()

    def interrupted(signum, frame):
        raise TimeoutError('Experiment terminated by operator or hard deadline')

    signal.signal(signal.SIGTERM, interrupted)
    save()
    try:
        # Never run against an existing world or silently accept a new EULA.
        if (SERVER / 'world').exists():
            raise ValueError('Instance-11 world already exists; refusing to reuse it')
        if not any(line.strip() == 'eula=true' for line in (SERVER / 'eula.txt').read_text().splitlines()):
            raise ValueError('The project server assets must carry the prior EULA consent')
        record['server_jar_sha256'] = hashlib.sha256((SERVER / 'server.jar').read_bytes()).hexdigest()
        properties = '\n'.join([
            'server-ip=127.0.0.1', 'server-port=25576', 'online-mode=false',
            'level-name=world', 'level-seed=20261110', 'level-type=minecraft:flat',
            'gamemode=survival', 'difficulty=normal', 'spawn-protection=0',
            'spawn-monsters=false', 'spawn-animals=false', 'spawn-npcs=false',
            'view-distance=4', 'simulation-distance=4', 'max-players=2',
            'generate-structures=false', 'enable-rcon=false', 'max-tick-time=60000',
        ]) + '\n'
        (SERVER / 'server.properties').write_text(properties)
        stream = (directory / 'minecraft-console.log').open('x'); streams.append(stream)
        java = subprocess.Popen([str(ROOT / '.runtime/java17/bin/java'), '-XX:ActiveProcessorCount=2',
                                 '-Xms512M', '-Xmx2G', '-jar', 'server.jar', 'nogui'],
                                cwd=SERVER, stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT,
                                text=True)
        processes.append(java)
        wait_for(lambda: 'Done (' in (directory / 'minecraft-console.log').read_text(), 120, java)
        for command in ['gamerule doMobSpawning false', 'gamerule doDaylightCycle false',
                        'gamerule doWeatherCycle false', 'gamerule randomTickSpeed 0',
                        'gamerule spawnRadius 0', 'time set 6000', 'weather clear',
                        'forceload add -16 -16 16 16',
                        'fill -16 99 -16 16 99 16 minecraft:stone',
                        'fill -16 100 -16 16 106 16 minecraft:air',
                        'setworldspawn 0 100 0']:
            admin(command)
        catalogue = json.loads((ROOT / 'environments/training-models.json').read_text())['models']
        for size, port in [('9B', 18091), ('0.8B', 18080)]:
            model = next(entry for entry in catalogue if entry['id'] == 'Qwen/Qwen3.5-' + size)
            stream = (directory / f'model-{size}.log').open('x'); streams.append(stream)
            process = subprocess.Popen([
                sys.executable, '-m', 'scripts.local_model_server', '--model', model['id'],
                '--revision', model['revision'], '--family', model['family'],
                '--model-dir', str(ROOT / 'models' / model['id'].split('/')[1] / model['revision']),
                '--port', str(port), '--seed', '20261', '--max-context', '8192',
                '--log', str(directory / f'generations-{size}.jsonl')],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            processes.append(process)
            def healthy():
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                        health = json.load(response)
                    if health['model'] != model['id'] or health['revision'] != model['revision']:
                        raise ValueError('Unexpected model endpoint identity')
                    record.setdefault('model_health', {})[size] = health
                    return True
                except OSError:
                    return False
            wait_for(healthy, 120, process)
        save()
        for mode in Mode:
            small = mode == Mode.INTERRUPT
            os.environ[f'AIMC_{mode.value.upper()}_MODEL'] = record['models'][mode.value]
            os.environ[f'AIMC_{mode.value.upper()}_ENDPOINT'] = (
                f'http://127.0.0.1:{18080 if small else 18091}/v1/chat/completions')
        asyncio.run(asyncio.wait_for(episode(args.initial_mode, directory, record, save, admin),
                                    min(320, max(1, deadline - time.monotonic()))))
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
    finally:
        for process in reversed(processes):
            try:
                if process.poll() is None:
                    if process is java:
                        process.stdin.write('stop\n'); process.stdin.flush()
                    else:
                        process.terminate()
                    process.wait(timeout=60 if process is java else 15)
                if process is java:
                    record['normal_world_save_confirmed'] = 'All dimensions are saved' in (
                        directory / 'minecraft-console.log').read_text()
                    if not record['normal_world_save_confirmed']:
                        record['cleanup_errors'].append('Normal Minecraft save not confirmed')
            except Exception as error:
                record['cleanup_errors'].append(str(error))
                if process.poll() is None:
                    process.kill(); process.wait(timeout=10)
        for stream in streams:
            stream.close()
        record['finished_at'] = utc(); save()
    print(json.dumps({key: value for key, value in record.items()
                      if key in ('status', 'acceptance', 'error', 'cleanup_errors')}, ensure_ascii=False), flush=True)
    return 0 if record.get('acceptance', {}).get('combat_passed') and not record['cleanup_errors'] else 1


async def episode(initial_mode, directory, record, save, admin):
    config, environment_path, _, prompts, specs = read_config(CONFIG)
    game = None
    clients = {mode: ChatModel(config['modes'][mode.value]['model']) for mode in Mode}
    active = {'mode': initial_mode}
    evidence = []
    transitions = []
    try:
        with (directory / 'events.jsonl').open('x') as stream:
            def log(kind, data):
                stream.write(json.dumps(dict(timestamp=utc(), type=kind, data=data), ensure_ascii=False) + '\n')
                stream.flush()
                if kind == 'harness_model_request':
                    active['mode'] = data['mode']
                if kind == 'harness_transition':
                    transitions.append(data)
            game = await GameClient.start(environment_path, directory / 'game-events.jsonl', timeout=90, local_only=True)
            await game.rpc('connect')
            admin('tp AIMCCombat08 0 100 0')
            admin('clear AIMCCombat08')
            admin('give AIMCCombat08 minecraft:iron_sword 1')
            for _ in range(20):
                observation = await game.observe()
                if observation['inventory'].get('iron_sword') == 1:
                    break
                await asyncio.sleep(.2)
            else:
                raise RuntimeError('Sword did not arrive')
            # An ordinary, mobile, full-health husk; no AI freeze or resistance.
            admin('summon minecraft:husk 8 100 0 {Tags:["aimc_qwen08_combat"],PersistenceRequired:1b}')
            for _ in range(20):
                observation = await game.observe()
                targets = [entity for entity in observation['nearby_entities'] if entity['name'] == 'husk']
                if len(targets) == 1:
                    break
                await asyncio.sleep(.2)
            else:
                raise RuntimeError('Expected exactly one visible husk')
            record.update(initial_observation=observation, target_id=targets[0]['id']); save()
            async def execute(call, arguments):
                raw = await game.execute(call, arguments)
                evidence.append(dict(mode=active['mode'], call=call, arguments=arguments, result=raw))
                log('game_tool_result', evidence[-1])
                return feedback(raw, True)
            modes = {mode: ModeOptions(model=clients[mode], prompt=prompts[mode],
                        tools=[spec for spec in specs if spec['name'] in config['modes'][mode.value]['tools']],
                        execute=execute, observe=game.observe) for mode in Mode}
            payload = ('overall_goal: Defeat the visible husk and survive. '
                       'subgoal: Handle this immediate hostile threat using the iron sword in your inventory. '
                       'success_condition: The attack tool confirms this husk was killed and you are alive. '
                       'failure_condition: Death or two materially different defensive failures. '
                       'confirmed_facts: One ordinary husk is nearby; one iron sword is owned but not equipped. '
                       'next_action: Choose equipment and actions from the observation. '
                       'fallback: If unsafe, retreat and switch to thinking with evidence. '
                       'After safety is restored, return to task with the full contract and combat evidence. '
                       'Task may finish with a concise report when the success condition is observed.')
            record['entry_payload'] = payload; save()
            try:
                record['ending'] = await run_harness(HarnessOptions(modes=modes, initial_mode=Mode(initial_mode),
                    max_turns=12, history_turns=3, max_context_chars=28000,
                    run_timeout_seconds=300, log=log), payload)
                record['status'] = 'finished'
            except Exception:
                record.update(status='failed', error=traceback.format_exc())
            finally:
                final = await game.observe()
                kills = [item for item in evidence if item['call']['function']['name'] == 'attack_entity'
                         and item['arguments'].get('entity_id') == record['target_id']
                         and item['result'].get('status') == 'succeeded'
                         and item['result'].get('data', {}).get('result', {}).get('killed') is True]
                record.update(final_observation=final, actions=evidence, transitions=transitions,
                    acceptance=dict(combat_passed=bool(kills) and final['health'] > 0,
                                    killed_by_interrupt=any(item['mode'] == 'interrupt' for item in kills),
                                    returned_to_task=any(item['from'] == 'interrupt' and item['to'] == 'task'
                                                         for item in transitions),
                                    target_death_confirmed=bool(kills), survived=final['health'] > 0))
                save()
    finally:
        if game:
            try:
                await game.close()
            except Exception as error:
                record['cleanup_errors'].append(str(error))
        for client in clients.values():
            await client.close()


if __name__ == '__main__':
    raise SystemExit(main())
