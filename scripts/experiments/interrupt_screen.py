"""Explicitly launched frozen 0.8B combat/escape screen, without a 9B model."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
import uuid

from scripts.minecraft_assets import server_command, remove_local_binaries
from harness.game import GameClient
from harness.game_tools import TOOLS
from harness.model import ChatModel
from harness.runner import SWITCH_TOOL, validate_message, HarnessError, TransportError
from training.interrupt_eval import make_cases, score_case, WEIGHTS, REWARD_VERSION

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / 'servers/aimc-1.20.4-11'
USERNAME = 'AIMCCombat08'
CONTROL_VERSION = 'interrupt-control-v4-action-deadline-stop'
PROMPT = '''You are the interrupt controller for a Minecraft survival bot. Decide whether to fight or flee using only current observations, owned equipment and the provided tools.
The entry contract says whether killing a particular monster type and count is required. If required, that quota remains unmet when you flee without those kills. When not required, survival and escaping are sufficient; fighting is optional.
Issue exactly one native function call per turn. Use actual observed entity IDs and coordinates. Do not attack players. Never invent tools or inventory. An attack skill handles pursuit, equipping and attack timing; ranged_attack fires only one shot and does not confirm a kill.
To leave interrupt, call switch_mode to task or thinking with a concise evidence-based payload. No other model will execute in this evaluation. The bot will remain stationary for 30 seconds after leaving; do not leave until safe. The first death ends the episode, including this exit check; respawning is not an escape. Plain text does not end interrupt.
Reward: death -1, each health point lost -0.05, each server-confirmed monster kill +0.2, any monster-caused health loss within 30 seconds after leaving adds -0.2 once. Clean escape gives no extra reward. Required tasks additionally lose 0.2 for each missing required kill. Choose actions from the situation; do not claim unobserved success.'''


def utc():
    return datetime.now(timezone.utc).isoformat()


class OwnedRuntime:
    def __init__(self, directory, deadline):
        self.directory, self.deadline = directory, deadline
        self.username, self.mob_types, self.model_port = USERNAME, ('husk', 'zombie'), 18080
        self.children, self.streams, self.java = [], [], None
        self.commands, self.cleanup_errors = [], []
        self.world_save_timed_out = False

    def start(self, command, log, **kwargs):
        stream = (self.directory / log).open('x'); self.streams.append(stream)
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, **kwargs)
        self.children.append(child)
        return child

    def ready(self, test, child, seconds=120):
        end = min(self.deadline, time.monotonic() + seconds)
        while time.monotonic() < end:
            if child.poll() is not None:
                raise RuntimeError('Owned runtime exited; inspect its log')
            if test():
                return
            time.sleep(.25)
        raise TimeoutError('Runtime readiness budget exhausted')

    def admin(self, command):
        self.commands.append(dict(t=time.time(), command=command))
        self.java.stdin.write(command + '\n'); self.java.stdin.flush()

    def stats(self):
        marker = uuid.uuid4().hex
        log = self.directory / 'minecraft-console.log'
        offset = log.stat().st_size
        def tail():
            with log.open('rb') as stream:
                stream.seek(offset)
                return stream.read().decode()
        for mob in self.mob_types:
            self.admin(f'scoreboard players get {self.username} {getattr(self,"kill_objective_prefix","ik_")}{mob}')
        self.admin('say AIMC_STATS_' + marker)
        self.ready(lambda: 'AIMC_STATS_' + marker in tail(), self.java, 5)
        text = tail()
        counts = {}
        for mob in self.mob_types:
            objective = getattr(self,'kill_objective_prefix','ik_')+mob
            match = re.search(rf'{self.username} has (\d+) \[{objective}\]', text)
            if match:
                counts[mob] = int(match[1])
            elif re.search(rf"Can't get value of {objective} for {self.username}; none is set", text):
                counts[mob] = 0
            else:
                raise RuntimeError('Unrecognized server kill-stat response: ' + text)
        return counts

    def close(self):
        for child in reversed(self.children):
            try:
                if child.poll() is None:
                    if child is self.java and getattr(self, 'discard_private_world', False):
                        child.kill()
                    elif child is self.java:
                        self.admin('stop')
                    else:
                        child.terminate()
                    child.wait(timeout=60 if child is self.java else 15)
                if child is self.java and not getattr(self, 'discard_private_world', False) and 'All dimensions are saved' not in (
                        self.directory / 'minecraft-console.log').read_text():
                    self.cleanup_errors.append('Normal world save was not confirmed')
            except Exception as error:
                if child is self.java and isinstance(error, subprocess.TimeoutExpired):
                    self.world_save_timed_out = True
                self.cleanup_errors.append(str(error))
                if child.poll() is None:
                    child.kill(); child.wait(timeout=10)
        for stream in self.streams:
            stream.close()
        if getattr(self, 'server', None) is not None:
            if self.java is not None and self.java.poll() is None:
                self.cleanup_errors.append('Server still running; runtime files were retained')
            else:
                try:
                    remove_local_binaries(self.server)
                except OSError as error:
                    self.cleanup_errors.append('Runtime cleanup failed: '+str(error))


def setup(runtime, continuing=False):
    if (SERVER / 'world').exists() and not continuing:
        raise ValueError('Dedicated world exists; refusing to overwrite or silently reuse it')
    if 'eula=true' not in (SERVER / 'eula.txt').read_text().splitlines():
        raise ValueError('Missing prior EULA consent in the project server assets')
    (SERVER / 'server.properties').write_text('\n'.join([
        'server-ip=127.0.0.1', 'server-port=25576', 'online-mode=false', 'level-name=world',
        'level-seed=20261110', 'level-type=minecraft:flat', 'gamemode=survival', 'difficulty=normal',
        'spawn-protection=0', 'spawn-monsters=true', 'spawn-animals=false', 'spawn-npcs=false',
        'view-distance=4', 'simulation-distance=4', 'max-players=2', 'generate-structures=false',
        'enable-rcon=false', 'max-tick-time=60000', 'initial-enabled-packs=vanilla',
    ]) + '\n')
    runtime.server = SERVER
    runtime.java = runtime.start(server_command(ROOT, SERVER, version='1.20.4'), 'minecraft-console.log',
        cwd=SERVER, stdin=subprocess.PIPE, text=True)
    runtime.ready(lambda: 'Done (' in (runtime.directory / 'minecraft-console.log').read_text(), runtime.java)
    for command in ['gamerule doMobSpawning false', 'gamerule doDaylightCycle false',
        'gamerule doWeatherCycle false', 'gamerule randomTickSpeed 0', 'gamerule spawnRadius 0',
        'time set 18000', 'weather clear', 'forceload add -48 -48 48 48',
        'fill -48 99 -48 48 99 48 minecraft:stone',
        'fill -48 100 -48 48 102 48 minecraft:air', 'setworldspawn 0 100 0',
        'scoreboard objectives add ik_husk minecraft.killed:minecraft.husk',
        'scoreboard objectives add ik_zombie minecraft.killed:minecraft.zombie']:
        runtime.admin(command)
    # Wait for the server to execute setup before a bot can enter the arena.
    marker = uuid.uuid4().hex; runtime.admin('say AIMC_SETUP_' + marker)
    runtime.ready(lambda: marker in (runtime.directory / 'minecraft-console.log').read_text(), runtime.java, 30)


async def execute_with_budget(game, call, arguments, seconds):
    """Stop a timed-out skill through the API without cancelling its RPC session."""
    task=asyncio.create_task(game.execute(call,arguments))
    try:
        try:
            return await asyncio.wait_for(asyncio.shield(task),seconds),False
        except asyncio.TimeoutError:
            # Cancelling GameClient.rpc deliberately destroys an uncertain session.
            # A normal /stop instead lets the tool return its interrupted result,
            # leaving the event channel alive for first-life reward collection.
            await asyncio.wait_for(game._post('/stop'),5)
            result=await asyncio.wait_for(asyncio.shield(task),5)
            return result,True
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)


async def case(runtime, spec, client, directory, deadline, *, prompt=PROMPT):
    directory.mkdir()
    record = dict(case=spec, status='running', controller_version=CONTROL_VERSION, reward_version=REWARD_VERSION, started_at=utc(), actions=[], decisions=[], events=[],
                  exit_ms=None, exit_mode=None, cleanup_errors=[])
    game, cursor = None, 0
    event_gap = False
    def save():
        (directory / 'result.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    save()
    async def collect():
        nonlocal cursor, event_gap
        while True:
            batch = await game._post('/events', since=cursor, limit=500)
            if batch['events'] and batch['events'][0]['seq'] != cursor + 1:
                event_gap = True
            record['events'].extend(batch['events'])
            cursor = batch['last_seq']
            if not batch['has_more']:
                return
    try:
        # The server is single-request; health waits for any previous cancelled
        # inference to finish before resetting the seed or scene. No inference retry.
        def reset_seed():
            seed = (int(hashlib.sha256(spec['id'].encode()).hexdigest()[:8], 16) % (2**31)
                    if spec.get('version') == 'interrupt-scenes-v2' else spec['seed'] % 100001)
            request = urllib.request.Request(f'http://127.0.0.1:{runtime.model_port}/control/seed',
                data=json.dumps(dict(seed=seed)).encode(),
                headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        if hasattr(client, 'reset_case'):
            client.reset_case(runtime.sampling_seed)
        else:
            await asyncio.to_thread(reset_seed)
        if spec.get('version') == 'interrupt-scenes-v2':
            game, initial, observation, baseline, cursor = await runtime.prepare_generated(spec, directory)
            record.update(initial_observation=initial, kill_stats_before=baseline, initial_event_cursor=cursor,
                          threat_observation=observation)
        else:
            runtime.admin('kill @e[type=!minecraft:player]')
            game = await GameClient.start(ROOT / 'configs/text-interrupt-eval.json',
                                          directory / 'game-events.jsonl', timeout=25, local_only=True)
            await game.rpc('connect')
            for command in [f'tp {USERNAME} 0 100 0', f'clear {USERNAME}',
                            f'effect clear {USERNAME}', f'effect give {USERNAME} minecraft:instant_health 1 10 true',
                            f'effect give {USERNAME} minecraft:saturation 1 10 true']:
                runtime.admin(command)
            for item, count in spec['inventory'].items():
                runtime.admin(f'give {USERNAME} minecraft:{item} {count}')
            for _ in range(30):
                initial = await game.observe()
                if initial['health'] == 20 and initial['inventory'] == spec['inventory']:
                    break
                await asyncio.sleep(.2)
            else:
                raise RuntimeError('Initial inventory/full-health contract was not met')
            baseline = await asyncio.to_thread(runtime.stats)
            # Discard setup health changes and death/despawn events.
            while True:
                batch = await game._post('/events', since=cursor, limit=500)
                cursor = batch['last_seq']
                if not batch['has_more']:
                    break
            record.update(initial_observation=initial, kill_stats_before=baseline, initial_event_cursor=cursor)
            for x, y, z in spec['spawn_positions']:
                runtime.admin(f'summon minecraft:{spec["target_type"]} {x} {y} {z} '
                              '{Tags:["aimc_interrupt_screen"],PersistenceRequired:1b}')
            for _ in range(20):
                observation = await game.observe()
                if len([e for e in observation['nearby_entities'] if e['name'] == spec['target_type']]) == spec['target_count']:
                    break
                await asyncio.sleep(.1)
            else:
                raise RuntimeError('Expected threat count did not appear')
            record['threat_observation'] = observation
        if spec.get('version') == 'interrupt-scenes-v2':
            from training.interrupt_scenarios import model_entry
            payload = model_entry(spec)
        else:
            payload = dict(required_kills=spec['required_count'], target_type=spec['target_type'],
                           kill_required=bool(spec['required_count']),
                           goal='Handle the immediate threat and leave interrupt alive and safe.',
                           requirement='Kill the required count before leaving.' if spec['required_count'] else
                                       'No kill quota. You may escape, fight, or combine both.',
                           health_loss_unit='one health point is half a heart')
        history = [dict(role='user', content=json.dumps(dict(kind='mode_entry', to='interrupt', payload=payload)))]
        tools = [tool for tool in TOOLS if tool['name'] in
                 ('observe', 'navigate', 'equip', 'attack_entity', 'ranged_attack')] + [SWITCH_TOOL]
        episode_deadline = min(deadline - 35, time.monotonic() + getattr(runtime, "episode_seconds", 90))
        with (directory / 'model-requests.jsonl').open('x') as requests:
            for turn in range(getattr(runtime, "max_turns", 8)):
                await collect()
                if any(event['type'] == 'death' for event in record['events']):
                    record['ending'] = 'death'; break
                remaining = episode_deadline - time.monotonic()
                if remaining <= 0:
                    record['ending'] = 'time_budget'; break
                observation = await game.observe()
                confirmed = await asyncio.to_thread(runtime.stats)
                await collect()
                if any(event['type']=='death' for event in record['events']):
                    record['ending']='death'; break
                if spec.get('version') != 'interrupt-scenes-v2':
                    observation['confirmed_kills'] = {mob: confirmed[mob] - baseline[mob] for mob in baseline}
                # Bound history while always retaining the entry contract.
                remaining=episode_deadline-time.monotonic()
                if remaining<=0:
                    record['ending']='time_budget';break
                messages = [dict(role='system', content=prompt), history[0], *history[1:][-6:],
                            dict(role='user', content=json.dumps(dict(kind='observation', state=observation,
                                budget=dict(seconds_remaining=remaining,decisions_remaining=getattr(runtime,'max_turns',8)-turn))))]
                requests.write(json.dumps(dict(turn=turn, messages=messages, tools=tools)) + '\n'); requests.flush()
                started = time.monotonic()
                started_ms = time.time()*1000
                start_event_seq = cursor
                if hasattr(client, 'deadline'):
                    client.deadline = episode_deadline
                try:
                    response = await asyncio.wait_for(client.complete(messages, tools), remaining)
                except asyncio.TimeoutError:
                    record['ending'] = 'time_budget'; break
                record['decisions'].append(dict(turn=turn, seconds=time.monotonic() - started, response=response,
                    started_ms=started_ms,start_event_seq=start_event_seq,kill_stats_at_start=confirmed))
                # The game continues during generation. A reply produced after
                # death is training evidence, but must never execute an action
                # or enter the passive post-exit window in a respawned life.
                await collect()
                if any(event['type'] == 'death' for event in record['events']):
                    record['decisions'][-1]['execution_skipped'] = 'death_before_dispatch'
                    record['ending'] = 'death'
                    save(); break
                message = response['message']; calls = validate_message(message)
                history.append(message)
                try:
                    if len(calls) != 1:
                        raise ValueError('Use exactly one complete function call; plain text cannot exit interrupt')
                    call = calls[0]; name = call['function']['name']; arguments = json.loads(call['function']['arguments'])
                    if name == 'switch_mode':
                        if set(arguments) != {'mode', 'payload'} or arguments['mode'] not in ('task', 'thinking') or not (
                            arguments['payload'] is None or isinstance(arguments['payload'], str) and len(arguments['payload']) <= 8192):
                            raise ValueError('Invalid exit-mode handoff')
                        await game._post('/stop')
                        await collect()
                        if any(event['type'] == 'death' for event in record['events']):
                            record['decisions'][-1]['execution_skipped'] = 'death_before_exit'
                            record['ending'] = 'death'
                            save(); break
                        record.update(exit_ms=time.time() * 1000, exit_mode=arguments['mode'],
                                      exit_payload=arguments['payload'], ending='left_interrupt')
                        save(); break
                    if name not in {tool['name'] for tool in tools if tool['name'] != 'switch_mode'}:
                        raise ValueError('Tool is unavailable in interrupt')
                    result,expired = await execute_with_budget(game,call,arguments,max(.1,episode_deadline-time.monotonic()))
                    record['actions'].append(dict(turn=turn, call=call, arguments=arguments, result=result))
                    if expired:
                        record.update(ending='time_budget',action_stopped_at_budget=True)
                        break
                    history.append(dict(role='tool', tool_call_id=call['id'], content=json.dumps(result)))
                except asyncio.TimeoutError:
                    record['ending'] = 'time_budget'; break
                except TransportError:
                    raise
                except (ValueError, KeyError, TypeError) as error:
                    record.setdefault('invalid_outputs', []).append(dict(turn=turn, error=str(error)))
                    # Do not put unmatched tool calls into the next native template.
                    history = [history[0], dict(role='user', content='Invalid output: ' + str(error))]
                await collect(); save()
            else:
                record['ending'] = 'turn_budget'
        score_horizon_ms=record['exit_ms']+30_000 if record['exit_ms'] is not None else time.time()*1000
        if record['exit_ms'] is not None:
            while time.time() * 1000 < record['exit_ms'] + 30_000:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Global evaluation budget exhausted during escape observation')
                await collect()
                if any(event['type']=='death' and event['t']<=score_horizon_ms for event in record['events']):
                    record['ending']='death_after_exit'; break
                await asyncio.sleep(.2)
        await collect()
        try:
            final = await game.observe()
        except TransportError:
            if not any(event['type'] == 'death_loop' for event in record['events']):
                raise
            final = dict(connected=False, alive=False, health=0,
                         observer_end='existing death-loop protection disconnected the bot')
        if hasattr(runtime,'freeze_stats'):
            runtime.freeze_stats()
        counts = await asyncio.to_thread(runtime.stats)
        await collect()
        kills = {mob: counts[mob] - baseline[mob] for mob in baseline}
        scored_events=[e for e in record['events'] if e['t']<=score_horizon_ms]
        first_death = next((e for e in scored_events if e['type']=='death'),None)
        score_end_ms = first_death['t'] if first_death else score_horizon_ms
        terminal_seq = first_death['seq'] if first_death else max((e['seq'] for e in scored_events),default=record['initial_event_cursor'])
        record.update(status='finished', final_observation=final, kill_stats_after=counts, event_gap=event_gap,
                      score_end_ms=score_end_ms,terminal_event_seq=terminal_seq,
                      kill_counter_source=getattr(runtime,'kill_counter_source','server_stats'),
                      score=score_case(record['events'], exit_ms=record['exit_ms'], end_ms=score_end_ms,
                            kills_by_type=kills, target_type=spec.get('target_type', ''),
                            required_count=spec.get('required_count', 0), missing_target_penalty=-.2,
                            required_kills=spec.get('mission', {}).get('required_kills'),
                            connected=final['connected'], event_gap=event_gap,stop_at_first_death=True,
                            ending=record['ending']))
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
    finally:
        if game:
            try:
                await game.close()
            except Exception as error:
                record['cleanup_errors'].append(str(error))
        record['finished_at'] = utc(); save()
    print(json.dumps(dict(case=spec['id'], status=record['status'], ending=record.get('ending'),
                          score=record.get('score'), error=record.get('error')), ensure_ascii=False), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=20261110)
    parser.add_argument('--cases', type=int, choices=(6, 12), default=12)
    parser.add_argument('--continue-from', type=Path,
                        help='Continue only the unattempted suffix of this recorded screen, within its original deadline')
    args = parser.parse_args()
    directory = args.output.resolve()
    if directory.parent != ROOT / 'runs':
        raise ValueError('Use a fresh direct child of runs/')
    directory.mkdir(exist_ok=False)
    cases = make_cases(args.seed, args.cases)
    remaining_seconds = 1800
    prior = None
    skipped = 0
    if args.continue_from:
        prior_path = args.continue_from.resolve()
        if prior_path.parent != ROOT / 'runs' or prior_path == directory:
            raise ValueError('Prior screen must be another direct child of runs/')
        prior = json.loads((prior_path / 'manifest.json').read_text())
        if (prior['status'] != 'incomplete' or prior['training'] or prior['nine_b_loaded']
                or prior['seed'] != args.seed or prior['cases'] != cases or prior['weights'] != WEIGHTS
                or prior['prompt'] != PROMPT or prior['cleanup_errors']):
            raise ValueError('Only an unchanged, normally stopped incomplete screen may continue')
        skipped = len(prior['episodes'])
        if not 0 < skipped < len(cases) or [e['case'] for e in prior['episodes']] != cases[:skipped]:
            raise ValueError('Prior attempts must be an exact prefix; no case is retried')
        remaining_seconds = 1800 - (time.time() - datetime.fromisoformat(prior['started_at']).timestamp())
        if remaining_seconds < 125:
            raise TimeoutError('Original approved screen budget has expired')
    deadline = time.monotonic() + remaining_seconds
    runtime = OwnedRuntime(directory, deadline)
    manifest = dict(status='running', started_at=utc(), training=False, adapter=None,
                    nine_b_loaded=False, seed=args.seed, cases=cases[skipped:],
                    prior_run=str(args.continue_from) if prior else None, prior_attempts=skipped,
                    original_deadline_seconds_remaining=remaining_seconds,
                    weights=WEIGHTS, missing_target_penalty=-.2, prompt=PROMPT,
                    budget=dict(total_seconds=1800, case_seconds=90, case_decisions=8, followup_seconds=30),
                    skill_boundary='existing tools handle pursuit, auto-equipping and attack/projectile timing',
                    kill_evidence='server per-player minecraft.killed counters; no credit from disappearing entities',
                    damage_evidence='health loss plus protocol damage sources; unknown attribution cannot certify escape',
                    episodes=[])
    def save():
        (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    def terminate(signum, frame):
        raise TimeoutError('Outer hard deadline or operator termination')
    signal.signal(signal.SIGTERM, terminate)
    from scripts.workspace import archive_sources, source_files
    manifest['source_sha256'] = archive_sources(directory / 'workspace-source.zip', source_files()); save()
    try:
        setup(runtime, continuing=prior is not None)
        manifest['initial_server_kill_stats'] = runtime.stats()
        model = next(m for m in json.loads((ROOT / 'environments/training-models.json').read_text())['models']
                     if m['id'] == 'Qwen/Qwen3.5-0.8B')
        manifest['model'] = model
        child = runtime.start([sys.executable, '-m', 'scripts.local_model_server', '--model', model['id'],
            '--revision', model['revision'], '--model-dir', str(ROOT / 'models/Qwen3.5-0.8B' / model['revision']),
            '--family', 'qwen35', '--port', '18080', '--seed', '20261', '--max-context', '8192',
            '--max-generation-seconds', '20', '--log', str(directory / 'generations.jsonl')],
            'model-server.log', cwd=ROOT)
        def healthy():
            try:
                with urllib.request.urlopen('http://127.0.0.1:18080/health', timeout=2) as response:
                    health = json.load(response)
                if health['model'] != model['id'] or health['revision'] != model['revision']:
                    raise ValueError('Unexpected model endpoint identity')
                manifest['model_health'] = health
                return True
            except OSError:
                return False
        runtime.ready(healthy, child)
        save()
        env = dict(os.environ, AIMC_INTERRUPT_MODEL=model['id'],
                   AIMC_INTERRUPT_ENDPOINT='http://127.0.0.1:18080/v1/chat/completions')
        options = dict(endpoint_env='AIMC_INTERRUPT_ENDPOINT', model_env='AIMC_INTERRUPT_MODEL',
                       api_key_env='AIMC_INTERRUPT_API_KEY', timeout_ms=30000, max_completion_tokens=256)
        async def screen():
            client = ChatModel(options, env=env)
            try:
                for spec in manifest['cases']:
                    if time.monotonic() + 125 >= deadline:
                        manifest['stop_reason'] = 'global_budget'; break
                    result = await case(runtime, spec, client, directory / spec['id'], deadline)
                    manifest['episodes'].append({key: result[key] for key in ('case', 'status', 'score', 'ending', 'error') if key in result})
                    save()
                    if result['status'] != 'finished' or result['cleanup_errors']:
                        manifest['stop_reason'] = 'infrastructure_failure'; break
            finally:
                await client.close()
        asyncio.run(screen())
        manifest['status'] = 'finished' if len(manifest['episodes']) == len(manifest['cases']) else 'incomplete'
    except BaseException:
        manifest.update(status='failed', error=traceback.format_exc())
    finally:
        runtime.close()
        manifest.update(finished_at=utc(), administrator_commands=runtime.commands, cleanup_errors=runtime.cleanup_errors)
        save()
    print(json.dumps(dict(status=manifest['status'], episodes=len(manifest['episodes']),
                          error=manifest.get('error'), cleanup_errors=runtime.cleanup_errors)), flush=True)
    return 0 if manifest['status'] == 'finished' and not runtime.cleanup_errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
