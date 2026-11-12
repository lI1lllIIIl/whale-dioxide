"""Bounded, serial real-game controls for first-decision latency; never trains."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import signal
import socket
import time
import traceback

from scripts.experiments.interrupt_scripted_baseline import ImmediateScript, fixtures, SEED
from scripts.experiments.interrupt_screen import case
from scripts.server_control import server_lock
from training.config import ROOT, read_policy
from training.interrupt_grpo import NativeClient, gpu_idle
from training.interrupt_metrics import atomic_json
from training.interrupt_scenarios import digest, read_settings
from training.interrupt_worker import ScenarioRuntime


def planned_cases():
    for scene, settings, spec in fixtures():
        yield dict(name=scene, replicate=spec['index'], settings=settings, spec=spec,
                   sampling_seed=SEED + spec['index'])
    history = ROOT / 'runs/interrupt-ppo-grpo-20261111-v1-base-eval'
    for index in range(2):
        group = history / f'group-{index + 1:04d}'
        payload = json.loads((group / 'worker-00/payload.json').read_text())
        spec = json.loads((group / 'scene.private.json').read_text())
        for replicate in range(2):
            yield dict(name=f'hard-{index}', replicate=replicate, settings=payload['settings'],
                       spec=spec, sampling_seed=20261110 + 100000 * index + 1000 * replicate)


class QuotaScript:
    """Attack a visible quota target, then retreat away from visible hostiles."""
    def __init__(self, required):
        self.required = required

    def reset_case(self, seed):
        self.done = Counter()
        self.turn = 0
        self.retreated = False
        self.previous_target = None

    async def complete(self, messages, tools):
        state = json.loads(messages[-1]['content'])['state']
        if self.previous_target is not None:
            # Only successful tool-confirmed kills advance script bookkeeping.
            # Acceptance still uses the independent server kill counters.
            result = next((json.loads(m['content']) for m in reversed(messages)
                           if m['role'] == 'tool'), {})
            if result.get('data', {}).get('result', {}).get('killed'):
                self.done[self.previous_target] += 1
            self.previous_target = None
        entities = [e for e in state['nearby_entities'] if e.get('type') == 'hostile']
        origin = state['position']
        distance = lambda e: math.hypot(e['position']['x'] - origin['x'],
                                       e['position']['z'] - origin['z'])
        targets = [e for e in entities if self.done[e['name']] < self.required.get(e['name'], 0)]
        if targets and not self.retreated:
            target = min(targets, key=distance)
            self.previous_target = target['name']
            name, args = 'attack_entity', dict(entity_id=target['id'], timeout=20_000)
        elif not self.retreated and entities:
            # Fixed legal destinations in the open arena; no private spawn data.
            choices = [dict(x=x, z=z) for x, z in ((28.5, .5), (-27.5, .5), (.5, 28.5), (.5, -27.5))]
            destination = max(choices, key=lambda p: min(
                math.hypot(e['position']['x'] - p['x'], e['position']['z'] - p['z']) for e in entities))
            name, args = 'navigate', dict(position=destination, range=1, timeout=15_000)
            self.retreated = True
        else:
            name, args = 'switch_mode', dict(mode='task', payload='Scripted quota/retreat sequence finished.')
        self.turn += 1
        return dict(message=dict(role='assistant', content=None, tool_calls=[dict(
            id=f'quota-{self.turn}', type='function',
            function=dict(name=name, arguments=json.dumps(args)))]))


def scripted(item):
    if item['name'].startswith('hard-'):
        return QuotaScript(item['spec']['mission']['required_kills'])
    return ImmediateScript(item['name'], item['settings']['mobs'][0])


class FirstDecisionDelay:
    def __init__(self, inner, seconds):
        if not math.isfinite(seconds) or not 0 <= seconds <= 120:
            raise ValueError('Invalid measured first-decision latency')
        self.inner, self.seconds = inner, seconds

    def reset_case(self, seed):
        self.first = True
        self.inner.reset_case(seed)

    async def complete(self, messages, tools):
        if self.first:
            self.first = False
            await asyncio.sleep(self.seconds)
        return await self.inner.complete(messages, tools)


def milliseconds(iso):
    return datetime.fromisoformat(iso.replace('Z', '+00:00')).timestamp() * 1000


def measurements(record, directory):
    events = [e for e in record['events']
              if e['seq'] <= record.get('terminal_event_seq', math.inf)
              and e['t'] <= record.get('score_end_ms', math.inf)]
    origin = record.get('threat_observation', {}).get('position')
    final = record.get('final_observation', {}).get('position')
    displacement = (math.hypot(final['x'] - origin['x'], final['z'] - origin['z'])
                    if origin and final else None)
    decision_damage = sum(e['damage'] for e in events if e['type'] == 'hurt' and any(
        d['started_ms'] <= e['t'] <= d['started_ms'] + d['seconds'] * 1000 for d in record['decisions']))
    hits, effective, first_dispatch, bad_arguments, failed_tools = 0, [], None, 0, 0
    for action in record['actions']:
        result = action['result']
        start = milliseconds(result['started_at'])
        first_dispatch = start if first_dispatch is None else min(first_dispatch, start)
        value = result.get('data', {}).get('result', {})
        hits += value.get('hits', 0)
        moved = value.get('position')
        if (result['tool'] == 'navigate' and result['status'] == 'succeeded' and moved and origin
                and math.hypot(moved['x'] - origin['x'], moved['z'] - origin['z']) >= 1):
            effective.append(start + result['elapsed_ms'])
        if result['status'] != 'succeeded':
            if result.get('error', {}).get('code') in ('invalid_arguments', 'invalid_args', 'bad_args', 'unknown_tool'):
                bad_arguments += 1
            else:
                failed_tools += 1
    log_events = []
    for line in (directory / 'game-events.jsonl').read_text().splitlines():
        try:
            log_events.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # Preserve non-JSON runtime diagnostics in the raw log.
    hit_times = [e['t'] for e in log_events if e.get('type') in ('combat_target_hurt', 'ranged_target_hurt')
                 and 't' in e and e['t'] <= record.get('score_end_ms', math.inf)]
    effective += hit_times
    death_times = [e['t'] for e in events if e['type'] == 'death']
    first_effective = min(effective, default=None)
    requests = [json.loads(line) for line in (directory / 'model-requests.jsonl').read_text().splitlines()]
    observed = (milliseconds(json.loads(requests[0]['messages'][-1]['content'])['state']['observed_at'])
                if requests else None)
    died_before_effective = None
    if death_times:
        if first_effective is not None and first_effective < min(death_times):
            died_before_effective = False
        elif not record['actions']:
            died_before_effective = True
        # A cancelled action may already have moved the bot: unknown, not zero.
    return dict(displacement=displacement, confirmed_hits=hits, first_hit_ms=min(hit_times, default=None),
                first_effective_ms=first_effective, first_dispatch_ms=first_dispatch,
                observation_to_first_dispatch_ms=(first_dispatch - observed if first_dispatch and observed else None),
                first_decision_seconds=(record['decisions'][0]['seconds'] if record['decisions'] else None),
                decision_seconds=[d['seconds'] for d in record['decisions']],
                damage_during_decisions=decision_damage,
                died_before_first_dispatch=bool(death_times and (first_dispatch is None or min(death_times) < first_dispatch)),
                died_before_effective_action=died_before_effective if death_times else False,
                effective_time_basis='confirmed target-hurt log or completed >=1 block navigation; movement onset is not timestamped',
                invalid_outputs=len(record.get('invalid_outputs', [])), bad_arguments=bad_arguments,
                failed_tools=failed_tools, action_count=len(record['actions']))


async def run(output, args, manifest, deadline):
    import torch
    from training.policy import HFPolicy
    torch.set_num_threads(2)
    policy = HFPolicy(read_policy('configs/policy/qwen35-08b-bf16.json'), SEED, trainable=False)
    atomic_json(output / 'policy-metadata.json', policy.metadata)
    runtime = ScenarioRuntime(output, deadline, 0, args.port, 0, None)
    runtime.episode_seconds, runtime.max_turns = 120, 16
    try:
        await runtime.start_server()
        for item in planned_cases():
            runtime.settings = read_settings(item['settings'])
            runtime.sampling_seed = item['sampling_seed']
            pair = output / f"{item['name']}-{item['replicate']}"
            pair.mkdir()
            atomic_json(pair / 'fixture.private.json', item)
            latency = None
            for mode in ('frozen', 'immediate', 'delayed'):
                if time.monotonic() + 155 >= deadline:
                    raise TimeoutError('Insufficient original budget for a complete episode and cleanup')
                directory = pair / mode
                if mode == 'frozen':
                    client = NativeClient(policy, False, deadline)
                elif mode == 'immediate':
                    client = scripted(item)
                else:
                    if latency is None:
                        raise RuntimeError('No matched first-decision latency; refusing to invent one')
                    client = FirstDecisionDelay(scripted(item), latency)
                record = await case(runtime, item['spec'], client, directory, deadline)
                if mode == 'frozen':
                    # No scoring passes during gameplay or its passive check.
                    atomic_json(directory / 'policy-samples.json', client.steps)
                    latency = record['decisions'][0]['seconds'] if record['decisions'] else None
                row = dict(scene=item['name'], replicate=item['replicate'], mode=mode,
                           fixture_id=item['spec']['id'], fixture_sha256=digest(item['spec']),
                           sampling_seed=item['sampling_seed'], path=str(directory.relative_to(ROOT)),
                           status=record['status'], ending=record.get('ending'), score=record.get('score'),
                           matched_first_decision_seconds=latency if mode == 'delayed' else None)
                if record['status'] == 'finished':
                    row.update(measurements(record, directory))
                manifest['episodes'].append(row)
                atomic_json(output / 'manifest.json', manifest)
                if record['status'] != 'finished' or record['cleanup_errors']:
                    raise RuntimeError(f'Incomplete episode; inspect {directory}')
        manifest['status'] = 'complete'
    finally:
        runtime.close()
        manifest['cleanup_errors'] = runtime.cleanup_errors
        if runtime.cleanup_errors:
            manifest['status'] = 'failed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--port', type=int, default=25662)
    parser.add_argument('--max-seconds', type=int, default=1800)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != ROOT / 'runs' or not 300 <= args.max_seconds <= 1800:
        parser.error('Use a fresh child of runs/ and a budget of 300..1800 seconds')
    # This check must happen before importing torch or allocating the model.
    preflight = gpu_idle()
    list(planned_cases())
    with server_lock(lock_path=ROOT / f'.runtime/interrupt-game-port-{args.port}.lock'):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', args.port))
        output.mkdir(exist_ok=False)
        manifest = dict(status='running', training=False, optimizer_steps=0, adapter=None,
                        gpu_preflight=preflight, started_at=datetime.now(timezone.utc).isoformat(),
                        deadline_epoch=time.time() + args.max_seconds, episode_seconds=120, max_turns=16,
                        planned_episodes=24, episodes=[], cleanup_errors=[],
                        latency_scope='First decision only; subsequent scripted decisions are immediate',
                        execution_order=['frozen', 'immediate', 'delayed'],
                        scoring='Frozen samples saved without likelihood scoring; no background workers',
                        source_sha256={})
        for name in ('scripts/experiments/interrupt_latency_pairs.py', 'scripts/experiments/interrupt_scripted_baseline.py',
                     'scripts/experiments/interrupt_screen.py', 'training/interrupt_worker.py', 'training/policy.py',
                     'training/interrupt_grpo.py', 'training/interrupt_eval.py', 'training/interrupt_scenarios.py',
                     'harness/game.py', 'harness/game_tools.py', 'src/environment/http.ts',
                     'src/environment/http-actions.ts', 'src/environment/mineflayer.ts'):
            manifest['source_sha256'][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        atomic_json(output / 'manifest.json', manifest)
        def stop(signum, frame):
            raise TimeoutError('Original paired evaluation deadline or operator cancellation')
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGALRM, stop)
        signal.alarm(args.max_seconds)
        try:
            asyncio.run(run(output, args, manifest, time.monotonic() + args.max_seconds - 15))
        except BaseException:
            manifest.update(status='failed', error=traceback.format_exc())
        finally:
            signal.alarm(0)
            manifest['finished_at'] = datetime.now(timezone.utc).isoformat()
            atomic_json(output / 'manifest.json', manifest)
    return 0 if manifest['status'] == 'complete' and not manifest['cleanup_errors'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
