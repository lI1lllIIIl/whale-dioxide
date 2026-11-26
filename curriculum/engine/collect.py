"""Course-agnostic Minecraft curriculum rollout collector.

All course-specific behavior (datapack setup, console ledger parsing, custom world
metrics, objective observation) is supplied declaratively via `curriculum.Course` hooks.
"""
import argparse
import asyncio
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from curriculum import COURSE_NAMES, load_course, prepare_world_start
from harness.cli import run
from harness.poi import PointsOfInterest
from scripts.minecraft_assets import server_command

from .api_helper import official_backend
from .runtime import ROOT, RuntimeConfig


def read_json(p: Path):
    return json.loads(p.read_text())


def save_json(p: Path, obj) -> None:
    tmp = p.with_suffix('.writing')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)


def _world_course(stage: Path, w: dict, course_name: str, course):
    sub_name = w.get('_subcourse')
    if sub_name:
        return sub_name, load_course(sub_name, stage.parent)
    return course_name, course


def serve_world(stage: Path, w: dict, course_name: str, course, eula: Path, runtime_path: Path | None = None):
    course_name, course = _world_course(stage, w, course_name, course)
    starter = [*w.get('setup_commands', ()), *(
        f'give {w["username"]} minecraft:{item} {amount}'
        for item, amount in w.get('starter_inventory', {}).items()
    )]
    tag = w['tag']
    server = stage / 'servers' / tag
    dest = stage / tag
    server.mkdir(parents=True, exist_ok=False)
    world = server / 'world'
    prepare_world_start(world, w['source'] if w['start'] == 'restore' else None)

    if course.prepare_world is not None:
        course.prepare_world(world, w, stage)

    shutil.copyfile(eula, server / 'eula.txt')
    props = {
        'server-ip': '127.0.0.1', 'server-port': w['port'], 'online-mode': 'false',
        'spawn-protection': 0, 'difficulty': w['difficulty'], 'level-seed': w['seed'],
        'level-name': 'world', 'view-distance': 5, 'simulation-distance': 4, 'max-players': 2,
    }
    props.update(w.get('server_properties', {}))
    (server / 'server.properties').write_text(''.join(f'{k}={v}\n' for k, v in props.items()))

    env = read_json(ROOT / 'configs/harness/distilled-survival-environment.json')
    env['server'].update(port=w['port'], username=w['username'])
    env['runtime']['run_timeout_ms'] = int(w['run_timeout_ms'])
    ep = stage / f'{tag}-env.json'
    save_json(ep, env)

    config = read_json(ROOT / 'configs/harness/hybrid-dual.json')
    config['environment'] = ep.name
    for role, spec in config['modes'].items():
        base_prompt = ROOT / 'configs/harness' / spec['prompt_file']
        if course.prompt and role in ('task', 'thinking'):
            prompt = stage / f'{tag}-{role}-prompt.txt'
            prompt.write_text(base_prompt.read_text().rstrip() + '\n\n' + course.prompt.read_text())
        else:
            prompt = base_prompt
        spec['prompt_file'] = os.path.relpath(prompt, stage)
        spec['model']['timeout_ms'] = 240_000
        spec['model']['fit_context_tokens'] = True
    task_tools = config['modes']['task']['tools']
    config['modes']['task']['tools'] = [name for name in task_tools if name not in course.excluded_task_tools]
    for role, tools in course.extra_tools:
        config['modes'][role]['tools'].extend(tools)
    save_json(stage / f'{tag}.json', config)

    ledger = stage / f'{tag}-objective.jsonl'
    ledger.touch()
    with (server / 'console.log').open('w') as console:
        p = subprocess.Popen(
            server_command(ROOT, server), cwd=server,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        ready = threading.Event()
        ready_extra = threading.Event()
        if not course.ready_token:
            ready_extra.set()

        def watch():
            awaiting_starter = bool(starter)
            with ledger.open('a', buffering=1) as f:
                for line in p.stdout:
                    console.write(line)
                    console.flush()
                    if 'Done (' in line:
                        ready.set()
                    if course.ready_token and course.ready_token in line:
                        ready_extra.set()
                    if awaiting_starter and f'{w["username"]} joined the game' in line:
                        awaiting_starter = False
                        for command in starter:
                            p.stdin.write(command + '\n')
                        p.stdin.flush()
                    if course.parse_console_line is not None:
                        parsed = course.parse_console_line(line)
                        if parsed is not None:
                            print(json.dumps(parsed), file=f)

        t = threading.Thread(target=watch, daemon=True)
        t.start()
        try:
            for _ in range(180):
                if ready.is_set() and ready_extra.is_set():
                    break
                if p.poll() is not None:
                    raise RuntimeError('mc exited early ' + tag)
                time.sleep(0.5)
            else:
                raise TimeoutError('server or objective pack did not load ' + tag)
            worker_cmd = [
                sys.executable, '-u', '-m', 'curriculum.engine.collect',
                'worker', str(stage), tag, '--course', course_name,
            ]
            if runtime_path is not None:
                worker_cmd.extend(['--runtime', str(runtime_path)])
            with (stage / f'{tag}.stdout.log').open('w') as stdout:
                subprocess.run(worker_cmd, stdout=stdout, stderr=subprocess.STDOUT, check=True)
        finally:
            if p.poll() is None:
                try:
                    p.stdin.write('stop\n')
                    p.stdin.flush()
                except Exception:
                    pass
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            t.join(5)
            if dest.exists() and (server / 'console.log').is_file():
                shutil.copyfile(server / 'console.log', dest / 'minecraft.log')
            shutil.rmtree(server, ignore_errors=True)

    result = read_json(dest / 'result.json')
    prog = read_json(dest / 'ppo-final-progress.json') if (dest / 'ppo-final-progress.json').is_file() else {}
    entries = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    base_metric = dict(
        tag=tag, course=course_name, start=w['start'], ckpt_kind=w.get('ckpt_kind'),
        starter_inventory=w.get('starter_inventory', {}), seed=w['seed'], difficulty=w['difficulty'],
        reason=result.get('reason'), turns=result.get('turns'), deaths=prog.get('deaths', 0),
        total_reward=prog.get('total_reward', 0.0), completed=prog.get('completed', []),
    )
    if course.objective:
        base_metric['objective'] = result.get('objective')
        return base_metric
    if course.summarize_world is not None:
        return {**base_metric, **course.summarize_world(dest, w, entries, prog)}
    return base_metric


async def worker(stage: Path, tag: str, course_name: str, runtime_path: Path | None = None):
    course = load_course(course_name, stage.parent)
    runtime = RuntimeConfig.load(runtime_path)
    worlds = {w['tag']: w for w in read_json(stage / 'worlds.json')}
    w = worlds[tag]
    role = stage.name.split('-')[1]
    os.environ.update(runtime.endpoint_env())
    for k in ('AIMC_TASK_API_KEY', 'AIMC_THINKING_API_KEY', 'AIMC_INTERRUPT_API_KEY'):
        os.environ.pop(k, None)
    pois = PointsOfInterest(w.get('pois'))
    observe_objective = course.objective(w, pois) if course.objective else None
    with official_backend(stage, tag, w['port'], w['username'], w['slot']):
        result = await run(
            stage / f'{tag}.json', w.get('goal', course.goal), stage / tag,
            native_interrupt=runtime.native_interrupt, record_role=role,
            observe_objective=observe_objective, pois=pois,
        )
    print(f'[WORLD {tag}] done reason={result.get("reason")} error={result.get("error")} turns={result.get("turns")}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Collect curriculum rollouts.')
    parser.add_argument('stage', type=Path)
    parser.add_argument('--course', default='iron_pickaxe')
    parser.add_argument('--eula', type=Path, default=ROOT / '.runtime/minecraft/eula.txt')
    parser.add_argument('--runtime', type=Path, default=None)
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        wp = argparse.ArgumentParser()
        wp.add_argument('stage', type=Path)
        wp.add_argument('tag')
        wp.add_argument('--course', required=True)
        wp.add_argument('--runtime', type=Path, default=None)
        wa = wp.parse_args(sys.argv[2:])
        asyncio.run(worker(wa.stage.resolve(), wa.tag, wa.course, wa.runtime.resolve() if wa.runtime else None))
        return
    args = parser.parse_args()
    stage = args.stage.resolve()
    eula = args.eula.resolve()
    runtime_path = args.runtime.resolve() if args.runtime else None
    course = load_course(args.course, stage.parent)
    worlds = course.plan(stage.name)
    save_json(stage / 'worlds.json', worlds)
    metrics = []
    for batch_id in sorted({w['batch'] for w in worlds}):
        batch_worlds = [w for w in worlds if w['batch'] == batch_id]
        print(f'[{stage.name}] batch {batch_id}: {len(batch_worlds)} worlds ({[w["tag"] for w in batch_worlds]})', flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch_worlds)) as pool:
            batch_metrics = list(pool.map(
                lambda w: serve_world(stage, w, args.course, course, eula, runtime_path), batch_worlds,
            ))
        metrics.extend(batch_metrics)
        save_json(stage / 'metrics.json', metrics)
        if course.metric == 'mixed':
            scenarios = {}
            for m in metrics:
                start_kind = ('restored' if m['start'] == 'restore' else
                              'provided_inventory' if m['starter_inventory'] else 'empty_inventory')
                key = (m['course'], m['ckpt_kind'], start_kind)
                summary = scenarios.setdefault(key, dict(course=m['course'], scenario=m['ckpt_kind'],
                                                         start=start_kind, completed=0, worlds=0))
                summary['worlds'] += 1
                summary['completed'] += bool((m.get('objective') or {}).get('complete') or m.get('iron_pickaxe'))
            save_json(stage / 'scenario-metrics.json', list(scenarios.values()))
        prefix = f'[{stage.name}] batch {batch_id} DONE:'
        if course.objective:
            completed = sum(bool((m['objective'] or {}).get('complete')) for m in batch_metrics)
            print(f'{prefix} {course.metric}={completed}/{len(batch_metrics)} deaths={sum(m["deaths"] for m in batch_metrics)}', flush=True)
        elif course.format_batch_summary is not None:
            print(f'{prefix} {course.format_batch_summary(batch_metrics)}', flush=True)
        elif course.metric == 'mixed':
            completed = sum(
                bool((m.get('objective') or {}).get('complete')) or bool(m.get('iron_pickaxe'))
                for m in batch_metrics
            )
            print(f'{prefix} mixed_complete={completed}/{len(batch_metrics)} deaths={sum(m["deaths"] for m in batch_metrics)}', flush=True)
        else:
            print(f'{prefix} worlds={len(batch_metrics)} deaths={sum(m["deaths"] for m in batch_metrics)}', flush=True)
    (stage / 'collected').write_text('ok\n')


if __name__ == '__main__':
    main()
