"""Prepare reproducible plans and collect isolated interrupt episodes concurrently.

prepare never starts a model/game. run --fixture-check validates real generated
worlds/players/mobs without inference; ordinary run collects frozen 0.8B episodes.
No optimizer or training update is performed by this entrypoint.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

from harness.model import ChatModel
from scripts.experiments.interrupt_screen import case
from scripts.server_control import server_lock
from training.interrupt_scenarios import ROOT, VERSION, digest, generate, read_settings, validate
from training.interrupt_worker import ScenarioRuntime


def prepare(output, settings, seed, count, split):
    if type(count) is not int or not 1 <= count <= 100_000:
        raise ValueError('Prepare between 1 and 100000 cases per plan')
    settings = read_settings(settings)
    output.mkdir(exist_ok=False)
    with (output/'scenes.jsonl').open('x') as stream:
        for index in range(count):
            stream.write(json.dumps(generate(settings, seed, index, split), separators=(',', ':'))+'\n')
    plan = dict(version=VERSION, settings=settings, settings_sha256=digest(settings),
                seed=seed, count=count, split=split,
                model_input='task quota only; scene population, positions, seed and environment metadata remain private')
    (output/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    return plan


def read_plan(path):
    path = Path(path).resolve()
    plan = json.loads((path/'plan.json').read_text())
    settings = read_settings(plan['settings'])
    if plan['version'] != VERSION or digest(settings) != plan['settings_sha256']:
        raise ValueError('Generator configuration identity differs')
    scenes = [json.loads(line) for line in (path/'scenes.jsonl').read_text().splitlines()]
    if len(scenes) != plan['count'] or len({s['id'] for s in scenes}) != len(scenes):
        raise ValueError('Plan count or unique scene identities differ')
    for index, scene in enumerate(scenes):
        if scene['index'] != index or scene['seed'] != plan['seed'] or scene['split'] != plan['split']:
            raise ValueError('Scene namespace/order differs from the plan')
        validate(scene, settings)
    return plan, scenes


def shards(scenes, workers, game_port, model_port):
    if type(workers) is not int or not 1 <= workers <= 4 or workers > len(scenes):
        raise ValueError('Use one to four workers, with at least one scene each')
    game = list(range(game_port, game_port+workers))
    model = list(range(model_port, model_port+workers))
    if any(not 1024 <= p <= 65535 for p in game+model) or len(set(game+model)) != 2*workers:
        raise ValueError('Game and model ports must be valid and disjoint')
    return [dict(index=i, game_port=game[i], model_port=model[i], scenes=scenes[i::workers]) for i in range(workers)]


async def worker_async(payload, output, deadline, summary):
    runtime = ScenarioRuntime(output, deadline, payload['index'], payload['game_port'],
                              payload['model_port'], payload['settings'])
    runtime.episode_seconds=payload.get('episode_seconds',180)
    runtime.max_turns=payload.get('max_turns',32)
    client = None
    try:
        await runtime.start_server()
        summary['server_ready_at'] = time.time()
        if not payload['fixture_check']:
            model = next(m for m in json.loads((ROOT/'environments/training-models.json').read_text())['models']
                         if m['id']=='Qwen/Qwen3.5-0.8B')
            child = runtime.start([sys.executable, '-m', 'scripts.local_model_server', '--model', model['id'],
                '--revision', model['revision'], '--model-dir', str(ROOT/'models/Qwen3.5-0.8B'/model['revision']),
                '--family', 'qwen35', '--port', str(runtime.model_port), '--max-context', '8192',
                '--max-generation-seconds', '20', '--log', str(output/'generations.jsonl')],
                'model-server.log', cwd=ROOT)
            def healthy():
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{runtime.model_port}/health', timeout=2) as response:
                        health=json.load(response)
                    if health['model'] != model['id'] or health['revision'] != model['revision']:
                        raise ValueError('Unexpected inference endpoint identity')
                    summary['model_health']=health
                    return True
                except OSError:
                    return False
            runtime.ready(healthy, child)
            options=dict(endpoint_env='E',model_env='M',api_key_env='K',timeout_ms=30000,max_completion_tokens=256)
            client=ChatModel(options, env=dict(E=f'http://127.0.0.1:{runtime.model_port}/v1/chat/completions',M=model['id']))
        for spec in payload['scenes']:
            reserve=30 if payload['fixture_check'] else runtime.episode_seconds+35
            if time.monotonic()+reserve >= deadline:
                summary['stop_reason']='global_budget'; break
            # A prior disconnect is allowed to finish saving; there is no model
            # inference retry and no scene is repeated on failure.
            for _ in range(30):
                try:
                    runtime.require_offline(); break
                except RuntimeError:
                    await asyncio.sleep(.2)
            else:
                raise RuntimeError('Previous player did not disconnect')
            directory=output/spec['id']
            if payload['fixture_check']:
                record=await runtime.fixture_check(spec,directory)
                (directory/'fixture-result.json').write_text(json.dumps(record,indent=2)+'\n')
            else:
                record=await case(runtime,spec,client,directory,deadline)
            summary['episodes'].append(dict(id=spec['id'],environment=spec['environment'],
                                            status=record['status'],score=record.get('score')))
            (output/'progress.json').write_text(json.dumps(summary,indent=2)+'\n')
            if record['status'] not in ('passed','finished'):
                summary['stop_reason']='episode_infrastructure_failure'; break
        summary['status']='complete' if len(summary['episodes'])==len(payload['scenes']) else 'incomplete'
    finally:
        if client:
            await client.close()
        runtime.close()
        summary['cleanup_errors']=runtime.cleanup_errors
        summary['server_stopped_at']=time.time()


def worker(payload_path):
    payload=json.loads(Path(payload_path).read_text());output=Path(payload['output'])
    summary=dict(status='running',worker=payload['index'],game_port=payload['game_port'],
                 model_port=payload['model_port'],player=f'AIMCI{payload["index"]:02d}',
                 training=False,nine_b_loaded=False,fixture_check=payload['fixture_check'],episodes=[],cleanup_errors=[])
    deadline=time.monotonic()+max(0,payload['deadline_epoch']-time.time())
    def stop(signum,frame):
        raise TimeoutError('Collection cancelled or deadline reached')
    signal.signal(signal.SIGTERM,stop)
    try:
        with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{payload["game_port"]}.lock'), \
             server_lock(lock_path=ROOT/f'.runtime/interrupt-model-port-{payload["model_port"]}.lock'):
            # A lock isolates cooperating collectors; bind also checks unrelated listeners.
            for port in (payload['game_port'],payload['model_port']):
                with socket.socket() as probe:
                    probe.bind(('127.0.0.1',port))
            asyncio.run(worker_async(payload,output,deadline,summary))
    except BaseException:
        summary.update(status='failed',error=traceback.format_exc())
    finally:
        (output/'worker-result.json').write_text(json.dumps(summary,indent=2)+'\n')
    return 0 if summary['status']=='complete' and not summary.get('cleanup_errors') else 1


def run(args):
    plan,scenes=read_plan(args.plan)
    batches=shards(scenes,args.workers,args.game_port,args.model_port)
    if not 150 <= args.max_seconds <= 86400:
        raise ValueError('Collection budget must be between 150 and 86400 seconds')
    if not 10 <= args.episode_seconds <= 1200 or not 1 <= args.max_turns <= 256:
        raise ValueError('Episode budget out of bounds')
    output=args.output.resolve();output.mkdir(exist_ok=False)
    from scripts.workspace import archive_sources,source_files
    manifest=dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),
                  fixture_check=args.fixture_check,training=False,nine_b_loaded=False,
                  plan=plan,workers=args.workers,case_count=len(scenes),max_seconds=args.max_seconds,
                  episode_seconds=args.episode_seconds,max_turns=args.max_turns,
                  source_sha256=archive_sources(output/'workspace-source.zip',source_files()),results=[])
    def save():
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save();processes=[]
    deadline=time.time()+args.max_seconds
    def stop(signum,frame):
        raise TimeoutError('Collection cancelled')
    signal.signal(signal.SIGTERM,stop)
    try:
        for batch in batches:
            directory=output/f'worker-{batch["index"]:02d}';directory.mkdir()
            payload={**batch,'settings':plan['settings'],'output':str(directory),
                     'deadline_epoch':deadline,'fixture_check':args.fixture_check,
                     'episode_seconds':args.episode_seconds,'max_turns':args.max_turns}
            path=directory/'payload.json';path.write_text(json.dumps(payload,indent=2)+'\n')
            log=(directory/'worker.log').open('x')
            proc=subprocess.Popen([sys.executable,'-m','scripts.experiments.interrupt_collect','worker','--payload',str(path)],
                                  cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            log.close();processes.append((proc,directory))
        while any(proc.poll() is None for proc,_ in processes):
            if time.time()>=deadline:
                raise TimeoutError('Global collection budget exhausted')
            if any(proc.poll() not in (None,0) for proc,_ in processes):
                raise RuntimeError('A worker failed; cancelling the remaining owned workers')
            time.sleep(.25)
        for proc,directory in processes:
            result=json.loads((directory/'worker-result.json').read_text());manifest['results'].append(result)
        manifest['status']='complete' if all(r['status']=='complete' and not r['cleanup_errors'] for r in manifest['results']) else 'incomplete'
        windows=[(r['server_ready_at'],r['server_stopped_at']) for r in manifest['results']]
        manifest['all_workers_overlap_seconds']=max(0,min(b for _,b in windows)-max(a for a,_ in windows))
    except BaseException:
        manifest.update(status='failed',error=traceback.format_exc())
    finally:
        for proc,directory in processes:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=75)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)
            if proc.returncode != 0:
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if not any(r.get('worker')==int(directory.name[-2:]) for r in manifest['results']) and (directory/'worker-result.json').exists():
                manifest['results'].append(json.loads((directory/'worker-result.json').read_text()))
        manifest['finished_at']=datetime.now(timezone.utc).isoformat();save()
    print(json.dumps(dict(status=manifest['status'],workers=args.workers,
                          episodes=sum(len(r['episodes']) for r in manifest['results']),
                          overlap_seconds=manifest.get('all_workers_overlap_seconds'),error=manifest.get('error'))),flush=True)
    return 0 if manifest['status']=='complete' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    prepare_parser=sub.add_parser('prepare');prepare_parser.add_argument('--output',required=True,type=Path)
    prepare_parser.add_argument('--settings',type=Path,default=ROOT/'configs/interrupt/scenarios-v2.json')
    prepare_parser.add_argument('--seed',type=int,default=20261110)
    prepare_parser.add_argument('--count',type=int,default=12)
    prepare_parser.add_argument('--split',choices=('train','eval'),default='train')
    runner=sub.add_parser('run');runner.add_argument('--plan',required=True,type=Path);runner.add_argument('--output',required=True,type=Path)
    runner.add_argument('--workers',type=int,default=2);runner.add_argument('--game-port',type=int,default=25620)
    runner.add_argument('--model-port',type=int,default=18120);runner.add_argument('--max-seconds',type=int,default=600)
    runner.add_argument('--episode-seconds',type=int,default=180);runner.add_argument('--max-turns',type=int,default=32)
    runner.add_argument('--fixture-check',action='store_true')
    child=sub.add_parser('worker');child.add_argument('--payload',required=True,type=Path)
    args=parser.parse_args()
    if args.command=='worker':
        return worker(args.payload)
    if args.output.resolve().parent != ROOT/'runs':
        parser.error('Use a fresh direct child of runs/ for --output')
    if args.command=='prepare':
        result=prepare(args.output, args.settings,args.seed,args.count,args.split)
        print(json.dumps(result));return 0
    return run(args)


if __name__=='__main__':
    raise SystemExit(main())
