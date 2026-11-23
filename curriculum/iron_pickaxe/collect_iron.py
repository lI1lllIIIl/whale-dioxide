"""Collect curriculum rollouts in restored or fresh Minecraft worlds."""
import argparse
import asyncio, concurrent.futures, json, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path

from curriculum import COURSE_NAMES, load_course, prepare_world_start
from harness.poi import PointsOfInterest
from harness.cli import run
from scripts.minecraft_assets import server_command

from .cycle import read, save
from .iron_pack import install
from .official_api_helper import official_backend

ROOT = Path(__file__).resolve().parents[2]


def serve_world(stage, w, course_name, course, eula):
    is_iron_pickaxe = course_name == 'iron_pickaxe'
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
    if w['start'] == 'restore':
        dp_dir = world / 'datapacks'
        if dp_dir.is_dir():
            for old_pack in dp_dir.glob('aimc_iron_*'): shutil.rmtree(old_pack)
    if is_iron_pickaxe:
        jar = next((ROOT / '.runtime/minecraft/1.21.11').glob('*/versions/*/*.jar'))
        install(world, jar, stage.name.replace('-', '') + tag.replace('-', ''), w['previous_furnace'])
    shutil.copyfile(eula, server / 'eula.txt')
    props = {
        'server-ip': '127.0.0.1', 'server-port': w['port'], 'online-mode': 'false',
        'spawn-protection': 0, 'difficulty': w['difficulty'], 'level-seed': w['seed'],
        'level-name': 'world', 'view-distance': 5, 'simulation-distance': 4, 'max-players': 2,
    }
    props.update(w.get('server_properties', {}))
    (server / 'server.properties').write_text(''.join(f'{k}={v}\n' for k, v in props.items()))
    env = read(ROOT / 'configs/harness/distilled-survival-environment.json')
    env['server'].update(port=w['port'], username=w['username'])
    env['runtime']['run_timeout_ms'] = int(w['run_timeout_ms'])
    ep = stage / (tag + '-env.json'); save(ep, env)
    config = read(ROOT / 'configs/harness/hybrid-dual.json')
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
    task_tools = config['modes']['task']['tools']
    config['modes']['task']['tools'] = [name for name in task_tools if name not in course.excluded_task_tools]
    for role, tools in course.extra_tools:
        config['modes'][role]['tools'].extend(tools)
    save(stage / (tag + '.json'), config)
    ledger = stage / (tag + '-objective.jsonl'); ledger.touch()
    with (server / 'console.log').open('w') as console:
        p = subprocess.Popen(server_command(ROOT, server), cwd=server, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ready = threading.Event(); pack = threading.Event()
        def watch():
            awaiting_starter = bool(starter)
            with ledger.open('a', buffering=1) as f:
                for line in p.stdout:
                    console.write(line); console.flush()
                    if 'Done (' in line: ready.set()
                    if 'AIMC_PACK_READY' in line: pack.set()
                    if awaiting_starter and line.rstrip().endswith(f': {w["username"]} joined the game'):
                        awaiting_starter = False
                        for command in starter:
                            p.stdin.write(command + '\n')
                        p.stdin.flush()
                    if '] AIMC_NEW_' not in line: continue
                    m = re.search(r'\] AIMC_NEW_RAW_IRON (\d+)\s*$', line)
                    if m: print(json.dumps(dict(time=time.time(), kind='iron', total=int(m[1]))), file=f)
                    elif line.rstrip().endswith('] AIMC_NEW_FURNACE'): print(json.dumps(dict(time=time.time(), kind='furnace')), file=f)
        t = threading.Thread(target=watch); t.start()
        try:
            for _ in range(180):
                if ready.is_set() and (not is_iron_pickaxe or pack.is_set()): break
                if p.poll() is not None: raise RuntimeError('world startup failed ' + tag)
                time.sleep(1)
            else: raise TimeoutError('server or objective pack did not load ' + tag)
            with (stage / (tag + '.log')).open('w') as stdout:
                subprocess.run([sys.executable, '-u', '-m', 'curriculum.iron_pickaxe.collect_iron', 'worker', str(stage), tag, '--course', course_name], stdout=stdout, stderr=subprocess.STDOUT, check=True)
        finally:
            if p.poll() is None:
                p.stdin.write('stop\n'); p.stdin.flush()
                try: p.wait(45)
                except subprocess.TimeoutExpired: p.terminate(); p.wait()
            t.join()
            if dest.exists(): shutil.copyfile(server / 'console.log', dest / 'minecraft.log')
    result = read(dest / 'result.json') if (dest / 'result.json').is_file() else {'reason': 'missing_result'}
    if course.objective:
        return dict(tag=tag, start=w['start'], ckpt_kind=w['ckpt_kind'], source_ckpt=w.get('source_ckpt'),
                    reason=result['reason'], objective=result.get('objective'), error=result.get('error'))
    state = read(dest / 'ppo-final-observation.json') if (dest / 'ppo-final-observation.json').is_file() else {}
    prog = read(dest / 'ppo-final-progress.json') if (dest / 'ppo-final-progress.json').is_file() else {}
    entries = [json.loads(l) for l in ledger.read_text().splitlines() if l.strip()]
    inv = state.get('inventory') or {}
    init_stone = None; skill_iron_calls = 0; manual_dig_calls = 0
    ev_path = dest / 'events.jsonl'
    if ev_path.is_file():
        for line in ev_path.read_text().splitlines():
            try: ev = json.loads(line)
            except Exception: continue
            if init_stone is None and ev.get('type') == 'harness_model_request':
                for msg in reversed(ev['data'].get('messages') or []):
                    if msg.get('role') == 'user':
                        try:
                            ob = json.loads(msg['content'])
                            if isinstance(ob, dict) and ob.get('kind') == 'observation':
                                init_stone = int(((ob.get('state') or {}).get('inventory') or {}).get('stone_pickaxe', 0)); break
                        except Exception: pass
            elif ev.get('type') == 'harness_model_response_world' and ev['data'].get('mode') == 'task':
                for tc in ((ev['data'].get('reply', {}).get('message') or {}).get('tool_calls') or []):
                    fn = (tc.get('function') or {}).get('name', '')
                    if fn == 'skill_smelt_iron_gear': skill_iron_calls += 1
                    elif fn in ('dig_block', 'collect_blocks'): manual_dig_calls += 1
    return dict(
        tag=tag, start=w['start'], ckpt_kind=w.get('ckpt_kind'), source_ckpt=w.get('source_ckpt'),
        difficulty=w['difficulty'], init_stone_pickaxe=init_stone, reason=result['reason'],
        total_reward=prog.get('total_reward', 0.0), completed=prog.get('completed', []),
        raw_iron=max([e['total'] for e in entries if e['kind'] == 'iron'] + [int(inv.get('raw_iron', 0))]),
        iron_ingot=int(inv.get('iron_ingot', 0)),
        iron_pickaxe=bool(inv.get('iron_pickaxe', 0)) or ('iron_pickaxe' in (prog.get('completed') or [])) or ('minecraft:story/iron_tools' in (prog.get('completed') or [])),
        stone_pickaxe=bool(inv.get('stone_pickaxe', 0)) or ('stone_pickaxe' in (prog.get('completed') or [])),
        skill_iron_calls=skill_iron_calls, manual_dig_calls=manual_dig_calls,
        deaths=prog.get('deaths', 0), final_inventory=inv, finished_at=result.get('finished_at_utc'),
    )

async def worker(stage, tag, course_name):
    course = load_course(course_name, stage.parent)
    world = next(w for w in read(stage / 'worlds.json') if w['tag'] == tag)
    role = stage.name.split('-')[1]
    os.environ['AIMC_TASK_ENDPOINT'] = 'http://127.0.0.1:19611/v1/chat/completions'
    os.environ['AIMC_TASK_MODEL'] = 'task'
    os.environ['AIMC_THINKING_ENDPOINT'] = 'http://127.0.0.1:19611/v1/chat/completions'
    os.environ['AIMC_THINKING_MODEL'] = 'thinking-v2'
    os.environ['AIMC_INTERRUPT_ENDPOINT'] = 'http://127.0.0.1:19612/v1/chat/completions'
    os.environ['AIMC_INTERRUPT_MODEL'] = 'interrupt-4b'
    for k in ('AIMC_TASK_API_KEY', 'AIMC_THINKING_API_KEY', 'AIMC_INTERRUPT_API_KEY'): os.environ.pop(k, None)
    pois = PointsOfInterest(world.get('pois'))
    observe_objective = course.objective(world, pois) if course.objective else None
    with official_backend(stage, tag, world['port'], world['username'], world['slot']):
        result = await run(stage / (tag + '.json'), world.get('goal', course.goal), stage / tag,
                           native_interrupt=False, record_role=role, observe_objective=observe_objective, pois=pois)
    print(result['reason'], result.get('error'), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('--course', choices=COURSE_NAMES, default='iron_pickaxe')
    parser.add_argument('--eula', type=Path, default=ROOT / 'servers/aimc-1.21.11-81/eula.txt')
    if sys.argv[1:2] == ['worker']:
        worker_parser = argparse.ArgumentParser()
        worker_parser.add_argument('stage', type=Path)
        worker_parser.add_argument('tag')
        worker_parser.add_argument('--course', choices=COURSE_NAMES, required=True)
        worker_args = worker_parser.parse_args(sys.argv[2:])
        asyncio.run(worker(worker_args.stage, worker_args.tag, worker_args.course))
        return

    args = parser.parse_args()
    stage = args.stage.resolve()
    course = load_course(args.course, stage.parent)
    worlds = course.plan(stage.name)
    save(stage / 'worlds.json', worlds)
    metrics = []
    batches = sorted({world['batch'] for world in worlds})
    for batch_id in batches:
        batch_worlds = [w for w in worlds if w['batch'] == batch_id]
        print(f'[COLLECT] {stage.name} Batch {batch_id + 1}/{len(batches)}: {[w["tag"] + "(" + w["ckpt_kind"] + ")" for w in batch_worlds]}', flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            batch_metrics = list(pool.map(lambda w: serve_world(stage, w, args.course, course, args.eula), batch_worlds))
        metrics.extend(batch_metrics)
        save(stage / 'metrics.json', metrics)
        prefix = f'[COLLECT] {stage.name} Batch {batch_id + 1}/{len(batches)} done:'
        if course.objective:
            completed = sum(bool((m['objective'] or {}).get('complete')) for m in batch_metrics)
            print(f'{prefix} {course.metric}={completed}/{len(batch_metrics)}', flush=True)
        else:
            print(f'{prefix} iron_pick={sum(1 for m in batch_metrics if m["iron_pickaxe"])}/{len(batch_metrics)} raw={[m["raw_iron"] for m in batch_metrics]} skill_iron={[m["skill_iron_calls"] for m in batch_metrics]} man_dig={[m["manual_dig_calls"] for m in batch_metrics]} deaths={sum(m["deaths"] for m in batch_metrics)}', flush=True)


if __name__ == '__main__':
    main()
