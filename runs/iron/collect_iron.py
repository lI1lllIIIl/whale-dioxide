"""v7 Scheme A+ Collector: 4 stone-pickaxe restore + 2 underground-partial restore + 2 fresh unseen worlds per stage."""
import asyncio, concurrent.futures, json, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
sys.path.insert(0, str(ROOT))
from harness.cli import run
from scripts.minecraft_assets import server_command
from iron_pack import install
from official_api_helper import official_backend
from cycle import read, save

BASE = Path('/workspace/aimc')
STONE_MANIFEST = BASE / 'runs/stone-ckpt-pool-20261122/pool/manifest.json'
PARTIAL_MANIFEST = BASE / 'runs/stone-ckpt-pool-20261122/partial/pool/manifest.json'
GOAL = 'Survive in this natural world and progress through wood, stone, and iron tools.'
BLIND_SEEDS = set(range(20261120, 20261128))

def plan(stage_name):
    num = int(stage_name.split('-')[0])
    role = stage_name.split('-')[1]
    stone_ckpts = [dict(**c, _base=str(STONE_MANIFEST.parent)) for c in read(STONE_MANIFEST)['checkpoints'] if c.get('valid')]
    partial_ckpts = []
    if PARTIAL_MANIFEST.is_file():
        partial_ckpts = [dict(**c, _base=str(PARTIAL_MANIFEST.parent)) for c in read(PARTIAL_MANIFEST)['checkpoints'] if c.get('valid')]
    assert len(stone_ckpts) >= 6, f'Need >=6 stone ckpts, got {len(stone_ckpts)}'

    # v8 Mix: 4 stone-restore (batch 0) + 1 underground-partial + 3 fresh unseen worlds (batch 1)!
    n_partial = min(1, len(partial_ckpts))
    n_stone = 5 - n_partial
    s_off = ((num - 22) * n_stone) % len(stone_ckpts)
    chosen = [stone_ckpts[(s_off + i) % len(stone_ckpts)] for i in range(n_stone)]
    if n_partial > 0:
        p_off = ((num - 22) * n_partial) % len(partial_ckpts)
        chosen.extend(partial_ckpts[(p_off + i) % len(partial_ckpts)] for i in range(n_partial))

    out = []
    for idx, c in enumerate(chosen):
        batch = 0 if idx < 4 else 1
        slot = idx if idx < 4 else idx - 4
        diff = ['normal', 'peaceful'][idx % 2]
        assert int(c['seed']) not in BLIND_SEEDS, f'Blind seed leak: {c["seed"]}'
        out.append(dict(
            tag=f'{role}-r{idx + 1:02d}', batch=batch, slot=slot, port=25920 + slot,
            difficulty=diff, seed=int(c['seed']), username=c['username'],
            start='restore', ckpt_kind=c.get('kind', 'stone'),
            source=str(Path(c['_base']) / c['tag'] / 'world'),
            previous_furnace=bool(c.get('has_furnace', False)),
            run_timeout_ms=480_000, source_ckpt=c['tag'],
        ))

    fresh_base = 20261700 + num * 10
    for k in range(3):
        seed = fresh_base + k
        assert seed not in BLIND_SEEDS
        slot = 1 + k
        diff = ['normal', 'normal', 'peaceful'][k]
        out.append(dict(
            tag=f'{role}-f{k + 1:02d}', batch=1, slot=slot, port=25920 + slot,
            difficulty=diff, seed=seed, username=f'IronV8F_{num}_{k}',
            start='fresh', ckpt_kind='fresh', previous_furnace=False, run_timeout_ms=720_000,
        ))
    return out

def serve_world(stage, w):
    tag = w['tag']
    server = stage / 'servers' / tag
    dest = stage / tag
    server.mkdir(parents=True, exist_ok=False)
    world = server / 'world'
    if w['start'] == 'restore':
        shutil.copytree(w['source'], world)
        slock = world / 'session.lock'
        if slock.exists(): slock.unlink()
        dp_dir = world / 'datapacks'
        if dp_dir.is_dir():
            for old_pack in dp_dir.glob('aimc_iron_*'): shutil.rmtree(old_pack)
    jar = next((ROOT / '.runtime/minecraft/1.21.11').glob('*/versions/*/*.jar'))
    install(world, jar, stage.name.replace('-', '') + tag.replace('-', ''), w['previous_furnace'])
    shutil.copyfile(BASE / 'servers/aimc-1.21.11-81/eula.txt', server / 'eula.txt')
    props = {
        'server-ip': '127.0.0.1', 'server-port': w['port'], 'online-mode': 'false',
        'spawn-protection': 0, 'difficulty': w['difficulty'], 'level-seed': w['seed'],
        'level-name': 'world', 'view-distance': 5, 'simulation-distance': 4, 'max-players': 2,
    }
    (server / 'server.properties').write_text(''.join(f'{k}={v}\n' for k, v in props.items()))
    env = read(ROOT / 'configs/harness/distilled-survival-environment.json')
    env['server'].update(port=w['port'], username=w['username'])
    env['runtime']['run_timeout_ms'] = int(w['run_timeout_ms'])
    ep = stage / (tag + '-env.json'); save(ep, env)
    config = read(ROOT / 'configs/harness/hybrid-dual.json')
    config['environment'] = ep.name
    for spec in config['modes'].values():
        spec['prompt_file'] = os.path.relpath(ROOT / 'configs/harness' / spec['prompt_file'], stage)
        spec['model']['timeout_ms'] = 240_000
    save(stage / (tag + '.json'), config)
    ledger = stage / (tag + '-objective.jsonl'); ledger.touch()
    with (server / 'console.log').open('w') as console:
        p = subprocess.Popen(server_command(ROOT, server), cwd=server, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ready = threading.Event(); pack = threading.Event()
        def watch():
            with ledger.open('a', buffering=1) as f:
                for line in p.stdout:
                    console.write(line); console.flush()
                    if 'Done (' in line: ready.set()
                    if 'AIMC_PACK_READY' in line: pack.set()
                    if '] AIMC_NEW_' not in line: continue
                    m = re.search(r'\] AIMC_NEW_RAW_IRON (\d+)\s*$', line)
                    if m: print(json.dumps(dict(time=time.time(), kind='iron', total=int(m[1]))), file=f)
                    elif line.rstrip().endswith('] AIMC_NEW_FURNACE'): print(json.dumps(dict(time=time.time(), kind='furnace')), file=f)
        t = threading.Thread(target=watch); t.start()
        try:
            for _ in range(180):
                if ready.is_set() and pack.is_set(): break
                if p.poll() is not None: raise RuntimeError('world startup failed ' + tag)
                time.sleep(1)
            else: raise TimeoutError('server or objective pack did not load ' + tag)
            with (stage / (tag + '.log')).open('w') as stdout:
                subprocess.run([sys.executable, '-u', __file__, 'worker', str(stage), tag, str(w['port']), w['username'], str(w['slot'])], stdout=stdout, stderr=subprocess.STDOUT, check=True)
        finally:
            if p.poll() is None:
                p.stdin.write('stop\n'); p.stdin.flush()
                try: p.wait(45)
                except subprocess.TimeoutExpired: p.terminate(); p.wait()
            t.join()
            if dest.exists(): shutil.copyfile(server / 'console.log', dest / 'minecraft.log')
    result = read(dest / 'result.json') if (dest / 'result.json').is_file() else {'reason': 'missing_result'}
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

async def worker(stage, tag, mc_port, username, slot):
    role = stage.name.split('-')[1]
    os.environ['AIMC_TASK_ENDPOINT'] = 'http://127.0.0.1:19611/v1/chat/completions'
    os.environ['AIMC_TASK_MODEL'] = 'task'
    os.environ['AIMC_THINKING_ENDPOINT'] = 'http://127.0.0.1:19611/v1/chat/completions'
    os.environ['AIMC_THINKING_MODEL'] = 'thinking-v2'
    os.environ['AIMC_INTERRUPT_ENDPOINT'] = 'http://127.0.0.1:19612/v1/chat/completions'
    os.environ['AIMC_INTERRUPT_MODEL'] = 'interrupt-4b'
    for k in ('AIMC_TASK_API_KEY', 'AIMC_THINKING_API_KEY', 'AIMC_INTERRUPT_API_KEY'): os.environ.pop(k, None)
    with official_backend(stage, tag, mc_port, username, slot):
        result = await run(stage / (tag + '.json'), GOAL, stage / tag, native_interrupt=False, record_role=role)
    print(result['reason'], result.get('error'), flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        asyncio.run(worker(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6])))
    else:
        stage = D / sys.argv[1]
        worlds = plan(stage.name)
        save(stage / 'worlds.json', worlds)
        metrics = []
        for batch_id in (0, 1):
            batch_worlds = [w for w in worlds if w['batch'] == batch_id]
            print(f'[COLLECT] {stage.name} Batch {batch_id + 1}/2: {[w["tag"] + "(" + w["ckpt_kind"] + ")" for w in batch_worlds]}', flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                batch_metrics = list(pool.map(lambda w: serve_world(stage, w), batch_worlds))
            metrics.extend(batch_metrics)
            save(stage / 'metrics.json', metrics)
            print(f'[COLLECT] {stage.name} Batch {batch_id + 1}/2 done: iron_pick={sum(1 for m in batch_metrics if m["iron_pickaxe"])}/{len(batch_metrics)} raw={[m["raw_iron"] for m in batch_metrics]} skill_iron={[m["skill_iron_calls"] for m in batch_metrics]} man_dig={[m["manual_dig_calls"] for m in batch_metrics]} deaths={sum(m["deaths"] for m in batch_metrics)}', flush=True)
