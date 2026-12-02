"""Reusable v11 evaluator / on-policy rollout runner using 0.8B V4 5Hz Native Interrupt + 9B vLLM.

Supports:
  - Single-world AMD GPU smoke test (--seeds 20269001 --minutes 6 --concurrency 1 --smoke-probe)
  - 4+4 x 30m blind evaluation (--seeds 20261120,20261121,20261122,20261123,20261124,20261125,20261126,20261127 --minutes 30 --concurrency 4)
  - 4+4 x 20m non-blind on-policy DPO data collection (--seeds 20269101..20269108 --minutes 20 --concurrency 4)
"""
import argparse
import asyncio
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
HOST = Path('/workspace/aimc')
sys.path.insert(0, str(ROOT))

from curriculum.engine.api_helper import official_backend
from curriculum.engine.cycle import stop, svc, wait_native_interrupt, wait_vllm
from harness.cli import run
from scripts.minecraft_assets import server_command

EULA = HOST / '.runtime/harness-audit-20261116-src/servers/aimc-1.21.11-84/eula.txt'
MODEL_9B = HOST / 'models/Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a'
VLLM_BIN = HOST / '.runtime/vllm-rocm721/venv/bin/vllm'
NATIVE_CKPT = ROOT / 'models/interrupt-survival-food-v4-round8-20261126/checkpoint.pt'
GPU_LOCK = HOST / '.runtime/local-map-gpu0.lock'

GOAL = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
    'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
)


def save_json(p: Path, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(p)


def verify_native_tick_probe(run_dir: Path):
    """Minimal live Minecraft /ticks/start -> /ticks/status -> /ticks/stop probe for 0.8B 5Hz Native Interrupt."""
    folder = run_dir / 'interrupt-smoke'
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copyfile(EULA, folder / 'eula.txt')
    (folder / 'server.properties').write_text(
        'server-ip=127.0.0.1\nserver-port=25959\nonline-mode=false\nspawn-protection=0\n'
        'difficulty=peaceful\nlevel-type=minecraft:flat\nview-distance=3\nsimulation-distance=3\n'
    )
    log = folder / 'minecraft.log'
    with log.open('w') as file:
        server = subprocess.Popen(
            server_command(ROOT, folder), cwd=folder, stdout=file,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 75
            while 'Done (' not in log.read_text(errors='replace'):
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Native Interrupt smoke Minecraft did not start')
                time.sleep(0.25)
            with official_backend(folder, 'native-probe', 25959, 'InterruptProbe', 39):
                base = os.environ['AIMC_GAME_API_URL']
                token = os.environ['AIMC_GAME_API_TOKEN']

                def post(path, data):
                    req = Request(
                        base + path, json.dumps(data).encode(),
                        {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token},
                    )
                    with urlopen(req, timeout=10) as resp:
                        body = json.load(resp)
                    if not body.get('ok'):
                        raise RuntimeError(body.get('error'))
                    return body['result']

                started = post('/ticks/start', {'seed': 20263260})
                try:
                    deadline = time.monotonic() + 12
                    while time.monotonic() < deadline:
                        ticks = post('/ticks/status', {})
                        if ticks.get('error'):
                            raise RuntimeError(ticks['error'])
                        if ticks.get('dispatched', 0) > 0:
                            break
                        time.sleep(0.25)
                    else:
                        raise RuntimeError('0.8B Interrupt never dispatched an action in Minecraft')
                finally:
                    evidence = post('/ticks/stop', {})
                save_json(folder / 'result.json', {'started': started, 'ticks': evidence})
                print(f'[SMOKE] 0.8B Native Interrupt OK: dispatched={evidence.get("dispatched")} err={evidence.get("error")}', flush=True)
        finally:
            stop(server)


_MILESTONE_PATTERNS = (
    ("Isn't It Iron Pick", 'iron_ready'),
    ('Cover Me with Diamonds', 'diamond_ready'),
    ('Ice Bucket Challenge', 'obsidian_ready'),
    ('We Need to Go Deeper', 'nether_entered'),
)


def _snapshot_world_safe(proc, srv_world: Path, out_dir: Path, meta: dict):
    try:
        if proc.stdin and proc.poll() is None:
            proc.stdin.write('save-all flush\n')
            proc.stdin.flush()
            time.sleep(1.2)
        dst_world = out_dir / 'world'
        if dst_world.exists():
            shutil.rmtree(dst_world, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(srv_world, dst_world, ignore=shutil.ignore_patterns('session.lock'))
        save_json(out_dir / 'meta.json', meta)
        print(f'[MILESTONE-CKPT] Saved {out_dir.name}', flush=True)
    except Exception as exc:
        print(f'[MILESTONE-CKPT] Snapshot warning ({out_dir.name}): {exc!r}', flush=True)


def run_worker(
    run_dir: Path, idx: int, seed: int, slot: int, minutes: int, prefix: str, difficulty: str,
    *, milestones_dir: Path | None = None,
):
    tag = f'world-{idx + 1:02d}'
    mc_port = 25950 + slot
    username = f'{prefix}_{idx + 1}'
    srv = run_dir / 'servers' / tag
    dest = run_dir / tag
    if srv.exists():
        shutil.rmtree(srv)
    srv.mkdir(parents=True)
    shutil.copyfile(EULA, srv / 'eula.txt')
    props = {
        'server-ip': '127.0.0.1', 'server-port': mc_port, 'online-mode': 'false',
        'spawn-protection': 0, 'difficulty': difficulty, 'level-seed': seed,
        'level-name': 'world', 'view-distance': 5, 'simulation-distance': 4, 'max-players': 2,
    }
    (srv / 'server.properties').write_text(''.join(f'{k}={v}\n' for k, v in props.items()))

    env = json.loads((ROOT / 'configs/harness/distilled-survival-environment.json').read_text())
    env['server'].update(port=mc_port, username=username)
    env['runtime']['run_timeout_ms'] = int(minutes * 60_000)
    ep = run_dir / f'{tag}-env.json'
    save_json(ep, env)

    config = json.loads((ROOT / 'configs/harness/hybrid-dual.json').read_text())
    config['environment'] = ep.name
    config['modes']['task']['history_turns'] = 4
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    for role, spec in config['modes'].items():
        base_prompt = ROOT / 'configs/harness' / spec['prompt_file']
        if role in ('task', 'thinking'):
            prompt_p = run_dir / f'{tag}-{role}-prompt.txt'
            prompt_p.write_text(base_prompt.read_text().rstrip() + '\n\n' + course_prompt + '\n')
        else:
            prompt_p = base_prompt
        spec['prompt_file'] = os.path.relpath(prompt_p, run_dir)
        spec['model']['timeout_ms'] = 240_000
        spec['model']['fit_context_tokens'] = True
        spec['model'].pop('api_key_file', None)
    cfg_path = run_dir / f'{tag}.json'
    save_json(cfg_path, config)

    ready = threading.Event()
    proc = subprocess.Popen(
        server_command(ROOT, srv), cwd=srv,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )

    saved_milestones: set[str] = set()

    def watch():
        with (srv / 'console.log').open('w') as logf:
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                if 'Done (' in line:
                    ready.set()
                if milestones_dir is not None and username in line and 'advancement' in line:
                    for needle, ms_name in _MILESTONE_PATTERNS:
                        if needle in line and ms_name not in saved_milestones:
                            saved_milestones.add(ms_name)
                            snap_dir = milestones_dir / f'{prefix}_seed{seed}_{ms_name}'
                            meta = {
                                'seed': seed, 'tag': tag, 'username': username,
                                'milestone': ms_name, 'advancement': needle,
                                'run_dir': str(run_dir), 'saved_utc': time.time(),
                            }
                            threading.Thread(
                                target=_snapshot_world_safe,
                                args=(proc, srv / 'world', snap_dir, meta),
                                daemon=True,
                            ).start()

    threading.Thread(target=watch, daemon=True).start()
    started = time.monotonic()
    outcome = {'tag': tag, 'seed': seed, 'status': 'unknown'}
    try:
        if not ready.wait(timeout=90):
            raise RuntimeError(f'{tag} Minecraft server startup timeout')
        with official_backend(run_dir, tag, mc_port, username, slot):
            os.environ.update(
                AIMC_THINKING_ENDPOINT='http://127.0.0.1:19611/v1/chat/completions',
                AIMC_THINKING_MODEL='hybrid-thinking',
                AIMC_TASK_ENDPOINT='http://127.0.0.1:19611/v1/chat/completions',
                AIMC_TASK_MODEL='hybrid-task',
                AIMC_INTERRUPT_ENDPOINT='http://127.0.0.1:19612/v1/chat/completions',
                AIMC_INTERRUPT_MODEL='hybrid-interrupt',
            )
            for k in ('AIMC_TASK_API_KEY', 'AIMC_THINKING_API_KEY', 'AIMC_INTERRUPT_API_KEY'):
                os.environ.pop(k, None)
            result = asyncio.run(run(cfg_path, GOAL, dest, native_interrupt=True, record_final_progress=True))
        dt = round(time.monotonic() - started, 1)
        outcome = {'tag': tag, 'seed': seed, 'status': result.get('status'), 'reason': result.get('reason'), 'dt': dt}
        print(f'[EVAL] {tag} (seed={seed}) FINISHED status={result.get("status")} reason={result.get("reason")} dt={dt}s', flush=True)
    except Exception as exc:
        dt = round(time.monotonic() - started, 1)
        outcome = {'tag': tag, 'seed': seed, 'status': 'error', 'error': repr(exc), 'dt': dt}
        print(f'[EVAL] {tag} (seed={seed}) ERROR: {exc!r} dt={dt}s', flush=True)
    finally:
        save_json(run_dir / f'{tag}-outcome.json', outcome)
        if proc.poll() is None:
            try:
                proc.stdin.write('stop\n')
                proc.stdin.flush()
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
        if dest.exists() and (srv / 'console.log').is_file():
            shutil.copyfile(srv / 'console.log', dest / 'minecraft.log')
        shutil.rmtree(srv, ignore_errors=True)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == '--worker':
        ap = argparse.ArgumentParser()
        ap.add_argument('--worker', action='store_true')
        ap.add_argument('--run-dir', type=Path, required=True)
        ap.add_argument('--idx', type=int, required=True)
        ap.add_argument('--seed', type=int, required=True)
        ap.add_argument('--slot', type=int, required=True)
        ap.add_argument('--minutes', type=int, required=True)
        ap.add_argument('--prefix', default='AIMCv11')
        ap.add_argument('--difficulty', default='normal')
        ap.add_argument('--save-milestones-dir', type=Path, default=None)
        wa = ap.parse_args()
        run_worker(
            wa.run_dir.resolve(), wa.idx, wa.seed, wa.slot, wa.minutes, wa.prefix, wa.difficulty,
            milestones_dir=wa.save_milestones_dir.resolve() if wa.save_milestones_dir else None,
        )
        return

    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--thinking-adapter', type=Path, required=True)
    ap.add_argument('--task-adapter', type=Path, required=True)
    ap.add_argument('--seeds', required=True, help='Comma-separated seeds')
    ap.add_argument('--minutes', type=int, default=30)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--prefix', default='AIMCv11')
    ap.add_argument('--difficulty', default='normal')
    ap.add_argument('--smoke-probe', action='store_true', help='Run /ticks/start probe before worlds')
    ap.add_argument('--save-milestones-dir', type=Path, default=None, help='Auto-snapshot natural survival milestone checkpoints')
    args = ap.parse_args()

    assert 1 <= args.concurrency <= 4, 'Single GPU max 4 concurrent worlds!'
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    save_json(run_dir / 'manifest.json', {
        'thinking_adapter': str(args.thinking_adapter.resolve()),
        'task_adapter': str(args.task_adapter.resolve()),
        'native_interrupt_checkpoint': str(NATIVE_CKPT),
        'seeds': seeds, 'minutes': args.minutes, 'concurrency': args.concurrency,
        'started_utc': time.time(),
    })

    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock = GPU_LOCK.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    vram_path = Path('/sys/class/drm/card1/device/mem_info_vram_used')
    if vram_path.is_file():
        vram = int(vram_path.read_text().strip())
        if vram >= 1073741824:
            raise RuntimeError(f'GPU 0 VRAM not idle: {vram} bytes')

    ni_proc = vllm_proc = None
    try:
        ni_log = run_dir / 'interrupt-08b.log'
        print(f'[EVAL] Starting 0.8B V4 5Hz Native Interrupt ({NATIVE_CKPT.name})...', flush=True)
        ni_proc = svc([sys.executable, '-u', '-m', 'scripts.experiments.tick_interrupt.serve', str(NATIVE_CKPT)], ni_log, cwd=ROOT)
        ready_line = wait_native_interrupt(ni_proc, ni_log)
        print(f'[EVAL] 0.8B Native Interrupt {ready_line}', flush=True)

        if args.smoke_probe:
            verify_native_tick_probe(run_dir)

        print(f'[EVAL] Starting 9B vLLM (thinking={args.thinking_adapter.name}, task={args.task_adapter.name})...', flush=True)
        vllm_proc = svc([
            str(VLLM_BIN), 'serve', str(MODEL_9B),
            '--host', '127.0.0.1', '--port', '19611', '--dtype', 'bfloat16', '--language-model-only',
            '--enable-lora', '--max-lora-rank', '8', '--max-loras', '2',
            '--max-model-len', '16384', '--max-num-seqs', '4', '--max-num-batched-tokens', '8192',
            '--enforce-eager', '--enable-prefix-caching', '--enable-auto-tool-choice',
            '--tool-call-parser', 'qwen3_xml', '--reasoning-parser', 'qwen3',
            '--gpu-memory-utilization', '0.55',
            '--lora-modules',
            f'hybrid-thinking={args.thinking_adapter.resolve()}',
            f'hybrid-task={args.task_adapter.resolve()}',
        ], run_dir / 'vllm-9b.log', cwd=ROOT)
        models = wait_vllm(vllm_proc, 19611, '9B')
        print(f'[EVAL] 9B vLLM ready: {[m["id"] for m in models]}', flush=True)

        logs = run_dir / 'worker-logs'
        logs.mkdir(exist_ok=True)
        all_results = []
        n_batches = (len(seeds) + args.concurrency - 1) // args.concurrency
        for b_idx in range(n_batches):
            start = b_idx * args.concurrency
            batch = list(enumerate(seeds[start:start + args.concurrency], start))
            print(f'[EVAL] === BATCH {b_idx + 1}/{n_batches} START: seeds={[s for _, s in batch]} ({args.minutes}m) ===', flush=True)
            save_json(run_dir / 'eval-progress.json', {'batch': b_idx + 1, 'phase': 'running', 'utc': time.time(), 'results': all_results})
            procs = []
            for slot, (idx, seed) in enumerate(batch):
                tag = f'world-{idx + 1:02d}'
                logf = (logs / f'{tag}.log').open('w')
                p = subprocess.Popen(
                    [
                        sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                        '--run-dir', str(run_dir), '--idx', str(idx), '--seed', str(seed),
                        '--slot', str(slot), '--minutes', str(args.minutes),
                        '--prefix', args.prefix, '--difficulty', args.difficulty,
                        *(['--save-milestones-dir', str(args.save_milestones_dir.resolve())] if args.save_milestones_dir else []),
                    ],
                    stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT,
                )
                procs.append((tag, seed, p, logf))
            for tag, seed, p, logf in procs:
                rc = p.wait()
                logf.close()
                op = run_dir / f'{tag}-outcome.json'
                out = json.loads(op.read_text()) if op.is_file() else {'tag': tag, 'seed': seed, 'status': f'rc={rc}'}
                all_results.append(out)
                print(f'[EVAL] {tag} done: {out}', flush=True)
            save_json(run_dir / 'eval-progress.json', {'batch': b_idx + 1, 'phase': 'batch_done', 'utc': time.time(), 'results': all_results})
        save_json(run_dir / 'eval-progress.json', {'batch': n_batches, 'phase': 'all_completed', 'utc': time.time(), 'results': all_results})
        print(f'[EVAL] ALL {len(seeds)} WORLDS COMPLETE!', flush=True)
    finally:
        stop(vllm_proc)
        stop(ni_proc)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    main()
