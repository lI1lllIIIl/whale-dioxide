"""Replay directly from harvested 100% natural survival milestone checkpoints (ZERO /give commands!).

Restores the authentic `world/` directory + exact offline `username` from each checkpoint's `meta.json`
so the bot resumes with its real natural survival inventory, armor, coordinates, and advancements,
and runs fast 15-20 minute Nether Portal / late-game trials & trajectory harvesting.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = Path('/workspace/aimc')
sys.path.insert(0, str(ROOT))

from curriculum import BLIND_SEEDS
from curriculum.engine.api_helper import official_backend
from curriculum.engine.cycle import stop, svc, wait_native_interrupt, wait_vllm
from harness.cli import run
from scripts.minecraft_assets import server_command
from scripts.run_v11_eval import GOAL, _MILESTONE_PATTERNS, _snapshot_world_safe

EULA = HOST / '.runtime/harness-audit-20261116-src/servers/aimc-1.21.11-84/eula.txt'
MODEL_9B = HOST / 'models/Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a'
VLLM_BIN = HOST / '.runtime/vllm-rocm721/venv/bin/vllm'
NATIVE_CKPT = ROOT / 'models/interrupt-survival-food-v4-round8-20261126/checkpoint.pt'
GPU_LOCK = HOST / '.runtime/local-map-gpu0.lock'


def save_json(p: Path, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(p)


def run_worker(
    run_dir: Path, ckpt_dir: Path, idx: int, slot: int, minutes: int, difficulty: str,
    *, allow_blind: bool = False, save_milestones_dir: Path | None = None,
):
    meta = json.loads((ckpt_dir / 'meta.json').read_text())
    seed = int(meta['seed'])
    username = str(meta['username'])
    if not allow_blind and seed in BLIND_SEEDS:
        raise ValueError(f'Refusing to run natural checkpoint on BLIND seed {seed} without --allow-blind!')
    src_world = ckpt_dir / 'world'
    if not src_world.is_dir():
        raise FileNotFoundError(f'Missing world/ in checkpoint {ckpt_dir}')

    tag = f'world-{idx + 1:02d}'
    mc_port = 26010 + slot
    srv = run_dir / 'servers' / tag
    dest = run_dir / tag
    if srv.exists():
        shutil.rmtree(srv)
    srv.mkdir(parents=True)
    shutil.copyfile(EULA, srv / 'eula.txt')
    shutil.copytree(src_world, srv / 'world', ignore=shutil.ignore_patterns('session.lock'))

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
    saved_ms: set[str] = set()
    proc = subprocess.Popen(
        server_command(ROOT, srv), cwd=srv,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )

    def watch():
        with (srv / 'console.log').open('w') as logf:
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                if 'Done (' in line:
                    ready.set()
                if save_milestones_dir is not None and username in line and 'advancement' in line:
                    for needle, ms_name in _MILESTONE_PATTERNS:
                        if needle in line and ms_name not in saved_ms:
                            saved_ms.add(ms_name)
                            snap = save_milestones_dir / f'NATCKPT_seed{seed}_{ms_name}'
                            if (snap / 'world').exists():
                                continue
                            smeta = {
                                'seed': seed, 'tag': tag, 'username': username, 'milestone': ms_name,
                                'advancement': needle, 'source_ckpt': str(ckpt_dir),
                                'run_dir': str(run_dir), 'saved_utc': time.time(),
                            }
                            threading.Thread(target=_snapshot_world_safe, args=(proc, srv / 'world', snap, smeta), daemon=True).start()

    threading.Thread(target=watch, daemon=True).start()
    started = time.monotonic()
    outcome = {'tag': tag, 'seed': seed, 'source_ckpt': str(ckpt_dir), 'status': 'unknown'}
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
        outcome = {'tag': tag, 'seed': seed, 'source_ckpt': str(ckpt_dir), 'status': result.get('status'), 'reason': result.get('reason'), 'dt': dt}
        print(f'[NATCKPT] {tag} ({ckpt_dir.name}) FINISHED status={result.get("status")} reason={result.get("reason")} dt={dt}s', flush=True)
    except Exception as exc:
        dt = round(time.monotonic() - started, 1)
        outcome = {'tag': tag, 'seed': seed, 'source_ckpt': str(ckpt_dir), 'status': 'error', 'error': repr(exc), 'dt': dt}
        print(f'[NATCKPT] {tag} ERROR: {exc!r} dt={dt}s', flush=True)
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
        ap.add_argument('--ckpt-dir', type=Path, required=True)
        ap.add_argument('--idx', type=int, required=True)
        ap.add_argument('--slot', type=int, required=True)
        ap.add_argument('--minutes', type=int, required=True)
        ap.add_argument('--difficulty', default='normal')
        ap.add_argument('--allow-blind', action='store_true')
        ap.add_argument('--save-milestones-dir', type=Path, default=None)
        wa = ap.parse_args()
        run_worker(
            wa.run_dir.resolve(), wa.ckpt_dir.resolve(), wa.idx, wa.slot, wa.minutes, wa.difficulty,
            allow_blind=wa.allow_blind,
            save_milestones_dir=wa.save_milestones_dir.resolve() if wa.save_milestones_dir else None,
        )
        return

    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--checkpoints', nargs='+', type=Path, required=True, help='One or more natural checkpoint dirs containing world/ and meta.json')
    ap.add_argument('--thinking-adapter', type=Path, required=True)
    ap.add_argument('--task-adapter', type=Path, required=True)
    ap.add_argument('--minutes', type=int, default=20)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--difficulty', default='normal')
    ap.add_argument('--allow-blind', action='store_true')
    ap.add_argument('--save-milestones-dir', type=Path, default=None)
    args = ap.parse_args()

    ckpts = [c.resolve() for c in args.checkpoints]
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / 'manifest.json', {
        'mode': 'natural_checkpoint',
        'checkpoints': [str(c) for c in ckpts],
        'thinking_adapter': str(args.thinking_adapter.resolve()),
        'task_adapter': str(args.task_adapter.resolve()),
        'minutes': args.minutes, 'concurrency': args.concurrency,
        'started_utc': time.time(),
    })

    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock = GPU_LOCK.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    vram_path = Path('/sys/class/drm/card1/device/mem_info_vram_used')
    if vram_path.is_file() and int(vram_path.read_text().strip()) >= 1073741824:
        raise RuntimeError('GPU 0 VRAM not idle')

    ni_proc = vllm_proc = None
    try:
        ni_log = run_dir / 'interrupt-08b.log'
        ni_proc = svc([sys.executable, '-u', '-m', 'scripts.experiments.tick_interrupt.serve', str(NATIVE_CKPT)], ni_log, cwd=ROOT)
        wait_native_interrupt(ni_proc, ni_log)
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
        wait_vllm(vllm_proc, 19611, '9B')

        logs = run_dir / 'worker-logs'
        logs.mkdir(exist_ok=True)
        procs = []
        for slot, ckpt in enumerate(ckpts[:args.concurrency]):
            tag = f'world-{slot + 1:02d}'
            logf = (logs / f'{tag}.log').open('w')
            p = subprocess.Popen(
                [
                    sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                    '--run-dir', str(run_dir), '--ckpt-dir', str(ckpt),
                    '--idx', str(slot), '--slot', str(slot),
                    '--minutes', str(args.minutes), '--difficulty', args.difficulty,
                    *(['--allow-blind'] if args.allow_blind else []),
                    *(['--save-milestones-dir', str(args.save_milestones_dir.resolve())] if args.save_milestones_dir else []),
                ],
                stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT,
            )
            procs.append((tag, ckpt, p, logf))
        results = []
        for tag, ckpt, p, logf in procs:
            p.wait()
            logf.close()
            op = run_dir / f'{tag}-outcome.json'
            results.append(json.loads(op.read_text()) if op.is_file() else {'tag': tag, 'source_ckpt': str(ckpt)})
        save_json(run_dir / 'eval-progress.json', {'phase': 'all_completed', 'utc': time.time(), 'results': results})
        print('[NATCKPT] ALL NATURAL CHECKPOINT RUNS COMPLETE!', flush=True)
    finally:
        stop(vllm_proc)
        stop(ni_proc)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    main()
