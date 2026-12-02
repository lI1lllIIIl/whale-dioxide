"""Pre-portal checkpoint creator & fast evaluator (NON-BLIND seeds only!).

Saves reusable pre-portal Minecraft world checkpoints (bot equipped with diamond_boots,
diamond_pickaxe, iron_pickaxe, bucket/water_bucket, crafting_table, cobble, food, coal)
and runs fast 12-minute Nether Portal trials + trajectory harvesting from those checkpoints.
"""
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


def send_cmd(proc, cmd: str):
    if proc.stdin and proc.poll() is None:
        proc.stdin.write(cmd.rstrip() + '\n')
        proc.stdin.flush()


def copy_world(src_world: Path, dst_world: Path):
    if dst_world.exists():
        shutil.rmtree(dst_world)
    shutil.copytree(
        src_world,
        dst_world,
        ignore=shutil.ignore_patterns('session.lock'),
    )


def provision_preportal_gear(proc, username: str, with_water_bucket: bool):
    cmds = [
        f'gamemode survival {username}',
        f'clear {username}',
        f'item replace entity {username} armor.feet with minecraft:diamond_boots 1',
        f'give {username} minecraft:diamond_pickaxe 1',
        f'give {username} minecraft:iron_pickaxe 2',
        f'give {username} minecraft:water_bucket 1' if with_water_bucket else f'give {username} minecraft:bucket 1',
        f'give {username} minecraft:bucket 1' if with_water_bucket else f'give {username} minecraft:iron_ingot 2',
        f'give {username} minecraft:crafting_table 1',
        f'give {username} minecraft:furnace 1',
        f'give {username} minecraft:cobblestone 64',
        f'give {username} minecraft:oak_planks 16',
        f'give {username} minecraft:coal 8',
        f'give {username} minecraft:cooked_beef 12',
        f'give {username} minecraft:torch 16',
        f'give {username} minecraft:shield 1',
        f'give {username} minecraft:flint_and_steel 1',
        f'advancement grant {username} only minecraft:story/root',
        f'advancement grant {username} only minecraft:story/mine_stone',
        f'advancement grant {username} only minecraft:story/upgrade_tools',
        f'advancement grant {username} only minecraft:story/smelt_iron',
        f'advancement grant {username} only minecraft:story/iron_tools',
        f'advancement grant {username} only minecraft:story/mine_diamond',
        f'advancement grant {username} only minecraft:story/shiny_gear',
        'time set 1000',
        'weather clear',
        'save-all',
    ]
    for c in cmds:
        send_cmd(proc, c)
        time.sleep(0.08)


def run_worker(run_dir: Path, ckpt_dir: Path, idx: int, seed: int, slot: int, minutes: int, prefix: str, difficulty: str):
    if seed in BLIND_SEEDS:
        raise ValueError(f'Refusing to run pre-portal checkpoint on BLIND seed {seed}!')
    tag = f'world-{idx + 1:02d}'
    ckpt_world = ckpt_dir / f'ckpt-{idx + 1:02d}_seed{seed}' / 'world'
    mc_port = 25950 + slot
    username = f'{prefix}_{idx + 1}'
    srv = run_dir / 'servers' / tag
    dest = run_dir / tag
    if srv.exists():
        shutil.rmtree(srv)
    srv.mkdir(parents=True)
    shutil.copyfile(EULA, srv / 'eula.txt')

    reusing_ckpt = ckpt_world.is_dir()
    if reusing_ckpt:
        copy_world(ckpt_world, srv / 'world')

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

    def watch():
        with (srv / 'console.log').open('w') as logf:
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                if 'Done (' in line:
                    ready.set()

    threading.Thread(target=watch, daemon=True).start()
    started = time.monotonic()
    outcome = {'tag': tag, 'seed': seed, 'reused_ckpt': reusing_ckpt, 'status': 'unknown'}
    try:
        if not ready.wait(timeout=90):
            raise RuntimeError(f'{tag} Minecraft server startup timeout')
        with official_backend(run_dir, tag, mc_port, username, slot):
            # Provision pre-portal state if creating fresh checkpoint (or ensure player has gear on different prefix)
            with_water = (idx % 2 == 1)
            if not reusing_ckpt:
                time.sleep(1.5)
                provision_preportal_gear(proc, username, with_water_bucket=with_water)
                time.sleep(2.5)
                # Save reusable checkpoint world snapshot right before agent starts!
                ckpt_world.parent.mkdir(parents=True, exist_ok=True)
                copy_world(srv / 'world', ckpt_world)
                save_json(ckpt_world.parent / 'meta.json', {
                    'seed': seed, 'username': username, 'with_water_bucket': with_water,
                    'created_utc': time.time(),
                })
            else:
                # Re-grant exact gear for current username in case prefix changed
                time.sleep(1.0)
                provision_preportal_gear(proc, username, with_water_bucket=with_water)
                time.sleep(1.0)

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
        outcome = {'tag': tag, 'seed': seed, 'reused_ckpt': reusing_ckpt, 'status': result.get('status'), 'reason': result.get('reason'), 'dt': dt}
        print(f'[PREPORTAL] {tag} (seed={seed}) FINISHED status={result.get("status")} reason={result.get("reason")} dt={dt}s', flush=True)
    except Exception as exc:
        dt = round(time.monotonic() - started, 1)
        outcome = {'tag': tag, 'seed': seed, 'reused_ckpt': reusing_ckpt, 'status': 'error', 'error': repr(exc), 'dt': dt}
        print(f'[PREPORTAL] {tag} (seed={seed}) ERROR: {exc!r} dt={dt}s', flush=True)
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
        ap.add_argument('--checkpoint-dir', type=Path, required=True)
        ap.add_argument('--idx', type=int, required=True)
        ap.add_argument('--seed', type=int, required=True)
        ap.add_argument('--slot', type=int, required=True)
        ap.add_argument('--minutes', type=int, required=True)
        ap.add_argument('--prefix', default='AIMCPP')
        ap.add_argument('--difficulty', default='normal')
        wa = ap.parse_args()
        run_worker(wa.run_dir.resolve(), wa.checkpoint_dir.resolve(), wa.idx, wa.seed, wa.slot, wa.minutes, wa.prefix, wa.difficulty)
        return

    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--checkpoint-dir', type=Path, required=True)
    ap.add_argument('--thinking-adapter', type=Path, required=True)
    ap.add_argument('--task-adapter', type=Path, required=True)
    ap.add_argument('--seeds', default='20269201,20269202,20269203,20269204')
    ap.add_argument('--minutes', type=int, default=12)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--prefix', default='AIMCPP')
    ap.add_argument('--difficulty', default='normal')
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    for s in seeds:
        assert s not in BLIND_SEEDS, f'Blind seed {s} forbidden in pre-portal checkpoint runs!'

    run_dir = args.run_dir.resolve()
    ckpt_dir = args.checkpoint_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / 'manifest.json', {
        'mode': 'preportal_checkpoint',
        'checkpoint_dir': str(ckpt_dir),
        'thinking_adapter': str(args.thinking_adapter.resolve()),
        'task_adapter': str(args.task_adapter.resolve()),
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
        print(f'[PREPORTAL] Starting 0.8B V4 5Hz Native Interrupt...', flush=True)
        ni_proc = svc([sys.executable, '-u', '-m', 'scripts.experiments.tick_interrupt.serve', str(NATIVE_CKPT)], ni_log, cwd=ROOT)
        ready_line = wait_native_interrupt(ni_proc, ni_log)
        print(f'[PREPORTAL] 0.8B Native Interrupt {ready_line}', flush=True)

        print(f'[PREPORTAL] Starting 9B vLLM...', flush=True)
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
        print(f'[PREPORTAL] 9B vLLM ready: {[m["id"] for m in models]}', flush=True)

        logs = run_dir / 'worker-logs'
        logs.mkdir(exist_ok=True)
        procs = []
        for slot, seed in enumerate(seeds[:args.concurrency]):
            tag = f'world-{slot + 1:02d}'
            logf = (logs / f'{tag}.log').open('w')
            p = subprocess.Popen(
                [
                    sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                    '--run-dir', str(run_dir), '--checkpoint-dir', str(ckpt_dir),
                    '--idx', str(slot), '--seed', str(seed),
                    '--slot', str(slot), '--minutes', str(args.minutes),
                    '--prefix', args.prefix, '--difficulty', args.difficulty,
                ],
                stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT,
            )
            procs.append((tag, seed, p, logf))
        results = []
        for tag, seed, p, logf in procs:
            p.wait()
            logf.close()
            op = run_dir / f'{tag}-outcome.json'
            out = json.loads(op.read_text()) if op.is_file() else {'tag': tag, 'seed': seed}
            results.append(out)
            print(f'[PREPORTAL] {tag} done: {out}', flush=True)
        save_json(run_dir / 'eval-progress.json', {'phase': 'all_completed', 'utc': time.time(), 'results': results})
        print('[PREPORTAL] ALL PRE-PORTAL CHECKPOINTS COMPLETE!', flush=True)
    finally:
        stop(vllm_proc)
        stop(ni_proc)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    main()
