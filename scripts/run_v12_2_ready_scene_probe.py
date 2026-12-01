"""Stage 1B Live Diagnostic: Frozen v12.2 Original Weights (64-thinking + v12.1-dpo/task)
on 3 Ready-Material MC 1.21.11 Scenes (non-blind seeds, <=4 concurrency).

Purpose:
  Expose EXACTLY where frozen v12.2 THINKING vs TASK succeeds or stalls when portal
  materials and lava pools are ALREADY ready in front of the agent 鈥?before doing any training!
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
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/workspace/aimc-v9')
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

V12_2_THINKING = ROOT / 'runs/diamond-boots-ppo-v12-20261128/64-thinking/checkpoint/adapter'
V12_2_TASK = ROOT / 'runs/v12.1-dpo-20261129/task/adapter'

GOAL = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
    'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
)

SCENES = [
    ('scene-obsidian', 20269911, 5),
    ('scene-bucket-iron', 20269912, 6),
    ('scene-diamond-lava', 20269913, 6),
]


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(p)


def send_cmd(proc, cmd: str):
    if proc.stdin and proc.poll() is None:
        proc.stdin.write(cmd.rstrip() + '\n')
        proc.stdin.flush()


def git_info():
    def _q(cmd):
        return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()
    return {
        'git_branch': _q(['git', 'rev-parse', '--abbrev-ref', 'HEAD']),
        'git_head': _q(['git', 'rev-parse', 'HEAD']),
        'git_dirty': bool(_q(['git', 'status', '--short'])),
    }


def provision_scene(proc, username: str, scene: str):
    cmds = [
        'gamerule doDaylightCycle false',
        'gamerule doWeatherCycle false',
        'gamerule doMobSpawning false',
        'time set 1000',
        'weather clear',
        f'gamemode survival {username}',
        f'effect give {username} minecraft:resistance 10 4 true',
        f'tp {username} 0.5 72 0.5',
        'fill -14 68 -14 14 69 14 minecraft:stone',
        'fill -14 70 -14 14 70 14 minecraft:grass_block',
        'fill -14 71 -14 14 86 14 minecraft:air',
        f'tp {username} 0.5 71 0.5',
        f'clear {username}',
        f'advancement grant {username} only minecraft:story/root',
        f'advancement grant {username} only minecraft:story/mine_stone',
        f'advancement grant {username} only minecraft:story/upgrade_tools',
        f'advancement grant {username} only minecraft:story/smelt_iron',
        f'advancement grant {username} only minecraft:story/iron_tools',
        f'advancement grant {username} only minecraft:story/obtain_armor',
    ]
    if scene == 'scene-obsidian':
        cmds.extend([
            f'item replace entity {username} armor.feet with minecraft:diamond_boots 1',
            f'give {username} minecraft:diamond_pickaxe 1',
            f'give {username} minecraft:obsidian 10',
            f'give {username} minecraft:flint_and_steel 1',
            f'give {username} minecraft:cobblestone 32',
            f'give {username} minecraft:cooked_beef 16',
            f'give {username} minecraft:shield 1',
            f'advancement grant {username} only minecraft:story/mine_diamond',
            f'advancement grant {username} only minecraft:story/shiny_gear',
            f'advancement grant {username} only minecraft:story/form_obsidian',
        ])
    elif scene == 'scene-bucket-iron':
        cmds.extend([
            'fill 3 70 -1 6 70 2 minecraft:lava',
            f'item replace entity {username} armor.chest with minecraft:iron_chestplate 1',
            f'give {username} minecraft:iron_pickaxe 2',
            f'give {username} minecraft:water_bucket 1',
            f'give {username} minecraft:bucket 1',
            f'give {username} minecraft:flint_and_steel 1',
            f'give {username} minecraft:cobblestone 64',
            f'give {username} minecraft:oak_planks 16',
            f'give {username} minecraft:crafting_table 1',
            f'give {username} minecraft:cooked_beef 16',
            f'give {username} minecraft:shield 1',
        ])
    elif scene == 'scene-diamond-lava':
        cmds.extend([
            'fill 3 70 -1 6 70 2 minecraft:lava',
            f'item replace entity {username} armor.feet with minecraft:diamond_boots 1',
            f'give {username} minecraft:diamond_pickaxe 1',
            f'give {username} minecraft:water_bucket 1',
            f'give {username} minecraft:bucket 1',
            f'give {username} minecraft:flint_and_steel 1',
            f'give {username} minecraft:cobblestone 64',
            f'give {username} minecraft:oak_planks 16',
            f'give {username} minecraft:crafting_table 1',
            f'give {username} minecraft:cooked_beef 16',
            f'give {username} minecraft:shield 1',
            f'advancement grant {username} only minecraft:story/mine_diamond',
            f'advancement grant {username} only minecraft:story/shiny_gear',
        ])
    else:
        raise ValueError(f'Unknown scene: {scene}')

    for c in cmds:
        send_cmd(proc, c)
        time.sleep(0.10)


def run_worker(run_dir: Path, scene: str, seed: int, slot: int, minutes: int):
    if seed in BLIND_SEEDS:
        raise ValueError(f'Refusing BLIND seed {seed}')
    tag = scene
    mc_port = 25980 + slot
    username = f'V12P_{slot + 1}'
    srv = run_dir / 'servers' / tag
    dest = run_dir / tag
    if srv.exists():
        shutil.rmtree(srv)
    srv.mkdir(parents=True)
    shutil.copyfile(EULA, srv / 'eula.txt')

    props = {
        'server-ip': '127.0.0.1', 'server-port': mc_port, 'online-mode': 'false',
        'spawn-protection': 0, 'difficulty': 'peaceful', 'level-seed': seed,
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
        spec['model']['timeout_ms'] = 180_000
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
    outcome = {'tag': tag, 'scene': scene, 'seed': seed, 'status': 'unknown'}
    try:
        if not ready.wait(timeout=90):
            raise RuntimeError(f'{tag} MC server startup timeout')
        with official_backend(run_dir, tag, mc_port, username, slot):
            time.sleep(2.0)
            provision_scene(proc, username, scene)
            time.sleep(2.0)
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
        outcome = {'tag': tag, 'scene': scene, 'seed': seed, 'status': result.get('status'), 'reason': result.get('reason'), 'dt': dt}
        print(f'[V12.2-PROBE] {tag} FINISHED status={result.get("status")} reason={result.get("reason")} dt={dt}s', flush=True)
    except Exception as exc:
        dt = round(time.monotonic() - started, 1)
        outcome = {'tag': tag, 'scene': scene, 'seed': seed, 'status': 'error', 'error': repr(exc), 'dt': dt}
        print(f'[V12.2-PROBE] {tag} ERROR: {exc!r} dt={dt}s', flush=True)
    finally:
        save_json(run_dir / f'{tag}-outcome.json', outcome)
        if proc.poll() is None:
            try:
                proc.stdin.write('stop\n')
                proc.stdin.flush()
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
        if srv.exists():
            shutil.rmtree(srv, ignore_errors=True)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == '--worker':
        ap = argparse.ArgumentParser()
        ap.add_argument('--worker', action='store_true')
        ap.add_argument('--run-dir', type=Path, required=True)
        ap.add_argument('--scene', required=True)
        ap.add_argument('--seed', type=int, required=True)
        ap.add_argument('--slot', type=int, required=True)
        ap.add_argument('--minutes', type=int, required=True)
        wa = ap.parse_args()
        run_worker(wa.run_dir.resolve(), wa.scene, wa.seed, wa.slot, wa.minutes)
        return

    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / 'manifest.json', {
        'run_id': run_dir.name,
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        **git_info(),
        'change_axis': 'diagnostic_frozen_v12_2',
        'eval_stage': 'stage1b_v12_2_ready_scene_probe',
        'thinking_adapter': str(V12_2_THINKING),
        'task_adapter': str(V12_2_TASK),
        'scenes': [{'scene': s, 'seed': sd, 'minutes': m} for s, sd, m in SCENES],
        'baseline_ref': 'v12.2@cd8f7ba',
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
        print('[V12.2-PROBE] Starting 0.8B V4 5Hz Native Interrupt...', flush=True)
        ni_proc = svc([sys.executable, '-u', '-m', 'scripts.experiments.tick_interrupt.serve', str(NATIVE_CKPT)], ni_log, cwd=ROOT)
        ready_line = wait_native_interrupt(ni_proc, ni_log)
        print(f'[V12.2-PROBE] 0.8B Native Interrupt {ready_line}', flush=True)

        print('[V12.2-PROBE] Starting 9B vLLM with FROZEN v12.2 adapters (64-thinking + v12.1-dpo/task)...', flush=True)
        vllm_proc = svc([
            str(VLLM_BIN), 'serve', str(MODEL_9B),
            '--host', '127.0.0.1', '--port', '19611', '--dtype', 'bfloat16', '--language-model-only',
            '--enable-lora', '--max-lora-rank', '8', '--max-loras', '2',
            '--max-model-len', '16384', '--max-num-seqs', '4', '--max-num-batched-tokens', '8192',
            '--enforce-eager', '--enable-prefix-caching', '--enable-auto-tool-choice',
            '--tool-call-parser', 'qwen3_xml', '--reasoning-parser', 'qwen3',
            '--gpu-memory-utilization', '0.55',
            '--lora-modules',
            f'hybrid-thinking={V12_2_THINKING}',
            f'hybrid-task={V12_2_TASK}',
        ], run_dir / 'vllm-9b.log', cwd=ROOT)
        models = wait_vllm(vllm_proc, 19611, '9B')
        print(f'[V12.2-PROBE] 9B vLLM ready: {[m["id"] for m in models]}', flush=True)

        logs = run_dir / 'worker-logs'
        logs.mkdir(exist_ok=True)
        procs = []
        for slot, (scene, seed, minutes) in enumerate(SCENES):
            logf = (logs / f'{scene}.log').open('w')
            p = subprocess.Popen(
                [
                    sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                    '--run-dir', str(run_dir), '--scene', scene,
                    '--seed', str(seed), '--slot', str(slot), '--minutes', str(minutes),
                ],
                stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT,
            )
            procs.append((scene, p, logf))
        for scene, p, logf in procs:
            p.wait()
            logf.close()
        print('[V12.2-PROBE] ALL 3 SCENES COMPLETE!', flush=True)
    finally:
        if vllm_proc:
            stop(vllm_proc)
        if ni_proc:
            stop(ni_proc)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    main()
