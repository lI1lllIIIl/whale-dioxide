"""Stage 1A Live MC 1.21 Micro-Checkpoint: Pure-Script Verification of BOTH AltoClef Portal Methods.

Zero LLM / Zero GPU! Tests both methods directly against a real MC 1.21.11 server + mc-agent-api v1.3.25:
  - Case 1 (mode='obsidian'): 10 obsidian + flint_and_steel -> build 4x5 frame, light, enter the_nether.
  - Case 2 (mode='bucket'):   0 diamond_pickaxe, 0 obsidian, 1 water_bucket + 1 bucket + flint_and_steel
                              beside a 4x4 still lava pool -> AltoClef per-block mini-mold cast x10, light, enter the_nether.
"""
import argparse
import asyncio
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
from harness.config import read_config
from harness.game_tools import GameClient
from harness.hybrid_skills import HybridSkillExecutor
from harness.runner import feedback
from scripts.minecraft_assets import server_command

EULA = HOST / '.runtime/harness-audit-20261116-src/servers/aimc-1.21.11-84/eula.txt'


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


def setup_arena_and_gear(proc, username: str, mode: str):
    # Carve a clean flat dry stone+grass platform at y=70 (air y=71..85) centered at (0, 71, 0)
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
    ]
    if mode == 'obsidian':
        cmds.extend([
            f'give {username} minecraft:obsidian 10',
            f'give {username} minecraft:flint_and_steel 1',
            f'give {username} minecraft:cobblestone 32',
            f'give {username} minecraft:diamond_pickaxe 1',
            f'give {username} minecraft:cooked_beef 16',
        ])
    elif mode == 'bucket':
        # 4x4 still lava pool embedded at y=70 (solid stone underneath at y=69) at x=3..6, z=-1..2
        cmds.extend([
            'fill 3 70 -1 6 70 2 minecraft:lava',
            f'give {username} minecraft:water_bucket 1',
            f'give {username} minecraft:bucket 1',
            f'give {username} minecraft:flint_and_steel 1',
            f'give {username} minecraft:cobblestone 64',
            f'give {username} minecraft:iron_pickaxe 1',
            f'give {username} minecraft:cooked_beef 16',
        ])
    else:
        raise ValueError(f'Unknown mode: {mode}')

    for c in cmds:
        send_cmd(proc, c)
        time.sleep(0.12)


async def run_portal_skill(env_path: Path, run_dir: Path, tag: str, mode: str, timeout_s: int):
    _, _, environment, _, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    cfg = json.loads((ROOT / 'configs/harness/hybrid-dual.json').read_text())
    trace_path = run_dir / f'{tag}-steps.jsonl'
    game = await GameClient.start(
        env_path,
        run_dir / f'{tag}-game-events.jsonl',
        timeout=120,
        local_map=cfg['local_map'],
    )
    try:
        await game.rpc('connect')
        with trace_path.open('w', encoding='utf-8') as tf:
            def log(kind, data):
                tf.write(json.dumps({'t': round(time.monotonic(), 2), 'kind': kind, 'data': data}, ensure_ascii=False) + '\n')
                tf.flush()

            async def execute(call, args):
                raw = await game.execute(call, args)
                log('tool', {'name': call['function']['name'], 'args': args, 'status': raw.get('status'), 'error': raw.get('error')})
                return feedback(raw, True)

            ex = HybridSkillExecutor(game, execute, log=log, chunk_navigation=True)
            obs_before = await game.observe()
            log('obs_before', {'pos': obs_before.get('position'), 'dim': obs_before.get('dimension'), 'inv': obs_before.get('inventory')})
            res = await asyncio.wait_for(
                ex({'id': f'stage1_{mode}', 'function': {'name': 'skill_build_nether_portal'}}, {'mode': mode, 'enter_nether': True}),
                timeout=timeout_s,
            )
            obs_after = await game.observe()
            log('obs_after', {'pos': obs_after.get('position'), 'dim': obs_after.get('dimension'), 'inv': obs_after.get('inventory')})
            return res, obs_before, obs_after
    finally:
        await game.close()


def run_case(run_dir: Path, mode: str, seed: int, slot: int, timeout_s: int):
    if seed in BLIND_SEEDS:
        raise ValueError(f'Refusing BLIND seed {seed}')
    tag = f'stage1-{mode}'
    mc_port = 25970 + slot
    username = f'Stage1_{mode}'
    srv = run_dir / 'servers' / tag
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
    env['runtime']['run_timeout_ms'] = int(timeout_s * 1000)
    ep = run_dir / f'{tag}-env.json'
    save_json(ep, env)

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
    outcome = {'tag': tag, 'mode': mode, 'seed': seed, 'status': 'unknown'}
    try:
        if not ready.wait(timeout=90):
            raise RuntimeError(f'{tag} MC server startup timeout')
        with official_backend(run_dir, tag, mc_port, username, slot):
            # Connect briefly? official_backend already logs in the bot on mc-agent-api, wait for spawn!
            time.sleep(2.5)
            setup_arena_and_gear(proc, username, mode)
            time.sleep(2.0)
            res, obs_before, obs_after = asyncio.run(run_portal_skill(ep, run_dir, tag, mode, timeout_s))
            dt = round(time.monotonic() - started, 1)
            inner = (res.get('data') or {}).get('result') if isinstance(res, dict) else None
            outcome = {
                'tag': tag,
                'mode': mode,
                'seed': seed,
                'status': res.get('status') if isinstance(res, dict) else 'error',
                'error': res.get('error') if isinstance(res, dict) else None,
                'result': inner,
                'dim_before': obs_before.get('dimension'),
                'dim_after': obs_after.get('dimension'),
                'pos_after': obs_after.get('position'),
                'inv_after': obs_after.get('inventory'),
                'entered_nether': str(obs_after.get('dimension', '')).endswith('the_nether'),
                'elapsed_s': dt,
            }
            print(
                f'[STAGE1] {tag} status={outcome["status"]} entered_nether={outcome["entered_nether"]} '
                f'dim_after={outcome["dim_after"]} elapsed={dt}s err={outcome.get("error")}',
                flush=True,
            )
    except Exception as exc:
        dt = round(time.monotonic() - started, 1)
        outcome = {'tag': tag, 'mode': mode, 'seed': seed, 'status': 'exception', 'error': repr(exc), 'elapsed_s': dt}
        print(f'[STAGE1] {tag} EXCEPTION: {exc!r} elapsed={dt}s', flush=True)
    finally:
        save_json(run_dir / f'{tag}-outcome.json', outcome)
        if proc.poll() is None:
            try:
                proc.stdin.write('stop\n')
                proc.stdin.flush()
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
        # Clean up world directory to keep disk lean (logs & outcomes kept!)
        if srv.exists():
            shutil.rmtree(srv, ignore_errors=True)
    return outcome


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--modes', default='obsidian,bucket')
    ap.add_argument('--seed', type=int, default=20269901)
    ap.add_argument('--timeout', type=int, default=300)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    save_json(run_dir / 'manifest.json', {
        'run_id': run_dir.name,
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        **git_info(),
        'change_axis': 'code_only',
        'eval_stage': 'stage1_micro_live',
        'modes': modes,
        'seed': args.seed,
        'adapters': None,
    })

    results = {}
    for idx, mode in enumerate(modes):
        results[mode] = run_case(run_dir, mode, args.seed + idx, idx, args.timeout)

    summary = {
        'all_entered_nether': all(bool(results.get(m, {}).get('entered_nether')) for m in modes),
        'results': results,
    }
    save_json(run_dir / 'summary.json', summary)
    print(f'[STAGE1] DONE all_entered_nether={summary["all_entered_nether"]}', flush=True)


if __name__ == '__main__':
    main()
