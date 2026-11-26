"""Reusable parallel blind-seed survival evaluator for both native and hybrid configs."""
import argparse
import asyncio
import concurrent.futures
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from harness.cli import run
from scripts.minecraft_assets import server_command

from .api_helper import official_backend
from .cycle import _ensure_runtime_env, save, stop, svc, wait_vllm
from .runtime import ROOT, RuntimeConfig

DEFAULT_GOAL = 'Survive in this natural world and progress through wood, stone, and iron tools.'


def _eval_one_world(
    run_dir: Path,
    slot: int,
    seed: int,
    *,
    config_template: Path,
    eula: Path,
    minutes: int,
    difficulty: str,
    goal: str,
    runtime_path: Path | None,
) -> dict:
    tag = f'world-{slot + 1:02d}'
    port = 25940 + slot
    username = f'NativeEval_{slot + 1}'
    server = run_dir / 'servers' / tag
    dest = run_dir / tag
    server.mkdir(parents=True, exist_ok=False)

    shutil.copyfile(eula, server / 'eula.txt')
    props = {
        'server-ip': '127.0.0.1', 'server-port': port, 'online-mode': 'false',
        'spawn-protection': 0, 'difficulty': difficulty, 'level-seed': seed,
        'level-name': 'world', 'view-distance': 5, 'simulation-distance': 4, 'max-players': 2,
    }
    (server / 'server.properties').write_text(''.join(f'{k}={v}\n' for k, v in props.items()))

    env_cfg = json.loads((ROOT / 'configs/harness/distilled-survival-environment.json').read_text())
    env_cfg['server'].update(port=port, username=username)
    env_cfg['runtime']['run_timeout_ms'] = int(minutes * 60 * 1000)
    ep = run_dir / f'{tag}-env.json'
    save(ep, env_cfg)

    cfg = json.loads(config_template.read_text())
    cfg['environment'] = ep.name
    for role, spec in cfg['modes'].items():
        base_prompt = (config_template.parent / spec['prompt_file']).resolve()
        spec['prompt_file'] = os.path.relpath(base_prompt, run_dir)
        spec['model']['timeout_ms'] = 240_000
    cfg_file = run_dir / f'{tag}.json'
    save(cfg_file, cfg)

    with (server / 'console.log').open('w') as console:
        p = subprocess.Popen(
            server_command(ROOT, server), cwd=server,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        ready = threading.Event()

        def watch():
            for line in p.stdout:
                console.write(line)
                console.flush()
                if 'Done (' in line:
                    ready.set()

        t = threading.Thread(target=watch, daemon=True)
        t.start()
        try:
            for _ in range(180):
                if ready.is_set():
                    break
                if p.poll() is not None:
                    raise RuntimeError('MC server exited early: ' + tag)
                time.sleep(0.5)
            else:
                raise TimeoutError('MC server did not load: ' + tag)

            wcmd = [
                sys.executable, '-u', '-m', 'curriculum.engine.evaluate',
                'worker', str(run_dir), tag, str(port), username, str(slot), goal,
            ]
            if runtime_path is not None:
                wcmd.extend(['--runtime', str(runtime_path)])
            with (run_dir / f'{tag}.stdout.log').open('w') as out_f:
                subprocess.run(wcmd, stdout=out_f, stderr=subprocess.STDOUT, check=True)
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

    return read_world_metrics(dest, seed, difficulty)


def read_world_metrics(dest: Path, seed: int, difficulty: str) -> dict:
    result = json.loads((dest / 'result.json').read_text()) if (dest / 'result.json').is_file() else {}
    prog = json.loads((dest / 'ppo-final-progress.json').read_text()) if (dest / 'ppo-final-progress.json').is_file() else result.get('global_progress', {})
    event_progress = {}
    observed_deaths = 0
    inv = {}
    crafted_items = []
    tool_counts = {}
    tool_fails = {}
    ev_file = dest / 'events.jsonl'
    if ev_file.is_file():
        for line in ev_file.read_text().splitlines():
            e = json.loads(line)
            et = e.get('type')
            d = e.get('data') or {}
            if et == 'global_reward' and isinstance(d, dict):
                event_progress = d
                if 'deaths' in d and d['deaths'] is not None:
                    observed_deaths = max(observed_deaths, int(d['deaths']))
            elif et == 'game_tool_result':
                tn = d.get('tool', '')
                tool_counts[tn] = tool_counts.get(tn, 0) + 1
                if d.get('status') != 'succeeded':
                    tool_fails[tn] = tool_fails.get(tn, 0) + 1
                else:
                    res_obj = (d.get('data') or {}).get('result') or {}
                    if isinstance(res_obj, dict) and isinstance(res_obj.get('inventory'), dict):
                        inv = res_obj['inventory']
                    if tn == 'craft' and isinstance(res_obj, dict):
                        it = res_obj.get('item') or res_obj.get('crafted')
                        if it:
                            crafted_items.append(it)
            elif et == 'harness_model_request':
                for m in reversed(d.get('messages') or []):
                    if m.get('role') == 'user' and '"inventory"' in str(m.get('content') or ''):
                        try:
                            o = json.loads(m['content'])
                            st = o.get('state') if isinstance(o, dict) else None
                            if isinstance(st, dict) and isinstance(st.get('inventory'), dict):
                                inv = st['inventory']
                                break
                        except Exception:
                            pass
    deaths = prog.get('deaths')
    death_count_source = 'final_progress' if deaths is not None else None
    if deaths is None and observed_deaths:
        deaths = observed_deaths
        death_count_source = 'events'
    prog = prog or event_progress
    completed = prog.get('completed') or []
    advs = (prog.get('actual_progress') or {}).get('completed_advancements') or []
    all_done = set(completed) | set(advs) | set(crafted_items)
    return dict(
        tag=dest.name,
        seed=seed,
        difficulty=difficulty,
        reason=result.get('reason'),
        turns=result.get('turns'),
        deaths=deaths,
        death_count_source=death_count_source,
        total_reward=prog.get('total_reward', 0.0),
        completed=completed,
        crafted_items=crafted_items,
        crafting_table=bool(inv.get('crafting_table', 0)) or ('crafting_table' in all_done),
        wooden_pickaxe=bool(inv.get('wooden_pickaxe', 0)) or ('wooden_pickaxe' in all_done),
        stone_pickaxe=bool(inv.get('stone_pickaxe', 0)) or ('stone_pickaxe' in all_done) or ('minecraft:story/upgrade_tools' in all_done),
        furnace=bool(inv.get('furnace', 0)) or ('furnace' in all_done),
        iron_pickaxe=bool(inv.get('iron_pickaxe', 0)) or ('iron_pickaxe' in all_done) or ('minecraft:story/iron_tools' in all_done),
        raw_iron=int(inv.get('raw_iron', 0)),
        iron_ingot=int(inv.get('iron_ingot', 0)),
        final_inv=inv,
        top_tools=sorted(tool_counts.items(), key=lambda x: -x[1])[:8],
        top_fails=sorted(tool_fails.items(), key=lambda x: -x[1])[:6],
    )


async def _run_worker(run_dir: Path, tag: str, port: int, username: str, slot: int, goal: str, runtime_path: Path | None):
    rt = RuntimeConfig.load(runtime_path)
    os.environ.update(rt.endpoint_env())
    for k in ('AIMC_TASK_API_KEY', 'AIMC_THINKING_API_KEY', 'AIMC_INTERRUPT_API_KEY'):
        os.environ.pop(k, None)
    with official_backend(run_dir, tag, port, username, slot):
        res = await run(run_dir / f'{tag}.json', goal, run_dir / tag, native_interrupt=rt.native_interrupt, record_final_progress=True)
    print(f'[EVAL {tag}] done reason={res.get("reason")} turns={res.get("turns")} err={res.get("error")}', flush=True)


def main(argv=None):
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        wp = argparse.ArgumentParser()
        wp.add_argument('run_dir', type=Path)
        wp.add_argument('tag')
        wp.add_argument('port', type=int)
        wp.add_argument('username')
        wp.add_argument('slot', type=int)
        wp.add_argument('goal')
        wp.add_argument('--runtime', type=Path, default=None)
        wa = wp.parse_args(sys.argv[2:])
        asyncio.run(_run_worker(wa.run_dir.resolve(), wa.tag, wa.port, wa.username, wa.slot, wa.goal, wa.runtime.resolve() if wa.runtime else None))
        return

    parser = argparse.ArgumentParser(description='Run parallel blind-seed survival evaluation.')
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/harness/native-dual.json')
    parser.add_argument('--thinking-adapter', type=Path, required=True)
    parser.add_argument('--task-adapter', type=Path, required=True)
    parser.add_argument('--eula', type=Path, required=True)
    parser.add_argument('--seeds', default='20261120,20261121,20261122,20261123')
    parser.add_argument('--minutes', type=int, default=15)
    parser.add_argument('--difficulty', default='normal')
    parser.add_argument('--goal', default=DEFAULT_GOAL)
    parser.add_argument('--runtime', type=Path, default=None)
    args = parser.parse_args(argv)

    _ensure_runtime_env()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    rt = RuntimeConfig.load(args.runtime.resolve() if args.runtime else None)
    Path(rt.lock_file).parent.mkdir(parents=True, exist_ok=True)
    lock = Path(rt.lock_file).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    m9 = m4 = None
    try:
        print(f'[EVAL] starting vLLM 9B + 4B ({args.config.name}, seeds={seeds}, {args.minutes}m)', flush=True)
        common = [
            '--host', '127.0.0.1', '--dtype', 'bfloat16', '--language-model-only',
            '--enable-lora', '--max-lora-rank', str(rt.max_lora_rank),
            '--max-model-len', str(rt.max_model_len),
            '--max-num-seqs', str(rt.max_num_seqs),
            '--max-num-batched-tokens', str(rt.max_num_batched_tokens),
            '--enforce-eager', '--enable-auto-tool-choice',
            '--tool-call-parser', 'qwen3_xml', '--reasoning-parser', 'qwen3',
        ]
        if rt.native_interrupt:
            ni_log = run_dir / 'interrupt-08b.log'
            m4 = svc([
                sys.executable, '-u', '-m', 'scripts.experiments.tick_interrupt.serve',
                rt.native_interrupt_checkpoint,
            ], ni_log, cwd=ROOT)
            ready_line = wait_native_interrupt(m4, ni_log)
            print(f'[EVAL] 0.8B native interrupt {ready_line}', flush=True)

        m9 = svc([
            rt.vllm_bin, 'serve', rt.model_9b,
            *common, '--port', str(rt.port_9b),
            '--gpu-memory-utilization', str(rt.gpu_mem_9b), '--max-loras', '2',
            '--lora-modules', f'task={args.task_adapter.resolve()}', f'thinking-v2={args.thinking_adapter.resolve()}',
        ], run_dir / 'vllm-9b.log')
        wait_vllm(m9, rt.port_9b, '9B')

        if not rt.native_interrupt:
            m4 = svc([
                rt.vllm_bin, 'serve', rt.model_4b,
                *common, '--port', str(rt.port_4b),
                '--gpu-memory-utilization', str(rt.gpu_mem_4b), '--max-loras', '1',
                '--lora-modules', f'interrupt-4b={rt.interrupt_adapter}',
            ], run_dir / 'vllm-4b.log')
            wait_vllm(m4, rt.port_4b, '4B')

        concurrency = min(4, len(seeds))
        print(f'[EVAL] launching {len(seeds)} worlds (up to {concurrency} in parallel)...', flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [
                pool.submit(
                    _eval_one_world, run_dir, slot, seed,
                    config_template=args.config.resolve(), eula=args.eula.resolve(),
                    minutes=args.minutes, difficulty=args.difficulty, goal=args.goal,
                    runtime_path=args.runtime.resolve() if args.runtime else None,
                )
                for slot, seed in enumerate(seeds)
            ]
            results = [f.result() for f in futs]

        summary = dict(
            config=str(args.config.resolve()),
            minutes=args.minutes,
            difficulty=args.difficulty,
            worlds=results,
            stone_pickaxe_rate=f'{sum(1 for r in results if r["stone_pickaxe"])}/{len(results)}',
            iron_pickaxe_rate=f'{sum(1 for r in results if r["iron_pickaxe"])}/{len(results)}',
            total_deaths=sum(r['deaths'] for r in results if r['deaths'] is not None),
            unknown_death_worlds=sum(r['deaths'] is None for r in results),
            mean_reward=round(sum(r['total_reward'] for r in results) / max(1, len(results)), 3),
        )
        save(run_dir / 'eval-summary.json', summary)
        print('[EVAL] DONE:', json.dumps({k: summary[k] for k in ('stone_pickaxe_rate', 'iron_pickaxe_rate', 'total_deaths', 'unknown_death_worlds', 'mean_reward')}), flush=True)
    finally:
        stop(m4)
        stop(m9)


if __name__ == '__main__':
    main()
