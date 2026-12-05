"""Continuous competition runner for AIMC Overworld-to-Nether hybrid harness.

Supports:
- Direct HTTPS mc-agent-api connection (with token file or AIMC_GAME_API_TOKEN env var)
- Dual-mode 9B LoRA vLLM endpoint (hybrid-thinking + hybrid-task)
- Opt-in real-time 0.8B dual-checkpoint PPO interrupt server (AIMC_OFFICIAL_INTERRUPT_ENDPOINT)
- Anti-xray compliant /get_section local map (AIMC_FAST_SECTION_LOCAL_MAP=1)
"""
import argparse
import asyncio
import json
import os
import signal
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness.cli import run

GOAL = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
    'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal '
    '(including story/lava_bucket Hot Stuff).'
)

STOP = False


def _on_sig(signum, _frame):
    global STOP
    STOP = True
    print(f'[COMP] Received signal {signum}, stopping cleanly.', flush=True)


def save_json(p: Path, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(p)


def http_json(url: str, headers=None, timeout=10):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode('utf-8', errors='replace'))


def wait_vllm_ready(vllm_base: str):
    models_url = vllm_base.rstrip('/') + '/v1/models'
    while not STOP:
        try:
            st, data = http_json(models_url, timeout=5)
            ids = [m['id'] for m in data.get('data', [])]
            if st == 200 and 'hybrid-thinking' in ids and 'hybrid-task' in ids:
                return True
        except Exception as e:
            print(f'[COMP] Waiting for 9B vLLM ({models_url}): {e}', flush=True)
        time.sleep(3)
    return False


def build_episode_config(ep_dir: Path, username: str, minutes: int, max_turns: int):
    ep_dir.mkdir(parents=True, exist_ok=True)
    env = json.loads((ROOT / 'configs/harness/distilled-survival-environment.json').read_text(encoding='utf-8'))
    if username:
        env['server'].update(username=username)
    env['runtime']['run_timeout_ms'] = int(minutes * 60_000)
    env_path = ep_dir / 'env.json'
    save_json(env_path, env)

    config = json.loads((ROOT / 'configs/harness/hybrid-dual.json').read_text(encoding='utf-8'))
    config['environment'] = env_path.name
    config['max_turns'] = int(max_turns)
    config['modes']['task']['history_turns'] = 4
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text(encoding='utf-8').strip()
    for role, spec in config['modes'].items():
        base_prompt = ROOT / 'configs/harness' / spec['prompt_file']
        if role in ('task', 'thinking'):
            prompt_p = ep_dir / f'{role}-prompt.txt'
            prompt_p.write_text(
                base_prompt.read_text(encoding='utf-8').rstrip() + '\n\n' + course_prompt + '\n',
                encoding='utf-8',
            )
        else:
            prompt_p = base_prompt
        spec['prompt_file'] = os.path.relpath(prompt_p, ep_dir)
        spec['model']['timeout_ms'] = 240_000
        spec['model']['fit_context_tokens'] = True
        spec['model'].pop('api_key_file', None)
    cfg_path = ep_dir / 'config.json'
    save_json(cfg_path, config)
    return cfg_path


def main():
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    ap = argparse.ArgumentParser(description='AIMC continuous competition runner')
    ap.add_argument('--run-dir', type=Path, required=True, help='Output directory for episode logs and configs')
    ap.add_argument('--api-url', default='https://apiin.nmo.net.cn/api/v1', help='Official mc-agent-api base URL')
    ap.add_argument('--vllm-url', default='http://127.0.0.1:19611', help='vLLM OpenAI base URL')
    ap.add_argument('--interrupt-endpoint', default='', help='Optional 0.8B PPO interrupt TCP endpoint (host:port)')
    ap.add_argument('--token-file', type=Path, default=None, help='Path to file containing API bearer token (or set AIMC_GAME_API_TOKEN)')
    ap.add_argument('--username', default=os.environ.get('AIMC_USERNAME', ''), help='Minecraft account username')
    ap.add_argument('--episode-minutes', type=int, default=600, help='Per-episode wall-clock timeout in minutes')
    ap.add_argument('--max-turns', type=int, default=20000, help='Maximum harness turns per episode')
    ap.add_argument('--cooldown-seconds', type=int, default=36, help='Reconnect cooldown between episodes')
    args = ap.parse_args()

    token = os.environ.get('AIMC_GAME_API_TOKEN', '').strip()
    if args.token_file is not None:
        token = args.token_file.read_text(encoding='utf-8').strip()
    if not token:
        raise SystemExit('Missing API token: pass --token-file or set AIMC_GAME_API_TOKEN')

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    os.environ.update(
        AIMC_GAME_API_URL=args.api_url,
        AIMC_GAME_API_TOKEN=token,
        AIMC_FAST_SECTION_LOCAL_MAP=os.environ.get('AIMC_FAST_SECTION_LOCAL_MAP', '1'),
        AIMC_THINKING_ENDPOINT=f'{args.vllm_url.rstrip("/")}/v1/chat/completions',
        AIMC_THINKING_MODEL='hybrid-thinking',
        AIMC_TASK_ENDPOINT=f'{args.vllm_url.rstrip("/")}/v1/chat/completions',
        AIMC_TASK_MODEL='hybrid-task',
        AIMC_INTERRUPT_ENDPOINT=f'{args.vllm_url.rstrip("/")}/v1/chat/completions',
        AIMC_INTERRUPT_MODEL='hybrid-task',
    )
    if args.interrupt_endpoint:
        os.environ['AIMC_OFFICIAL_INTERRUPT_ENDPOINT'] = args.interrupt_endpoint
    for k in ('AIMC_TASK_API_KEY', 'AIMC_THINKING_API_KEY', 'AIMC_INTERRUPT_API_KEY'):
        os.environ.pop(k, None)

    ep_idx = 0
    while not STOP:
        ep_idx += 1
        if not wait_vllm_ready(args.vllm_url):
            break
        ep_tag = f'ep-{ep_idx:03d}'
        ep_cfg_dir = run_dir / f'{ep_tag}-cfg'
        ep_out_dir = run_dir / ep_tag
        cfg_path = build_episode_config(ep_cfg_dir, args.username, args.episode_minutes, args.max_turns)
        t0 = time.monotonic()
        print(f'[COMP] === Starting {ep_tag} (api={args.api_url}, max={args.episode_minutes}m) ===', flush=True)
        save_json(run_dir / 'live-status.json', {
            'episode': ep_tag, 'state': 'running', 'started_utc': time.time(),
            'pid': os.getpid(), 'api_url': args.api_url,
        })
        try:
            result = asyncio.run(run(cfg_path, GOAL, ep_out_dir, native_interrupt=False, record_final_progress=True))
            dt = round(time.monotonic() - t0, 1)
            print(f'[COMP] {ep_tag} ended: status={result.get("status")} reason={result.get("reason")} error={result.get("error")} dt={dt}s', flush=True)
            save_json(run_dir / 'live-status.json', {
                'episode': ep_tag, 'state': 'between_episodes', 'last_result': {
                    'status': result.get('status'), 'reason': result.get('reason'),
                    'error': result.get('error'), 'dt': dt,
                }, 'updated_utc': time.time(), 'pid': os.getpid(),
            })
            if result.get('reason') in ('unauthorized', 'invalid_token', 'forbidden'):
                print('[COMP] Auth token invalid/expired; stopping loop.', flush=True)
                break
        except Exception as exc:
            dt = round(time.monotonic() - t0, 1)
            print(f'[COMP] {ep_tag} EXCEPTION after {dt}s: {exc!r}', flush=True)

        if STOP:
            break
        print(f'[COMP] Sleeping {args.cooldown_seconds}s for reconnect cooldown...', flush=True)
        for _ in range(args.cooldown_seconds):
            if STOP:
                break
            time.sleep(1)

    print('[COMP] Runner exited cleanly.', flush=True)


if __name__ == '__main__':
    main()
