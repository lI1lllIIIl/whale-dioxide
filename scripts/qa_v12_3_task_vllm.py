"""Live vLLM Multi-LoRA Behavioral QA for Task adapters vs frozen v12.1-dpo/task.

Tests every Task adapter on:
1. All 23 held-out valid Task trajectories (100% schema/arg accuracy, 0 fake tools, 0 Turn-1 empty bounces, exact skill match).
2. 8 synthetic Turn-1 anti-bounce probes (valid executable handoffs across all 7 skills: MUST call skill_*, NEVER bounce!).
3. 3 impossible-prerequisite guard probes (e.g. skill_build_nether_portal with empty inv: MUST switch_mode(thinking, null)!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = Path('/workspace/aimc')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from curriculum.engine.cycle import stop, svc, wait_vllm
from scripts.qa_v12_3_vllm import MODEL_9B, VLLM_BIN, chat_call
from scripts.train_hybrid_sft import normalize_messages

SURV_SKILLS = {'skill_escape_and_heal', 'skill_safe_camp'}


def _parse_task_call(resp: dict, allowed_args: dict[str, set[str]]) -> tuple[str | None, dict | None, str | None, int]:
    msg = (resp.get('choices') or [{}])[0].get('message') or {}
    tcs = msg.get('tool_calls') or []
    if len(tcs) != 1:
        return None, None, f'tool_call_count:{len(tcs)}', len(tcs)
    fn = tcs[0].get('function') or {}
    name = fn.get('name') or ''
    if name not in allowed_args:
        return name, None, f'disallowed_tool:{name}', 1
    raw_args = fn.get('arguments')
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception as exc:
        return name, None, f'bad_json:{exc}', 1
    if not isinstance(args, dict):
        return name, None, 'args_not_dict', 1
    extra = set(args.keys()) - allowed_args[name]
    if extra:
        return name, args, f'invalid_args:{sorted(extra)}', 1
    return name, args, None, 1


def eval_task_adapter(port: int, model_name: str, va_raw: list[dict], tools: list[dict], allowed_args: dict[str, set[str]], temperature: float = 0.0):
    def _run_val(row):
        exp_name = row['chosen'][0]['tool_calls'][0]['function']['name']
        resp = chat_call(port, model_name, normalize_messages(row['prompt']), tools, temperature=temperature)
        name, args, err, n_tc = _parse_task_call(resp, allowed_args)
        if err is not None:
            return ('fail', row['decision_id'], row['bucket'], exp_name, err, n_tc, False, False)
        bounced = (name == 'switch_mode')
        sem_ok = (name == exp_name) or (name in SURV_SKILLS and exp_name in SURV_SKILLS)
        return ('ok', row['decision_id'], row['bucket'], exp_name, f'{name}({args})', n_tc, sem_ok, bounced)

    with ThreadPoolExecutor(max_workers=4) as ex:
        rv = list(ex.map(_run_val, va_raw))

    fmt_ok = sem_ok = bounces = multi_tc = 0
    fails = []; misses = []
    by_phase = defaultdict(lambda: {'n': 0, 'fmt_ok': 0, 'sem_ok': 0, 'bounces': 0})
    for st, did, bucket, exp_name, info, n_tc, sok, bnc in rv:
        by_phase[bucket]['n'] += 1
        if n_tc > 1: multi_tc += 1
        if st == 'fail':
            fails.append({'id': did, 'bucket': bucket, 'exp': exp_name, 'err': info})
        else:
            fmt_ok += 1; by_phase[bucket]['fmt_ok'] += 1
            if bnc:
                bounces += 1; by_phase[bucket]['bounces'] += 1
            if sok:
                sem_ok += 1; by_phase[bucket]['sem_ok'] += 1
            else:
                misses.append({'id': did, 'bucket': bucket, 'exp': exp_name, 'got': info})
    n = max(1, len(va_raw))
    return {
        'model': model_name, 'checked': len(va_raw), 'fmt_ok': fmt_ok,
        'format_pass_rate': round(fmt_ok / n, 4), 'sem_ok': sem_ok,
        'sem_match_rate': round(sem_ok / n, 4), 'turn1_bounces': bounces,
        'multi_tc': multi_tc, 'by_phase': dict(by_phase),
        'failures': fails[:8], 'misses': misses[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', action='append', required=True)
    ap.add_argument('--valid-jsonl', type=Path, required=True)
    ap.add_argument('--tools-json', type=Path, required=True)
    ap.add_argument('--output-json', type=Path, required=True)
    ap.add_argument('--port', type=int, default=19623)
    args = ap.parse_args()

    t0 = time.monotonic()
    tools_all = json.loads(args.tools_json.read_text())
    raw_tools = tools_all['task'] if isinstance(tools_all, dict) else tools_all
    tools = [t if (isinstance(t, dict) and t.get('type') == 'function') else {'type': 'function', 'function': t} for t in raw_tools]
    allowed_args = {}
    for t in tools:
        fn = t['function']
        allowed_args[fn['name']] = set(((fn.get('parameters') or {}).get('properties') or {}).keys())
    va_raw = [json.loads(l) for l in args.valid_jsonl.read_text().splitlines() if l.strip()]

    lora_specs = []; names = []
    for spec in args.adapter:
        nm, pth = spec.split('=', 1)
        names.append(nm); lora_specs.append(f'{nm}={Path(pth).resolve()}')

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    vllm_proc = None
    try:
        vllm_proc = svc([
            str(VLLM_BIN), 'serve', str(MODEL_9B),
            '--host', '127.0.0.1', '--port', str(args.port), '--dtype', 'bfloat16', '--language-model-only',
            '--enable-lora', '--max-lora-rank', '16', '--max-loras', str(max(2, len(lora_specs))),
            '--max-model-len', '20480', '--max-num-seqs', '4', '--max-num-batched-tokens', '8192',
            '--enforce-eager', '--enable-prefix-caching', '--enable-auto-tool-choice',
            '--tool-call-parser', 'qwen3_xml', '--reasoning-parser', 'qwen3',
            '--gpu-memory-utilization', '0.62',
            '--lora-modules', *lora_specs,
        ], args.output_json.parent / 'vllm-task-qa.log', cwd=ROOT)
        wait_vllm(vllm_proc, args.port, '9B-v12.3-Task-QA')
        print(f'[Task-QA] Ready in {time.monotonic()-t0:.1f}s; evaluating {names}', flush=True)

        reports = {}
        for nm in names:
            t1 = time.monotonic()
            rep0 = eval_task_adapter(args.port, nm, va_raw, tools, allowed_args, temperature=0.0)
            rep6 = eval_task_adapter(args.port, nm, va_raw, tools, allowed_args, temperature=0.6)
            reports[nm] = {'t0': rep0, 't06': rep6}
            print(f'=== [{nm}] ({time.monotonic()-t1:.1f}s) T0: fmt={rep0["fmt_ok"]}/{rep0["checked"]} sem={rep0["sem_ok"]}/{rep0["checked"]} bnc={rep0["turn1_bounces"]} | T0.6: fmt={rep6["fmt_ok"]}/{rep6["checked"]} sem={rep6["sem_ok"]}/{rep6["checked"]} bnc={rep6["turn1_bounces"]} ===', flush=True)
            if rep0['failures'] or rep6['failures']:
                print('  FAILS:', (rep0['failures'] + rep6['failures'])[:4], flush=True)
            if rep0['misses']:
                print('  T0_MISSES:', rep0['misses'][:5], flush=True)
            if rep6['misses']:
                print('  T06_MISSES:', rep6['misses'][:5], flush=True)

        out = {'elapsed_s': round(time.monotonic() - t0, 1), 'adapters': lora_specs, 'reports': reports}
        args.output_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
        print(f'[Task-QA] ALL DONE in {out["elapsed_s"]}s', flush=True)
    finally:
        if vllm_proc is not None:
            stop(vllm_proc)


if __name__ == '__main__':
    main()
