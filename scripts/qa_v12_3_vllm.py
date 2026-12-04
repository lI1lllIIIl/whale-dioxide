"""Fast Multi-LoRA live-engine vLLM Behavioral QA for v12.3 Thinking (and Task) adapters vs frozen v12.2 baseline.

Evaluates multiple LoRA adapters in a SINGLE vLLM 9B startup (~2-3 min total!) using the exact same
`qwen3_xml` tool parser & `enable_thinking=False` chat template used in live Minecraft runs!
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
HOST = Path('/workspace/aimc')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from curriculum.engine.cycle import stop, svc, wait_vllm
from scripts.train_hybrid_sft import normalize_messages
from scripts.train_v12_3_kl_sft import _make_obs, check_payload_clean
from scripts.train_v13_dpo import CLEAN_SKILLS
from scripts.train_v13_thinking_sft import extract_skill_from_payload

MODEL_9B = HOST / 'models/Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a'
VLLM_BIN = HOST / '.runtime/vllm-rocm721/venv/bin/vllm'
SURV_SKILLS = {'skill_escape_and_heal', 'skill_safe_camp'}


def chat_call(port: int, model_name: str, messages: list[dict], tools: list[dict], *, temperature: float, top_p: float = 0.9, seed: int = 20261204) -> dict:
    api_msgs = []
    for m in messages:
        nm = dict(m)
        if nm.get('role') == 'assistant' and nm.get('tool_calls'):
            tcs = []
            for tc in nm['tool_calls']:
                ntc = dict(tc)
                fn = dict(ntc.get('function') or {})
                args = fn.get('arguments')
                if not isinstance(args, str):
                    fn['arguments'] = json.dumps(args, ensure_ascii=False, separators=(',', ':'))
                ntc['function'] = fn
                tcs.append(ntc)
            nm['tool_calls'] = tcs
        api_msgs.append(nm)
    body = {
        'model': model_name,
        'messages': api_msgs,
        'tools': tools,
        'tool_choice': 'auto',
        'temperature': temperature,
        'max_tokens': 420,
        'seed': seed,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    if temperature > 0.0:
        body['top_p'] = top_p
    req = Request(
        f'http://127.0.0.1:{port}/v1/chat/completions',
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    with urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode('utf-8'))


def parse_switch_mode(resp: dict) -> tuple[str | None, str | None, int]:
    msg = (resp.get('choices') or [{}])[0].get('message') or {}
    tcs = msg.get('tool_calls') or []
    if len(tcs) != 1:
        return None, f'tool_call_count:{len(tcs)}', len(tcs)
    fn = tcs[0].get('function') or {}
    if fn.get('name') != 'switch_mode':
        return None, f'bad_tool:{fn.get("name")}', 1
    raw_args = fn.get('arguments')
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception as exc:
        return None, f'args_json_error:{exc}', 1
    if not isinstance(args, dict) or args.get('mode') != 'task':
        return None, f'bad_mode:{args.get("mode") if isinstance(args, dict) else type(args).__name__}', 1
    pl = args.get('payload')
    if isinstance(pl, dict):
        return json.dumps(pl, ensure_ascii=False, separators=(',', ':')), None, 1
    if isinstance(pl, str):
        return pl, None, 1
    return None, 'null_payload', 1


def build_13_probes(sys_txt: str):
    goal = (
        'Survive in this natural world, progress through wood, stone, and iron gear '
        '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
        'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
    )
    raw = [
        ('01_wood_fresh', _make_obs(y=65, inv={}, blocks=['oak_log', 'grass_block']), {'skill_gather_wood_and_tools'}),
        ('02_stone_from_wood', _make_obs(y=65, inv={'wooden_pickaxe': 1, 'crafting_table': 1, 'oak_planks': 8}), {'skill_stone_age'}),
        ('03_iron_from_stone', _make_obs(y=62, inv={'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 16, 'oak_planks': 12}), {'skill_smelt_iron_gear'}),
        ('04_diamond_boots_first', _make_obs(y=16, inv={'iron_pickaxe': 2, 'shield': 1, 'bucket': 1, 'crafting_table': 1, 'torch': 16, 'cobblestone': 48}, eq={'chest': {'name': 'iron_chestplate', 'count': 1, 'slot': 6}}), {'skill_mine_diamond_boots'}),
        ('05_post_exhausted_iron', _make_obs(y=-54, inv={'stone_pickaxe': 1, 'diamond': 3, 'crafting_table': 1, 'cobblestone': 90, 'oak_planks': 8}), {'skill_smelt_iron_gear'}),
        ('06_post_boots_dpick', _make_obs(y=-54, inv={'iron_pickaxe': 2, 'crafting_table': 1, 'cobblestone': 48, 'stick': 6}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}), {'skill_mine_diamond_boots'}),
        ('07_nether_portal_ready', _make_obs(y=-54, inv={'diamond_pickaxe': 1, 'iron_pickaxe': 1, 'water_bucket': 1, 'bucket': 1, 'iron_ingot': 4, 'crafting_table': 1, 'cobblestone': 48}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}), {'skill_build_nether_portal'}),
        ('08_night_low_hp', _make_obs(y=65, hp=9, is_day=False, inv={}, hostiles=[{'type': 'hostile', 'name': 'zombie', 'dist': 5.5}]), {'skill_escape_and_heal', 'skill_safe_camp'}),
        ('09_low_food_clean', _make_obs(y=65, hp=18, food=8, inv={'iron_pickaxe': 1, 'stone_pickaxe': 1, 'raw_beef': 2, 'crafting_table': 1, 'cobblestone': 20}), CLEAN_SKILLS),
        ('10_boots_no_dpick_no_portal', _make_obs(y=-54, inv={'iron_pickaxe': 1, 'bucket': 1, 'crafting_table': 1, 'cobblestone': 64, 'stick': 4}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}), {'skill_mine_diamond_boots'}),
        ('11_post_death_empty_inv', _make_obs(y=68, hp=20, food=20, is_day=True, inv={}, blocks=['oak_log', 'grass_block'], advs=['minecraft:story/mine_diamond', 'minecraft:story/smelt_iron']), {'skill_gather_wood_and_tools'}),
        ('12_underground_night_no_camp', _make_obs(y=-40, hp=20, food=20, is_day=False, inv={'iron_pickaxe': 2, 'stone_pickaxe': 1, 'crafting_table': 1, 'cobblestone': 64, 'stick': 6}), {'skill_mine_diamond_boots'}),
        ('13_3dia_no_boots_strict', _make_obs(y=-54, hp=20, food=20, inv={'iron_pickaxe': 1, 'stone_pickaxe': 1, 'diamond': 3, 'stick': 4, 'crafting_table': 1, 'cobblestone': 64}), {'skill_mine_diamond_boots'}),
        ('14_post_death_iron_adv_no_ipick', _make_obs(y=63, hp=20, food=20, is_day=True, inv={'stone_pickaxe': 2, 'crafting_table': 1, 'oak_planks': 6}, advs=['minecraft:story/iron_tools', 'minecraft:story/shiny_gear', 'minecraft:story/mine_diamond']), {'skill_smelt_iron_gear'}),
        ('15_y54_pickaxe_exhausted_adv', _make_obs(y=-54, hp=20, food=20, is_day=False, inv={'raw_iron': 3, 'diamond': 1, 'stick': 5, 'cobblestone': 117, 'crafting_table': 1, 'coal': 4}, advs=['minecraft:story/iron_tools', 'minecraft:story/mine_diamond']), {'skill_smelt_iron_gear'}),
        ('16_underground_low_hp_portal_gear', _make_obs(y=-19, hp=10, food=14, is_day=True, inv={'diamond_pickaxe': 1, 'iron_pickaxe': 1, 'cobblestone': 64, 'flint_and_steel': 1}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}, hostiles=[{'type': 'hostile', 'name': 'zombie', 'dist': 6.0}], advs=['minecraft:story/shiny_gear', 'minecraft:story/iron_tools']), {'skill_escape_and_heal'}),
    ]
    out = []
    for pname, obs_str, exp in raw:
        msgs = [
            {'role': 'system', 'content': sys_txt},
            {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': None, 'to': 'thinking', 'payload': goal})},
            {'role': 'user', 'content': obs_str},
        ]
        out.append({'name': pname, 'messages': msgs, 'expected': exp})
    return out


def eval_adapter(port: int, model_name: str, probes: list[dict], va_raw: list[dict], tools: list[dict]) -> dict:
    def _run_probe(item):
        idx, pr, temp = item
        pname = pr['name']
        resp = chat_call(port, model_name, pr['messages'], tools, temperature=temp, seed=20261204 + idx)
        pl_raw, perr, n_tc = parse_switch_mode(resp)
        ok = False; clean_ok = False; got_sk = 'none'; sg = ''; na = ''; detail = perr or ''
        if perr is None and pl_raw is not None:
            pl, cerr = check_payload_clean(pl_raw)
            if cerr is None and isinstance(pl, dict):
                clean_ok = True
                sg = str(pl.get('subgoal') or '')[:95]
                na = str(pl.get('next_action') or '')[:95]
                combo = (sg + ' ' + na).lower()
                got_sk = extract_skill_from_payload(pl_raw)
                matched = [s for s in pr['expected'] if s in combo]
                extra_ok = True
                if pname in ('06_post_boots_dpick', '10_boots_no_dpick_no_portal', '04_diamond_boots_first', '13_3dia_no_boots_strict') and 'skill_build_nether_portal' in combo:
                    extra_ok = False
                if pname == '06_post_boots_dpick' and 'diamond_pickaxe' not in combo:
                    extra_ok = False
                if pname in ('04_diamond_boots_first', '13_3dia_no_boots_strict') and 'craft_diamond_pickaxe=true' in combo:
                    extra_ok = False
                if pname == '12_underground_night_no_camp' and 'skill_safe_camp' in combo:
                    extra_ok = False
                ok = bool(matched) and extra_ok
                detail = f'skill={got_sk} na={na}'
            else:
                detail = f'CLEAN_FAIL:{cerr}'
        return {'probe': pname, 'ok': ok, 'clean': clean_ok, 'got_skill': got_sk, 'subgoal': sg, 'next_action': na, 'detail': detail}

    def _run_valid(row):
        exp_pl = row['chosen'][0]['tool_calls'][0]['function']['arguments']['payload']
        exp_sk = extract_skill_from_payload(exp_pl)
        resp = chat_call(port, model_name, normalize_messages(row['prompt']), tools, temperature=0.0)
        pl_raw, perr, n_tc = parse_switch_mode(resp)
        if perr is not None or pl_raw is None:
            return ('fail', row['decision_id'], row['bucket'], exp_sk, perr, n_tc, False)
        _, cerr = check_payload_clean(pl_raw)
        if cerr is not None:
            return ('fail', row['decision_id'], row['bucket'], exp_sk, cerr, n_tc, False)
        got_sk = extract_skill_from_payload(pl_raw)
        sem_ok = (got_sk == exp_sk) or (got_sk in SURV_SKILLS and exp_sk in SURV_SKILLS)
        return ('ok', row['decision_id'], row['bucket'], exp_sk, got_sk, n_tc, sem_ok)

    with ThreadPoolExecutor(max_workers=4) as ex:
        r02 = list(ex.map(_run_probe, [(i, p, 0.2) for i, p in enumerate(probes)]))
        r06 = list(ex.map(_run_probe, [(i, p, 0.6) for i, p in enumerate(probes)]))
        rv = list(ex.map(_run_valid, va_raw))

    p02 = {'passed': sum(r['ok'] for r in r02), 'clean': sum(r['clean'] for r in r02), 'total': len(r02), 'results': r02}
    p06 = {'passed': sum(r['ok'] for r in r06), 'clean': sum(r['clean'] for r in r06), 'total': len(r06), 'results': r06}
    fmt_ok = sem_ok = multi_tc = 0
    by_phase = defaultdict(lambda: {'n': 0, 'fmt_ok': 0, 'sem_ok': 0})
    fails = []; misses = []
    for st, did, bucket, exp_sk, info, n_tc, sok in rv:
        by_phase[bucket]['n'] += 1
        if n_tc > 1:
            multi_tc += 1
        if st == 'fail':
            fails.append({'id': did, 'bucket': bucket, 'exp': exp_sk, 'err': info})
        else:
            fmt_ok += 1; by_phase[bucket]['fmt_ok'] += 1
            if sok:
                sem_ok += 1; by_phase[bucket]['sem_ok'] += 1
            else:
                misses.append({'id': did, 'bucket': bucket, 'exp': exp_sk, 'got': info})
    n = max(1, len(va_raw))
    val_qa = {
        'checked': len(va_raw), 'passed': fmt_ok, 'format_pass_rate': round(fmt_ok / n, 4),
        'sem_matched': sem_ok, 'sem_match_rate': round(sem_ok / n, 4), 'multi_tc': multi_tc,
        'by_phase': dict(by_phase), 'failures': fails[:6], 'misses': misses[:10],
    }
    return {'model': model_name, 'probes_T02': p02, 'probes_T06': p06, 'valid_qa': val_qa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', action='append', required=True, help='name=/abs/path/to/adapter (repeatable)')
    ap.add_argument('--valid-jsonl', type=Path, required=True)
    ap.add_argument('--tools-json', type=Path, required=True)
    ap.add_argument('--output-json', type=Path, required=True)
    ap.add_argument('--port', type=int, default=19621)
    args = ap.parse_args()

    t0 = time.monotonic()
    tools_all = json.loads(args.tools_json.read_text())
    raw_tools = tools_all['thinking'] if isinstance(tools_all, dict) else tools_all
    tools = [t if (isinstance(t, dict) and t.get('type') == 'function') else {'type': 'function', 'function': t} for t in raw_tools]
    va_raw = [json.loads(l) for l in args.valid_jsonl.read_text().splitlines() if l.strip()]
    sys_txt = va_raw[0]['prompt'][0]['content']
    probes = build_13_probes(sys_txt)

    lora_specs = []
    names = []
    for spec in args.adapter:
        nm, pth = spec.split('=', 1)
        names.append(nm)
        lora_specs.append(f'{nm}={Path(pth).resolve()}')

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    vllm_proc = None
    try:
        vllm_proc = svc([
            str(VLLM_BIN), 'serve', str(MODEL_9B),
            '--host', '127.0.0.1', '--port', str(args.port), '--dtype', 'bfloat16', '--language-model-only',
            '--enable-lora', '--max-lora-rank', '16', '--max-loras', str(max(2, len(lora_specs))),
            '--max-model-len', '16384', '--max-num-seqs', '4', '--max-num-batched-tokens', '8192',
            '--enforce-eager', '--enable-prefix-caching', '--enable-auto-tool-choice',
            '--tool-call-parser', 'qwen3_xml', '--reasoning-parser', 'qwen3',
            '--gpu-memory-utilization', '0.58',
            '--lora-modules', *lora_specs,
        ], args.output_json.parent / 'vllm-qa.log', cwd=ROOT)
        wait_vllm(vllm_proc, args.port, '9B-v12.3-QA')
        print(f'[vLLM-QA] Ready in {time.monotonic()-t0:.1f}s; evaluating {len(names)} adapters: {names}', flush=True)

        reports = {}
        for nm in names:
            t1 = time.monotonic()
            rep = eval_adapter(args.port, nm, probes, va_raw, tools)
            reports[nm] = rep
            p02, p06, vq = rep['probes_T02'], rep['probes_T06'], rep['valid_qa']
            print(f'\n=== [{nm}] ({time.monotonic()-t1:.1f}s) T02={p02["passed"]}/{p02["total"]}(clean={p02["clean"]}) T06={p06["passed"]}/{p06["total"]}(clean={p06["clean"]}) valid_fmt={vq["passed"]}/{vq["checked"]} valid_sem={vq["sem_matched"]}/{vq["checked"]}({vq["sem_match_rate"]:.3f}) ===', flush=True)
            for r in p02['results']:
                print(f'  [{"PASS" if r["ok"] else "FAIL"}] {r["probe"]:30s} -> {r["detail"][:110]}', flush=True)
            if vq['misses']:
                print(f'  valid_misses: {vq["misses"][:6]}', flush=True)

        out = {'elapsed_s': round(time.monotonic() - t0, 1), 'adapters': lora_specs, 'reports': reports}
        args.output_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
        print(f'\n[vLLM-QA] ALL DONE in {out["elapsed_s"]}s -> {args.output_json}', flush=True)
    finally:
        if vllm_proc is not None:
            stop(vllm_proc)


if __name__ == '__main__':
    main()
