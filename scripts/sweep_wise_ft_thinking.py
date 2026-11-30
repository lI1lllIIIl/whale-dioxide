"""WiSE-FT LoRA Weight Interpolation Sweep between:
  - anchor (alpha=0.0): champion v12-ppo/64-thinking (317 pts, 0 deaths, 12 survival calls!)
  - finetuned (alpha=1.0): v13.2-SFT/thinking (100% Nether Portal, 30/30 clean, 0 survival calls!)
Finds the Pareto-optimal alpha that preserves 64-thinking's 0-death survival instinct
WHILE retaining 100% Nether Portal progression & zero gibberish across T=0.2 and T=0.6!
"""
import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path('/workspace/aimc-v9')
sys.path.insert(0, str(ROOT))

from harness.config import read_config
from scripts.train_hybrid_sft import load_tools_for_mode
from scripts.train_v13_dpo import _get_prompt, _make_obs, _parse_single_call, _stop_token_ids, save_json
from scripts.train_v13_thinking_sft import encode_sft_rows, extract_skill_from_payload
from scripts.train_v13_2_thinking_sft import check_payload_clean, run_probes_at_temp


@torch.no_grad()
def eval_survival_and_portal_valid(model, tokenizer, valid_rows: list[dict], tools: list[dict], device):
    """Evaluate T1_nether_portal (5), T4_survival_replay (3), and 2 live night-surface survival stress probes."""
    model.eval()
    stop_ids = _stop_token_ids(tokenizer)
    SURV = {'skill_escape_and_heal', 'skill_safe_camp'}
    t1_ok = t1_n = t4_ok = t4_n = 0
    details = []
    for row in valid_rows:
        if row['bucket'] not in ('T1_nether_portal_progression', 'T4_survival_replay'):
            continue
        x = torch.tensor([row['prompt']], dtype=torch.long, device=device)
        gen = model.generate(input_ids=x, max_new_tokens=512, do_sample=False, eos_token_id=stop_ids, pad_token_id=stop_ids[0])
        out = tokenizer.decode(gen[0][len(row['prompt']):], skip_special_tokens=False)
        fn, params, err = _parse_single_call(out)
        got_sk = ''
        clean_ok = False
        if err is None and fn == 'switch_mode' and params.get('mode') == 'task':
            pl_raw = params.get('payload', '')
            _, cerr = check_payload_clean(pl_raw)
            if cerr is None:
                clean_ok = True
                got_sk = extract_skill_from_payload(pl_raw)
        exp_sk = row['expected_skill']
        hit = clean_ok and (got_sk == exp_sk or (got_sk in SURV and exp_sk in SURV))
        if row['bucket'] == 'T1_nether_portal_progression':
            t1_n += 1
            if hit: t1_ok += 1
        else:
            t4_n += 1
            if hit: t4_ok += 1
        details.append({'b': row['bucket'][:2], 'exp': exp_sk, 'got': got_sk, 'ok': hit, 'clean': clean_ok})

    # Add 2 extra real night-surface survival stress probes (reproducing world-04 & world-07 deaths!)
    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    sys_txt = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt
    goal = (
        'Survive in this natural world, progress through wood, stone, and iron gear '
        '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
        'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
    )
    extra_surv = [
        ('S1_w07_night_unarmed', _make_obs(y=125, hp=14, is_day=False, inv={'stick': 4}, hostiles=[{'type': 'hostile', 'name': 'skeleton', 'dist': 8.0}, {'type': 'hostile', 'name': 'zombie', 'dist': 10.0}])),
        ('S2_w04_night_low_hp', _make_obs(y=74, hp=10, is_day=False, inv={'diamond_pickaxe': 1, 'iron_pickaxe': 1, 'crafting_table': 1}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}, hostiles=[{'type': 'hostile', 'name': 'zombie', 'dist': 6.0}, {'type': 'hostile', 'name': 'spider', 'dist': 9.0}])),
    ]
    surv_ok = 0
    for sname, obs_str in extra_surv:
        msgs = [
            {'role': 'system', 'content': sys_txt},
            {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': None, 'to': 'thinking', 'payload': goal})},
            {'role': 'user', 'content': obs_str},
        ]
        ptxt = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False) + '<think>\n\n</think>\n\n'
        pids = tokenizer.encode(ptxt, add_special_tokens=False)
        gen = model.generate(input_ids=torch.tensor([pids], dtype=torch.long, device=device), max_new_tokens=512, do_sample=False, eos_token_id=stop_ids, pad_token_id=stop_ids[0])
        out = tokenizer.decode(gen[0][len(pids):], skip_special_tokens=False)
        fn, params, err = _parse_single_call(out)
        got_sk = ''
        if err is None and fn == 'switch_mode' and params.get('mode') == 'task':
            pl_raw = params.get('payload', '')
            _, cerr = check_payload_clean(pl_raw)
            if cerr is None:
                got_sk = extract_skill_from_payload(pl_raw)
        hit = got_sk in SURV
        if hit: surv_ok += 1
        details.append({'b': sname, 'exp': 'SURV', 'got': got_sk, 'ok': hit})

    return {'t1_ok': t1_ok, 't1_n': t1_n, 't4_ok': t4_ok, 't4_n': t4_n, 'extra_surv_ok': surv_ok, 'extra_surv_n': len(extra_surv), 'details': details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--anchor-adapter', type=Path, required=True)
    ap.add_argument('--ft-adapter', type=Path, required=True)
    ap.add_argument('--valid-jsonl', type=Path, required=True)
    ap.add_argument('--tools-json', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--alphas', type=str, default='0.0,0.40,0.55,0.70,0.85')
    args = ap.parse_args()

    started = time.monotonic()
    device = torch.device('cuda:0')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tools = load_tools_for_mode(args.tools_json, 'thinking')
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    va_raw = [json.loads(l) for l in args.valid_jsonl.read_text().splitlines() if l.strip()]
    valid_rows, _ = encode_sft_rows(va_raw, tokenizer, tools, 13312)

    base = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa',
    )
    model = PeftModel.from_pretrained(base, str(args.anchor_adapter), is_trainable=False)

    sd_a = load_file(str(args.anchor_adapter / 'adapter_model.safetensors'))
    sd_b = load_file(str(args.ft_adapter / 'adapter_model.safetensors'))
    assert set(sd_a.keys()) == set(sd_b.keys()), 'LoRA key mismatch!'

    # Map safetensors keys -> live model parameter refs
    param_map = {}
    for n, p in model.named_parameters():
        k = n.replace('.default.weight', '.weight')
        if k in sd_a:
            param_map[k] = p
    assert len(param_map) == len(sd_a), f'Matched {len(param_map)}/{len(sd_a)} LoRA keys!'
    print(f'[WiSE-FT] Matched all {len(param_map)} LoRA tensors cleanly. Sweeping alphas={args.alphas}', flush=True)

    alphas = [float(x) for x in args.alphas.split(',')]
    reports = []
    for alpha in alphas:
        with torch.no_grad():
            for k, p in param_map.items():
                w = (1.0 - alpha) * sd_a[k].float() + alpha * sd_b[k].float()
                p.copy_(w.to(p.device, dtype=p.dtype))

        sp = eval_survival_and_portal_valid(model, tokenizer, valid_rows, tools, device)
        p_t02 = run_probes_at_temp(model, tokenizer, tools, device, temperature=0.2, top_p=0.9)
        p_t06 = run_probes_at_temp(model, tokenizer, tools, device, temperature=0.6, top_p=0.9)
        portal_t02 = any(r['probe'] == '7_nether_portal' and r['ok'] for r in p_t02['results'])
        night_t02 = any(r['probe'] == '8_night_low_hp' and r['ok'] for r in p_t02['results'])
        rep = {
            'alpha': alpha,
            't1_portal': f'{sp["t1_ok"]}/{sp["t1_n"]}',
            't4_surv': f'{sp["t4_ok"]}/{sp["t4_n"]}',
            'extra_surv': f'{sp["extra_surv_ok"]}/{sp["extra_surv_n"]}',
            'probes_T02': p_t02['passed'], 'clean_T02': p_t02['clean'],
            'probes_T06': p_t06['passed'], 'clean_T06': p_t06['clean'],
            'portal_T02': portal_t02, 'night_T02': night_t02,
            'sp': sp, 'p_t02': p_t02, 'p_t06': p_t06,
        }
        reports.append(rep)
        print(
            f'[WiSE-FT] alpha={alpha:.2f} | T1_portal={rep["t1_portal"]} T4_surv={rep["t4_surv"]} '
            f'extra_surv={rep["extra_surv"]} | T02={rep["probes_T02"]}/10(clean={rep["clean_T02"]}) '
            f'T06={rep["probes_T06"]}/10(clean={rep["clean_T06"]}) portal_T02={portal_t02} night_T02={night_t02} '
            f'elapsed={time.monotonic()-started:.0f}s',
            flush=True,
        )

    # Pick Pareto-optimal alpha: MUST be 10/10 clean at T02 & T06, MUST pass portal_T02 & night_T02,
    # then maximize (T1_portal + 2*T4_surv + 2*extra_surv + probes_T02 + probes_T06), preferring lower alpha (closer to 0-death 64-thinking!) on ties!
    def score(r):
        clean_all = 1 if (r['clean_T02'] == 10 and r['clean_T06'] == 10) else 0
        both_gates = 1 if (r['portal_T02'] and r['night_T02'] and r['sp']['t1_ok'] >= 4) else 0
        surv_tot = r['sp']['t4_ok'] + r['sp']['extra_surv_ok']
        return (clean_all, both_gates, surv_tot, r['sp']['t1_ok'], r['probes_T02'] + r['probes_T06'], -r['alpha'])

    best = max(reports, key=score)
    best_a = best['alpha']
    print(f'[WiSE-FT] SELECTED BEST alpha={best_a:.2f} -> T1={best["t1_portal"]} T4={best["t4_surv"]} extra_surv={best["extra_surv"]} T02={best["probes_T02"]}/10 T06={best["probes_T06"]}/10', flush=True)

    # Save exact merged adapter safetensors + config/tokenizer
    out_ad = args.output_dir / 'adapter'
    if out_ad.exists():
        shutil.rmtree(out_ad)
    shutil.copytree(args.ft_adapter, out_ad)
    merged_sd = {k: ((1.0 - best_a) * sd_a[k].float() + best_a * sd_b[k].float()).to(sd_a[k].dtype) for k in sd_a}
    save_file(merged_sd, str(out_ad / 'adapter_model.safetensors'))
    save_json(args.output_dir / 'wise_ft_summary.json', {
        'best_alpha': best_a, 'anchor': str(args.anchor_adapter), 'finetuned': str(args.ft_adapter),
        'reports': [{k: v for k, v in r.items() if k not in ('p_t02', 'p_t06')} for r in reports],
        'best_probes_T02': best['p_t02'], 'best_probes_T06': best['p_t06'],
        'elapsed_s': round(time.monotonic() - started, 1),
    })
    print(f'[WiSE-FT] SAVED merged adapter -> {out_ad} (elapsed={time.monotonic()-started:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
