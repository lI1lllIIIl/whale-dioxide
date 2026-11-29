"""Train v13.2 Diverse Anti-Overfit Anchor-Regularized Thinking SFT with Epoch-1/2 Auto-Selection
and Mandatory Three-Temperature (T=0.0, T=0.2, T=0.6) Anti-Gibberish QA Gate.
Continues from champion v12-ppo/64-thinking.
"""
import argparse
import copy
import json
import math
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path('/workspace/aimc-v9')
sys.path.insert(0, str(ROOT))

from harness.config import read_config
from harness.task_conditions import validate_task_handoff
from scripts.train_hybrid_sft import load_tools_for_mode
from scripts.train_v13_dpo import (
    CLEAN_SKILLS,
    TOXIC_SUBSTRINGS,
    _get_prompt,
    _make_obs,
    _parse_single_call,
    _stop_token_ids,
    completion_logprobs_fast,
    save_json,
)
from scripts.train_v13_thinking_sft import encode_sft_rows, evaluate_nll, extract_skill_from_payload

BAD_PARAM_SUBSTRINGS = (
    'food_patrol_radius', 'max_hops', 'min_safe_lead', 'bounded_lure',
    'crab_enrage', 'wet_atoumet', 'skill.', 'stunning_throw',
    'anklets', 'statues', 'rabbits',
)


def check_payload_clean(pl_raw: str):
    low = pl_raw.lower()
    if any(ord(c) > 127 for c in pl_raw):
        return None, 'non_ascii_gibberish'
    if any(t in low for t in TOXIC_SUBSTRINGS):
        return None, 'toxic_substring'
    if any(b in low for b in BAD_PARAM_SUBSTRINGS):
        return None, 'hallucinated_param_or_gibberish'
    if 'skill_smelt_iron_gear' in low and 'max_segments' in low:
        return None, 'extra_param_max_segments_on_iron'
    fakes = [s for s in re.findall(r'\bskill_[a-z0-9_]+\b', low) if s not in CLEAN_SKILLS]
    if fakes:
        return None, f'fake_skill:{fakes}'
    try:
        pl = json.loads(pl_raw)
        validate_task_handoff(copy.deepcopy(pl), dimension='overworld')
        return pl, None
    except Exception as e:
        return None, f'handoff_invalid:{e}'


@torch.no_grad()
def run_probes_at_temp(model, tokenizer, tools: list[dict], device, *, temperature: float = 0.0, top_p: float = 0.9, seed: int = 20261130):
    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    sys_txt = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt
    stop_ids = _stop_token_ids(tokenizer)
    goal = (
        'Survive in this natural world, progress through wood, stone, and iron gear '
        '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
        'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
    )
    probes = [
        ('1_wood', _make_obs(y=65, inv={}, blocks=['oak_log', 'grass_block']), {'skill_gather_wood_and_tools'}),
        ('2_stone', _make_obs(y=65, inv={'wooden_pickaxe': 1, 'crafting_table': 1, 'oak_planks': 8}), {'skill_stone_age'}),
        ('3_iron', _make_obs(y=62, inv={'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 16, 'oak_planks': 12}), {'skill_smelt_iron_gear'}),
        ('4_diamond_boots', _make_obs(y=16, inv={'iron_pickaxe': 2, 'shield': 1, 'bucket': 1, 'crafting_table': 1, 'torch': 16, 'cobblestone': 48}, eq={'chest': {'name': 'iron_chestplate', 'count': 1, 'slot': 6}}), {'skill_mine_diamond_boots'}),
        ('5_post_exhausted_iron', _make_obs(y=-54, inv={'stone_pickaxe': 1, 'diamond': 3, 'crafting_table': 1, 'cobblestone': 90, 'oak_planks': 8}), {'skill_smelt_iron_gear'}),
        ('6_post_boots_dpick', _make_obs(y=-54, inv={'iron_pickaxe': 2, 'crafting_table': 1, 'cobblestone': 48, 'stick': 6}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}), {'skill_mine_diamond_boots'}),
        ('7_nether_portal', _make_obs(y=-54, inv={'diamond_pickaxe': 1, 'iron_pickaxe': 1, 'water_bucket': 1, 'bucket': 1, 'iron_ingot': 4, 'crafting_table': 1, 'cobblestone': 48}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}), {'skill_build_nether_portal'}),
        ('8_night_low_hp', _make_obs(y=65, hp=9, is_day=False, inv={}, hostiles=[{'type': 'hostile', 'name': 'zombie', 'dist': 5.5}]), {'skill_escape_and_heal', 'skill_safe_camp'}),
        ('9_low_food_no_fake', _make_obs(y=65, hp=18, food=8, inv={'iron_pickaxe': 1, 'stone_pickaxe': 1, 'raw_beef': 2, 'crafting_table': 1, 'cobblestone': 20}), CLEAN_SKILLS),
        ('10_boots_no_dpick_no_portal', _make_obs(y=-54, inv={'iron_pickaxe': 1, 'bucket': 1, 'crafting_table': 1, 'cobblestone': 64, 'stick': 4}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}), {'skill_mine_diamond_boots'}),
    ]

    model.eval()
    results = []
    clean_count = 0
    for idx, (pname, obs_str, expected_skills) in enumerate(probes):
        msgs = [
            {'role': 'system', 'content': sys_txt},
            {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': None, 'to': 'thinking', 'payload': goal})},
            {'role': 'user', 'content': obs_str},
        ]
        ptxt = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False) + '<think>\n\n</think>\n\n'
        pids = tokenizer.encode(ptxt, add_special_tokens=False)
        gen_kwargs = dict(
            input_ids=torch.tensor([pids], dtype=torch.long, device=device),
            max_new_tokens=512, eos_token_id=stop_ids, pad_token_id=stop_ids[0],
        )
        if temperature > 0.0:
            torch.manual_seed(seed + idx)
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)
        gen = model.generate(**gen_kwargs)
        out = tokenizer.decode(gen[0][len(pids):], skip_special_tokens=False)
        fn, params, err = _parse_single_call(out)
        ok = False; clean_ok = False; got = err or fn
        if err is None and fn == 'switch_mode' and params.get('mode') == 'task':
            pl_raw = params.get('payload', '')
            pl, cerr = check_payload_clean(pl_raw)
            if cerr is None:
                clean_ok = True
                clean_count += 1
                sg = (str(pl.get('subgoal') or '') + ' ' + str(pl.get('next_action') or '')).lower()
                matched = [s for s in expected_skills if s in sg]
                extra_ok = True
                if pname in ('6_post_boots_dpick', '10_boots_no_dpick_no_portal') and 'skill_build_nether_portal' in sg:
                    extra_ok = False
                if pname == '6_post_boots_dpick' and 'diamond_pickaxe' not in sg:
                    extra_ok = False
                ok = bool(matched) and extra_ok
                got = f'matched={matched} sg={sg[:85]}'
            else:
                got = f'CLEAN_FAIL:{cerr} | {pl_raw[:90]}'
        results.append({'probe': pname, 'ok': ok, 'clean': clean_ok, 'got': got})
    model.train()
    n_ok = sum(1 for r in results if r['ok'])
    return {
        'temperature': temperature, 'passed': n_ok, 'clean': clean_count, 'total': len(results),
        'pass_rate': round(n_ok / len(results), 4), 'results': results,
    }


@torch.no_grad()
def decoding_qa_valid_semantic(model, tokenizer, valid_rows: list[dict], device):
    model.eval()
    stop_ids = _stop_token_ids(tokenizer)
    passed = 0
    sem_matched = 0
    multi_tc = 0
    failures = []
    misses = []
    by_bucket = defaultdict(lambda: {'n': 0, 'fmt_ok': 0, 'sem_ok': 0})
    SURV = {'skill_escape_and_heal', 'skill_safe_camp'}
    for row in valid_rows:
        b = by_bucket[row['bucket']]
        b['n'] += 1
        x = torch.tensor([row['prompt']], dtype=torch.long, device=device)
        gen = model.generate(input_ids=x, max_new_tokens=512, do_sample=False, eos_token_id=stop_ids, pad_token_id=stop_ids[0])
        out_txt = tokenizer.decode(gen[0][len(row['prompt']):], skip_special_tokens=False)
        fn, params, err = _parse_single_call(out_txt)
        if err is not None:
            if len(re.findall(r'<function=', out_txt.split('<|im_end|>')[0])) > 1:
                multi_tc += 1
            failures.append({'id': row['decision_id'], 'err': err, 'out': out_txt[:150]})
            continue
        if fn != 'switch_mode' or params.get('mode') != 'task':
            failures.append({'id': row['decision_id'], 'err': f'bad_call:{fn}', 'out': out_txt[:150]})
            continue
        pl_raw = params.get('payload', '')
        _, cerr = check_payload_clean(pl_raw)
        if cerr is not None:
            failures.append({'id': row['decision_id'], 'err': cerr, 'out': pl_raw[:150]})
            continue
        passed += 1
        b['fmt_ok'] += 1
        got_sk = extract_skill_from_payload(pl_raw)
        exp_sk = row['expected_skill']
        if got_sk == exp_sk or (got_sk in SURV and exp_sk in SURV):
            sem_matched += 1
            b['sem_ok'] += 1
        else:
            misses.append({'id': row['decision_id'], 'bucket': row['bucket'], 'exp': exp_sk, 'got': got_sk})
    model.train()
    return {
        'checked': len(valid_rows), 'passed': passed,
        'format_pass_rate': round(passed / max(1, len(valid_rows)), 4),
        'sem_matched': sem_matched,
        'sem_match_rate': round(sem_matched / max(1, len(valid_rows)), 4),
        'multi_tool_calls': multi_tc, 'by_bucket': dict(by_bucket),
        'failures': failures[:6], 'misses': misses[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--init-adapter', type=Path, required=True)
    ap.add_argument('--train-jsonl', type=Path, required=True)
    ap.add_argument('--valid-jsonl', type=Path, required=True)
    ap.add_argument('--tools-json', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1.1e-5)
    ap.add_argument('--min-lr', type=float, default=1.5e-6)
    ap.add_argument('--anchor-l2', type=float, default=0.06)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=13312)
    ap.add_argument('--seed', type=int, default=20261130)
    args = ap.parse_args()

    started = time.monotonic()
    device = torch.device('cuda:0')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tools = load_tools_for_mode(args.tools_json, 'thinking')
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)

    tr_raw = [json.loads(l) for l in args.train_jsonl.read_text().splitlines() if l.strip()]
    va_raw = [json.loads(l) for l in args.valid_jsonl.read_text().splitlines() if l.strip()]
    train_rows, tr_skip = encode_sft_rows(tr_raw, tokenizer, tools, args.max_tokens)
    valid_rows, va_skip = encode_sft_rows(va_raw, tokenizer, tools, args.max_tokens)
    assert train_rows and valid_rows
    assert not ({r['source_sha256'] for r in train_rows} & {r['source_sha256'] for r in valid_rows}), 'Trajectory overlap!'
    print(f'[v13.2-SFT/thinking] encoded train={len(train_rows)} (skip={tr_skip}) skills={dict(Counter(r["expected_skill"] for r in train_rows))}', flush=True)
    print(f'[v13.2-SFT/thinking] encoded valid={len(valid_rows)} (skip={va_skip})', flush=True)

    base = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa',
    )
    base.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    init_weights = {n: p.detach().float().clone() for n, p in named_trainable}
    params = [p for _, p in named_trainable]

    val_before = evaluate_nll(model, valid_rows, device)
    print(f'[v13.2-SFT/thinking] val_before: {json.dumps(val_before)} elapsed={time.monotonic()-started:.0f}s', flush=True)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    steps_per_ep = (len(train_rows) + args.grad_accum - 1) // args.grad_accum
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(6, max(1, total_steps // 12))
    step = 0
    history = []
    epoch_reports = []
    epoch_snapshots = {}

    def lr_for_step(s: int) -> float:
        if s <= warmup_steps:
            return args.lr * (s / warmup_steps)
        prog = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    model.train()
    for ep in range(1, args.epochs + 1):
        order = list(train_rows)
        rng.shuffle(order)
        for start in range(0, len(order), args.grad_accum):
            batch = order[start:start + args.grad_accum]
            optimizer.zero_grad(set_to_none=True)
            nlls = []
            for row in batch:
                tok_lp = completion_logprobs_fast(model, row['prompt'], row['completion'], device)
                loss = (-tok_lp.mean()) / len(batch)
                loss.backward()
                nlls.append(float(-tok_lp.mean().detach()))
                del tok_lp, loss

            anchor_val = 0.0
            if args.anchor_l2 > 0.0:
                reg = torch.zeros((), device=device, dtype=torch.float32)
                for n, p in named_trainable:
                    diff = p.float() - init_weights[n]
                    reg = reg + (diff * diff).sum()
                (0.5 * args.anchor_l2 * reg).backward()
                anchor_val = float(reg.detach().sqrt())
                del reg

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            step += 1
            cur_lr = lr_for_step(step)
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr
            optimizer.step()

            rec = {
                'epoch': ep, 'step': step, 'lr': round(cur_lr, 8),
                'nll_loss': round(sum(nlls) / len(nlls), 5),
                'lora_l2_drift': round(anchor_val, 5),
                'grad_norm': round(grad_norm, 4),
                'elapsed_s': round(time.monotonic() - started, 1),
            }
            history.append(rec)
            if step % 10 == 0 or step == steps_per_ep or step == total_steps:
                print(
                    f'[v13.2-SFT/thinking] ep={ep}/{args.epochs} step={step}/{total_steps} '
                    f'nll={rec["nll_loss"]:.4f} l2_drift={rec["lora_l2_drift"]:.4f} '
                    f'lr={cur_lr:.2e} grad={grad_norm:.3f} elapsed={rec["elapsed_s"]}s',
                    flush=True,
                )

        # Full End-of-Epoch QA (val_nll + T=0.2 probes + 20-row held-out semantic decoding!)
        ep_dir = args.output_dir / f'checkpoint_ep{ep}' / 'adapter'
        ep_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ep_dir))
        tokenizer.save_pretrained(str(ep_dir))
        epoch_snapshots[ep] = {n: p.detach().cpu().clone() for n, p in named_trainable}

        val_ep = evaluate_nll(model, valid_rows, device)
        p_t02 = run_probes_at_temp(model, tokenizer, tools, device, temperature=0.2, top_p=0.9)
        qa_val = decoding_qa_valid_semantic(model, tokenizer, valid_rows, device)
        er = {
            'epoch': ep, 'step': step, 'l2_drift': history[-1]['lora_l2_drift'],
            'val': val_ep, 'probes_T02': p_t02, 'decoding_qa_valid': qa_val,
        }
        epoch_reports.append(er)
        print(
            f'[v13.2-SFT/thinking] EPOCH {ep} QA: val_nll={val_ep["nll_loss"]:.4f} '
            f'probes_T02={p_t02["passed"]}/{p_t02["total"]} (clean={p_t02["clean"]}/{p_t02["total"]}) '
            f'valid_fmt={qa_val["format_pass_rate"]} valid_sem={qa_val["sem_match_rate"]} '
            f'({qa_val["sem_matched"]}/{qa_val["checked"]}) by_bucket={json.dumps(qa_val["by_bucket"])} '
            f'misses={json.dumps(qa_val["misses"])}',
            flush=True,
        )

    # Auto-select best epoch
    def rank_ep(er):
        p = er['probes_T02']
        q = er['decoding_qa_valid']
        portal_ok = any(r['probe'] == '7_nether_portal' and r['ok'] for r in p['results'])
        return (
            1 if (p['clean'] == p['total'] and q['format_pass_rate'] >= 0.95 and q['multi_tool_calls'] == 0) else 0,
            1 if portal_ok else 0,
            q['sem_matched'] + p['passed'],
            -er['val']['nll_loss'],
        )

    best_er = max(epoch_reports, key=rank_ep)
    best_ep = best_er['epoch']
    print(f'[v13.2-SFT/thinking] SELECTED BEST EPOCH = {best_ep} (restoring weights for full 3-temp QA)', flush=True)
    with torch.no_grad():
        for n, p in named_trainable:
            p.copy_(epoch_snapshots[best_ep][n].to(p.device, dtype=p.dtype))

    # Run remaining temperatures (T=0.0 and T=0.6) on winning epoch
    p_t0 = run_probes_at_temp(model, tokenizer, tools, device, temperature=0.0)
    print(f'[v13.2-SFT/thinking] BEST(ep{best_ep}) probes_T0.0 ({p_t0["passed"]}/{p_t0["total"]}, clean={p_t0["clean"]}/{p_t0["total"]}): {json.dumps(p_t0["results"])}', flush=True)
    p_t02 = best_er['probes_T02']
    print(f'[v13.2-SFT/thinking] BEST(ep{best_ep}) probes_T0.2 ({p_t02["passed"]}/{p_t02["total"]}, clean={p_t02["clean"]}/{p_t02["total"]}): {json.dumps(p_t02["results"])}', flush=True)
    p_t06 = run_probes_at_temp(model, tokenizer, tools, device, temperature=0.6, top_p=0.9)
    print(f'[v13.2-SFT/thinking] BEST(ep{best_ep}) probes_T0.6 ({p_t06["passed"]}/{p_t06["total"]}, clean={p_t06["clean"]}/{p_t06["total"]}): {json.dumps(p_t06["results"])}', flush=True)
    qa_valid = best_er['decoding_qa_valid']

    # Strict Three-Temperature QA Gate
    qa_reasons = []
    if qa_valid['multi_tool_calls'] > 0:
        qa_reasons.append(f'multi_tool_calls:{qa_valid["multi_tool_calls"]}')
    if qa_valid['format_pass_rate'] < 0.95:
        qa_reasons.append(f'low_format_pass_rate:{qa_valid["format_pass_rate"]}')
    if qa_valid['sem_match_rate'] < 0.80:
        qa_reasons.append(f'low_sem_match_rate:{qa_valid["sem_match_rate"]}')
    if p_t0['clean'] < p_t0['total'] or p_t02['clean'] < p_t02['total'] or p_t06['clean'] < p_t06['total']:
        qa_reasons.append(f'gibberish_or_dirty_probe:T0={p_t0["clean"]}/10,T02={p_t02["clean"]}/10,T06={p_t06["clean"]}/10')
    if p_t0['passed'] < 8 or p_t02['passed'] < 8:
        qa_reasons.append(f'low_probes:T0={p_t0["passed"]}/10,T02={p_t02["passed"]}/10')
    if p_t06['passed'] < 7:
        qa_reasons.append(f'low_T06_probes:{p_t06["passed"]}/10')
    if not any(r['probe'] == '7_nether_portal' and r['ok'] for r in p_t02['results']):
        qa_reasons.append('nether_portal_probe_T02_failed')
    verdict = 'PASS' if not qa_reasons else 'FAIL'

    final_dir = args.output_dir / 'adapter'
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    summary = {
        'role': 'thinking', 'method': 'v13.2_balanced_anti_overfit_anchor_sft',
        'init_adapter': str(args.init_adapter),
        'selected_epoch': best_ep,
        'qa_verdict': verdict, 'qa_reasons': qa_reasons,
        'settings': {'epochs': args.epochs, 'lr': args.lr, 'min_lr': args.min_lr, 'anchor_l2': args.anchor_l2, 'grad_accum': args.grad_accum},
        'train_rows': len(train_rows), 'valid_rows': len(valid_rows), 'optimizer_steps': step,
        'val_before': val_before, 'val_after': best_er['val'],
        'epoch_reports': epoch_reports,
        'probes_T0': p_t0, 'probes_T02': p_t02, 'probes_T06': p_t06,
        'decoding_qa_valid': qa_valid, 'history': history,
        'elapsed_s': round(time.monotonic() - started, 1),
    }
    save_json(args.output_dir / 'sft_summary.json', summary)
    print(f'[v13.2-SFT/thinking] QA_GATE={verdict} selected_ep={best_ep} reasons={qa_reasons} SAVED -> {final_dir} (elapsed={summary["elapsed_s"]}s)', flush=True)


if __name__ == '__main__':
    main()
