"""v12.3 Anti-Overfitting / Anti-Forgetting Reference-KL + Anchor-L2 SFT Trainer for Thinking (from v12.2 64-thinking)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from harness.task_conditions import validate_task_handoff
from scripts.train_v13_dpo import (
    CLEAN_SKILLS,
    TOXIC_SUBSTRINGS,
    _parse_single_call,
    _stop_token_ids,
    completion_logprobs_fast,
    save_json,
)
from scripts.train_v13_thinking_sft import encode_sft_rows, evaluate_nll, extract_skill_from_payload
from training.reference_kl import anchored_completion_loss


from contextlib import contextmanager


@contextmanager
def _fast_eval_kv_cache(model):
    """Disable gradient checkpointing and enable KV cache during eval/generate (20x faster!)."""
    model.eval()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    base = getattr(model, 'base_model', model)
    for m in (model, base, getattr(base, 'model', None)):
        if m is not None and hasattr(m, 'config') and hasattr(m.config, 'use_cache'):
            m.config.use_cache = True
    try:
        yield
    finally:
        for m in (model, base, getattr(base, 'model', None)):
            if m is not None and hasattr(m, 'config') and hasattr(m.config, 'use_cache'):
                m.config.use_cache = False
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.enable_input_require_grads()
        except Exception:
            pass
        model.train()


def check_payload_clean(pl_raw: str) -> tuple[dict | None, str | None]:
    if not isinstance(pl_raw, str) or not pl_raw.strip():
        return None, 'empty_payload'
    low = pl_raw.lower()
    for tx in TOXIC_SUBSTRINGS:
        if tx in low:
            return None, f'toxic:{tx}'
    try:
        pl = json.loads(pl_raw)
    except Exception as e:
        return None, f'bad_json:{e}'
    if not isinstance(pl, dict):
        return None, 'payload_not_dict'
    try:
        validate_task_handoff(copy.deepcopy(pl), dimension=str(pl.get('dimension') or 'overworld'))
    except Exception as e:
        return None, f'handoff_invalid:{e}'
    return pl, None


def _make_obs(*, y=65, hp=20, food=20, is_day=True, inv=None, eq=None, blocks=None, hostiles=None, advs=None, dim='overworld'):
    st = {
        'dimension': dim,
        'position': {'x': 12.5, 'y': y, 'z': -24.5},
        'health': hp, 'food': food,
        'time': {'is_day': is_day, 'time_of_day': 3000 if is_day else 16000},
        'is_day': is_day, 'in_water': False, 'submerged': False,
        'inventory': inv or {},
        'equipment': eq or {'head': None, 'chest': None, 'legs': None, 'feet': None},
        'nearby_blocks': {'names': blocks or ['stone', 'dirt']},
        'nearby_entities': hostiles or [],
    }
    if advs is not None:
        st['completed_advancements'] = advs
    return json.dumps({'kind': 'observation', 'state': st}, ensure_ascii=False)


@torch.no_grad()
def run_13_behavioral_probes(model, tokenizer, tools: list[dict], sys_txt: str, device, *, temperature: float = 0.2, top_p: float = 0.9, seed: int = 20261204):
    stop_ids = _stop_token_ids(tokenizer)
    goal = (
        'Survive in this natural world, progress through wood, stone, and iron gear '
        '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
        'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
    )
    probes = [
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
            max_new_tokens=360, use_cache=True, eos_token_id=stop_ids, pad_token_id=stop_ids[0],
        )
        if temperature > 0.0:
            torch.manual_seed(seed + idx)
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)
        gen = model.generate(**gen_kwargs)
        out = tokenizer.decode(gen[0][len(pids):], skip_special_tokens=False)
        fn, params, err = _parse_single_call(out)
        ok = False; clean_ok = False; got_skill = 'none'; sg_short = ''; na_short = ''; detail = err or str(fn)
        if err is None and fn == 'switch_mode' and params.get('mode') == 'task':
            pl_raw = params.get('payload', '')
            pl, cerr = check_payload_clean(pl_raw)
            if cerr is None and isinstance(pl, dict):
                clean_ok = True; clean_count += 1
                sg_short = str(pl.get('subgoal') or '')[:95]
                na_short = str(pl.get('next_action') or '')[:95]
                combo = (sg_short + ' ' + na_short).lower()
                got_skill = extract_skill_from_payload(pl_raw)
                matched = [s for s in expected_skills if s in combo]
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
                detail = f'skill={got_skill} na={na_short}'
            else:
                detail = f'CLEAN_FAIL:{cerr}'
        results.append({
            'probe': pname, 'ok': ok, 'clean': clean_ok, 'got_skill': got_skill,
            'subgoal': sg_short, 'next_action': na_short, 'detail': detail,
        })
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
    passed = 0; sem_matched = 0; multi_tc = 0; failures = []; misses = []
    by_bucket = defaultdict(lambda: {'n': 0, 'fmt_ok': 0, 'sem_ok': 0})
    SURV = {'skill_escape_and_heal', 'skill_safe_camp'}
    for row in valid_rows:
        b = by_bucket[row['bucket']]; b['n'] += 1
        x = torch.tensor([row['prompt']], dtype=torch.long, device=device)
        gen = model.generate(input_ids=x, max_new_tokens=360, do_sample=False, use_cache=True, eos_token_id=stop_ids, pad_token_id=stop_ids[0])
        out_txt = tokenizer.decode(gen[0][len(row['prompt']):], skip_special_tokens=False)
        fn, params, err = _parse_single_call(out_txt)
        if err is not None:
            if len(re.findall(r'<function=', out_txt.split('<|im_end|>')[0])) > 1:
                multi_tc += 1
            failures.append({'id': row['decision_id'], 'err': err, 'out': out_txt[:140]})
            continue
        if fn != 'switch_mode' or params.get('mode') != 'task':
            failures.append({'id': row['decision_id'], 'err': f'bad_call:{fn}', 'out': out_txt[:140]})
            continue
        pl_raw = params.get('payload', '')
        _, cerr = check_payload_clean(pl_raw)
        if cerr is not None:
            failures.append({'id': row['decision_id'], 'err': cerr, 'out': pl_raw[:140]})
            continue
        passed += 1; b['fmt_ok'] += 1
        got_sk = extract_skill_from_payload(pl_raw)
        exp_sk = row['expected_skill']
        if got_sk == exp_sk or (got_sk in SURV and exp_sk in SURV):
            sem_matched += 1; b['sem_ok'] += 1
        else:
            misses.append({'id': row['decision_id'], 'bucket': row['bucket'], 'exp': exp_sk, 'got': got_sk})
    model.train()
    return {
        'checked': len(valid_rows), 'passed': passed,
        'format_pass_rate': round(passed / max(1, len(valid_rows)), 4),
        'sem_matched': sem_matched,
        'sem_match_rate': round(sem_matched / max(1, len(valid_rows)), 4),
        'multi_tool_calls': multi_tc, 'by_bucket': dict(by_bucket),
        'failures': failures[:6], 'misses': misses[:12],
    }


def _print_probe_report(tag: str, p02: dict, p06: dict, qa_val: dict, val_nll: dict):
    print(f'\n========== [{tag}] BEHAVIORAL QA REPORT ==========', flush=True)
    print(f'  val_nll={val_nll["nll_loss"]:.5f} by_phase={val_nll["by_bucket"]}', flush=True)
    print(f'  valid_decode: fmt={qa_val["passed"]}/{qa_val["checked"]} ({qa_val["format_pass_rate"]:.3f}) sem={qa_val["sem_matched"]}/{qa_val["checked"]} ({qa_val["sem_match_rate"]:.3f}) multi_tc={qa_val["multi_tool_calls"]}', flush=True)
    print(f'  valid_by_phase={qa_val["by_bucket"]}', flush=True)
    if qa_val['misses']:
        print(f'  valid_misses: {qa_val["misses"][:6]}', flush=True)
    print(f'  probes_T02={p02["passed"]}/{p02["total"]} (clean={p02["clean"]}/{p02["total"]})  probes_T06={p06["passed"]}/{p06["total"]} (clean={p06["clean"]}/{p06["total"]})', flush=True)
    for r in p02['results']:
        mark = 'PASS' if r['ok'] else 'FAIL'
        print(f'    [{mark}] {r["probe"]:30s} -> {r["detail"][:110]}', flush=True)


def _score_candidate(p02: dict, p06: dict, qa_val: dict) -> tuple:
    r02 = {r['probe']: r['ok'] for r in p02['results']}
    portal_ok = int(bool(r02.get('07_nether_portal_ready')))
    anti_rush_ok = int(bool(r02.get('10_boots_no_dpick_no_portal')) and bool(r02.get('11_post_death_empty_inv')) and bool(r02.get('13_3dia_no_boots_strict')))
    early_ok = int(bool(r02.get('01_wood_fresh')) and bool(r02.get('02_stone_from_wood')) and bool(r02.get('03_iron_from_stone')) and bool(r02.get('04_diamond_boots_first')))
    clean_all = int(p02['clean'] == p02['total'] and p06['clean'] == p06['total'] and qa_val['format_pass_rate'] >= 0.96)
    return (clean_all, early_ok, anti_rush_ok, portal_ok, p02['passed'] + p06['passed'], qa_val['sem_match_rate'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--init-adapter', type=Path, required=True)
    ap.add_argument('--train-jsonl', type=Path, required=True)
    ap.add_argument('--valid-jsonl', type=Path, required=True)
    ap.add_argument('--tools-json', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=6.5e-6)
    ap.add_argument('--min-lr', type=float, default=1.0e-6)
    ap.add_argument('--reference-kl', type=float, default=0.35)
    ap.add_argument('--anchor-l2', type=float, default=0.05)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=13312)
    ap.add_argument('--seed', type=int, default=20261204)
    ap.add_argument('--wise-alphas', default='0.50,0.70,0.85')
    ap.add_argument('--reference-adapter', type=Path, default=None, help='Frozen v12.2 anchor adapter for Reference-KL & Anchor-L2 (defaults to --init-adapter)')
    ap.add_argument('--skip-inline-decode', action='store_true', help='Skip slow HF eager generate; save epoch & WiSE-FT adapters for fast vLLM Multi-LoRA QA')
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device('cuda:0')

    tools_all = json.loads(args.tools_json.read_text())
    tools = tools_all['thinking'] if isinstance(tools_all, dict) else tools_all
    tr_raw = [json.loads(l) for l in args.train_jsonl.read_text().splitlines() if l.strip()]
    va_raw = [json.loads(l) for l in args.valid_jsonl.read_text().splitlines() if l.strip()]
    sys_txt = tr_raw[0]['prompt'][0]['content']

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
    train_rows, tr_skip = encode_sft_rows(tr_raw, tokenizer, tools, args.max_tokens)
    valid_rows, va_skip = encode_sft_rows(va_raw, tokenizer, tools, args.max_tokens)
    assert train_rows and valid_rows
    assert not ({r['source_sha256'] for r in train_rows} & {r['source_sha256'] for r in valid_rows}), 'Trajectory overlap!'
    print(f'[v12.3-KL-SFT] encoded train={len(train_rows)} (skip={tr_skip}) valid={len(valid_rows)} (skip={va_skip})', flush=True)

    base = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir), torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if args.reference_adapter is not None and args.reference_adapter != args.init_adapter:
        from safetensors.torch import load_file as _st_load
        ref_st = _st_load(str(args.reference_adapter / 'adapter_model.safetensors'), device=str(device))
        init_weights = {}
        for n, p in named_trainable:
            k = n.replace('.default.', '.')
            if k in ref_st:
                init_weights[n] = ref_st[k].to(device=device, dtype=p.dtype).clone()
            elif n in ref_st:
                init_weights[n] = ref_st[n].to(device=device, dtype=p.dtype).clone()
            else:
                init_weights[n] = p.detach().clone()
        print(f'[v12.3-KL-SFT] Loaded frozen reference anchor weights from {args.reference_adapter} ({len(init_weights)} tensors)', flush=True)
    else:
        init_weights = {n: p.detach().clone() for n, p in named_trainable}

    def _run_full_qa(tag_name):
        t_q = time.time()
        with _fast_eval_kv_cache(model):
            v_nll = evaluate_nll(model, valid_rows, device)
            print(f'[{tag_name}] val_nll={v_nll["nll_loss"]:.5f} by_phase={v_nll["by_bucket"]} ({time.time()-t_q:.1f}s)', flush=True)
            if args.skip_inline_decode:
                empty_p = {'temperature': 0.0, 'passed': 0, 'clean': 0, 'total': 0, 'pass_rate': 0.0, 'results': []}
                empty_v = {'checked': 0, 'passed': 0, 'format_pass_rate': 0.0, 'sem_matched': 0, 'sem_match_rate': 0.0, 'multi_tool_calls': 0, 'by_bucket': {}, 'failures': [], 'misses': []}
                return v_nll, empty_p, empty_p, empty_v
            p02 = run_13_behavioral_probes(model, tokenizer, tools, sys_txt, device, temperature=0.2, seed=args.seed)
            print(f'[{tag_name}] probes_T02={p02["passed"]}/{p02["total"]} clean={p02["clean"]} ({time.time()-t_q:.1f}s)', flush=True)
            p06 = run_13_behavioral_probes(model, tokenizer, tools, sys_txt, device, temperature=0.6, seed=args.seed + 100)
            print(f'[{tag_name}] probes_T06={p06["passed"]}/{p06["total"]} clean={p06["clean"]} ({time.time()-t_q:.1f}s)', flush=True)
            qa_v = decoding_qa_valid_semantic(model, tokenizer, valid_rows, device)
            print(f'[{tag_name}] valid_decode fmt={qa_v["passed"]}/{qa_v["checked"]} sem={qa_v["sem_matched"]}/{qa_v["checked"]} ({time.time()-t_q:.1f}s)', flush=True)
        return v_nll, p02, p06, qa_v

    t0_all = time.time()
    val_0, p02_0, p06_0, qa_0 = _run_full_qa('EP0_v12.2')
    _print_probe_report('EPOCH 0 BASELINE (v12.2)', p02_0, p06_0, qa_0, val_0)
    ep0_rep = {'epoch': 0, 'val': val_0, 'probes_T02': p02_0, 'probes_T06': p06_0, 'decoding_qa_valid': qa_0}
    save_json(args.output_dir / 'qa-epoch-0.json', ep0_rep)

    params = [p for _, p in named_trainable]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(len(train_rows) / args.grad_accum) * args.epochs
    step = 0
    epoch_reports = []
    best_ep_score = _score_candidate(p02_0, p06_0, qa_0)
    best_ep_weights = {n: p.detach().clone() for n, p in named_trainable}
    best_ep_idx = 0

    for ep in range(1, args.epochs + 1):
        order = list(train_rows)
        random.Random(args.seed + ep).shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        acc_nll, acc_kl = [], []
        for idx, row in enumerate(order, 1):
            cur_step = step + 1
            prog = min(1.0, (cur_step - 1) / max(1, total_steps - 1))
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg['lr'] = lr

            if args.reference_kl > 0.0:
                loss_i, nll_v, kl_v = anchored_completion_loss(
                    model, row['prompt'], row['completion'], device,
                    named_trainable, init_weights, args.reference_kl,
                )
            else:
                lp = completion_logprobs_fast(model, row['prompt'], row['completion'], device)
                loss_i = -lp.mean()
                nll_v, kl_v = float(loss_i.detach()), 0.0

            (loss_i / args.grad_accum).backward()
            acc_nll.append(float(nll_v)); acc_kl.append(float(kl_v))

            if idx % args.grad_accum == 0 or idx == len(order):
                if args.anchor_l2 > 0.0:
                    reg = torch.zeros((), device=device, dtype=torch.float32)
                    for n, p in named_trainable:
                        reg = reg + (p.float() - init_weights[n].float()).pow(2).sum()
                    (0.5 * args.anchor_l2 * reg).backward()
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                l2_drift = math.sqrt(sum(float((p.detach().float() - init_weights[n].float()).pow(2).sum()) for n, p in named_trainable))
                rec = {
                    'epoch': ep, 'step': step, 'total_steps': total_steps, 'lr': lr,
                    'nll_loss': round(sum(acc_nll) / len(acc_nll), 5),
                    'reference_kl': round(sum(acc_kl) / len(acc_kl), 5),
                    'lora_l2_drift': round(l2_drift, 5), 'grad_norm': round(gn, 4),
                    'elapsed_s': round(time.time() - t0_all, 1),
                }
                save_json(args.output_dir / 'train-progress.json', rec)
                if step % 4 == 0 or idx == len(order):
                    print(
                        f'[v12.3-KL-SFT] ep={ep} step={step}/{total_steps} lr={lr:.2e} '
                        f'nll={rec["nll_loss"]:.4f} kl={rec["reference_kl"]:.5f} '
                        f'l2={rec["lora_l2_drift"]:.4f} gn={rec["grad_norm"]:.3f} dt={rec["elapsed_s"]:.0f}s',
                        flush=True,
                    )
                acc_nll, acc_kl = [], []

        ep_dir = args.output_dir / f'adapter-epoch-{ep}'
        model.save_pretrained(str(ep_dir))
        tokenizer.save_pretrained(str(ep_dir))
        val_ep, p02_ep, p06_ep, qa_ep = _run_full_qa(f'EP{ep}')
        _print_probe_report(f'EPOCH {ep}', p02_ep, p06_ep, qa_ep, val_ep)
        er = {'epoch': ep, 'val': val_ep, 'probes_T02': p02_ep, 'probes_T06': p06_ep, 'decoding_qa_valid': qa_ep}
        save_json(args.output_dir / f'qa-epoch-{ep}.json', er)
        epoch_reports.append(er)

        if args.skip_inline_decode:
            best_ep_weights = {n: p.detach().clone() for n, p in named_trainable}
            best_ep_idx = ep
        else:
            sc = _score_candidate(p02_ep, p06_ep, qa_ep)
            if sc >= best_ep_score:
                best_ep_score = sc
                best_ep_weights = {n: p.detach().clone() for n, p in named_trainable}
                best_ep_idx = ep

    print(f'\n[v12.3-KL-SFT] Running WiSE-FT sweep around best_epoch={best_ep_idx}...', flush=True)
    ft_weights = best_ep_weights
    alphas = [float(x) for x in args.wise_alphas.split(',') if x.strip()]
    wise_reports = []
    best_wise_score = _score_candidate(p02_0, p06_0, qa_0)
    best_wise_alpha = 0.0
    best_wise_weights = {n: init_weights[n].clone() for n, _ in named_trainable}

    for alpha in alphas:
        with torch.no_grad():
            for n, p in named_trainable:
                p.copy_((1.0 - alpha) * init_weights[n] + alpha * ft_weights[n])
        w_dir = args.output_dir / f'wise-a{int(round(alpha * 100)):03d}'
        model.save_pretrained(str(w_dir))
        tokenizer.save_pretrained(str(w_dir))
        val_a, p02_a, p06_a, qa_a = _run_full_qa(f'WiSE_{alpha:.2f}')
        _print_probe_report(f'WiSE-FT alpha={alpha:.2f}', p02_a, p06_a, qa_a, val_a)
        wrep = {'alpha': alpha, 'val': val_a, 'probes_T02': p02_a, 'probes_T06': p06_a, 'decoding_qa_valid': qa_a}
        wise_reports.append(wrep)
        sc = _score_candidate(p02_a, p06_a, qa_a)
        if sc >= best_wise_score:
            best_wise_score = sc
            best_wise_alpha = alpha
            best_wise_weights = {n: p.detach().clone() for n, p in named_trainable}

    with torch.no_grad():
        for n, p in named_trainable:
            p.copy_(best_wise_weights[n])
    best_dir = args.output_dir / 'best-adapter'
    model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    summary = {
        'role': 'thinking',
        'method': 'v12.3_reference_kl_anchor_l2_wise_ft',
        'init_adapter': str(args.init_adapter),
        'best_epoch': best_ep_idx,
        'best_wise_alpha': best_wise_alpha,
        'best_adapter_dir': str(best_dir),
        'settings': {
            'epochs': args.epochs, 'lr': args.lr, 'min_lr': args.min_lr,
            'reference_kl': args.reference_kl, 'anchor_l2': args.anchor_l2, 'grad_accum': args.grad_accum,
        },
        'train_rows': len(train_rows), 'valid_rows': len(valid_rows),
        'epoch_0': ep0_rep,
        'epoch_reports': epoch_reports,
        'wise_reports': wise_reports,
        'elapsed_s': round(time.time() - t0_all, 1),
    }
    save_json(args.output_dir / 'sft_summary.json', summary)
    print(f'\n[v12.3-KL-SFT] COMPLETE! best_epoch={best_ep_idx} best_wise_alpha={best_wise_alpha} elapsed={summary["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
