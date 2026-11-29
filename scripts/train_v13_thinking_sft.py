"""Anti-Forgetting Anchor-Regularized Continuation SFT for v13 Thinking (from v12-ppo/64-thinking).

Why Anchor-SFT instead of weak-NLL DPO for Thinking:
- Empirical finding from v13-DPO/thinking: DPO (beta=0.8, nll_alpha=0.18, lr=2e-6) shifted rejected logprobs by -0.675
  while moving chosen logprobs on brand-new skill_build_nether_portal by only +0.030 (probes stayed 6/9 -> 6/9).
- To teach a brand-new skill name (skill_build_nether_portal) and fix post-pickaxe_exhausted -> skill_smelt_iron_gear
  without ANY negative-gradient format collapse (multi-switch_mode), we continue from 64-thinking with:
  1. 100% validate_task_handoff()-verified multi-phase balanced replay (wood/stone/iron/diamond/dpick/portal/survival).
  2. Explicit L2 anchor penalty toward init_adapter (64-thinking) weights to prevent forgetting.
  3. Per-epoch validation NLL + 9-scenario live progression probes + full 20-row held-out greedy decoding QA
     measuring BOTH format_pass_rate (0 multi_tc, 0 fake skills) AND exact skill_match_rate!
"""
import argparse
import copy
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/workspace/aimc-v9')
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from harness.task_conditions import validate_task_handoff
from scripts.train_hybrid_sft import load_tools_for_mode, normalize_messages
from scripts.train_v13_dpo import (
    CLEAN_SKILLS,
    TOXIC_SUBSTRINGS,
    _parse_single_call,
    _stop_token_ids,
    completion_logprobs_fast,
    run_live_progression_probes,
    save_json,
)


def extract_skill_from_payload(payload_str: str) -> str:
    low = payload_str.lower()
    try:
        pl = json.loads(payload_str)
        sg = (str(pl.get('subgoal') or '') + ' ' + str(pl.get('next_action') or '')).lower()
    except Exception:
        sg = low
    for s in (
        'skill_build_nether_portal',
        'skill_mine_diamond_boots',
        'skill_smelt_iron_gear',
        'skill_stone_age',
        'skill_gather_wood_and_tools',
        'skill_escape_and_heal',
        'skill_safe_camp',
        'skill_hunt_food',
    ):
        if s in sg:
            return s
    return 'other'


def encode_sft_rows(rows: list[dict], tokenizer, tools: list[dict], max_tokens: int):
    encoded = []
    skipped = 0
    for row in rows:
        prompt = normalize_messages(row['prompt'])
        prompt_text = tokenizer.apply_chat_template(
            prompt, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        comp_msgs = normalize_messages(row['chosen'])
        full_text = tokenizer.apply_chat_template(
            prompt + comp_msgs, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        if not full_text.startswith(prompt_text):
            skipped += 1
            continue
        comp_text = full_text[len(prompt_text):]
        think_prefix = '<think>\n\n</think>\n\n'
        if comp_text.startswith(think_prefix):
            p_text = prompt_text + think_prefix
            comp_text = comp_text[len(think_prefix):]
        else:
            p_text = prompt_text
        p_ids = tokenizer.encode(p_text, add_special_tokens=False)
        c_ids = tokenizer.encode(comp_text, add_special_tokens=False)
        if not c_ids or len(p_ids) + len(c_ids) > max_tokens:
            skipped += 1
            continue
        pl_raw = row['chosen'][0]['tool_calls'][0]['function']['arguments']['payload']
        expected_skill = extract_skill_from_payload(pl_raw)
        encoded.append({
            'decision_id': row['decision_id'],
            'source_sha256': row['source_sha256'],
            'bucket': row.get('bucket', 'unknown'),
            'category': row.get('category', 'unknown'),
            'expected_skill': expected_skill,
            'prompt': p_ids,
            'completion': c_ids,
        })
    return encoded, skipped


@torch.no_grad()
def evaluate_nll(model, rows: list[dict], device):
    model.eval()
    by_b = defaultdict(list)
    all_nll = []
    for row in rows:
        lp = completion_logprobs_fast(model, row['prompt'], row['completion'], device)
        nll = float(-lp.mean())
        all_nll.append(nll)
        by_b[row['bucket']].append(nll)
    model.train()
    return {
        'pairs': len(all_nll),
        'nll_loss': round(sum(all_nll) / max(1, len(all_nll)), 5),
        'by_bucket': {k: round(sum(v) / len(v), 5) for k, v in sorted(by_b.items())},
    }


@torch.no_grad()
def decoding_qa_thinking(model, tokenizer, valid_rows: list[dict], device):
    model.eval()
    stop_ids = _stop_token_ids(tokenizer)
    passed = 0
    skill_matched = 0
    multi_tc = 0
    failures = []
    by_bucket = defaultdict(lambda: {'n': 0, 'fmt_ok': 0, 'skill_ok': 0})
    for row in valid_rows:
        b = by_bucket[row['bucket']]
        b['n'] += 1
        x = torch.tensor([row['prompt']], dtype=torch.long, device=device)
        gen = model.generate(
            input_ids=x, max_new_tokens=512, do_sample=False,
            eos_token_id=stop_ids, pad_token_id=stop_ids[0],
        )
        out_txt = tokenizer.decode(gen[0][len(row['prompt']):], skip_special_tokens=False)
        fn, params, err = _parse_single_call(out_txt)
        if err is not None:
            if len(re.findall(r'<function=', out_txt.split('<|im_end|>')[0])) > 1:
                multi_tc += 1
            failures.append({'id': row['decision_id'], 'err': err, 'out': out_txt[:180]})
            continue
        if fn != 'switch_mode' or params.get('mode') != 'task':
            failures.append({'id': row['decision_id'], 'err': f'bad call {fn}({params.get("mode")})', 'out': out_txt[:180]})
            continue
        try:
            pl_raw = params.get('payload', '')
            pl = json.loads(pl_raw)
            validate_task_handoff(copy.deepcopy(pl), dimension='overworld')
            low = pl_raw.lower()
            if any(t in low for t in TOXIC_SUBSTRINGS):
                raise ValueError('toxic substring')
            fakes = [s for s in re.findall(r'\bskill_[a-z0-9_]+\b', low) if s not in CLEAN_SKILLS]
            if fakes:
                raise ValueError(f'fake skill {fakes}')
            passed += 1
            b['fmt_ok'] += 1
            got_skill = extract_skill_from_payload(pl_raw)
            if got_skill == row['expected_skill']:
                skill_matched += 1
                b['skill_ok'] += 1
        except Exception as e:
            failures.append({'id': row['decision_id'], 'err': f'handoff invalid: {e}', 'out': out_txt[:180]})
    model.train()
    return {
        'checked': len(valid_rows),
        'passed': passed,
        'format_pass_rate': round(passed / max(1, len(valid_rows)), 4),
        'skill_matched': skill_matched,
        'skill_match_rate': round(skill_matched / max(1, len(valid_rows)), 4),
        'multi_tool_calls': multi_tc,
        'by_bucket': dict(by_bucket),
        'failures': failures[:6],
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
    ap.add_argument('--lr', type=float, default=1.5e-5)
    ap.add_argument('--min-lr', type=float, default=1.5e-6)
    ap.add_argument('--anchor-l2', type=float, default=0.05)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=13312)
    ap.add_argument('--seed', type=int, default=20261129)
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
    print(f'[v13-SFT/thinking] encoded train={len(train_rows)} (skip={tr_skip}) skills={dict(Counter(r["expected_skill"] for r in train_rows))}', flush=True)
    print(f'[v13-SFT/thinking] encoded valid={len(valid_rows)} (skip={va_skip}) skills={dict(Counter(r["expected_skill"] for r in valid_rows))}', flush=True)

    base = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa',
    )
    base.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)

    # Snapshot init LoRA weights for anti-forgetting anchor regularization
    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    init_weights = {n: p.detach().float().clone() for n, p in named_trainable}
    params = [p for _, p in named_trainable]

    val_before = evaluate_nll(model, valid_rows, device)
    print(f'[v13-SFT/thinking] val_before: {json.dumps(val_before)} elapsed={time.monotonic()-started:.0f}s', flush=True)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    steps_per_ep = (len(train_rows) + args.grad_accum - 1) // args.grad_accum
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(4, max(1, total_steps // 10))
    step = 0
    history = []
    ep_reports = []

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

            # Anchor L2 penalty toward init_adapter (64-thinking)
            anchor_val = 0.0
            if args.anchor_l2 > 0.0:
                reg = torch.zeros((), device=device, dtype=torch.float32)
                for n, p in named_trainable:
                    diff = p.float() - init_weights[n]
                    reg = reg + (diff * diff).sum()
                anchor_loss = 0.5 * args.anchor_l2 * reg
                anchor_loss.backward()
                anchor_val = float(reg.detach().sqrt())
                del reg, anchor_loss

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
            if step % 5 == 0 or step == ep * steps_per_ep or step == total_steps:
                print(
                    f'[v13-SFT/thinking] ep={ep}/{args.epochs} step={step}/{total_steps} '
                    f'nll={rec["nll_loss"]:.4f} l2_drift={rec["lora_l2_drift"]:.4f} '
                    f'lr={cur_lr:.2e} grad={grad_norm:.3f} elapsed={rec["elapsed_s"]}s',
                    flush=True,
                )

        # End-of-epoch checkpoint + live probes QA!
        val_ep = evaluate_nll(model, valid_rows, device)
        probes_ep = run_live_progression_probes(model, tokenizer, 'thinking', tools, device)
        ep_dir = args.output_dir / f'checkpoint_ep{ep}' / 'adapter'
        ep_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ep_dir))
        tokenizer.save_pretrained(str(ep_dir))
        print(f'[v13-SFT/thinking] EPOCH {ep} QA: val={json.dumps(val_ep)} probes={probes_ep["passed"]}/{probes_ep["total"]}', flush=True)
        print(f'[v13-SFT/thinking] EPOCH {ep} probes: {json.dumps(probes_ep["results"])}', flush=True)
        ep_reports.append({'epoch': ep, 'val': val_ep, 'probes': probes_ep, 'adapter': str(ep_dir)})

    # Full held-out 20-row greedy decoding QA on final model (and select best epoch if ep1 was better on probes!)
    best_ep = max(ep_reports, key=lambda r: (r['probes']['passed'], -r['val']['nll_loss']))
    if best_ep['epoch'] != args.epochs:
        print(f'[v13-SFT/thinking] Selecting earlier epoch {best_ep["epoch"]} (probes {best_ep["probes"]["passed"]}/{best_ep["probes"]["total"]}) for final decoding QA', flush=True)
        del model
        torch.cuda.empty_cache()
        model = PeftModel.from_pretrained(base, best_ep['adapter'], is_trainable=False)

    qa_after = decoding_qa_thinking(model, tokenizer, valid_rows, device)
    print(f'[v13-SFT/thinking] decoding_qa_after: fmt={qa_after["format_pass_rate"]} skill_match={qa_after["skill_match_rate"]} ({qa_after["skill_matched"]}/{qa_after["checked"]}) multi_tc={qa_after["multi_tool_calls"]} by_bucket={json.dumps(qa_after["by_bucket"])} failures={qa_after["failures"]}', flush=True)

    # Hard QA Gate
    probes_final = best_ep['probes']
    probe_map = {r['probe']: r['ok'] for r in probes_final['results']}
    qa_reasons = []
    if qa_after['multi_tool_calls'] > 0:
        qa_reasons.append(f'multi_tool_calls:{qa_after["multi_tool_calls"]}')
    if qa_after['format_pass_rate'] < 0.95:
        qa_reasons.append(f'low_format_pass_rate:{qa_after["format_pass_rate"]}')
    if qa_after['skill_match_rate'] < 0.75:
        qa_reasons.append(f'low_skill_match_rate:{qa_after["skill_match_rate"]}')
    if probes_final['passed'] < 8:
        qa_reasons.append(f'probes_below_8_of_9:{probes_final["passed"]}/9')
    for must_probe in ('1_wood', '2_stone', '3_iron', '5_post_exhausted_iron', '6_post_boots_dpick', '7_nether_portal', '8_night_low_hp', '9_low_food_no_fake'):
        if not probe_map.get(must_probe):
            qa_reasons.append(f'failed_critical_probe:{must_probe}')
    verdict = 'PASS' if not qa_reasons else 'FAIL'

    final_dir = args.output_dir / 'adapter'
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    summary = {
        'role': 'thinking', 'method': 'anchor_replay_sft',
        'init_adapter': str(args.init_adapter), 'selected_epoch': best_ep['epoch'],
        'qa_verdict': verdict, 'qa_reasons': qa_reasons,
        'settings': {'epochs': args.epochs, 'lr': args.lr, 'min_lr': args.min_lr, 'anchor_l2': args.anchor_l2, 'grad_accum': args.grad_accum},
        'train_rows': len(train_rows), 'valid_rows': len(valid_rows), 'optimizer_steps': step,
        'val_before': val_before, 'epoch_reports': ep_reports, 'decoding_qa_after': qa_after,
        'history': history, 'elapsed_s': round(time.monotonic() - started, 1),
    }
    save_json(args.output_dir / 'sft_summary.json', summary)
    print(f'[v13-SFT/thinking] QA_GATE={verdict} reasons={qa_reasons} selected_ep={best_ep["epoch"]} SAVED -> {final_dir} (elapsed={summary["elapsed_s"]}s)', flush=True)


if __name__ == '__main__':
    main()
