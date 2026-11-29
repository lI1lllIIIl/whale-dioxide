"""Anti-forgetting v12.1 Task continuation DPO+NLL trainer (continuing from v12-ppo 65-task).

Extends train_v11_dpo.py with:
- Exact single-graph DPO + NLL (RPO) initialized from any champion LoRA adapter (actor + frozen reference).
- Per-bucket validation tracking (A_turn1_anti_idle, B_protected_switch, C_smart_recovery, D_anti_forgetting)
  so we verify Turn-1 anti-idle improves WITHOUT breaking Turn-2+ protected switch_mode handoffs.
- Full-validation greedy decoding behavioral QA BEFORE & AFTER training (format + tool match per bucket).
"""
import argparse
import copy
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path('/workspace/aimc-v9')
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from scripts.train_hybrid_sft import load_tools_for_mode, normalize_messages

CLEAN_SKILLS = {
    'skill_gather_wood_and_tools',
    'skill_stone_age',
    'skill_smelt_iron_gear',
    'skill_mine_diamond_boots',
    'skill_safe_camp',
    'skill_escape_and_heal',
    'skill_hunt_food',
    'skill_build_nether_portal',
}


def save_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def completion_logprobs_fast(model, prompt_ids: list[int], completion_ids: list[int], device) -> torch.Tensor:
    full_ids = prompt_ids + completion_ids
    keep = len(completion_ids) + 1
    x = torch.tensor([full_ids], dtype=torch.long, device=device)
    out = model(input_ids=x, use_cache=False, logits_to_keep=keep)
    shift_logits = out.logits[:, :-1, :].float()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    targets = torch.tensor([completion_ids], dtype=torch.long, device=device)
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).squeeze(0)


def encode_dpo_rows(rows: list[dict], tokenizer, tools: list[dict], max_tokens: int):
    encoded = []
    skipped = 0
    for row in rows:
        prompt = normalize_messages(row['prompt'])
        prompt_text = tokenizer.apply_chat_template(
            prompt, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        ch_fn = row['chosen'][0]['tool_calls'][0]['function']['name']
        rj_fn = row['rejected'][0]['tool_calls'][0]['function']['name']
        item = {
            'decision_id': row['decision_id'],
            'source_sha256': row['source_sha256'],
            'bucket': row.get('bucket', 'unknown'),
            'category': row.get('category', 'unknown'),
            'chosen_tool': ch_fn,
            'rejected_tool': rj_fn,
            'prompt': prompt_ids,
            'prompt_text': prompt_text,
        }
        ok = True
        for label in ('chosen', 'rejected'):
            comp_msgs = normalize_messages(row[label])
            full_text = tokenizer.apply_chat_template(
                prompt + comp_msgs, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False,
            )
            if not full_text.startswith(prompt_text):
                ok = False
                break
            comp_text = full_text[len(prompt_text):]
            think_prefix = '<think>\n\n</think>\n\n'
            if comp_text.startswith(think_prefix):
                prompt_with_tp = prompt_text + think_prefix
                comp_text = comp_text[len(think_prefix):]
                p_ids = tokenizer.encode(prompt_with_tp, add_special_tokens=False)
            else:
                p_ids = prompt_ids
            c_ids = tokenizer.encode(comp_text, add_special_tokens=False)
            if not c_ids or len(p_ids) + len(c_ids) > max_tokens:
                ok = False
                break
            item[f'{label}_prompt'] = p_ids
            item[label] = c_ids
        if ok:
            encoded.append(item)
        else:
            skipped += 1
    return encoded, skipped


def dpo_pair_backward(model, row, ref, *, beta: float, nll_alpha: float, length_norm: bool, divisor: int, device):
    def score_tensor(p_ids, c_ids):
        tok_lp = completion_logprobs_fast(model, p_ids, c_ids, device)
        return (tok_lp.mean() if length_norm else tok_lp.sum()), tok_lp.mean()

    with torch.no_grad():
        rej_score, _ = score_tensor(row['rejected_prompt'], row['rejected'])

    ch_score, ch_mean_lp = score_tensor(row['chosen_prompt'], row['chosen'])
    margin = (ch_score.detach() - rej_score) - (ref['chosen'] - ref['rejected'])
    dpo_loss = -F.logsigmoid(beta * margin)
    nll_loss = -ch_mean_lp.detach()
    coeff = (-beta * torch.sigmoid(-beta * margin)).detach() / divisor
    total_chosen_obj = coeff * ch_score + (nll_alpha / divisor) * (-ch_mean_lp)
    total_chosen_obj.backward()
    del ch_score, ch_mean_lp, total_chosen_obj

    rej_score_grad, _ = score_tensor(row['rejected_prompt'], row['rejected'])
    (-coeff * rej_score_grad).backward()
    del rej_score_grad

    return {
        'dpo_loss': float(dpo_loss),
        'nll_loss': float(nll_loss),
        'total_loss': float(dpo_loss + nll_alpha * nll_loss),
        'margin': float(beta * margin),
    }


def _agg_measures(measures):
    n = max(1, len(measures))
    return {
        'pairs': len(measures),
        'loss': round(sum(m['loss'] for m in measures) / n, 5),
        'dpo_loss': round(sum(m['dpo_loss'] for m in measures) / n, 5),
        'nll_loss': round(sum(m['nll_loss'] for m in measures) / n, 5),
        'preference_accuracy': round(sum(m['raw_logprob_margin'] > 0 for m in measures) / n, 4),
        'positive_reference_relative_margin': round(sum(m['reference_relative_margin'] > 0 for m in measures) / n, 4),
        'mean_chosen_logprob_delta': round(sum(m['chosen_logprob_delta'] for m in measures) / n, 5),
        'mean_rejected_logprob_delta': round(sum(m['rejected_logprob_delta'] for m in measures) / n, 5),
    }


@torch.no_grad()
def evaluate_dpo(model, rows, references, *, beta: float, nll_alpha: float, length_norm: bool, device):
    model.eval()
    measures = []
    by_bucket = defaultdict(list)
    for row in rows:
        ch_tok = completion_logprobs_fast(model, row['chosen_prompt'], row['chosen'], device)
        rj_tok = completion_logprobs_fast(model, row['rejected_prompt'], row['rejected'], device)
        ch = float(ch_tok.mean() if length_norm else ch_tok.sum())
        rj = float(rj_tok.mean() if length_norm else rj_tok.sum())
        nll = float(-ch_tok.mean())
        ref = references[row['decision_id']]
        rel_margin = (ch - rj) - (ref['chosen'] - ref['rejected'])
        dpo_loss = float(-F.logsigmoid(torch.tensor(beta * rel_margin)))
        m = {
            'decision_id': row['decision_id'],
            'bucket': row['bucket'],
            'dpo_loss': dpo_loss,
            'nll_loss': nll,
            'loss': dpo_loss + nll_alpha * nll,
            'raw_logprob_margin': ch - rj,
            'reference_relative_margin': beta * rel_margin,
            'chosen_logprob_delta': ch - ref['chosen'],
            'rejected_logprob_delta': rj - ref['rejected'],
        }
        measures.append(m)
        by_bucket[row['bucket']].append(m)
    model.train()
    res = _agg_measures(measures)
    res['by_bucket'] = {k: _agg_measures(v) for k, v in sorted(by_bucket.items())}
    return res


@torch.no_grad()
def behavioral_decoding_qa(model, tokenizer, valid_rows: list[dict], tools_bundle_path: Path, device):
    """Run real greedy decoding on ALL validation rows and report format + behavioral metrics per bucket."""
    model.eval()
    bundle = json.loads(tools_bundle_path.read_text())
    allowed_task_props = {
        t['name']: set(((t.get('parameters') or {}).get('properties') or {}).keys())
        for t in bundle['task_tools']
    }
    fmt_passed = 0
    failures = []
    by_bucket = defaultdict(lambda: {'n': 0, 'fmt_ok': 0, 'chose_expected': 0, 'chose_rejected': 0, 'chose_switch': 0, 'chose_skill': 0})
    details = []
    for row in valid_rows:
        b = by_bucket[row['bucket']]
        b['n'] += 1
        x = torch.tensor([row['chosen_prompt']], dtype=torch.long, device=device)
        gen = model.generate(input_ids=x, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        out_txt = tokenizer.decode(gen[0][len(row['chosen_prompt']):], skip_special_tokens=False)
        fn_matches = re.findall(r'<function=([^>]+)>', out_txt)
        if len(fn_matches) != 1:
            failures.append({'id': row['decision_id'], 'err': f'expected 1 tool call, got {fn_matches}', 'out': out_txt[:180]})
            continue
        fn = fn_matches[0].strip()
        params = {k.strip(): v.strip() for k, v in re.findall(r'<parameter=([^>]+)>\s*(.*?)\s*</parameter>', out_txt, flags=re.S)}
        if fn not in CLEAN_SKILLS and fn != 'switch_mode':
            failures.append({'id': row['decision_id'], 'err': f'disallowed raw tool {fn}', 'out': out_txt[:180]})
            continue
        allowed = allowed_task_props.get(fn)
        if allowed is not None and not all(k in allowed for k in params.keys()):
            failures.append({'id': row['decision_id'], 'err': f'invalid args {list(params.keys())} for {fn}', 'out': out_txt[:180]})
            continue
        fmt_passed += 1
        b['fmt_ok'] += 1
        if fn == 'switch_mode':
            b['chose_switch'] += 1
        elif fn in CLEAN_SKILLS:
            b['chose_skill'] += 1
        if fn == row['chosen_tool']:
            b['chose_expected'] += 1
        if fn == row['rejected_tool']:
            b['chose_rejected'] += 1
        details.append({
            'id': row['decision_id'], 'bucket': row['bucket'], 'cat': row['category'],
            'gen': fn, 'expected': row['chosen_tool'], 'rejected': row['rejected_tool'],
        })
    model.train()
    return {
        'checked': len(valid_rows),
        'format_passed': fmt_passed,
        'format_pass_rate': round(fmt_passed / max(1, len(valid_rows)), 4),
        'by_bucket': dict(by_bucket),
        'failures': failures[:8],
        'samples': details,
    }


def self_test():
    torch.manual_seed(0)
    w = torch.randn(4, 10, requires_grad=True)
    ch_ids, rj_ids = [1, 2, 3], [4, 5]
    ref_c, ref_r, beta, alpha = -2.1, -2.3, 0.8, 0.12
    lp = F.log_softmax(w, dim=-1)
    ch_m, rj_m = lp[0, ch_ids].mean(), lp[0, rj_ids].mean()
    direct_loss = -F.logsigmoid(beta * ((ch_m - rj_m) - (ref_c - ref_r))) + alpha * (-ch_m)
    direct_grad = torch.autograd.grad(direct_loss, w)[0]

    w2 = w.detach().clone().requires_grad_(True)
    with torch.no_grad():
        rj_det = F.log_softmax(w2, dim=-1)[0, rj_ids].mean()
    ch_g = F.log_softmax(w2, dim=-1)[0, ch_ids].mean()
    margin = (ch_g.detach() - rj_det) - (ref_c - ref_r)
    coeff = (-beta * torch.sigmoid(-beta * margin)).detach()
    (coeff * ch_g + alpha * (-ch_g)).backward()
    rj_g = F.log_softmax(w2, dim=-1)[0, rj_ids].mean()
    (-coeff * rj_g).backward()
    diff = float((direct_grad - w2.grad).abs().max())
    assert diff < 1e-6, f'Gradient mismatch: {diff}'
    print(json.dumps({'self_test': 'PASSED', 'max_grad_diff': diff}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--model-dir', type=Path)
    ap.add_argument('--init-adapter', type=Path)
    ap.add_argument('--data-dir', type=Path)
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=2.5e-6)
    ap.add_argument('--beta', type=float, default=0.8)
    ap.add_argument('--nll-alpha', type=float, default=0.12)
    ap.add_argument('--no-length-norm', action='store_true')
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=13312)
    ap.add_argument('--seed', type=int, default=20261129)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    started = time.monotonic()
    length_norm = not args.no_length_norm
    device = torch.device('cuda:0')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tools_path = args.data_dir / 'v11_tools.json'
    tools = load_tools_for_mode(tools_path, 'task')

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    tr_raw = [json.loads(l) for l in (args.data_dir / 'task-train.jsonl').read_text().splitlines() if l.strip()]
    va_raw = [json.loads(l) for l in (args.data_dir / 'task-valid.jsonl').read_text().splitlines() if l.strip()]
    train_rows, tr_skip = encode_dpo_rows(tr_raw, tokenizer, tools, args.max_tokens)
    valid_rows, va_skip = encode_dpo_rows(va_raw, tokenizer, tools, args.max_tokens)
    tok_lens = [len(r['chosen_prompt']) for r in train_rows]
    print(f'[v12.1-DPO/task] encoded train={len(train_rows)} (skip={tr_skip}), valid={len(valid_rows)} (skip={va_skip}), prompt_tok med={sorted(tok_lens)[len(tok_lens)//2]} max={max(tok_lens)}', flush=True)
    assert train_rows and valid_rows, 'Empty DPO train or valid set!'
    assert not ({r['source_sha256'] for r in train_rows} & {r['source_sha256'] for r in valid_rows}), 'Trajectory overlap!'

    base = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa',
    )
    base.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)

    # 1. Cache frozen reference logprobs (= init_adapter = v12-ppo 65-task)
    model.eval()
    refs = {}
    with torch.no_grad():
        for i, row in enumerate(train_rows + valid_rows, 1):
            ch_tok = completion_logprobs_fast(model, row['chosen_prompt'], row['chosen'], device)
            rj_tok = completion_logprobs_fast(model, row['rejected_prompt'], row['rejected'], device)
            refs[row['decision_id']] = {
                'chosen': float(ch_tok.mean() if length_norm else ch_tok.sum()),
                'rejected': float(rj_tok.mean() if length_norm else rj_tok.sum()),
            }
            if i % 25 == 0 or i == len(train_rows) + len(valid_rows):
                print(f'[v12.1-DPO/task] ref_cache {i}/{len(train_rows) + len(valid_rows)} elapsed={time.monotonic()-started:.0f}s', flush=True)
    save_json(args.output_dir / 'reference-logprobs.json', refs)

    val_before = evaluate_dpo(model, valid_rows, refs, beta=args.beta, nll_alpha=args.nll_alpha, length_norm=length_norm, device=device)
    print(f'[v12.1-DPO/task] validation_before: {json.dumps(val_before)}', flush=True)

    qa_before = behavioral_decoding_qa(model, tokenizer, valid_rows, tools_path, device)
    print(f'[v12.1-DPO/task] decoding_qa_before: fmt={qa_before["format_pass_rate"]} by_bucket={json.dumps(qa_before["by_bucket"])}', flush=True)

    # 2. Train anti-forgetting DPO + NLL
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    step = 0
    history = []
    for ep in range(1, args.epochs + 1):
        order = list(train_rows)
        rng.shuffle(order)
        for start in range(0, len(order), args.grad_accum):
            batch = order[start:start + args.grad_accum]
            optimizer.zero_grad(set_to_none=True)
            b_metrics = []
            for row in batch:
                b_metrics.append(dpo_pair_backward(
                    model, row, refs[row['decision_id']],
                    beta=args.beta, nll_alpha=args.nll_alpha, length_norm=length_norm,
                    divisor=len(batch), device=device,
                ))
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            optimizer.step()
            step += 1
            rec = {
                'epoch': ep, 'step': step,
                'total_loss': round(sum(m['total_loss'] for m in b_metrics) / len(b_metrics), 5),
                'dpo_loss': round(sum(m['dpo_loss'] for m in b_metrics) / len(b_metrics), 5),
                'nll_loss': round(sum(m['nll_loss'] for m in b_metrics) / len(b_metrics), 5),
                'grad_norm': round(grad_norm, 4),
                'elapsed_s': round(time.monotonic() - started, 1),
            }
            history.append(rec)
            if step % 3 == 0 or start + len(batch) >= len(order):
                print(f'[v12.1-DPO/task] ep={ep}/{args.epochs} step={step} loss={rec["total_loss"]:.4f} (dpo={rec["dpo_loss"]:.4f}, nll={rec["nll_loss"]:.4f}) grad_norm={grad_norm:.3f} elapsed={rec["elapsed_s"]}s', flush=True)

    val_after = evaluate_dpo(model, valid_rows, refs, beta=args.beta, nll_alpha=args.nll_alpha, length_norm=length_norm, device=device)
    print(f'[v12.1-DPO/task] validation_after: {json.dumps(val_after)}', flush=True)

    qa_after = behavioral_decoding_qa(model, tokenizer, valid_rows, tools_path, device)
    print(f'[v12.1-DPO/task] decoding_qa_after: fmt={qa_after["format_pass_rate"]} by_bucket={json.dumps(qa_after["by_bucket"])}', flush=True)

    adapter_dir = args.output_dir / 'adapter'
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    summary = {
        'role': 'task',
        'init_adapter': str(args.init_adapter),
        'settings': {
            'epochs': args.epochs, 'lr': args.lr, 'beta': args.beta,
            'nll_alpha': args.nll_alpha, 'length_norm': length_norm, 'grad_accum': args.grad_accum,
        },
        'train_pairs': len(train_rows), 'valid_pairs': len(valid_rows), 'optimizer_steps': step,
        'validation_before': val_before, 'validation_after': val_after,
        'decoding_qa_before': {k: v for k, v in qa_before.items() if k != 'samples'},
        'decoding_qa_after': {k: v for k, v in qa_after.items() if k != 'samples'},
        'decoding_samples_before': qa_before['samples'],
        'decoding_samples_after': qa_after['samples'],
        'history': history,
        'elapsed_s': round(time.monotonic() - started, 1),
    }
    save_json(args.output_dir / 'dpo_summary.json', summary)
    print(f'[v12.1-DPO/task] SAVED adapter -> {adapter_dir} (elapsed={summary["elapsed_s"]}s)', flush=True)


if __name__ == '__main__':
    main()
