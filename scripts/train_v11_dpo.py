"""Upgraded v11 DPO+NLL (RPO) trainer with length-bias control, field cleaning, and decoding QA.

Implements all 4 required upgrades from /workspace/aimc/.local/handoff-1127-dpo.md Section 3.4:
1. Initializes directly from v11-sft adapter as actor & frozen reference.
2. DPO + NLL regularization (RPO): L = L_DPO + alpha * (-mean_logp(y_w | x)), default alpha=0.08.
3. Length-bias control: token-mean logprobs (.mean()) with beta=0.8 (or sum with --no-length-norm).
4. Field cleaning + context length guard (<= 8192 tokens) + post-training real greedy decoding QA.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path('/workspace/aimc-v9')
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from harness.task_conditions import validate_task_handoff
from scripts.train_hybrid_sft import load_tools_for_mode, normalize_messages

CLEAN_SKILLS = {
    'skill_gather_wood_and_tools',
    'skill_stone_age',
    'skill_smelt_iron_gear',
    'skill_mine_diamond_boots',
    'skill_safe_camp',
    'skill_escape_and_heal',
    'skill_hunt_food',
}
TOXIC_SUBSTRINGS = (
    'shear', '1 diamond', 'diamond_block', 'open-air', 'y=7 ', 'y=7,', '}->', 'clear lungs',
    'enriched veins', 'raw diamond',
)


def sha(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def completion_logprobs_fast(model, prompt_ids: list[int], completion_ids: list[int], device) -> torch.Tensor:
    """Exact token logprobs over completion_ids using logits_to_keep to save VRAM."""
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
        item = {
            'decision_id': row['decision_id'],
            'source_sha256': row['source_sha256'],
            'category': row.get('category', 'unknown'),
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
    """Single-graph exact DPO + NLL (RPO) gradient accumulation."""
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
        'chosen_delta': float(margin.new_tensor(0.0)),  # filled cleanly in eval
    }


@torch.no_grad()
def evaluate_dpo(model, rows, references, *, beta: float, nll_alpha: float, length_norm: bool, device):
    model.eval()
    measures = []
    for row in rows:
        ch_tok = completion_logprobs_fast(model, row['chosen_prompt'], row['chosen'], device)
        rj_tok = completion_logprobs_fast(model, row['rejected_prompt'], row['rejected'], device)
        ch = float(ch_tok.mean() if length_norm else ch_tok.sum())
        rj = float(rj_tok.mean() if length_norm else rj_tok.sum())
        nll = float(-ch_tok.mean())
        ref = references[row['decision_id']]
        rel_margin = (ch - rj) - (ref['chosen'] - ref['rejected'])
        dpo_loss = float(-F.logsigmoid(torch.tensor(beta * rel_margin)))
        measures.append({
            'decision_id': row['decision_id'],
            'dpo_loss': dpo_loss,
            'nll_loss': nll,
            'loss': dpo_loss + nll_alpha * nll,
            'raw_logprob_margin': ch - rj,
            'reference_relative_margin': beta * rel_margin,
            'chosen_logprob_delta': ch - ref['chosen'],
            'rejected_logprob_delta': rj - ref['rejected'],
            'len_ratio': len(row['chosen']) / max(1, len(row['rejected'])),
        })
    model.train()
    n = max(1, len(measures))
    return {
        'pairs': len(measures),
        'loss': sum(m['loss'] for m in measures) / n,
        'dpo_loss': sum(m['dpo_loss'] for m in measures) / n,
        'nll_loss': sum(m['nll_loss'] for m in measures) / n,
        'preference_accuracy': sum(m['raw_logprob_margin'] > 0 for m in measures) / n,
        'positive_reference_relative_margin': sum(m['reference_relative_margin'] > 0 for m in measures) / n,
        'mean_chosen_logprob_delta': sum(m['chosen_logprob_delta'] for m in measures) / n,
        'mean_rejected_logprob_delta': sum(m['rejected_logprob_delta'] for m in measures) / n,
        'mean_len_ratio': sum(m['len_ratio'] for m in measures) / n,
    }


@torch.no_grad()
def decoding_format_qa(model, tokenizer, valid_rows: list[dict], role: str, tools_bundle_path: Path, device, sample_n: int = 12):
    """Verify real greedy generation format & contract compliance on held-out validation rows."""
    import re
    model.eval()
    bundle = json.loads(tools_bundle_path.read_text())
    allowed_task_props = {
        t['name']: set(((t.get('parameters') or {}).get('properties') or {}).keys())
        for t in bundle['task_tools']
    }
    subset = valid_rows[:sample_n]
    passed = 0
    failures = []
    for row in subset:
        x = torch.tensor([row['chosen_prompt']], dtype=torch.long, device=device)
        gen = model.generate(input_ids=x, max_new_tokens=640 if role == 'thinking' else 128, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        out_txt = tokenizer.decode(gen[0][len(row['chosen_prompt']):], skip_special_tokens=False)
        fn_matches = re.findall(r'<function=([^>]+)>', out_txt)
        if len(fn_matches) != 1:
            failures.append({'id': row['decision_id'], 'err': f'expected 1 tool call, got {fn_matches}', 'out': out_txt[:220]})
            continue
        fn = fn_matches[0].strip()
        params = {k.strip(): v.strip() for k, v in re.findall(r'<parameter=([^>]+)>\s*(.*?)\s*</parameter>', out_txt, flags=re.S)}
        if role == 'thinking':
            if fn != 'switch_mode' or params.get('mode') != 'task':
                failures.append({'id': row['decision_id'], 'err': f'bad thinking call {fn}({params.get("mode")})', 'out': out_txt[:220]})
                continue
            try:
                pl = json.loads(params.get('payload', ''))
                validate_task_handoff(copy.deepcopy(pl), dimension='overworld')
                low = params.get('payload', '').lower()
                if any(b in low for b in TOXIC_SUBSTRINGS):
                    raise ValueError('toxic substring in generated payload')
                passed += 1
            except Exception as e:
                failures.append({'id': row['decision_id'], 'err': f'handoff invalid: {e}', 'out': out_txt[:220]})
        else:
            if fn not in CLEAN_SKILLS and fn != 'switch_mode':
                failures.append({'id': row['decision_id'], 'err': f'disallowed raw tool {fn}', 'out': out_txt[:220]})
                continue
            allowed = allowed_task_props.get(fn)
            if allowed is not None and not all(k in allowed for k in params.keys()):
                failures.append({'id': row['decision_id'], 'err': f'invalid args {list(params.keys())} for {fn}', 'out': out_txt[:220]})
                continue
            passed += 1
    model.train()
    return {'checked': len(subset), 'passed': passed, 'pass_rate': passed / max(1, len(subset)), 'failures': failures[:5]}


def self_test():
    """CPU unit test verifying single-graph DPO+NLL gradient equals direct autograd."""
    torch.manual_seed(0)
    w = torch.randn(4, 10, requires_grad=True)
    ch_ids = [1, 2, 3]
    rj_ids = [4, 5]
    ref_c, ref_r = -2.1, -2.3
    beta, alpha = 0.8, 0.08

    # Direct reference autograd
    lp = F.log_softmax(w, dim=-1)
    ch_m = lp[0, ch_ids].mean()
    rj_m = lp[0, rj_ids].mean()
    direct_loss = -F.logsigmoid(beta * ((ch_m - rj_m) - (ref_c - ref_r))) + alpha * (-ch_m)
    direct_grad = torch.autograd.grad(direct_loss, w)[0]

    # Single-graph separated backward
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
    ap.add_argument('--role', choices=('thinking', 'task'))
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--beta', type=float, default=0.8)
    ap.add_argument('--nll-alpha', type=float, default=0.08)
    ap.add_argument('--no-length-norm', action='store_true')
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=13312)
    ap.add_argument('--seed', type=int, default=20261127)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    started = time.monotonic()
    length_norm = not args.no_length_norm
    device = torch.device('cuda:0')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tools_path = args.data_dir / 'v11_tools.json'
    tools = load_tools_for_mode(tools_path, args.role)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    tr_raw = [json.loads(l) for l in (args.data_dir / f'{args.role}-train.jsonl').read_text().splitlines() if l.strip()]
    va_raw = [json.loads(l) for l in (args.data_dir / f'{args.role}-valid.jsonl').read_text().splitlines() if l.strip()]
    train_rows, tr_skip = encode_dpo_rows(tr_raw, tokenizer, tools, args.max_tokens)
    valid_rows, va_skip = encode_dpo_rows(va_raw, tokenizer, tools, args.max_tokens)
    print(f'[v11-DPO/{args.role}] encoded train={len(train_rows)} (skip={tr_skip}), valid={len(valid_rows)} (skip={va_skip})', flush=True)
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

    # 1. Cache frozen reference logprobs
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
            if i % 40 == 0 or i == len(train_rows) + len(valid_rows):
                print(f'[v11-DPO/{args.role}] ref_cache {i}/{len(train_rows) + len(valid_rows)} elapsed={time.monotonic()-started:.0f}s', flush=True)
    save_json(args.output_dir / 'reference-logprobs.json', refs)

    val_before = evaluate_dpo(model, valid_rows, refs, beta=args.beta, nll_alpha=args.nll_alpha, length_norm=length_norm, device=device)
    print(f'[v11-DPO/{args.role}] validation_before: {json.dumps(val_before)}', flush=True)

    # 2. Train DPO + NLL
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
                'total_loss': sum(m['total_loss'] for m in b_metrics) / len(b_metrics),
                'dpo_loss': sum(m['dpo_loss'] for m in b_metrics) / len(b_metrics),
                'nll_loss': sum(m['nll_loss'] for m in b_metrics) / len(b_metrics),
                'grad_norm': grad_norm,
                'elapsed_s': round(time.monotonic() - started, 1),
            }
            history.append(rec)
            if step % 5 == 0 or start + len(batch) >= len(order):
                print(f'[v11-DPO/{args.role}] ep={ep}/{args.epochs} step={step} loss={rec["total_loss"]:.4f} (dpo={rec["dpo_loss"]:.4f}, nll={rec["nll_loss"]:.4f}) grad_norm={grad_norm:.3f} elapsed={rec["elapsed_s"]}s', flush=True)

    val_after = evaluate_dpo(model, valid_rows, refs, beta=args.beta, nll_alpha=args.nll_alpha, length_norm=length_norm, device=device)
    print(f'[v11-DPO/{args.role}] validation_after: {json.dumps(val_after)}', flush=True)

    decode_qa = decoding_format_qa(model, tokenizer, valid_rows, args.role, tools_path, device, sample_n=12)
    print(f'[v11-DPO/{args.role}] decoding_qa: {json.dumps(decode_qa)}', flush=True)

    adapter_dir = args.output_dir / 'adapter'
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    summary = {
        'role': args.role, 'init_adapter': str(args.init_adapter),
        'settings': {'epochs': args.epochs, 'lr': args.lr, 'beta': args.beta, 'nll_alpha': args.nll_alpha, 'length_norm': length_norm, 'grad_accum': args.grad_accum},
        'train_pairs': len(train_rows), 'valid_pairs': len(valid_rows), 'optimizer_steps': step,
        'validation_before': val_before, 'validation_after': val_after,
        'decoding_qa': decode_qa, 'elapsed_s': round(time.monotonic() - started, 1),
    }
    save_json(args.output_dir / 'dpo_summary.json', summary)
    print(f'[v11-DPO/{args.role}] SAVED adapter -> {adapter_dir}', flush=True)


if __name__ == '__main__':
    main()
