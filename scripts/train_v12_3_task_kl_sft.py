"""v12.3 Anti-Bounce Reference-KL + Anchor-L2 SFT Trainer for Task (from v12.1-dpo/task).

Why Reference-KL SFT instead of aggressive DPO:
- Historical v14 task_dpo over-pushed negative gradients and caused fake tool hallucination (`skill_hunt_chicken`, `target_food`).
- Gentle 1-epoch Reference-KL (0.30) + Anchor-L2 (0.05) SFT on 100% schema-validated Turn-1 skill executions reinforces
  executing valid handoffs on Turn 1 (fixing v12.2's 183 empty_task_bounce_blocked bounces) with ZERO fake-tool risk.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from scripts.train_hybrid_sft import normalize_messages
from scripts.train_v13_dpo import completion_logprobs_fast, save_json
from training.reference_kl import anchored_completion_loss


@contextmanager
def _fast_eval(model):
    model.eval()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    try:
        yield
    finally:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.enable_input_require_grads()
        except Exception:
            pass
        model.train()


def encode_task_rows(rows: list[dict], tokenizer, tools: list[dict], max_tokens: int):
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
        encoded.append({
            'decision_id': row['decision_id'],
            'source_sha256': row['source_sha256'],
            'bucket': row.get('bucket', 'unknown'),
            'target_skill': row.get('target_skill', 'unknown'),
            'prompt': p_ids,
            'completion': c_ids,
        })
    return encoded, skipped


@torch.no_grad()
def evaluate_nll(model, rows: list[dict], device):
    by_b = defaultdict(list)
    all_nll = []
    with _fast_eval(model):
        for row in rows:
            lp = completion_logprobs_fast(model, row['prompt'], row['completion'], device)
            nll = float(-lp.mean())
            all_nll.append(nll)
            by_b[row['bucket']].append(nll)
    return {
        'pairs': len(all_nll),
        'nll_loss': round(sum(all_nll) / max(1, len(all_nll)), 5),
        'by_bucket': {k: round(sum(v) / len(v), 5) for k, v in sorted(by_b.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--init-adapter', type=Path, required=True)
    ap.add_argument('--train-jsonl', type=Path, required=True)
    ap.add_argument('--valid-jsonl', type=Path, required=True)
    ap.add_argument('--tools-json', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=6.0e-6)
    ap.add_argument('--min-lr', type=float, default=1.5e-6)
    ap.add_argument('--reference-kl', type=float, default=0.30)
    ap.add_argument('--anchor-l2', type=float, default=0.05)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=13312)
    ap.add_argument('--seed', type=int, default=20261204)
    ap.add_argument('--wise-alphas', default='0.50,0.70,0.85')
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device('cuda:0')

    tools_all = json.loads(args.tools_json.read_text())
    raw_tools = tools_all['task'] if isinstance(tools_all, dict) else tools_all
    tools = [t if (isinstance(t, dict) and t.get('type') == 'function') else {'type': 'function', 'function': t} for t in raw_tools]

    tr_raw = [json.loads(l) for l in args.train_jsonl.read_text().splitlines() if l.strip()]
    va_raw = [json.loads(l) for l in args.valid_jsonl.read_text().splitlines() if l.strip()]
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
    train_rows, tr_skip = encode_task_rows(tr_raw, tokenizer, tools, args.max_tokens)
    valid_rows, va_skip = encode_task_rows(va_raw, tokenizer, tools, args.max_tokens)
    assert train_rows and valid_rows
    assert not ({r['source_sha256'] for r in train_rows} & {r['source_sha256'] for r in valid_rows})
    print(f'[v12.3-Task-KL] encoded train={len(train_rows)} (skip={tr_skip}) valid={len(valid_rows)} (skip={va_skip})', flush=True)

    base = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir), torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    init_weights = {n: p.detach().clone() for n, p in named_trainable}

    t0 = time.time()
    v0 = evaluate_nll(model, valid_rows, device)
    print(f'[Task EP0 v12.1-dpo] val_nll={v0["nll_loss"]:.5f} by_phase={v0["by_bucket"]} ({time.time()-t0:.1f}s)', flush=True)

    params = [p for _, p in named_trainable]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(len(train_rows) / args.grad_accum) * args.epochs
    step = 0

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
            loss_i, nll_v, kl_v = anchored_completion_loss(
                model, row['prompt'], row['completion'], device,
                named_trainable, init_weights, args.reference_kl,
            )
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
                l2 = math.sqrt(sum(float((p.detach().float() - init_weights[n].float()).pow(2).sum()) for n, p in named_trainable))
                rec = {
                    'epoch': ep, 'step': step, 'total_steps': total_steps, 'lr': lr,
                    'nll_loss': round(sum(acc_nll) / len(acc_nll), 5),
                    'reference_kl': round(sum(acc_kl) / len(acc_kl), 5),
                    'lora_l2_drift': round(l2, 5), 'grad_norm': round(gn, 4),
                    'elapsed_s': round(time.time() - t0, 1),
                }
                save_json(args.output_dir / 'train-progress.json', rec)
                if step % 4 == 0 or idx == len(order):
                    print(f'[v12.3-Task-KL] ep={ep} step={step}/{total_steps} lr={lr:.2e} nll={rec["nll_loss"]:.4f} kl={rec["reference_kl"]:.5f} l2={rec["lora_l2_drift"]:.4f} gn={rec["grad_norm"]:.3f} dt={rec["elapsed_s"]:.0f}s', flush=True)
                acc_nll, acc_kl = [], []

        ep_dir = args.output_dir / f'adapter-epoch-{ep}'
        model.save_pretrained(str(ep_dir)); tokenizer.save_pretrained(str(ep_dir))
        ve = evaluate_nll(model, valid_rows, device)
        print(f'[Task EP{ep}] val_nll={ve["nll_loss"]:.5f} by_phase={ve["by_bucket"]}', flush=True)

    ft_weights = {n: p.detach().clone() for n, p in named_trainable}
    wise_vals = {}
    for alpha in [float(x) for x in args.wise_alphas.split(',') if x.strip()]:
        with torch.no_grad():
            for n, p in named_trainable:
                p.copy_((1.0 - alpha) * init_weights[n] + alpha * ft_weights[n])
        w_dir = args.output_dir / f'wise-a{int(round(alpha * 100)):03d}'
        model.save_pretrained(str(w_dir)); tokenizer.save_pretrained(str(w_dir))
        va = evaluate_nll(model, valid_rows, device)
        wise_vals[f'{alpha:.2f}'] = va
        print(f'[Task WiSE_{alpha:.2f}] val_nll={va["nll_loss"]:.5f} by_phase={va["by_bucket"]}', flush=True)

    save_json(args.output_dir / 'sft_summary.json', {'role': 'task', 'val_ep0': v0, 'val_ep1': ve, 'wise_vals': wise_vals, 'elapsed_s': round(time.time() - t0, 1)})
    print(f'[v12.3-Task-KL] COMPLETE in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
