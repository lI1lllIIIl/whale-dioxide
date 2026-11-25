"""Fresh LoRA SFT trainer for Qwen3.5-9B / 4B on mc-workspace (ROCm 7.2.1).

Strictly isomorphic to aimc/training/policy.py HFPolicy:
  - Frozen base weights (never modifies models/Qwen3.5-*).
  - LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias='none', target_modules=text Linear layers only).
  - Assistant-only cross-entropy loss (prompt tokens masked to -100).
  - Native Qwen3.5 tool-call XML chat template with enable_thinking=False.
  - Saves PEFT adapter + tokenizer ready for vLLM --lora-modules, PEFT weighted merge, and PPO RL continuation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer, get_cosine_schedule_with_warmup


def load_tools_for_mode(tools_bundle_path: Path, mode: str) -> list[dict[str, Any]]:
    bundle = json.loads(tools_bundle_path.read_text(encoding="utf-8-sig"))
    if mode == "thinking" and "thinking_tools" in bundle:
        return [{"type": "function", "function": spec} for spec in bundle["thinking_tools"]]
    if mode == "task" and "task_tools" in bundle:
        return [{"type": "function", "function": spec} for spec in bundle["task_tools"]]

    game_by_name = {t["name"]: t for t in bundle["game_tools"]}
    hybrid_by_name = {t["name"]: t for t in bundle["hybrid_tools"]}

    switch_generic = {
        "name": "switch_mode",
        "description": "Switch to another execution mode.",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": [m for m in ("thinking", "task", "interrupt") if m != mode]},
                "payload": {"type": ["object", "null"], "description": "Structured task handoff object (thinking->task) or null (returning to thinking)."},
            },
            "required": ["mode", "payload"],
            "additionalProperties": False,
        },
    }

    if mode == "thinking":
        raw_specs = [game_by_name["query_recipe"], switch_generic]
    elif mode == "task":
        raw_specs = [
            *bundle["game_tools"],
            *bundle["hybrid_tools"],
            switch_generic,
        ]
    elif mode == "interrupt":
        names = ["observe", "navigate", "equip", "use_item", "attack_entity", "ranged_attack"]
        raw_specs = [game_by_name[n] for n in names if n in game_by_name]
        raw_specs.append(hybrid_by_name["skill_escape_and_heal"])
        raw_specs.append(switch_generic)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return [{"type": "function", "function": spec} for spec in raw_specs]


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure assistant tool_calls function.arguments are parsed dicts for Qwen3.5 Jinja template."""
    out = []
    for m in messages:
        m_copy = dict(m)
        if m_copy.get("role") == "assistant" and m_copy.get("tool_calls"):
            new_tcs = []
            for tc in m_copy["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                fn["arguments"] = args if isinstance(args, dict) else {}
                tc_copy["function"] = fn
                new_tcs.append(tc_copy)
            m_copy["tool_calls"] = new_tcs
        out.append(m_copy)
    return out


def _encode_multi_turn_masked(
    msgs: list[dict[str, Any]],
    tokenizer: Any,
    tools: list[dict[str, Any]],
    max_length: int,
    train_indices: set[int],
    log_sample: bool = False,
) -> tuple[list[int], list[int], int] | None:
    """Encode a full multi-turn trajectory masking ALL non-selected turns (including earlier assistant answers) to -100."""
    full_text = tokenizer.apply_chat_template(
        msgs, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    asst_msg_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    matches = list(re.finditer(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", full_text, flags=re.S))
    if len(matches) != len(asst_msg_indices):
        return None

    input_ids: list[int] = []
    labels: list[int] = []
    cursor = 0
    masked_asst = 0

    for m_idx, match in zip(asst_msg_indices, matches):
        comp_start, comp_end = match.start(1), match.end(1)
        if comp_start > cursor:
            pre_ids = tokenizer.encode(full_text[cursor:comp_start], add_special_tokens=False)
            input_ids.extend(pre_ids)
            labels.extend([-100] * len(pre_ids))
        comp_text = full_text[comp_start:comp_end]
        think_prefix = "<think>\n\n</think>\n\n"
        if comp_text.startswith(think_prefix):
            tp_ids = tokenizer.encode(think_prefix, add_special_tokens=False)
            input_ids.extend(tp_ids)
            labels.extend([-100] * len(tp_ids))
            comp_text = comp_text[len(think_prefix):]
        comp_ids = tokenizer.encode(comp_text, add_special_tokens=False)
        input_ids.extend(comp_ids)
        if m_idx in train_indices:
            labels.extend(comp_ids)
            if log_sample:
                print(f"=== MASKED ACTIVE TURN [{m_idx}] ===", flush=True)
                print(comp_text, flush=True)
        else:
            labels.extend([-100] * len(comp_ids))
            masked_asst += 1
        cursor = comp_end

    if cursor < len(full_text):
        tail_ids = tokenizer.encode(full_text[cursor:], add_special_tokens=False)
        input_ids.extend(tail_ids)
        labels.extend([-100] * len(tail_ids))

    if not any(v != -100 for v in labels):
        return None
    if len(input_ids) > max_length:
        first_active = next(idx for idx, v in enumerate(labels) if v != -100)
        active_tail = len(input_ids) - first_active
        if active_tail >= max_length - 256:
            input_ids = input_ids[-max_length:]
            labels = labels[-max_length:]
        else:
            head_keep = min(1400, max_length - active_tail - 128)
            tail_keep = max_length - head_keep
            input_ids = input_ids[:head_keep] + input_ids[-tail_keep:]
            labels = labels[:head_keep] + labels[-tail_keep:]
        if not any(v != -100 for v in labels):
            return None
    return input_ids, labels, masked_asst

def encode_dataset(
    jsonl_path: Path,
    tokenizer: Any,
    tools: list[dict[str, Any]],
    max_length: int,
    *,
    max_samples: int | None = None,
    mask_tools: set[str] | None = None,
    log_first: bool = False,
) -> tuple[list[tuple[list[int], list[int]]], int]:
    samples: list[tuple[list[int], list[int]]] = []
    skipped = 0
    total_toks = 0
    active_toks = 0
    total_masked_asst = 0
    lines = [l for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_samples is not None and len(lines) > max_samples:
        rng_sub = random.Random(20261119)
        rng_sub.shuffle(lines)
        lines = lines[:max_samples]

    for idx, line in enumerate(lines):
        row = json.loads(line)
        msgs = normalize_messages(row["messages"])
        if len(msgs) < 2:
            skipped += 1
            continue

        row_turn_indices = row.get("train_turn_indices")
        use_selective = (row_turn_indices is not None) or bool(mask_tools)
        if use_selective:
            if row_turn_indices is not None:
                selected = {int(i) for i in row_turn_indices}
            else:
                selected = set()
                for i, m in enumerate(msgs):
                    if m.get("role") == "assistant":
                        tcs = m.get("tool_calls") or []
                        if any((tc.get("function") or {}).get("name") in (mask_tools or set()) for tc in tcs):
                            selected.add(i)
            if mask_tools and row_turn_indices is not None:
                selected = {
                    i for i in selected
                    if i < len(msgs) and any(
                        (tc.get("function") or {}).get("name") in mask_tools
                        for tc in (msgs[i].get("tool_calls") or [])
                    )
                }
            res = _encode_multi_turn_masked(
                msgs, tokenizer, tools, max_length, selected, log_sample=(log_first and idx == 0)
            )
            if res is None:
                skipped += 1
                continue
            input_ids, labels, masked_asst = res
            total_masked_asst += masked_asst
            total_toks += len(input_ids)
            active_toks += sum(1 for v in labels if v != -100)
            samples.append((input_ids, labels))
            continue

        if msgs[-1].get("role") != "assistant":
            skipped += 1
            continue
        prompt_text = tokenizer.apply_chat_template(
            msgs[:-1], tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_text = tokenizer.apply_chat_template(
            msgs, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        if not full_text.startswith(prompt_text):
            skipped += 1
            continue
        completion_text = full_text[len(prompt_text):]
        if log_first and idx == 0:
            print("=== SAMPLE 0 COMPLETION ===", flush=True)
            print(completion_text, flush=True)

        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        comp_ids = tokenizer.encode(completion_text, add_special_tokens=False)
        if not comp_ids:
            skipped += 1
            continue
        total_len = len(prompt_ids) + len(comp_ids)
        if total_len > max_length:
            budget = max_length - len(comp_ids)
            if budget < 256:
                skipped += 1
                continue
            head_keep = min(budget // 2, 1800)
            tail_keep = budget - head_keep
            prompt_ids = prompt_ids[:head_keep] + prompt_ids[-tail_keep:]

        input_ids = prompt_ids + comp_ids
        labels = ([-100] * len(prompt_ids)) + comp_ids
        total_toks += len(input_ids)
        active_toks += len(comp_ids)
        samples.append((input_ids, labels))

    if log_first and total_toks > 0:
        pct = 100.0 * active_toks / total_toks
        print(
            f"Training mask summary: active_loss_tokens={active_toks:,}/{total_toks:,} ({pct:.2f}%), "
            f"masked_earlier_assistant_turns={total_masked_asst}",
            flush=True,
        )
    return samples, skipped



def _forward_active_ce(model: Any, input_ids: list[int], labels: list[int], device: torch.device):
    """Compute exact shifted cross-entropy using logits_to_keep so lm_head never materializes full-prompt logits."""
    first_active = next((i for i, v in enumerate(labels) if v != -100), None)
    if first_active is None:
        return None, None, None
    # Position (first_active - 1) predicts labels[first_active].
    keep = min(len(input_ids), len(input_ids) - max(1, first_active) + 1)
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    y_tail = torch.tensor([labels[len(input_ids) - keep + 1:]], dtype=torch.long, device=device)
    out = model(input_ids=x, use_cache=False, logits_to_keep=keep)
    shift_logits = out.logits[:, :-1, :].float()
    loss = torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        y_tail.reshape(-1),
        ignore_index=-100,
    )
    return loss, shift_logits, y_tail


@torch.no_grad()
def evaluate(model: Any, samples: list[tuple[list[int], list[int]]], device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    for input_ids, labels in samples:
        loss, shift_logits, y_tail = _forward_active_ce(model, input_ids, labels, device)
        if loss is None:
            continue
        comp_mask = y_tail != -100
        n_tok = int(comp_mask.sum().item())
        if n_tok > 0:
            total_loss += float(loss.item()) * n_tok
            preds = shift_logits.argmax(dim=-1)
            correct_tokens += int(((preds == y_tail) & comp_mask).sum().item())
            total_tokens += n_tok
    model.train()
    return {
        "val_loss": round(total_loss / max(1, total_tokens), 5),
        "val_token_acc": round(correct_tokens / max(1, total_tokens), 5),
        "val_tokens": total_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--tools-bundle", type=Path, required=True)
    parser.add_argument("--mode", choices=["thinking", "task", "interrupt"], required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--valid-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=6144)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--eval-every", type=int, default=80)
    parser.add_argument("--eval-subset", type=int, default=120)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-valid-samples", type=int, default=None)
    parser.add_argument("--init-adapter", type=Path, default=None, help="Continue LoRA SFT from an existing PEFT adapter checkpoint.")
    parser.add_argument("--mask-tools", type=str, default="", help="Comma-separated tool names to compute loss on (masking all other/earlier assistant turns to -100).")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"[{datetime.now(timezone.utc).isoformat()}] Starting {args.mode} SFT -> {args.output_dir}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    tools = load_tools_for_mode(args.tools_bundle, args.mode)

    mask_tools = {t.strip() for t in args.mask_tools.split(",") if t.strip()} or None
    train_samples, tr_skip = encode_dataset(
        args.train_file, tokenizer, tools, args.max_length,
        max_samples=args.max_train_samples, mask_tools=mask_tools, log_first=True
    )
    valid_samples, va_skip = encode_dataset(
        args.valid_file, tokenizer, tools, args.max_length,
        max_samples=args.max_valid_samples, mask_tools=mask_tools, log_first=False
    )
    print(f"Encoded train={len(train_samples)} (skipped={tr_skip}), valid={len(valid_samples)} (skipped={va_skip})", flush=True)
    if not train_samples:
        raise RuntimeError("No training samples encoded")

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    targets = [
        name for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name
        and not any(part in name.lower() for part in ("visual", "vision", "lm_head"))
    ]
    if args.init_adapter is not None:
        print(f"Continuing LoRA SFT from existing checkpoint: {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"LoRA ready: targets={len(targets)}, r={args.lora_r}, alpha={args.lora_alpha}, trainable_params={n_trainable:,}", flush=True)

    device = torch.device("cuda:0")
    total_opt_steps = max(1, math.ceil(len(train_samples) * args.epochs / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.06))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    # Initial baseline validation before training
    init_eval = evaluate(model, valid_samples[:min(120, len(valid_samples))], device)
    print(f"Step 0 baseline valid: {init_eval}", flush=True)

    best_val_loss = float("inf")
    history = [{"step": 0, "epoch": 0, **init_eval}]
    global_opt_step = 0
    rng = random.Random(args.seed)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_loss = 0.0
    accum_cnt = 0
    step_t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_samples)))
        rng.shuffle(order)
        for step_in_epoch, s_idx in enumerate(order, 1):
            input_ids, labels = train_samples[s_idx]
            raw_loss, _, _ = _forward_active_ce(model, input_ids, labels, device)
            if raw_loss is None:
                continue
            loss = raw_loss / args.grad_accum
            loss.backward()
            accum_loss += float(raw_loss.item())
            accum_cnt += 1

            is_boundary = (step_in_epoch % args.grad_accum == 0) or (step_in_epoch == len(order))
            if is_boundary:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if global_opt_step % 10 == 0 or global_opt_step == 1 or global_opt_step == total_opt_steps:
                    avg_l = accum_loss / max(1, accum_cnt)
                    vram_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                    elapsed_s = time.monotonic() - t0
                    sec_per_sample = (time.monotonic() - step_t0) / max(1, accum_cnt)
                    print(
                        f"epoch={epoch}/{args.epochs} opt_step={global_opt_step}/{total_opt_steps} "
                        f"train_loss={avg_l:.4f} grad_norm={grad_norm:.3f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"speed={sec_per_sample:.2f}s/sample peak_vram={vram_gb:.2f}GiB elapsed={elapsed_s:.0f}s",
                        flush=True,
                    )
                    accum_loss = 0.0
                    accum_cnt = 0
                    step_t0 = time.monotonic()

                if args.eval_every > 0 and global_opt_step % args.eval_every == 0 and global_opt_step < total_opt_steps:
                    sub_ev = evaluate(model, valid_samples[:min(args.eval_subset, len(valid_samples))], device)
                    rec = {"step": global_opt_step, "epoch": epoch, **sub_ev, "elapsed_s": round(time.monotonic() - t0, 1)}
                    history.append(rec)
                    print(f"Mid-epoch valid @ step {global_opt_step}: {rec}", flush=True)
                    if sub_ev["val_loss"] < best_val_loss:
                        best_val_loss = sub_ev["val_loss"]
                        adapter_dir = args.output_dir / "adapter"
                        adapter_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(adapter_dir)
                        tokenizer.save_pretrained(adapter_dir)
                        print(f"Saved best adapter -> {adapter_dir} (val_loss={best_val_loss:.5f})", flush=True)
                    step_t0 = time.monotonic()

        # End-of-epoch full validation & save best adapter
        ev = evaluate(model, valid_samples, device)
        rec = {"step": global_opt_step, "epoch": epoch, **ev, "elapsed_s": round(time.monotonic() - t0, 1)}
        history.append(rec)
        print(f"Epoch {epoch} full valid: {rec}", flush=True)

        if ev["val_loss"] < best_val_loss:
            best_val_loss = ev["val_loss"]
            adapter_dir = args.output_dir / "adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)
            print(f"Saved best adapter -> {adapter_dir} (val_loss={best_val_loss:.5f})", flush=True)

    summary = {
        "status": "completed",
        "mode": args.mode,
        "base_model_dir": str(args.model_dir),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_targets_count": len(targets),
        "trainable_params": n_trainable,
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "epochs": args.epochs,
        "optimizer_steps": global_opt_step,
        "best_val_loss": best_val_loss,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2),
        "total_seconds": round(time.monotonic() - t0, 1),
        "history": history,
        "adapter_path": str((args.output_dir / "adapter").resolve()),
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("=== DONE ===", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
