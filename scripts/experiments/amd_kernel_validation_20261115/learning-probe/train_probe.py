"""Isolated matched six-update SFT experiment; never changes the production run."""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import statistics
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['baseline', 'fast'], required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    out = root / args.mode
    out.mkdir(exist_ok=False)

    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from training.policy import HFPolicy
    from training.checkpoint import digest
    from scripts.experiments import local_map_sft as sft

    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    free, total = torch.cuda.mem_get_info()
    assert free > .9 * total, (free, total)
    names = ['torch_chunk_gated_delta_rule', 'causal_conv1d_fn',
             'torch_recurrent_gated_delta_rule', 'causal_conv1d_update']
    native = {name: getattr(hf, name) for name in names}
    reference = {name: inspect.unwrap(fn) for name, fn in native.items()}

    def path(fn):
        impl = inspect.getclosurevars(fn).nonlocals.get('implementation', fn)
        return impl.__module__ + '.' + impl.__qualname__

    paths = {name: path(fn) for name, fn in native.items()}
    if args.mode == 'fast':
        assert paths[names[0]].startswith('fla.')
        assert paths[names[1]].startswith('causal_conv1d.')
    else:
        assert not any(value.startswith(('fla.', 'causal_conv1d.')) for value in paths.values())

    def dump(name, value):
        sft.dump(out / name, value)

    def emit(value):
        print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)

    @contextmanager
    def backend(which):
        functions = reference if which == 'reference' else native
        for name, fn in functions.items():
            setattr(hf, name, fn)
        try:
            yield
        finally:
            for name, fn in native.items():
                setattr(hf, name, fn)

    started = time.monotonic()
    config = sft.policy_config(2048)
    policy = HFPolicy(config, sft.SEED, trainable=True, enable_thinking=False)
    assert policy.model.is_gradient_checkpointing
    cases = sft.load_cases(root / 'train.jsonl')
    dev_cases = sft.load_cases(root / 'dev-coordinates.jsonl')
    sft.check_eval_split(cases, dev_cases)
    samples = sft.encode_cases(policy, cases)
    usable = [(case, sample) for case, sample in zip(cases, samples) if any(sample[2])]
    dev_tokens = sft.encode_cases(policy, dev_cases)
    order = list(range(len(usable)))
    random.Random(sft.SEED).shuffle(order)
    schedule = [[order[(step * 8 + i) % len(order)] for i in range(8)] for step in range(6)]
    selected_ids = [[usable[index][0]['id'] for index in selected] for selected in schedule]
    params = {name: p for name, p in policy.model.named_parameters() if p.requires_grad}
    assert params and all('lora_' in name for name in params)
    optimizer = torch.optim.AdamW(list(params.values()), lr=1e-4, weight_decay=0)

    def lora_hash():
        checksum = hashlib.sha256()
        for name, p in params.items():
            checksum.update(name.encode())
            checksum.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return checksum.hexdigest()

    def frozen_sample_hash():
        checksum = hashlib.sha256()
        for name, p in policy.model.named_parameters():
            if 'lora_' in name:
                continue
            checksum.update(name.encode())
            checksum.update(p.detach().reshape(-1)[:128].cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return checksum.hexdigest()

    initial_hash = lora_hash()
    frozen_hash = frozen_sample_hash()
    report = dict(status='running', mode=args.mode, seed=sft.SEED, policy=config,
                  implementations=paths, optimizer='AdamW', learning_rate=1e-4,
                  weight_decay=0, clip_gradient_norm=1, optimizer_updates=6,
                  microbatch_size=2, microbatches_per_update=4, examples_per_update=8,
                  selected_ids=selected_ids, initial_lora_sha256=initial_hash,
                  frozen_parameter_sample_sha256=frozen_hash,
                  train_sha256=digest(root / 'train.jsonl'),
                  eval_sha256=digest(root / 'dev-coordinates.jsonl'),
                  synthetic=True, game_connected=False, gradient_checkpointing=True,
                  torch=torch.__version__, model_metadata=policy.metadata)
    dump('report.json', report)
    emit(dict(event='ready', mode=args.mode, initial_lora_sha256=initial_hash,
              schedule=selected_ids, implementations=paths))
    checkpoint, _ = sft.save_sft_checkpoint(out, policy, optimizer, config,
                                          report['train_sha256'], report['eval_sha256'])
    report['initial_checkpoint'] = str(checkpoint)

    # Same weights and fixed work in both modes: two real prompts, one prefill
    # and 32 cached teacher-forced decode tokens. No free-generation quality claim.
    probe_cases = [next(case for case in dev_cases if case['family'] == family)
                   for family in ['index', 'refresh']]
    probe_tokens = sft.encode_cases(policy, probe_cases)
    inference_rows = []
    policy.model.eval()
    for repeat in range(3):
        for case, (prompt, completion, _) in zip(probe_cases, probe_tokens):
            inputs = torch.tensor([prompt], dtype=torch.long, device='cuda')
            mask = torch.ones_like(inputs)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            with torch.no_grad():
                result = policy.model(input_ids=inputs, attention_mask=mask,
                                      use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                prefill_seconds = time.monotonic() - t0
                cache = result.past_key_values
                assert cache is not None
                del result
                t1 = time.monotonic()
                for step in range(32):
                    token = torch.tensor([[completion[step % len(completion)]]],
                                         dtype=torch.long, device='cuda')
                    mask = torch.cat([mask, torch.ones((1, 1), dtype=mask.dtype, device='cuda')], 1)
                    result = policy.model(input_ids=token, attention_mask=mask,
                                          past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache = result.past_key_values
                    del result
                torch.cuda.synchronize()
                decode_seconds = time.monotonic() - t1
            row = dict(case_id=case['id'], repeat=repeat, warmup=repeat == 0,
                       prompt_tokens=len(prompt), prefill_seconds=prefill_seconds,
                       decode_tokens=32, decode_seconds=decode_seconds,
                       decode_tokens_per_second=32 / decode_seconds)
            inference_rows.append(row)
            dump('hf-inference.json', inference_rows)
            emit(dict(event='hf-inference', mode=args.mode, **row))
            del cache, inputs, mask, token
    torch.cuda.empty_cache()

    def evaluate(step, which):
        emit(dict(event='eval-start', mode=args.mode, step=step, backend=which))
        with backend(which):
            result = sft.eval_loss(policy, dev_tokens, dev_cases, 2)
        result.update(step=step, backend=which)
        dump(f'eval-{step:04d}-{which}.json', result)
        emit(dict(event='eval-complete', mode=args.mode, step=step, backend=which,
                  eval_loss=result['eval_loss'], seconds=result['seconds']))
        return result

    initial_eval = evaluate(0, 'native')
    policy.model.train()
    steps = []
    for step, selected in enumerate(schedule):
        chosen = [usable[index][1] for index in selected]
        count = sum(sum(sample[2]) for sample in chosen)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        loss_sum = 0.
        for micro in range(0, 8, 2):
            losses, _ = sft.completion_losses(policy, chosen[micro:micro + 2])
            loss = losses.sum() / count
            loss.backward()
            loss_sum += float(loss.detach())
            del losses, loss
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params.values())
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1, error_if_nonfinite=True)
        optimizer.step()
        policy.version += 1
        torch.cuda.synchronize()
        assert all(bool(torch.isfinite(p).all()) for p in params.values())
        assert not any(p.grad is not None for name, p in policy.model.named_parameters() if 'lora_' not in name)
        record = dict(step=step + 1, loss=loss_sum, coordinate_tokens=count,
                      gradient_norm=float(norm), seconds=time.monotonic() - t0,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      finite_gradients=True, finite_parameters=True,
                      sample_ids=selected_ids[step])
        assert math.isfinite(loss_sum)
        steps.append(record)
        with (out / 'steps.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        emit(dict(event='step', mode=args.mode, **record))
        report['completed_updates'] = policy.version
        dump('report.json', report)
    optimizer.zero_grad(set_to_none=True)
    checkpoint, _ = sft.save_sft_checkpoint(out, policy, optimizer, config,
                                          report['train_sha256'], report['eval_sha256'])
    final_eval = evaluate(6, 'native')
    reference_eval = evaluate(6, 'reference') if args.mode == 'fast' else final_eval
    final_hash = lora_hash()
    assert final_hash != initial_hash
    assert frozen_hash == frozen_sample_hash()
    report.update(status='completed', completed_updates=6, seconds=time.monotonic() - started,
                  final_lora_sha256=final_hash, frozen_parameter_samples_unchanged=True,
                  frozen_base_received_no_gradients=True, final_checkpoint=str(checkpoint),
                  initial_native_eval_loss=initial_eval['eval_loss'],
                  final_native_eval_loss=final_eval['eval_loss'],
                  final_common_reference_eval_loss=reference_eval['eval_loss'],
                  update_seconds=[row['seconds'] for row in steps],
                  median_update_seconds=statistics.median(row['seconds'] for row in steps[1:]),
                  max_peak_allocated_bytes=max(row['peak_allocated_bytes'] for row in steps),
                  adapter_changed=True)
    dump('report.json', report)
    emit(dict(event='completed', **report))


if __name__ == '__main__':
    main()
