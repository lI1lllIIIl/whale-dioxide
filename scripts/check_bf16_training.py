#!/usr/bin/env python3
"""Bounded synthetic BF16 LoRA acceptance check; never connects to Minecraft.

Run as a module from the workspace: python -m scripts.check_bf16_training.
When enabled, the frozen replica uses a fresh adapter, not a trained Task adapter.
No model, adapter, optimizer or training checkpoint is saved.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', default='configs/policy/qwen35-bf16.json')
    parser.add_argument('--contexts', type=int, nargs='+', default=[512, 8192])
    parser.add_argument('--replicas', type=int, choices=[1, 2], default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if any(length < 16 or length > 8192 for length in args.contexts):
        parser.error('Acceptance contexts must be between 16 and 8192 tokens')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the report before loading the GPU; never overwrite earlier evidence.
    with args.output.open('x') as stream:
        json.dump({'status': 'starting'}, stream)
    started = time.monotonic()
    report = {'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'synthetic_inputs': True, 'game_connected': False,
              'checkpoint_saved': False, 'optimizer_steps': 0, 'checks': [],
              'frozen_replica': ('fresh base and adapter; not the trained Task checkpoint'
                                 if args.replicas == 2 else None),
              'replicas': args.replicas}

    def save():
        report['wall_seconds'] = time.monotonic() - started
        args.output.write_text(json.dumps(report, indent=2) + '\n')

    try:
        import torch
        from training.policy import HFPolicy
        from training.algorithms import trainable_parameters
        from training.config import read_policy
        from training.objective import completion_statistics
        config = read_policy(args.policy)
        if config['quantization'] != 'none':
            raise ValueError('This check requires the unquantized BF16 policy')
        if not torch.cuda.is_available():
            raise RuntimeError('No GPU available through the PyTorch CUDA/HIP API')
        torch.set_num_threads(4)
        free, total = torch.cuda.mem_get_info()
        if free < 32 * 2**30:
            raise RuntimeError('At least 32 GiB free VRAM is required for this acceptance check')
        report.update(torch=torch.__version__, hip_runtime=torch.version.hip,
                      cuda_runtime=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                      architectures=torch.cuda.get_arch_list(),
                      free_bytes_before_load=free, total_bytes=total)
        policy = HFPolicy(config, 20261110, trainable=True, with_value_head=True)
        replica = HFPolicy(config, 20261110, trainable=False) if args.replicas == 2 else None
        if replica is not None and any(p.requires_grad for p in replica.model.parameters()):
            raise AssertionError('Frozen replica has trainable parameters')
        trainable = trainable_parameters(policy)
        if any(p.requires_grad and 'lora_' not in name for name, p in policy.model.named_parameters()):
            raise AssertionError('Base model has trainable parameters')
        report['policy'] = policy.metadata
        report['allocated_bytes_after_load'] = torch.cuda.memory_allocated()
        report['base_parameter_dtypes'] = sorted({str(p.dtype) for name, p in policy.model.named_parameters() if 'lora_' not in name})
        optimizer = torch.optim.AdamW(trainable, lr=1e-5)
        # Retain representative base values to check that the update leaves them unchanged.
        base = next(p for name, p in policy.model.named_parameters() if 'lora_' not in name and p.numel() > 32)
        before_base = base.detach().reshape(-1)[:32].clone()
        adapter = next(p for name, p in policy.model.named_parameters() if 'lora_B' in name)
        before_adapter = adapter.detach().clone()
        # Match update_group: checkpoint recomputation is active in training mode.
        policy.model.train()
        policy.value_head.train()
        save()
        print(json.dumps({'stage': 'loaded', 'allocated_bytes': report['allocated_bytes_after_load']}), flush=True)
        generator = replica.model if replica is not None else policy.model
        generator.eval()
        inputs = torch.tensor([[100 + token for token in range(32)]], device=base.device)
        with torch.inference_mode():
            generated = generator.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                do_sample=False, max_new_tokens=8, use_cache=True,
                pad_token_id=policy.stop_ids[0], eos_token_id=policy.stop_ids)
        report['generation_tokens'] = generated.shape[-1] - inputs.shape[-1]
        if report['generation_tokens'] < 1:
            raise AssertionError('Generation produced no tokens')
        del inputs, generated
        policy.model.train()
        save()
        for index, length in enumerate(args.contexts):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            check_start = time.monotonic()
            # Valid vocabulary tokens, but deliberately not a task-capability evaluation.
            prompt = [100 + token % 200 for token in range(length - 8)]
            completion = [100 + token % 200 for token in range(8)]
            logprobs, value = completion_statistics(policy.model, prompt, completion, policy.value_head)
            loss = -logprobs.mean() + 0.5 * (value - 1).square()
            if not torch.isfinite(loss):
                raise AssertionError('Nonfinite synthetic loss')
            loss.backward()
            gradients = [p.grad for p in trainable if p.grad is not None]
            if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
                raise AssertionError('Missing or nonfinite adapter/critic gradients')
            if not any(torch.count_nonzero(gradient).item() for gradient in gradients):
                raise AssertionError('All gradients are zero')
            if any(p.grad is not None for name, p in policy.model.named_parameters() if 'lora_' not in name):
                raise AssertionError('Frozen base received gradients')
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            if index == 0:
                optimizer.step()
                report['optimizer_steps'] += 1
                if torch.equal(before_adapter, adapter):
                    raise AssertionError('Representative LoRA B matrix did not change')
                if not torch.equal(before_base, base.detach().reshape(-1)[:32]):
                    raise AssertionError('Representative frozen base values changed')
            torch.cuda.synchronize()
            check = {'context_tokens': length, 'completion_tokens': 8,
                     'loss': loss.detach().item(), 'gradient_norm': norm.item(),
                     'finite_gradients': True, 'frozen_base_has_no_gradients': True,
                     'optimizer_step': index == 0,
                     'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                     'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                     'wall_seconds': time.monotonic() - check_start}
            report['checks'].append(check)
            save()
            print(json.dumps({'stage': 'checked', **check}), flush=True)
            del logprobs, value, loss, gradients
        optimizer.zero_grad(set_to_none=True)
        report.update(status='passed', adapter_changed=True, sampled_base_values_unchanged=True)
    except BaseException as error:
        report.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
