"""Replay archived role prompts through production VLLMPolicies; no game or RL."""
import argparse
import asyncio
import fcntl
import hashlib
import importlib.metadata
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, help='Archived training config with the selected adapters')
    p.add_argument('--inference-config', required=True, help='Current config supplying inference settings')
    p.add_argument('--inputs', required=True, help='Archived role prompt_ids and source metadata')
    p.add_argument('--output', required=True)
    p.add_argument('--attention-backend')
    p.add_argument('--gemm-tuning-file', help='Override current table; use off for untuned control')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--tokens', type=int, default=128)
    p.add_argument('--profile', action='store_true')
    return p


async def run(args):
    import torch
    from vllm import SamplingParams
    from harness.runner import Mode
    from training.vllm_policy import VLLMPolicies, inference_settings
    from training.vllm_thinking import sampling_config
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)

    def emit(row):
        row['at'] = datetime.now(timezone.utc).isoformat()
        with (out/'metrics.jsonl').open('a') as file:
            file.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)

    cfg = json.loads(Path(args.config).read_text())
    cfg['inference'] = inference_settings(json.loads(Path(args.inference_config).read_text())['inference'])
    if args.attention_backend:
        cfg['inference']['attention_backend'] = args.attention_backend
    if args.gemm_tuning_file:
        cfg['inference']['gemm_tuning_file'] = None if args.gemm_tuning_file == 'off' else args.gemm_tuning_file
    picked = json.loads(Path(args.inputs).read_text())
    (out/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    (out/'inputs.json').write_text(json.dumps(picked)+'\n')
    emit(dict(kind='environment', gpu=torch.cuda.get_device_name(0),
              arch=torch.cuda.get_device_properties(0).gcnArchName,
              torch=torch.__version__, vllm=importlib.metadata.version('vllm'),
              inference=cfg['inference']))
    for role, item in picked.items():
        emit(dict(kind='input', role=role, prompt_tokens=len(item['prompt_ids']),
                  sha256=hashlib.sha256(json.dumps(item['prompt_ids']).encode()).hexdigest()))
    manager = VLLMPolicies(cfg['inference'], log=lambda typ, data: emit(dict(kind=typ, **data)))
    counter = 0
    try:
        if args.profile:
            from vllm.engine import arg_utils
            original = arg_utils.AsyncEngineArgs
            def engine_args(*a, **kw):
                kw['profiler_config'] = dict(profiler='torch', torch_profiler_dir=str(out/'traces'),
                                            torch_profiler_with_stack=False, ignore_frontend=True)
                return original(*a, **kw)
            arg_utils.AsyncEngineArgs = engine_args
        policies = await manager.load(sampling_config(cfg))
        emit(dict(kind='policies', roles={mode.value: policy.metadata for mode, policy in policies.items()}))

        async def request(role, tokens, seed, greedy=False):
            nonlocal counter
            counter += 1
            policy = policies[Mode(role)]
            params = SamplingParams(temperature=0. if greedy else 1., top_p=1., top_k=-1,
                                    seed=seed, max_tokens=tokens, min_tokens=tokens, ignore_eos=True,
                                    logprobs=0 if role == 'thinking' else None)
            start = time.monotonic()
            first = None
            first_count = 0
            async for result in policy.engine.generate(dict(prompt_token_ids=picked[role]['prompt_ids']),
                    params, f'bench-{counter}', lora_request=policy.adapter):
                if first is None and result.outputs[0].token_ids:
                    first = time.monotonic()
                    first_count = len(result.outputs[0].token_ids)
            end = time.monotonic()
            output = result.outputs[0]
            ids = list(output.token_ids)
            if len(ids) != tokens:
                raise RuntimeError(f'Incomplete benchmark request: {role}, {len(ids)}/{tokens}')
            chosen = ([float(entry[token].logprob) for token, entry in zip(ids, output.logprobs)]
                      if role == 'thinking' else None)
            if chosen is not None and (len(chosen) != len(ids) or not all(map(math.isfinite, chosen))):
                raise RuntimeError('Invalid sampled-token logprobs')
            row = dict(role=role, prompt_tokens=len(picked[role]['prompt_ids']), tokens=len(ids),
                       seconds=end-start, ttft=first-start, decode_tps=(len(ids)-first_count)/(end-first),
                       end_to_end_tps=len(ids)/(end-start),
                       output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
            if greedy:
                (out/(role+'-greedy.json')).write_text(json.dumps(dict(ids=ids, logprobs=chosen,
                    text=policy.tokenizer.decode(ids, skip_special_tokens=False)))+'\n')
            return row

        async def batch(label, roles, tokens):
            start = time.monotonic()
            results = await asyncio.gather(*(request(role, tokens, 1000+i) for i, role in enumerate(roles)))
            wall = time.monotonic()-start
            emit(dict(kind='batch', label=label, concurrency=len(roles), wall_seconds=wall,
                      aggregate_tps=sum(x['tokens'] for x in results)/wall,
                      median_decode_tps=statistics.median(x['decode_tps'] for x in results),
                      median_latency=statistics.median(x['seconds'] for x in results), requests=results))

        roles = ['thinking', 'task', 'interrupt']
        for role in roles:
            await batch('warmup-'+role, [role]*8, 32)
        for repeat in range(args.repeats):
            for n in ([1,4,8] if repeat % 2 == 0 else [8,4,1]):
                for role in roles:
                    await batch(f'{role}-{n}-repeat{repeat}', [role]*n, args.tokens)
        for role in roles:
            emit(dict(kind='greedy', **await request(role, 64, 1000, greedy=True)))
        if args.profile:
            engine = policies[Mode.THINKING].engine
            await engine.start_profile('thinking-8')
            await batch('profile-thinking-8', ['thinking']*8, 32)
            await engine.stop_profile()
        emit(dict(kind='complete'))
    finally:
        manager.close()


if __name__ == '__main__':
    args = parser().parse_args()
    with open('/workspace/aimc/.runtime/local-map-gpu0.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(args))
