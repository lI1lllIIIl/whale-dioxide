"""One persistent vLLM engine; identical held-out prompts for all three adapters."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    from transformers import AutoTokenizer, AutoConfig, GenerationConfig
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from training.vllm_policy import adapter_record
    from training.config import local_path
    from training.checkpoint import digest
    from scripts.local_model_server import eos_ids
    from scripts.experiments import local_map_sft as sft

    config = sft.policy_config(2048)
    directory = local_path(config['model_dir'])
    cases = sft.load_cases(root / 'dev-balanced.jsonl')
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    prompts = [tokenizer.apply_chat_template(case['messages'], tools=sft.NATIVE_TOOLS,
               tokenize=True, add_generation_prompt=True, enable_thinking=False,
               return_dict=False) for case in cases]
    assert max(map(len, prompts)) + config['max_new_tokens'] <= config['max_context_tokens']
    model_eos = GenerationConfig.from_model_config(AutoConfig.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False)).eos_token_id
    stops = eos_ids(model_eos, tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>'))
    llm = LLM(model=str(directory), tokenizer=str(directory), dtype='bfloat16',
              trust_remote_code=False, max_model_len=8192, max_num_seqs=8,
              gpu_memory_utilization=.65, enforce_eager=True,
              enable_prefix_caching=True, language_model_only=True,
              enable_lora=True, max_loras=3, max_cpu_loras=3, max_lora_rank=8, seed=sft.SEED)
    choices = [('initial', root / 'baseline/checkpoint-0000/adapter'),
               ('baseline-trained', root / 'baseline/checkpoint-0006/adapter'),
               ('fast-trained', root / 'fast/checkpoint-0006/adapter')]
    # Fixed output length, single request, empty prefix cache. This measures
    # practical engine latency without output-length or batching differences.
    initial_adapter = LoRARequest('initial', 1, str(choices[0][1].resolve()))
    inference_rows = []
    probe_indices = [next(i for i, case in enumerate(cases) if case['family'] == family)
                     for family in ['index', 'refresh']]
    for repeat in range(3):
        for index in probe_indices:
            assert llm.reset_prefix_cache()
            params = SamplingParams(temperature=0, top_p=1, top_k=-1,
                                    max_tokens=33, min_tokens=33, ignore_eos=True,
                                    seed=sft.SEED, repetition_penalty=1)
            t0 = time.monotonic()
            outputs = llm.generate([dict(prompt_token_ids=prompts[index])], params,
                                  lora_request=initial_adapter, use_tqdm=False)
            seconds = time.monotonic() - t0
            result = outputs[0]
            assert len(result.outputs[0].token_ids) == 33
            row = dict(case_id=cases[index]['id'], repeat=repeat, warmup=repeat == 0,
                       prompt_tokens=len(prompts[index]), output_tokens=33,
                       seconds=seconds, prefix_cache_cleared=True)
            metrics = getattr(result, 'metrics', None)
            if metrics is not None:
                row['metrics'] = {key: getattr(metrics, key, None) for key in
                    ['arrival_time', 'first_token_time', 'last_token_time', 'finished_time']}
            inference_rows.append(row)
            sft.dump(root / 'vllm-fixed-inference.json', inference_rows)
            print(sft.compact(dict(event='vllm-fixed-inference', **row)), flush=True)
    llm.reset_prefix_cache()
    summaries = {}
    for number, (name, adapter_path) in enumerate(choices, 1):
        _, identity = adapter_record(adapter_path)
        adapter = LoRARequest(name, number, str(adapter_path.resolve()))
        out = root / ('generation-' + name)
        out.mkdir(exist_ok=False)
        records, batches = [], []
        started = time.monotonic()
        with (out / 'predictions.jsonl').open('x') as stream:
            for start in range(0, len(cases), 8):
                params = [SamplingParams(temperature=0, top_p=1, top_k=-1,
                          max_tokens=2048, stop_token_ids=stops,
                          seed=sft.SEED + i, repetition_penalty=1)
                          for i in range(start, min(start + 8, len(cases)))]
                t0 = time.monotonic()
                outputs = llm.generate([dict(prompt_token_ids=p) for p in prompts[start:start + 8]],
                                       params, lora_request=adapter, use_tqdm=False)
                elapsed = time.monotonic() - t0
                for case, result in zip(cases[start:start + 8], outputs):
                    output = result.outputs[0]
                    raw = tokenizer.decode(output.token_ids, skip_special_tokens=False)
                    record = sft.evaluate_output(case, raw, output.finish_reason, len(output.token_ids))
                    metrics = getattr(result, 'metrics', None)
                    if metrics is not None:
                        record['vllm_metrics'] = {key: getattr(metrics, key, None) for key in
                            ['arrival_time', 'first_scheduled_time', 'first_token_time',
                             'last_token_time', 'finished_time', 'time_in_queue']}
                    stream.write(sft.compact(record) + '\n')
                    stream.flush()
                    records.append(record)
                batches.append(dict(start=start, examples=len(outputs), seconds=elapsed,
                    output_tokens=sum(len(result.outputs[0].token_ids) for result in outputs)))
                print(sft.compact(dict(event='generation-progress', adapter=name,
                    completed=len(records), total=len(cases), correct=sum(r['correct'] for r in records),
                    last_batch=batches[-1])), flush=True)
        assert len(records) == len(cases)
        families = defaultdict(Counter)
        for record in records:
            families[record['family']].update(total=1, correct=int(record['correct']),
                valid=int(record['valid']), truncated=int(record['finish_reason'] == 'length'))
        seconds = time.monotonic() - started
        summary = dict(name=name, adapter=str(adapter_path), identity=identity,
            adapter_sha256=digest(adapter_path / 'adapter_model.safetensors'),
            source_data_sha256=digest(root / 'dev-balanced.jsonl'),
            total=len(records), correct=sum(r['correct'] for r in records),
            valid=sum(r['valid'] for r in records), truncated=sum(r['finish_reason'] == 'length' for r in records),
            coordinates=sft.summarize_coordinates(records),
            by_family={key: dict(value) for key, value in families.items()},
            seconds=seconds, output_tokens=sum(r['completion_tokens'] for r in records),
            batches=batches, temperature=0, max_new_tokens=2048,
            synthetic=True, game_connected=False, backend='vllm',
            throughput_scope='40 held-out prompts in batches of 8; includes per-adapter warmup, excludes engine initialization')
        summary['aggregate_output_tokens_per_second'] = summary['output_tokens'] / seconds
        sft.dump(out / 'summary.json', summary)
        summaries[name] = summary
        sft.dump(root / 'generation-summary.json', summaries)
        print(sft.compact(dict(event='generation-complete', **summary)), flush=True)
    llm.llm_engine.engine_core.shutdown()


if __name__ == '__main__':
    main()
