"""Recompute a compact comparison from complete, saved probe evidence."""
import argparse
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    baseline = read(root / 'baseline/report.json')
    fast = read(root / 'fast/report.json')
    assert baseline['status'] == fast['status'] == 'completed'
    assert baseline['completed_updates'] == fast['completed_updates'] == 6
    for key in ['initial_lora_sha256', 'selected_ids', 'train_sha256', 'eval_sha256', 'policy']:
        assert baseline[key] == fast[key], key
    generations = read(root / 'generation-summary.json')
    gen_base = generations['baseline-trained']
    gen_fast = generations['fast-trained']
    assert all(value['total'] == 40 for value in generations.values())
    assert len({value['source_data_sha256'] for value in generations.values()}) == 1
    reference_loss_base = baseline['final_common_reference_eval_loss']
    reference_loss_fast = fast['final_common_reference_eval_loss']
    steps_base = [json.loads(line) for line in (root / 'baseline/steps.jsonl').read_text().splitlines()]
    steps_fast = [json.loads(line) for line in (root / 'fast/steps.jsonl').read_text().splitlines()]
    assert len(steps_base) == len(steps_fast) == 6
    assert all(a['sample_ids'] == b['sample_ids'] for a, b in zip(steps_base, steps_fast))
    assert all(row['finite_gradients'] and row['finite_parameters'] for row in steps_base + steps_fast)
    timing = {}
    for name in ['baseline', 'fast']:
        rows = [row for row in read(root / name / 'hf-inference.json') if not row['warmup']]
        assert len(rows) == 4
        timing[name] = dict(prefill_mean_seconds=statistics.mean(row['prefill_seconds'] for row in rows),
            cached_decode_tokens_per_second=sum(row['decode_tokens'] for row in rows) / sum(row['decode_seconds'] for row in rows),
            prefill_plus_32_decode_mean_seconds=statistics.mean(row['prefill_seconds'] + row['decode_seconds'] for row in rows),
            case_ids=sorted({row['case_id'] for row in rows}),
            prompt_lengths=sorted({row['prompt_tokens'] for row in rows}))
    assert timing['baseline']['case_ids'] == timing['fast']['case_ids']
    assert timing['baseline']['prompt_lengths'] == timing['fast']['prompt_lengths']
    vllm_rows = [row for row in read(root / 'vllm-fixed-inference.json') if not row['warmup']]
    assert len(vllm_rows) == 4 and all(row['output_tokens'] == 33 and row['prefix_cache_cleared'] for row in vllm_rows)
    vllm_mean = statistics.mean(row['seconds'] for row in vllm_rows)
    before = baseline['initial_native_eval_loss']
    counts_base, counts_fast = gen_base['coordinates'], gen_fast['coordinates']
    checks = dict(
        both_completed_six_updates=True,
        matching_initial_weights_and_schedule=True,
        finite_gradients_and_parameters=True,
        baseline_native_heldout_ce_improved=reference_loss_base < before,
        fast_native_heldout_ce_improved=fast['final_native_eval_loss'] < fast['initial_native_eval_loss'],
        fast_common_reference_ce_within_five_percent=reference_loss_fast <= 1.05 * reference_loss_base,
        coordinate_exact_drop_at_most_one=counts_fast['exact_coordinate_samples'] >= counts_base['exact_coordinate_samples'] - 1,
        valid_tool_calls_drop_at_most_one=gen_fast['valid'] >= gen_base['valid'] - 1,
        no_additional_truncation=gen_fast['truncated'] <= gen_base['truncated'])
    by_name = {}
    for name in generations:
        records = [json.loads(line) for line in (root / ('generation-' + name) / 'predictions.jsonl').read_text().splitlines()]
        assert len(records) == 40
        by_name[name] = {row['id']: row for row in records}
    assert set(by_name['initial']) == set(by_name['baseline-trained']) == set(by_name['fast-trained'])
    paired = dict(both_correct=0, baseline_only_correct=0, fast_only_correct=0, both_wrong=0,
                  baseline_only_coordinate_exact=0, fast_only_coordinate_exact=0)
    differences = []
    for case_id, a in by_name['baseline-trained'].items():
        b = by_name['fast-trained'][case_id]
        key = ('both_correct' if a['correct'] and b['correct'] else
               'baseline_only_correct' if a['correct'] else
               'fast_only_correct' if b['correct'] else 'both_wrong')
        paired[key] += 1
        ax = bool(a['coordinates']['exact_coordinate_samples'])
        bx = bool(b['coordinates']['exact_coordinate_samples'])
        paired['baseline_only_coordinate_exact'] += int(ax and not bx)
        paired['fast_only_coordinate_exact'] += int(bx and not ax)
        if a['correct'] != b['correct'] or ax != bx or a['valid'] != b['valid']:
            differences.append(dict(id=case_id, family=a['family'],
                baseline=dict(correct=a['correct'], coordinate_exact=ax, valid=a['valid']),
                fast=dict(correct=b['correct'], coordinate_exact=bx, valid=b['valid'])))
    result = dict(
        scope=dict(model=baseline['policy']['model'], optimizer_updates_per_backend=6,
                   training_examples_seen_per_backend=48, teacher_forced_holdout_examples=28,
                   generated_holdout_examples_per_adapter=40, generated_coordinate_examples=28,
                   synthetic=True, game_connected=False),
        matching_initial_lora_sha256=baseline['initial_lora_sha256'],
        training=dict(
            baseline_median_update_seconds=baseline['median_update_seconds'],
            fast_median_update_seconds=fast['median_update_seconds'],
            median_update_speedup=baseline['median_update_seconds'] / fast['median_update_seconds'],
            all_six_updates_speedup=sum(baseline['update_seconds']) / sum(fast['update_seconds']),
            paired_step_speedups=[a['seconds'] / b['seconds'] for a, b in zip(steps_base, steps_fast)],
            baseline_peak_gib=baseline['max_peak_allocated_bytes'] / 2**30,
            fast_peak_gib=fast['max_peak_allocated_bytes'] / 2**30),
        heldout_loss=dict(initial_reference=before, initial_fast=fast['initial_native_eval_loss'],
            baseline_final_reference=reference_loss_base, fast_final_reference=reference_loss_fast,
            fast_final_native=fast['final_native_eval_loss'],
            fast_vs_baseline_common_reference_relative_difference=reference_loss_fast / reference_loss_base - 1),
        generation={name: {key: value[key] for key in ['total', 'correct', 'valid', 'truncated',
                    'coordinates', 'seconds', 'output_tokens', 'aggregate_output_tokens_per_second', 'by_family']}
                    for name, value in generations.items()},
        paired_generation=paired, generation_differences=differences,
        hf_fixed_work_inference=dict(
            baseline=timing['baseline'], fast=timing['fast'],
            prefill_speedup=timing['baseline']['prefill_mean_seconds'] / timing['fast']['prefill_mean_seconds'],
            cached_decode_speedup=timing['fast']['cached_decode_tokens_per_second'] / timing['baseline']['cached_decode_tokens_per_second'],
            scope='same two real prompts, identical untrained adapter; one warmup and two measured repeats, 32 teacher-forced decode tokens per prompt; excludes network/tokenization'),
        vllm_fixed_work_inference=dict(
            requests_measured=4, batch_size=1, prompt_lengths=timing['baseline']['prompt_lengths'],
            output_tokens=33, mean_seconds=vllm_mean, prefix_cache_cleared=True,
            hf_reference_vs_vllm_latency_ratio=timing['baseline']['prefill_plus_32_decode_mean_seconds'] / vllm_mean,
            scope='same prompts and initial adapter; one prefill plus 32 decode steps, excluding engine initialization; vLLM greedily generates and HF uses teacher continuation'),
        diagnostic_checks=checks, diagnostic_checks_all_pass=all(checks.values()),
        limits=['One seed and six updates; does not establish long-run convergence.',
                'Only 28 coordinate holdout examples; diagnostic tolerances are not statistical noninferiority.',
                'Synthetic local-map outputs are not actual Minecraft gameplay acceptance.',
                'All quality generations use the same fast vLLM engine; this compares trained adapters, not two inference implementations.',
                'vLLM output lengths vary; aggregate throughput across adapters is not a controlled backend speedup.'])
    (root / 'comparison.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
