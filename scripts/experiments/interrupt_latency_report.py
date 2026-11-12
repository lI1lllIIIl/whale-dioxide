"""Recompute paired-run findings from first-life events and server counters."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from scripts.experiments.interrupt_latency_pairs import measurements
from training.config import ROOT
from training.interrupt_eval import score_case
from training.interrupt_metrics import atomic_json


def analyze(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    rows, groups, pairs = [], defaultdict(list), defaultdict(dict)
    for original in manifest['episodes']:
        path = directory / f"{original['scene']}-{original['replicate']}" / original['mode']
        record = json.loads((path / 'result.json').read_text())
        if record['status'] != 'finished' or record['cleanup_errors']:
            raise ValueError(f'Incomplete record: {path}')
        spec = record['case']
        kills = {mob: count - record['kill_stats_before'][mob] for mob, count in record['kill_stats_after'].items()}
        score = score_case(record['events'], exit_ms=record['exit_ms'], end_ms=record['score_end_ms'],
                           kills_by_type=kills, target_type=spec.get('target_type', ''),
                           required_count=spec.get('required_count', 0), missing_target_penalty=-.2,
                           required_kills=spec['mission']['required_kills'],
                           connected=record['final_observation']['connected'], event_gap=record['event_gap'],
                           stop_at_first_death=True)
        if score != record['score'] or score != original['score']:
            raise ValueError(f'Recomputed score differs: {path}')
        # Never count damage from respawned lives while a late reply finishes.
        terminal_events = [e for e in record['events'] if e['seq'] <= record['terminal_event_seq']
                           and e['t'] <= record['score_end_ms']]
        measured = measurements(dict(record, events=terminal_events), path)
        errors = [a['result'].get('error', {}) for a in record['actions'] if a['result']['status'] != 'succeeded']
        bad = sum(e.get('code') in ('invalid_arguments', 'invalid_args', 'bad_args', 'unknown_tool') for e in errors)
        row = dict(original, **measured)
        row.update(bad_arguments=bad, failed_tools=len(errors) - bad,
                   death_before_first_reply=bool(record['decisions'] and
                       record['decisions'][0].get('execution_skipped') == 'death_before_dispatch'),
                   damage_during_first_decision=sum(e['damage'] for e in terminal_events
                       if e['type'] == 'hurt' and record['decisions'] and
                       record['decisions'][0]['started_ms'] <= e['t'] <=
                       record['decisions'][0]['started_ms'] + record['decisions'][0]['seconds'] * 1000))
        rows.append(row)
        groups[(row['scene'], row['mode'])].append(row)
        pairs[(row['scene'], row['replicate'])][row['mode']] = row
    summary = []
    for (scene, mode), values in groups.items():
        losses = sum(r['score']['health_lost'] for r in values)
        damage = sum(r['damage_during_decisions'] for r in values)
        summary.append(dict(scene=scene, mode=mode, n=len(values),
            successes=sum(r['score']['success'] for r in values),
            deaths=sum(r['score']['deaths'] for r in values),
            kills=sum(sum(r['score']['kills_by_type'].values()) for r in values),
            health_lost=losses, first_decision_mean_seconds=statistics.mean(r['first_decision_seconds'] for r in values),
            death_before_first_reply=sum(r['death_before_first_reply'] for r in values),
            action_count=sum(r['action_count'] for r in values),
            bad_arguments=sum(r['bad_arguments'] for r in values),
            invalid_outputs=sum(r['invalid_outputs'] for r in values),
            damage_during_decisions=damage, damage_fraction=damage / losses if losses else None))
    comparisons = []
    for (scene, replicate), modes in pairs.items():
        if set(modes) != {'immediate', 'delayed', 'frozen'}:
            raise ValueError('Incomplete three-way pair')
        immediate, delayed, frozen = (modes[m] for m in ('immediate', 'delayed', 'frozen'))
        if len({r['fixture_sha256'] for r in modes.values()}) != 1 or len({r['sampling_seed'] for r in modes.values()}) != 1:
            raise ValueError('Scene or sampling seed mismatch')
        if immediate['score']['success'] and not delayed['score']['success']:
            finding = 'matched_first_decision_delay_sufficient_to_break_this_script'
        elif immediate['score']['success'] and delayed['score']['success'] and not frozen['score']['success']:
            finding = 'first_delay_alone_does_not_explain_model_failure; inspect_actions_and_later_decisions'
        elif not immediate['score']['success']:
            finding = 'immediate_script_also_fails; no_latency_only_attribution'
        else:
            finding = 'no_failure_difference'
        comparisons.append(dict(scene=scene, replicate=replicate, finding=finding,
                                measured_first_delay_seconds=frozen['first_decision_seconds']))
    result = dict(status=manifest['status'], episodes=len(rows), scores_recomputed=True,
                  metric_scope='First-life terminal events only; this report supersedes raw manifest derived metrics',
                  limitations=['Two fixed instances per scene; descriptive comparisons, not population success estimates',
                               'Delay injection matches only first decision; later model delays remain a possible cause',
                               'First confirmed hit has an event timestamp; navigation timing is completion, not movement onset',
                               'Scenario layout and policy seeds are paired; Minecraft entity RNG is not reset'],
                  groups=summary, comparisons=comparisons, rows=rows,
                  analysis_source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (Path(__file__).resolve(), ROOT / 'scripts/experiments/interrupt_latency_pairs.py')})
    atomic_json(directory / 'analysis.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run.resolve())
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
