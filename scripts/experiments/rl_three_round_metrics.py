"""Read-only export of saved three-round audit records; no experiment is run."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path

from harness.game_progress import ADVANCEMENT_ALIASES


def ratio(numerator, denominator):
    return dict(numerator=numerator, denominator=denominator, value=numerator/denominator if denominator else None)


def percentile(values, fraction):
    values = sorted(value for value in values if type(value) in (int,float) and math.isfinite(value))
    if not values: return None
    offset = (len(values)-1)*fraction; low = int(offset); high = min(low+1,len(values)-1)
    return values[low]+(values[high]-values[low])*(offset-low)


def stamp(value):
    return datetime.fromisoformat(value).timestamp() if value else None


def classification(generation):
    reason = generation.get('finish_reason')
    if reason in ('time_limit','length'): return 'generation_time_limit' if reason=='time_limit' else 'generation_token_limit'
    return 'invalid_model_output'


def export(audit):
    worlds, rounds = [], []
    for round_ in audit['rounds']:
        rows=[]
        for world in round_['worlds']:
            generations = world.get('generations') or []
            errors=world.get('model_errors') or []
            progress=world.get('final_progress') or {}
            completed=progress.get('completed')
            milestones={}
            # Wall timestamps are retained as wall timestamps. Missing exact active-clock
            # first-hit times remain null instead of being inferred from generation latency.
            names = dict.fromkeys([*ADVANCEMENT_ALIASES.values(), 'ender_pearl', *(completed or [])])
            for name in names:
                first=next((entry['time'] for entry in world.get('progress_events',[])
                    if any(event.get('kind')=='milestone' and event.get('id')==name for event in entry['data'].get('events',[]))),None)
                milestones[name]=dict(reached=name in completed if isinstance(completed,list) else None,
                    first_reached_at_utc=first, first_reached_game_seconds=None)
            roles={}
            for role in ('thinking','task','interrupt'):
                selected=[g for g in generations if g['mode']==role]
                selected_errors=[e for e in errors if e['mode']==role]
                limits=Counter(classification(e.get('generation') or {}) for e in selected_errors)
                roles[role]=dict(generations=len(selected),
                    generation_seconds_p50=percentile([g.get('generation_seconds') for g in selected],.5),
                    generation_seconds_p95=percentile([g.get('generation_seconds') for g in selected],.95),
                    timeouts=sum(g.get('finish_reason')=='time_limit' for g in selected),
                    token_truncations=sum(g.get('finish_reason')=='length' for g in selected),
                    raw_error_labels=dict(Counter(e['error']['code'] for e in selected_errors)),
                    corrected_error_labels=dict(limits),
                    corrected_format_error_rate=ratio(limits['invalid_model_output'],len(selected)))
            attempts=(world.get('scorer') or {}).get('attempts',[])
            scoring_tokens=[(attempt.get('returned_metadata') or {}).get('usage',{}).get('prompt_tokens') for attempt in attempts]
            row=dict(round=round_['round'],world_index=world['index'],seed=world['seed'],
                behavior_policy_version=round_.get('behavior_version'),
                updated_policy_version=round_.get('update',{}).get('policy_version_final'),
                milestones=milestones,deaths=progress.get('deaths'),
                reward_components=world.get('reward_summary'),
                # This old collector's high-water record is NOT cumulative production/acquisition.
                inventory_high_water=world.get('high_water'),
                cumulative_obtained=None,final_holdings=(world.get('final_observation') or {}).get('inventory'),
                tasks=[dict(task_id=t['task_id'],end_kind=t.get('end_kind'),end_reason=t.get('end_reason'),
                    condition_state=t.get('condition_assessment',{}).get('state'),
                    elapsed_game_seconds=t.get('elapsed_game_seconds'),accepted_budget_seconds=t.get('max_seconds'))
                    for t in world.get('tasks',[])],
                task_budget_deadline_rate=ratio(sum(t.get('end_reason')=='task_budget_expired' for t in world.get('tasks',[])),len(world.get('tasks',[]))),
                roles=roles,tool_failure_reasons=dict(Counter(t.get('code') or 'unlabelled' for t in world.get('tools',[]) if t['status']!='succeeded')),
                raw_decisions=world.get('raw_thinking_steps'),retained_decisions=world.get('retained_steps'),
                scoring_input_tokens=sum(scoring_tokens) if scoring_tokens and all(v is not None for v in scoring_tokens) else None,
                raw_errors=[dict(time=e['time'],role=e['mode'],label=e['error']['code'],
                    corrected_label=classification(e.get('generation') or {}),finish_reason=(e.get('generation') or {}).get('finish_reason')) for e in errors],
                states=dict(collection=world.get('status'),scoring=world.get('scorer',{}).get('status'),
                    update=round_.get('update',{}).get('status'),evaluation=None))
            worlds.append(row);rows.append(row)
        summary=dict(round=round_['round'],worlds=len(rows),behavior_policy_version=round_.get('behavior_version'),
            updated_policy_version=round_.get('update',{}).get('policy_version_final'),
            deaths=sum(row['deaths'] for row in rows),raw_decisions=sum(row['raw_decisions'] for row in rows),
            retained_decisions=sum(row['retained_decisions'] for row in rows),
            task_budget_deadline_rate=ratio(sum(row['task_budget_deadline_rate']['numerator'] for row in rows),sum(len(row['tasks']) for row in rows)),
            generation_limit_misclassification_rate=ratio(sum(e['corrected_label']!='invalid_model_output' for row in rows for e in row['raw_errors']),sum(len(row['raw_errors']) for row in rows)),
            scoring_input_tokens=sum(row['scoring_input_tokens'] for row in rows) if all(row['scoring_input_tokens'] is not None for row in rows) else None,
            milestones={name:ratio(sum(row['milestones'].get(name, {}).get('reached') is True for row in rows),len(rows))
                        for name in dict.fromkeys(name for row in rows for name in row['milestones'])},
            states=dict(collection=round_.get('collect_status'),update=round_.get('update',{}).get('status'),
                scoring='scored' if all(row['states']['scoring']=='scored' for row in rows) else 'incomplete',evaluation=None))
        summary['roles']={}
        for role in ('thinking','task','interrupt'):
            samples=[g for w in round_['worlds'] for g in w.get('generations',[]) if g['mode']==role]
            errors=[e for row in rows for e in row['raw_errors'] if e['role']==role]
            corrected=Counter(e['corrected_label'] for e in errors)
            summary['roles'][role]=dict(generations=len(samples),
                generation_seconds_p50=percentile([g.get('generation_seconds') for g in samples],.5),
                generation_seconds_p95=percentile([g.get('generation_seconds') for g in samples],.95),
                timeouts=sum(g.get('finish_reason')=='time_limit' for g in samples),
                token_truncations=sum(g.get('finish_reason')=='length' for g in samples),
                raw_error_labels=dict(Counter(e['label'] for e in errors)),corrected_error_labels=dict(corrected),
                corrected_format_error_rate=ratio(corrected['invalid_model_output'],len(samples)))
        summary['tool_failure_reasons']=dict(sum((Counter(row['tool_failure_reasons']) for row in rows),Counter()))
        summary['task_end_reasons']=dict(Counter(task['end_reason'] for row in rows for task in row['tasks']))
        summary['task_condition_states']=dict(Counter(task['condition_state'] for row in rows for task in row['tasks']))
        summary['reward_components']={name:sum(row['reward_components'].get(name) for row in rows)
            if all(row['reward_components'].get(name) is not None for row in rows) else None
            for name in rows[0]['reward_components']}
        summary['cumulative_obtained']=None
        rounds.append(summary)
    finish=audit.get('finish',{})
    evaluation=dict(policy_version=rounds[-1]['updated_policy_version'],exit_code=finish.get('evaluation_exit_code'),
        raw_status=finish.get('evaluation_status'),status='failed' if finish.get('evaluation_exit_code') else finish.get('evaluation_status'))
    rounds[-1]['states']['evaluation']=evaluation['status']
    return dict(schema_version='three-round-offline-metrics-v1',source_checked_at=audit.get('checked_at'),
        scope='Saved records only; no rescoring, rollout, update, or live acceptance.',
        missing_data=dict(cumulative_obtained='Raw complete pickup/craft event streams are not present in this audit; high-water holdings are not total acquisition.',
            first_reached_game_seconds='Exact active-clock event timestamps are not recorded in this projection.',
            per_world_evaluation='Evaluation failed before producing world results.'),
        totals=dict(worlds=len(worlds),raw_decisions=sum(r['raw_decisions'] for r in rounds),
            retained_decisions=sum(r['retained_decisions'] for r in rounds),deaths=sum(r['deaths'] for r in rounds),
            task_budget_deadline_rate=ratio(sum(r['task_budget_deadline_rate']['numerator'] for r in rounds),sum(r['task_budget_deadline_rate']['denominator'] for r in rounds)),
            generation_limit_misclassification_rate=ratio(sum(r['generation_limit_misclassification_rate']['numerator'] for r in rounds),sum(r['generation_limit_misclassification_rate']['denominator'] for r in rounds))),
        evaluation=evaluation,rounds=rounds,worlds=worlds)


def diagnostics(audit):
    """Saved trace timing only. Missing early events are not invented."""
    collection, recovery, combat = [], [], []
    read_only={'observe','inspect_inventory','inspect_block','inspect_container','find_blocks','query_recipe','switch_mode'}
    for round_ in audit['rounds']:
        for world in round_['worlds']:
            key=dict(round=round_['round'],world_index=world['index'],seed=world['seed'])
            tools=world.get('tools',[])
            for tool in tools:
                if tool['tool']!='collect_blocks':continue
                partial=tool.get('partial') or {}
                collection.append(dict(**key,time=tool['time'],status=tool['status'],code=tool.get('code'),
                    phase=partial.get('incomplete_stage'),gained=partial.get('gained') if tool['status']!='succeeded' else (tool.get('result') or {}).get('gained'),
                    blocks_dug=partial.get('blocks_dug') if tool['status']!='succeeded' else (tool.get('result') or {}).get('blocks_dug'),
                    candidate_failures=tool.get('candidate_failures'),elapsed_ms=tool.get('elapsed_ms')))
            recovery_calls=[tool for tool in tools if tool['tool']=='recover_death_drops']
            recovery.append(dict(**key,deaths=world.get('final_progress',{}).get('deaths'),
                stale_frame_rejections=sum(t.get('code')=='stale_coordinate_frame' for t in tools),
                recovery_task_initiated=None, # Free-text goals do not prove controller initiation.
                recovery_calls=len(recovery_calls),
                recovered_items=[(t.get('result') or {}).get('gained') for t in recovery_calls],
                respawn_count=None,reconnect_count=None,
                limitation='Aggregate final progress records deaths; full lifecycle/action streams are unavailable in this projection.'))
            events=world.get('interrupts',[])
            entries=[event for event in events if event['type']=='interrupt_entered']
            for index,entered in enumerate(entries):
                at=stamp(entered['time']);identifier=entered.get('id')
                next_entry=entries[index+1] if index+1<len(entries) else None
                exited=next((e for e in events if e['type']=='interrupt_exited' and e.get('id')==identifier
                    and stamp(e['time'])>=at),None)
                boundary=min([stamp(e['time']) for e in (exited,next_entry) if e] or [math.inf])
                admitted=next((e for e in events if e['type']=='interrupt_first_action_admitted' and e.get('id')==identifier
                    and at<=stamp(e['time'])<boundary),None)
                generations=world.get('generations',[])
                in_segment=[g for g in generations if g['mode']=='interrupt' and at<=stamp(g['time'])<boundary
                    and (g.get('generation_seconds') is None or stamp(g['time'])-g['generation_seconds']>=at-.002)]
                first=in_segment[0] if in_segment else None
                def owned_action(tool):
                    if not admitted or tool['tool'] in read_only:return False
                    end=stamp(tool['time'])
                    if tool.get('elapsed_ms') is None:return False
                    started=end-tool['elapsed_ms']/1000
                    if not stamp(admitted['time'])-.002<=started<boundary or end>=boundary:return False
                    owner=next((g for g in reversed(generations) if stamp(g['time'])<=started+.002),None)
                    return bool(owner and owner in in_segment)
                actions=[tool for tool in tools if owned_action(tool)]
                first_action=actions[0] if actions else None
                previous=stamp(entries[index-1]['time']) if index else -math.inf
                drain=next((e for e in reversed(events) if e['type']=='interrupt_operation_drained'
                    and previous<stamp(e['time'])<=at),None)
                start=stamp(first['time'])-first['generation_seconds'] if first and first.get('generation_seconds') is not None else None
                action_start=stamp(first_action['time'])-first_action['elapsed_ms']/1000 if first_action else None
                combat.append(dict(**key,interrupt_id=identifier,first_damage_at_utc=None,
                    interrupt_exited_at_utc=exited['time'] if exited else None,
                    next_interrupt_at_utc=next_entry['time'] if next_entry else None,
                    first_action_admitted_at_utc=admitted['time'] if admitted else None,
                    old_operation_drained_at_utc=drain['time'] if drain else None,
                    drain_seconds=drain.get('drain_seconds') if drain else None,
                    interrupt_entered_at_utc=entered['time'],generation_start_unix_estimate=start,
                    generation_seconds=first.get('generation_seconds') if first else None,
                    queue_after_entry_seconds_estimate=max(0,start-at) if start is not None else None,
                    damage_to_interrupt_queue_seconds=None,first_action_start_unix_estimate=action_start,
                    first_action=first_action,
                    first_successful_action=next((tool for tool in actions if tool['status']=='succeeded'),None),
                    timing_basis='Bound to the same interrupt id, admission marker, generation role, exit/next-entry interval. Starts subtract measured duration from completion timestamps (2 ms rounding tolerance). Missing ownership evidence stays null; observation is not defense.'))
    return dict(schema_version='three-round-offline-diagnostics-v1',scope='Saved traces and CPU reproduction only; no live games.',
        collection=dict(cases=collection,conclusion='Approach/dig/pickup cannot be replayed in the original worlds from this projection. Existing CPU regressions verify partial pickup accounting; no new collection implementation change.'),
        recovery=dict(worlds=recovery,historical_cause=dict(
            result='The earlier death-position rounding explanation was not reproduced through production serialization.',
            source='AgentEvents.attach death handler -> http-values.pos (one decimal) -> GameClient observation -> clean (two decimals).',
            correction='Removed the high-precision-only test and timestamp-only life comparison. Full last_death and dimension/liveness revocation remain.',
            live_causality='Saved stale_coordinate_frame errors do not establish a rounding cause; actual cause remains unproven.'),
            conclusion='No saved evidence establishes recovered inventory merely from respawn or a Task report.'),
        combat=dict(encounters=combat,conclusion='No independent duplicate-wait or cancellation bug was reproduced. Cancellation ownership regressions cover draining; model generation duration remains model latency. Missing first-damage events prevent a full queue-latency measurement.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',required=True);p.add_argument('--output',required=True)
    p.add_argument('--diagnostics')
    a=p.parse_args();audit=json.loads(Path(a.audit).read_text());result=export(audit)
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    if a.diagnostics:Path(a.diagnostics).write_text(json.dumps(diagnostics(audit),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(totals=result['totals'],evaluation=result['evaluation']),ensure_ascii=False))
