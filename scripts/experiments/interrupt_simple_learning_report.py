"""Verify and report a completed simple-scene learning pilot from raw evidence."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

from scripts.experiments.interrupt_latency_pairs import measurements
from training.interrupt_eval import score_case
from training.interrupt_metrics import atomic_json
from training.interrupt_scenarios import digest


def check_collection(directory, prompt, scene):
    records=[];finishes=[];scores=[];seed_rows=[]
    for worker in sorted(directory.glob('worker-*')):
        if not worker.is_dir():continue
        status=json.loads((worker/'worker-result.json').read_text())
        if status['status']!='complete' or status['cleanup_errors']:
            raise ValueError(f'Incomplete worker: {worker}')
        scores.append(status['scoring_started_at'])
        payload=json.loads((worker/'payload.json').read_text())
        for member in payload['members']:
            p=worker/f'member-{member["index"]:02d}'
            r=json.loads((p/'result.json').read_text())
            episode=json.loads((p/'episode.json').read_text())
            if r['status']!='finished' or r['cleanup_errors'] or r['event_gap'] or r['case']!=scene:
                raise ValueError(f'Invalid episode: {p}')
            for line in (p/'model-requests.jsonl').read_text().splitlines():
                request=json.loads(line)
                if request['messages'][0] != dict(role='system',content=prompt):
                    raise ValueError('Not the exact candidate prompt')
            kills={k:v-r['kill_stats_before'][k] for k,v in r['kill_stats_after'].items()}
            actual=score_case(r['events'],exit_ms=r['exit_ms'],end_ms=r['score_end_ms'],kills_by_type=kills,
                target_type='',required_count=0,missing_target_penalty=-.2,
                required_kills=scene['mission']['required_kills'],connected=r['final_observation']['connected'],
                event_gap=False,stop_at_first_death=True)
            if actual!=r['score'] or actual!=episode['score']:
                raise ValueError('Score differs from raw events/server counters')
            if not math.isclose(sum(s['transition']['reward'] for s in episode['steps']),actual['reward'],abs_tol=1e-8):
                raise ValueError('Decision reward sum differs')
            if any(s['sample']['scoring_pending'] or s['sample']['old_logprobs'] is None for s in episode['steps']):
                raise ValueError('Unscored sample')
            m=measurements(r,p)
            finishes.append(datetime.fromisoformat(r['finished_at']).timestamp())
            seed_rows.append((member['index'],member['sampling_seed']))
            rows=[json.loads(l) for l in (p/'game-events.jsonl').read_text().splitlines() if l.startswith('{')]
            terminal=r['score_end_ms']
            swing=sum(e.get('type')=='combat_attack' and e.get('t',math.inf)<=terminal for e in rows)
            target_hurts=sum(e.get('type') in ('combat_target_hurt','ranged_target_hurt')
                             and e.get('t',math.inf)<=terminal for e in rows)
            records.append(dict(path=str(p),score=actual,ending=r['ending'],**m,
                melee_swings=swing,target_hurt_events=target_hurts,decisions=len(r['decisions']),
                non_observe_calls=sum(a['result']['tool']!='observe' for a in r['actions'])))
    if not finishes or min(scores)<max(finishes):
        raise ValueError('Scoring overlaps a peer gameplay episode')
    return dict(n=len(records),successes=sum(r['score']['success'] for r in records),
        successes_with_effective_action_evidence=sum(r['score']['success'] and r['first_effective_ms'] is not None for r in records),
        deaths=sum(r['score']['deaths'] for r in records),kills=sum(sum(r['score']['kills_by_type'].values()) for r in records),
        health_lost=sum(r['score']['health_lost'] for r in records),reward_sum=sum(r['score']['reward'] for r in records),
        damage_during_decisions=sum(r['damage_during_decisions'] for r in records),
        observed_melee_swings=sum(r['melee_swings'] for r in records),
        observed_target_hurt_events=sum(r['target_hurt_events'] for r in records),
        invalid_outputs=sum(r['invalid_outputs'] for r in records),
        failed_tools=sum(r['failed_tools'] for r in records),
        non_observe_calls=sum(r['non_observe_calls'] for r in records),
        episodes_with_effective_action_evidence=sum(r['first_effective_ms'] is not None for r in records),
        first_hit_times_ms=[r['first_hit_ms'] for r in records],
        first_hit_since_first_request_ms=[r['first_hit_ms']-r0['started_ms']
            for r in records if r['first_hit_ms'] is not None
            for r0 in [json.loads((Path(r['path'])/'result.json').read_text())['decisions'][0]]],
        barrier_verified=True,sampling_seeds=sorted(seed_rows),records=records)


def analyze(output):
    manifest=json.loads((output/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Pilot incomplete; preserve partial evidence')
    fixtures={i['name']:i for i in manifest['fixtures']}
    evals=[];train=[]
    for row in manifest['evaluations']:
        directory=output/Path(row['directory']).name
        actual=check_collection(directory,manifest['config']['prompt'],fixtures[row['scene']][row['split']])
        for key in ('successes','deaths','kills','health_lost'):
            if actual[key]!=row[key]:raise ValueError('Evaluation summary differs')
        evals.append(dict(phase=row['phase'],scene=row['scene'],split=row['split'],
                          fixture_sha256=row['fixture_sha256'],policy_version=row['policy_version'],**actual))
    pairs=[]
    for name,item in fixtures.items():
        if item['train']['entities']==item['heldout']['entities']:
            raise ValueError('Heldout layout is not distinct')
        for split in ('train','heldout'):
            before,after=[next(r for r in evals if r['phase']==phase and r['scene']==name and r['split']==split)
                          for phase in ('before','after')]
            if before['fixture_sha256']!=after['fixture_sha256'] or before['sampling_seeds']!=after['sampling_seeds']:
                raise ValueError('Before/after fixtures or sampling seeds differ')
            pairs.append(dict(scene=name,split=split,n=before['n'],before_successes=before['successes'],
                after_successes=after['successes'],before_kills=before['kills'],after_kills=after['kills'],
                before_effective_action_episodes=before['episodes_with_effective_action_evidence'],
                after_effective_action_episodes=after['episodes_with_effective_action_evidence'],
                before_successes_with_effective_action=before['successes_with_effective_action_evidence'],
                after_successes_with_effective_action=after['successes_with_effective_action_evidence'],
                before_health_lost=before['health_lost'],after_health_lost=after['health_lost']))
    for row in manifest['groups']:
        directory=output/f'group-{row["group"]:04d}'
        actual=check_collection(directory,manifest['config']['prompt'],fixtures[row['scene']]['train'])
        update=json.loads((directory/'update.json').read_text())
        behavior=json.loads((directory/'behavior-check.json').read_text())
        if (update['optimizer_steps']!=row['optimizer_steps'] or behavior['max_abs_logprob_error']>.05
                or (behavior.get('max_abs_value_error') or 0)>.05):
            raise ValueError('Update or behavior snapshot mismatch')
        train.append(dict(group=row['group'],scene=row['scene'],optimizer_steps=row['optimizer_steps'],
                          policy_version=row['policy_version_after'],**actual))
    result=dict(status='complete',scores_rewards_barriers_prompts_and_pairs_verified=True,
        initial_success_and_failure_observed=manifest['initial_success_and_failure_observed'],
        initial_success_with_effective_action_observed=any(r['successes_with_effective_action_evidence']>0
                                                         for r in evals if r['phase']=='before'),
        trained_groups=len(train),training_episodes=sum(r['n'] for r in train),
        optimizer_steps=manifest['optimizer_steps'],final_policy_version=manifest['final_policy_version'],
        actor_changed=manifest['actor_changed'],training_stop_reason=manifest['training_stop_reason'],
        paired_evaluations=pairs,evaluation_details=evals,training_details=train,
        limitations=manifest['limitations'],
        metric_limit='Effective-action evidence uses confirmed target-hurt or >=1 block completed navigation; failures can contain unmeasured partial movement',
        report_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(output/'analysis.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    result=analyze(parser.parse_args().run.resolve())
    print(json.dumps({k:v for k,v in result.items() if k not in ('evaluation_details','training_details')},indent=2))
