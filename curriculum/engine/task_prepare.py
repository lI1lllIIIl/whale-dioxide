from datetime import datetime
from pathlib import Path
import json
from . import thinking_prepare as old
from training.task_ppo import prepare_world, death_ledger, ROLLOUT_VERSION
from harness.task_conditions import assess_conditions
load=old.load


def completed_world(result):
    return result['reason'] in ('iron_goal', 'world_completed')


def harness_world_boundary(result):
    reason = result['reason']
    if result['cleanup_errors']:
        raise ValueError(f'Harness cleanup failed at {reason}: {result["cleanup_errors"]}')
    if completed_world(result):
        return 'world_completed', 'world_completed'
    if reason == 'model_finished':
        return 'model_finished', 'model_finished'
    if reason in old.HARNESS_BUDGET_REASONS:
        return old.HARNESS_BUDGET_REASONS[reason], 'world_truncated'
    raise ValueError('Rollout did not reach a complete world boundary: '+reason)


def actual(p):return dict(advancements_ready=p['actual_progress']['ready'],completed_advancements=p['actual_progress']['completed_advancements'])
def task_world(w,identity,interface,cfg,username):
    result = load(w/'result.json')
    world_reason, end_kind = harness_world_boundary(result)
    def lines(n):return list(old.rows(w/n))
    generated={s['response_id']:s for s in lines('task.behavior.jsonl')} if (w/'task.behavior.jsonl').exists() else {}
    accepted={s['response_id'] for s in lines('task.accepted.jsonl')} if (w/'task.accepted.jsonl').exists() else set()
    tasks={};steps={};deaths={};events=[]
    current=None; boundary=None; request=None; opened={};closed={}
    def end(tid,obs,progress,reason,kind):
        t=tasks[tid];t.update(final_observation=obs,condition_assessment=assess_conditions(t['success_conditions'],obs),
            end_progress=actual(progress),end_kind=kind,end_reason=reason)
    def remember(progress):
        for ev in progress.get('events',[]):
            if ev['kind']=='death' and ev['component']=='base':deaths[ev['death']]=ev.copy()
    for e in lines('events.jsonl'):
        k=e['type'];v=e['data'];t=e['timestamp'];ms=datetime.fromisoformat(t).timestamp()*1000
        if k in ('global_reward','harness_tool_result','harness_transition'):
            events.append(dict(type=k,data=v,time=t))
        if k=='global_reward':remember(v)
        elif k=='ppo_task_boundary':
            assert boundary is None
            boundary=(v,ms)
        elif k=='ppo_task_lifecycle':
            contract=v
            assert boundary is not None
            v,ms=boundary
            assert (v['source'],v['target'])==(contract['source'],contract['target'])
            before=(contract['before'] or {}).get('task_id');after=(contract['after'] or {}).get('task_id')
            if before!=after:
                if before:
                    reason=contract['reason'];end(before,v['observation'],v['progress'],reason,{'task_death':'death','task_budget_expired':'budget_exhausted'}.get(reason,'returned'));closed[before]=ms
                if after:
                    tasks[after]=dict(task_id=after,success_conditions=contract['after']['success_conditions'],initial_observation=v['observation'],assigned_by_turn=v['turn'])
                    opened[after]=ms
            current=after
            boundary=None
        elif k=='harness_model_request' and v['mode']=='task':
            turn=v['turn'];obs=old.observation(v['messages'])
        elif k=='harness_model_request_world' and v['mode']=='task':
            public=old.observation(v['messages']);request=public.get('logical_task',{}).get('task_id')
        elif k=='harness_model_response_world' and v['mode']=='task':
            reply=v['reply'];rid=reply.get('response_id')
            if rid not in accepted:continue
            assert request==current and current in tasks,(w,turn,current,request)
            sample=generated[rid].copy();sample.update(completion_mask=[1]*len(sample['completion_ids']),scoring_pending=True,reference_requested=False,backend='vllm')
            steps[turn]=dict(decision_id=rid,logical_task_id=current,harness_turn=turn,observation_before=obs['state'],sample=sample,environment_results=[],invalid_reasons=['invalid_model_output'] if reply.get('hybrid_task_handoff') else [])
        elif k=='harness_tool_result' and v['mode']=='task' and v['turn'] in steps:
            res=v['result'];steps[v['turn']]['environment_results'].append(res)
            if res.get('error'):steps[v['turn']]['invalid_reasons'].append(res['error']['code'])
        elif k in ('harness_generation_limit','harness_model_output_error') and v.get('mode')=='task' and v['turn'] in steps:
            steps[v['turn']]['invalid_reasons'].append(v['error']['code'])
    assert boundary is None
    assert accepted=={s['decision_id'] for s in steps.values()},(w,accepted-{s['decision_id'] for s in steps.values()})
    final=load(w/'ppo-final-progress.json');remember(final)
    assert len(deaths)==final['deaths'],(w,'unmatched deaths')
    if current:
        # Preserve the experiment's completion reason in the replayed Task.
        end_reason = result['reason'] if end_kind == 'world_completed' else world_reason
        end(current,load(w/'ppo-final-observation.json'),final,end_reason,end_kind)
    for ev in deaths.values():
        ev['logical_task_id']=next((k for k,v in opened.items() if v<=ev['occurred_at_unix_ms']<closed.get(k,float('inf'))),None)
    dl=death_ledger(list(deaths.values()),(w/'minecraft.log').read_text().splitlines(),username)
    record=dict(version=ROLLOUT_VERSION,behavior=identity,reason=world_reason,world_id=w.name,interface_sha256=interface,
        capture_start_turn=0,progress_rewards=cfg['progress_rewards'],steps=list(steps.values()),tasks=list(tasks.values()),deaths=dl,
        progress_events=events,final_progress=actual(final))
    episodes = prepare_world(record, identity, task_credit=cfg.get('task_credit', 'with-continuation'),
                             conditions_only=cfg.get('conditions_only', False))
    for episode in episodes:
        episode.update(course_success=completed_world(result), world_truncated=end_kind == 'world_truncated')
    return episodes
