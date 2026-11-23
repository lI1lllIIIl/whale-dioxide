"""Prepare freshly sampled distilled-harness Thinking decisions for native AIMC PPO."""
from collections import Counter
from datetime import datetime
import hashlib
import json

from training.fragments import GameClock, TaskLifecycle
from training.reward_evidence import boundary_progress
from training.thinking_segments import apply_advancement_rewards

def load(path):
    return json.loads(path.read_text())

def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)

def observation(messages):
    for message in reversed(messages):
        if message['role'] == 'user':
            try:
                value = json.loads(message['content'])
            except (TypeError, ValueError):
                continue
            if isinstance(value, dict) and value.get('kind') == 'observation':
                return value
    raise ValueError('Missing original decision observation')

HARNESS_BUDGET_REASONS = {'run_budget': 'world_time_budget', 'turn_budget': 'world_turn_budget'}


def prepare(world, interface, cfg, seed):
    outcome = load(world/'result.json')
    assert (outcome['reason'] in HARNESS_BUDGET_REASONS or outcome['reason'] in ('context_budget', 'iron_goal', 'world_completed', 'model_finished')) and not outcome['cleanup_errors'], outcome
    generated = {s['response_id']:s for s in rows(world/'thinking-behavior.jsonl')}
    accepted = {s['response_id']:s for s in rows(world/'thinking-accepted.jsonl')}
    assert accepted and accepted.keys() <= generated.keys()
    steps, by_turn, starts, tasks, deaths = [], {}, {}, [], {}
    timing = TaskLifecycle(GameClock())
    pending_entry = None
    invalid = {'multiple_calls','duplicate_call_id','unknown_tool','invalid_arguments','same_mode','invalid_task_conditions'}
    def add_deaths(progress):
        for event in progress.get('events', []):
            if event.get('kind') == 'death' and event.get('component') == 'base':
                deaths[event['death']] = event.copy()
    def close_task(task, mono, reason, end):
        task.update(elapsed_game_seconds=max(0., mono-task.pop('started_at')), end_kind=end,
                    normal_return=(reason == 'model_handoff' and end == 'returned'))
        tasks.append(task)
    for event in rows(world/'events.jsonl'):
        k,d = event['type'],event['data']
        if k == 'harness_model_request' and d['mode']=='thinking':
            turn, obs = d['turn'], observation(d['messages'])
            add_deaths(obs['global_progress'])
        elif k == 'harness_model_response_world' and d['mode']=='thinking':
            reply = d['reply']; rid = reply['response_id']
            if rid not in accepted:continue
            sample = generated[rid].copy()
            assert turn not in by_turn and obs['global_progress'] is not None
            sample.update(completion_mask=[1]*len(sample['completion_ids']), scoring_pending=True, reference_requested=False)
            step = dict(decision_id=rid, turn=turn, accepted=True, invalid_reasons=[], sample=sample,
                        boundary_progress=boundary_progress(obs['global_progress']), transition={})
            if not steps: initial=obs['state']
            calls = reply['message'].get('tool_calls') or []
            step['attempted_task']=False
            for c in calls:
                if c['function']['name']=='switch_mode':
                    try:a=json.loads(c['function']['arguments'])
                    except (TypeError,ValueError):continue
                    if isinstance(a,dict) and a.get('mode')=='task':
                        step['attempted_task']=True
                        v=a.get('payload')
                        if isinstance(v,str):
                            try:v=json.loads(v)
                            except (TypeError,ValueError):pass
                        step['generated_task_id']=isinstance(v,dict) and 'task_id' in v
            steps.append(step);by_turn[turn]=step
            timing.accept_thinking(rid,accepted[rid]['accepted_at_unix_ms'])
        elif k in ('harness_model_output_error','harness_generation_limit','harness_tool_result') and d.get('mode')=='thinking':
            step=by_turn.get(d['turn'])
            if step is None:continue
            if k=='harness_tool_result':
                code=(d['result'].get('error') or {}).get('code')
                if code not in invalid:continue
            else:code=d['error']['code']
            step['invalid_reasons'].append(code)
        elif k=='ppo_task_lifecycle':
            pending_entry=d
        elif k=='harness_transition':
            if not pending_entry or (d['from'],d['to']) != (pending_entry['source'],pending_entry['target']):continue
            pe,pending_entry=pending_entry,None
            if d['from']=='thinking' and d['to']=='task':
                st=by_turn[d['turn']]
                t=pe['after'];tid=t['task_id'];aid=st['decision_id']+'/'+tid
                st.update(issued_task_id=tid,assignment_id=aid)
                starts[tid]=dict(task_id=tid,assignment_id=aid,assigned_by_mode='thinking',assigned_by_decision_id=st['decision_id'],
                                 max_seconds=t['max_seconds'],started_at=t['started_at'])
            elif pe['before'] and pe['after'] is None:
                tid=pe['before']['task_id']
                if tid in starts:
                    reason=pe['reason']
                    end={'task_death':'death','task_budget_expired':'budget_exhausted'}.get(reason,'returned')
                    close_task(starts.pop(tid),pe['monotonic'],reason,end)
        elif k=='global_reward':
            add_deaths(d)
    assert set(accepted)=={s['decision_id'] for s in steps}, (world.name,'unmatched accepted',len(accepted),len(steps))
    final=load(world/'ppo-final-progress.json')
    add_deaths(final)
    assert len(deaths)==final['deaths'], (world.name, list(deaths), final['deaths'])
    for ev in deaths.values():ev['thinking_decision_id']=timing.death_owner(ev)
    for t in starts.values():
        # Truncation waives all cost. Derive actual elapsed time using the start
        # transition clock and the UTC stop from this same worker.
        end_wall=datetime.fromisoformat(outcome['finished_at_utc']).timestamp()
        startwall=None
        for e in rows(world/'events.jsonl'):
            if e['type']=='ppo_task_lifecycle' and (e['data'].get('after') or {}).get('task_id')==t['task_id'] and e['data']['source']=='thinking':
                startwall=datetime.fromisoformat(e['timestamp']).timestamp();break
        assert startwall is not None
        reason = outcome['reason']
        if reason in ('world_completed', 'model_finished', 'iron_goal'):
            end = 'world_completed' if reason == 'iron_goal' else reason
            close_task(t, t['started_at'] + max(0., end_wall - startwall), reason, end)
        else:
            close_task(t, t['started_at'] + max(0., end_wall - startwall), 'run_budget', 'world_truncated')
    ep=dict(role='survival-thinking', task_id=cfg['goal'],fixture_id=world.name,fixture_sha256=hashlib.sha256(str(seed).encode()).hexdigest(),
            episode_id=world.parent.name+'/'+world.name,split='train', policy_version=1, interface_sha256=interface,initial_observation=initial,
            steps=steps,logical_tasks=tasks,raw_progress_events=list(deaths.values()),final_boundary_progress=boundary_progress(final),
            terminated=False,truncated=True,terminal_for_learning=False,bootstrap_value=None,reason=outcome['reason'])
    apply_advancement_rewards(ep,cfg)
    return ep
