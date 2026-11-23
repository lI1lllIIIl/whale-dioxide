"""Prepare freshly sampled distilled-harness Thinking decisions for native AIMC PPO."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import hashlib
import json
import sys

RUN = Path(__file__).resolve().parent
HOST = Path('/workspace/aimc')
SOURCE = RUN/'learner'
sys.path.insert(0, str(SOURCE))
from training.fragments import GameClock, TaskLifecycle
from training.reward_evidence import boundary_progress
from training.thinking_segments import apply_advancement_rewards

def load(path):
    return json.loads(path.read_text())

def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')

def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()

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

def prepare(world, interface, cfg, seed):
    outcome = load(world/'result.json')
    assert outcome['reason'] in ('run_budget','context_budget','iron_goal') and not outcome['cleanup_errors'], outcome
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
        close_task(t,t['started_at']+max(0.,end_wall-startwall),'run_budget','world_truncated')
    ep=dict(role='survival-thinking', task_id=cfg['goal'],fixture_id=world.name,fixture_sha256=hashlib.sha256(str(seed).encode()).hexdigest(),
            episode_id=RUN.name+'/'+world.name,split='train', policy_version=1, interface_sha256=interface,initial_observation=initial,
            steps=steps,logical_tasks=tasks,raw_progress_events=list(deaths.values()),final_boundary_progress=boundary_progress(final),
            terminated=False,truncated=True,terminal_for_learning=False,bootstrap_value=None,reason=outcome['reason'])
    apply_advancement_rewards(ep,cfg)
    return ep


def main():
    parent=load(RUN/'parent/checkpoint/checkpoint.json')
    cfg={**parent['config'],'max_groups':2}
    slots=load(RUN/'worker-slots.json')
    exits=load(RUN/'world-worker-exits.json')
    assert len(slots)==8 and set(exits)=={s['tag'] for s in slots}
    assert set(cfg['world_seeds']).isdisjoint(s['seed'] for s in slots)
    eps=[]
    for slot in slots:
        src=RUN/'work/runs'/slot['tag']
        dest=RUN/'retained'/slot['tag'];dest.mkdir(parents=True,exist_ok=True)
        result=load(src/'result.json')
        assert not result['cleanup_errors'],result
        if result['reason']=='context_budget':
            assert exits[slot['tag']]==1 and result['error']=='Mode entry and observation exceed context budget',result
        else:
            assert exits[slot['tag']]==0 and result['reason']=='run_budget',result
        generated={s['response_id']:s for s in rows(src/'thinking-behavior.jsonl')}
        accepted=list(rows(src/'thinking-accepted.jsonl'))
        # Retain the prefix ending at the final recorded Thinking input. Its
        # exact prompt tokens provide a real bootstrap state for the v1 critic.
        assert len(accepted)>=2,(slot['tag'],len(accepted))
        boundary=accepted[-1]['response_id']
        eventlist=list(rows(src/'events.jsonl'))
        req=None
        for idx,e in enumerate(eventlist):
            d=e['data']
            if e['type']=='harness_model_request' and d['mode']=='thinking':req=idx
            if e['type']=='harness_model_response_world' and d['mode']=='thinking' and d['reply']['response_id']==boundary:break
        else:raise RuntimeError('Missing observed bootstrap boundary')
        ob=observation(eventlist[req]['data']['messages'])
        def write_rows(name,records):
            with (dest/name).open('w') as f:
                for rec in records:f.write(json.dumps(rec)+'\n')
        write_rows('events.jsonl',eventlist[:req+1])
        write_rows('thinking-accepted.jsonl',accepted[:-1])
        write_rows('thinking-behavior.jsonl',[generated[a['response_id']] for a in accepted[:-1]])
        save(dest/'result.json',{**result,'finished_at_utc':eventlist[req]['timestamp']})
        save(dest/'ppo-final-progress.json',ob['global_progress'])
        ep=prepare(dest,parent['interface_sha256'],cfg,slot['seed'])
        ep['bootstrap_prompt_ids']=generated[boundary]['prompt_ids']
        ep['bootstrap_response_id']=boundary
        assert all(s['sample']['policy_version']==1 for s in ep['steps'])
        eps.append(ep)
    save(RUN/'ppo-config.json',cfg);save(RUN/'ppo-episodes.json',eps)
    print('retained',len(eps),sum(len(e['steps']) for e in eps),flush=True)
if __name__=='__main__':main()
