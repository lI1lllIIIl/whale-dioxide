"""Bounded GRPO/PPO learning with the exact tool-semantics candidate prompt."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import signal
import statistics
import time
import traceback

from scripts.experiments.interrupt_tool_semantics import COMPACT_PROMPT
from training.config import ROOT, bounded
from training.interrupt_grpo import collect_group, gpu_idle, interface, read_config, utc
from training.interrupt_metrics import atomic_json, write_metrics
from training.interrupt_scenarios import digest, generate

SEED = 20261111


def fixtures():
    base=json.loads((ROOT/'configs/interrupt/scenarios-v2.json').read_text())
    result=[]
    for name,mob,weapon,required in [('combat','husk','iron_sword',1),('escape','creeper','empty',0)]:
        settings=dict(base,mobs=[mob],environments=['open'],mixed_species=False,
            mob_count=dict(mode='fixed',value=1),spawn_distance=dict(min=12,max=12),
            loadouts=[weapon],health=[20],food=[20],required_probability=required)
        train=generate(settings,SEED,0,'train')
        # A different fixture hash alone is insufficient: require a genuinely
        # different spawn layout, selected before observing any policy results.
        heldout=next(spec for index in range(1,65)
                     for spec in [generate(settings,SEED,index,'eval')]
                     if spec['entities']!=train['entities'])
        result.append(dict(name=name,settings=settings,train=train,heldout=heldout))
    return result


def behavior_check(policy,episodes,path):
    import torch
    from training.objective import completion_statistics
    errors=[];value_errors=[]
    with torch.no_grad():
        for e in episodes:
            for step in e['steps']:
                s=step['sample']
                actual,value=completion_statistics(policy.model,s['prompt_ids'],s['completion_ids'],policy.value_head)
                errors.append(float((actual-torch.tensor(s['old_logprobs'],device=actual.device)).abs().max()))
                if value is not None:value_errors.append(abs(float(value)-s['old_value']))
    atomic_json(path,dict(max_abs_logprob_error=max(errors),sample_errors=errors,tolerance=.05,
        max_abs_value_error=max(value_errors,default=None),value_errors=value_errors))
    if max(errors)>.05 or max(value_errors,default=0)>.05:
        raise ValueError('Collector behavior differs from coordinator snapshot')


def learning_config(algorithm,max_groups,max_seconds,model_size='08b'):
    config=read_config(ROOT/f'configs/interrupt/{algorithm}-{model_size}.json')
    config.update(prompt=COMPACT_PROMPT,seed=SEED,episode_seconds=60,max_turns=8,game_port=25662,
                  max_groups=max_groups,max_run_seconds=max_seconds)
    return config


def critic_diagnostics(episodes,algorithm):
    """Pre-update on-policy fit diagnostics, not independent critic validation."""
    from training.algorithms import ppo_targets
    targets=[ppo_targets(e,algorithm) for e in episodes]
    values=[v for t in targets for v in t['old_values']]
    returns=[r for t in targets for r in t['returns']]
    advantages=[a for t in targets for a in t['advantages']]
    mean=statistics.mean(returns)
    return dict(decisions=len(values),prediction_mean=statistics.mean(values),target_mean=mean,
        rmse=math.sqrt(statistics.mean((v-r)**2 for v,r in zip(values,returns))),
        target_mean_baseline_rmse=math.sqrt(statistics.mean((r-mean)**2 for r in returns)),
        negative_advantages=sum(a<0 for a in advantages),positive_advantages=sum(a>0 for a in advantages),
        zero_advantages=sum(a==0 for a in advantages),
        interpretation='Pre-update values versus current-group GAE targets; target-mean baseline uses this group, not heldout data')


def evaluation(output,phase,config,items,checkpoint,version,interface_sha,deadline_epoch,manifest):
    """Both before/after use identical fixture IDs and policy RNG seeds."""
    from training.rollout import validate_group
    frozen=dict(config,evaluation=True,group_size=2)
    for item_index,item in enumerate(items):
        for split_index,split in enumerate(('train','heldout')):
            if time.time()+160>=deadline_epoch:
                raise TimeoutError('Insufficient original budget for complete evaluation')
            directory=output/f'{phase}-{item["name"]}-{split}'
            directory.mkdir()
            scene=item[split]
            episodes=collect_group(directory,frozen,item['settings'],scene,checkpoint/'adapter',version,
                100+2*item_index+split_index,deadline_epoch,interface_sha)
            validate_group(episodes,2)
            if any(e['credit_assignment']!='frozen-evaluation' or not e.get('evaluation') or e['policy_version']!=version for e in episodes):
                raise ValueError('Evaluation did not stay frozen')
            manifest['evaluations'].append(dict(phase=phase,scene=item['name'],split=split,
                fixture_id=scene['id'],fixture_sha256=digest(scene),policy_version=version,
                directory=str(directory.relative_to(ROOT)),episodes=len(episodes),
                successes=sum(e['success'] for e in episodes),deaths=sum(e['score']['deaths'] for e in episodes),
                kills=sum(sum(e['score']['kills_by_type'].values()) for e in episodes),
                health_lost=sum(e['score']['health_lost'] for e in episodes),rewards=[e['reward'] for e in episodes]))
            atomic_json(output/'manifest.json',manifest)
            print(json.dumps(dict(event='evaluation_complete',**manifest['evaluations'][-1])),flush=True)


def run(args,manifest,deadline_epoch):
    import torch
    from training.policy import HFPolicy
    from training.algorithms import trainable_parameters,update_group
    from training.checkpoint import save_checkpoint
    from training.rollout import validate_group
    from scripts.workspace import archive_sources,source_files
    torch.set_num_threads(2)
    output=args.output
    config=learning_config(args.algorithm,args.max_groups,args.max_seconds,args.model_size)
    items=fixtures()
    contract=interface(config)
    contract.update(settings_sha256=digest([i['settings'] for i in items]),
        scenario_plan=[dict(name=i['name'],settings=i['settings'],train=i['train'],heldout=i['heldout']) for i in items],
        loop='two fixed training fixtures repeated alternately; fresh on-policy RNG seeds per group')
    interface_sha=digest(contract)
    manifest.update(config=config,interface_sha256=interface_sha,fixtures=items)
    atomic_json(output/'interface.json',contract)
    manifest['source_sha256']=archive_sources(output/'workspace-source.zip',source_files())
    atomic_json(output/'manifest.json',manifest)
    policy=HFPolicy(config['policy'],SEED,trainable=True,with_value_head=args.algorithm=='ppo')
    optimizer=torch.optim.AdamW(trainable_parameters(policy),lr=config['optimizer']['learning_rate'])
    checkpoint=output/'checkpoint-initial'
    save_checkpoint(checkpoint,policy,optimizer,config,interface_sha,0)
    manifest.update(status='pre_evaluation',policy=policy.metadata,initial_checkpoint=str(checkpoint.relative_to(ROOT)))
    atomic_json(output/'manifest.json',manifest)
    evaluation(output,'before',config,items,checkpoint,policy.version,interface_sha,deadline_epoch,manifest)
    pre=manifest['evaluations']
    manifest['initial_success_and_failure_observed']=0<sum(e['successes'] for e in pre)<sum(e['episodes'] for e in pre)
    rows=[];zero_groups=0
    training_deadline_epoch=deadline_epoch-600
    for group in range(args.max_groups):
        if time.time()+380>=training_deadline_epoch:
            manifest['training_stop_reason']='reserve_time_for_post_evaluation';break
        item=items[group%len(items)]
        directory=output/f'group-{group+1:04d}';directory.mkdir()
        manifest.update(status='training',active_group=group+1)
        atomic_json(output/'manifest.json',manifest)
        atomic_json(directory/'scene.private.json',item['train'])
        before=policy.version
        episodes=collect_group(directory,config,item['settings'],item['train'],checkpoint/'adapter',before,
            group,training_deadline_epoch,interface_sha)
        validate_group(episodes,4)
        behavior_check(policy,episodes,directory/'behavior-check.json')
        critic=critic_diagnostics(episodes,config['algorithm']) if args.algorithm=='ppo' else None
        if critic is not None:atomic_json(directory/'critic-diagnostics.json',critic)
        deadline=time.monotonic()+max(0,training_deadline_epoch-time.time())
        update=update_group(policy,optimizer,episodes,config['optimizer'],deadline,config['algorithm'],SEED+group)
        atomic_json(directory/'update.json',update)
        rewards=[e['reward'] for e in episodes];updates=update.get('updates',[])
        row=dict(group=group+1,scene=item['name'],algorithm=args.algorithm,policy_version_before=before,
            policy_version_after=policy.version,optimizer_steps=update['optimizer_steps'],
            reward_mean=statistics.mean(rewards),reward_min=min(rewards),reward_max=max(rewards),
            reward_std=statistics.pstdev(rewards),success_rate=statistics.mean(e['success'] for e in episodes),
            deaths=sum(e['score']['deaths'] for e in episodes),kills=sum(sum(e['score']['kills_by_type'].values()) for e in episodes),
            health_lost=sum(e['score']['health_lost'] for e in episodes),advantages=update['advantages'],
            loss=statistics.mean(u['actor_loss'] for u in updates) if updates else None,
            value_loss=statistics.mean(u['value_loss'] for u in updates) if updates and args.algorithm=='ppo' else None,
            value_explained_variance=update.get('old_value_explained_variance'),critic=critic,
            gradient_norm=max((u['gradient_norm'] for u in updates),default=None),
            approx_kl=statistics.mean(u['approx_kl'] for u in updates) if updates else None,
            clip_fraction=statistics.mean(u['clip_fraction'] for u in updates) if updates else None,
            elapsed_seconds=args.max_seconds-(deadline_epoch-time.time()))
        rows.append(row);write_metrics(output,rows)
        checkpoint=output/f'checkpoint-{group+1:04d}'
        save_checkpoint(checkpoint,policy,optimizer,config,interface_sha,group+1)
        manifest['groups'].append(row)
        manifest['latest_checkpoint']=str(checkpoint.relative_to(ROOT))
        atomic_json(output/'manifest.json',manifest)
        print(json.dumps(dict(event='group_complete',**row)),flush=True)
        zero_groups=zero_groups+1 if not update['optimizer_steps'] else 0
        if zero_groups>=2:
            manifest['training_stop_reason']='two_consecutive_zero_variance_groups';break
        if args.eval_every and (group+1)%args.eval_every==0 and group+1<args.max_groups:
            if time.time()+640>=training_deadline_epoch:
                manifest['training_stop_reason']='reserve_time_for_post_evaluation';break
            manifest.update(status='milestone_evaluation')
            atomic_json(output/'manifest.json',manifest)
            evaluation(output,f'group-{group+1:04d}',config,items,checkpoint,policy.version,
                       interface_sha,training_deadline_epoch,manifest)
    else:
        manifest['training_stop_reason']='planned_group_limit'
    manifest.update(status='post_evaluation',final_policy_version=policy.version)
    atomic_json(output/'manifest.json',manifest)
    evaluation(output,'after',config,items,checkpoint,policy.version,interface_sha,deadline_epoch,manifest)
    manifest.update(status='complete',optimizer_steps=sum(r['optimizer_steps'] for r in rows),
                    actor_changed=hashlib.sha256((checkpoint/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()!=
                        hashlib.sha256((output/'checkpoint-initial/adapter/adapter_model.safetensors').read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-seconds',type=int,default=2700)
    parser.add_argument('--max-groups',type=int,default=8)
    parser.add_argument('--algorithm',choices=['grpo','ppo'],default='grpo')
    parser.add_argument('--model-size',choices=['08b','2b','4b'],default='08b')
    parser.add_argument('--eval-every',type=int,default=0)
    args=parser.parse_args();args.output=args.output.resolve()
    if args.output.parent!=ROOT/'runs':parser.error('Use a fresh direct child of runs/')
    bounded(args.max_groups,1,32 if args.algorithm=='ppo' else 8,'groups',True)
    if args.model_size in ('2b','4b') and args.algorithm!='ppo':parser.error('The 2B/4B comparison is PPO only')
    bounded(args.max_seconds,1200,14400 if args.model_size in ('2b','4b') else 9000 if args.algorithm=='ppo' else 2700,'seconds',True)
    bounded(args.eval_every,0,32,'eval_every',True)
    preflight=gpu_idle()
    args.output.mkdir(exist_ok=False)
    deadline_epoch=time.time()+args.max_seconds
    manifest=dict(status='preflight',started_at=utc(),deadline_epoch=deadline_epoch,
        deadline_utc=datetime.fromtimestamp(deadline_epoch,timezone.utc).isoformat(),gpu_preflight=preflight,
        training=True,algorithm=args.algorithm,model_size=args.model_size,groups=[],evaluations=[],
        maximum_game_episodes=4*args.max_groups+16+(8*((args.max_groups-1)//args.eval_every) if args.eval_every else 0),
        evaluation_interval_groups=args.eval_every,
        planned_groups=args.max_groups,prompt_sha256=hashlib.sha256(COMPACT_PROMPT.encode()).hexdigest(),
        limitations=['Two sampling seeds per fixed evaluation fixture; descriptive pilot only',
            'No original-prompt training arm, so this cannot rank training value of prompts',
            'Scenario layout and sampling seeds match before/after; Minecraft entity RNG is not reset'],
        early_stop='Two consecutive zero-variance groups; no learning-rate/reward/prompt retry')
    atomic_json(args.output/'manifest.json',manifest)
    def stop(signum,frame):raise TimeoutError('Simple learning loop hard deadline or cancellation')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(args.max_seconds)
    try:run(args,manifest,deadline_epoch)
    except BaseException:
        manifest.update(status='failed',error=traceback.format_exc())
    finally:
        signal.alarm(0);manifest['finished_at']=utc();atomic_json(args.output/'manifest.json',manifest)
    return 0 if manifest['status']=='complete' else 1


if __name__=='__main__':raise SystemExit(main())
