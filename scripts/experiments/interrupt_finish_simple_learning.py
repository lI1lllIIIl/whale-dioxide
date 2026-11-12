"""Finish exactly groups 31/32 of the interrupted 4B PPO run, then evaluate.

Uses a new output directory; original partial group and source evidence stay intact.
"""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import statistics
import time
import traceback

from training.config import ROOT
from training.interrupt_grpo import gpu_idle,interface,collect_group,utc
from training.interrupt_metrics import atomic_json,write_metrics
from training.interrupt_scenarios import digest
from scripts.experiments.interrupt_simple_learning import SEED,fixtures,learning_config,behavior_check,critic_diagnostics,evaluation


def compatible_controller_repair(old,new):
    if old.get('controller_version')!='interrupt-control-v3-first-life' or new.get('controller_version')!='interrupt-control-v4-action-deadline-stop':
        raise ValueError('Only the explicit v3-to-v4 action-timeout repair is allowed')
    ignored={'controller_version','controller_sha256'}
    if {k:v for k,v in old.items() if k not in ignored}!={k:v for k,v in new.items() if k not in ignored}:
        raise ValueError('Continuation changed more than controller timeout handling')
    return {k:dict(before=old[k],after=new[k]) for k in sorted(ignored)}


def equal_state(a,b):
    import torch
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    return a==b


def run(args,manifest,deadline_epoch):
    import torch
    from training.policy import HFPolicy
    from training.algorithms import trainable_parameters,update_group
    from training.checkpoint import restore_checkpoint,save_checkpoint,rng_state
    from training.rollout import validate_group
    from scripts.workspace import archive_sources,source_files
    torch.set_num_threads(2)
    source=args.source;output=args.output;old=json.loads((source/'manifest.json').read_text())
    boundary=source/'checkpoint-0030';saved=json.loads((boundary/'checkpoint.json').read_text())
    if len(old['groups'])!=30 or old['status']!='failed' or saved['next_group']!=30 or saved['policy_version']!=60:
        raise ValueError('Expected the specific complete group-30 boundary')
    if (source/'group-0031/update.json').exists() or (source/'checkpoint-0031/checkpoint.json').exists():
        raise ValueError('Source has ambiguous later optimizer work')
    config=learning_config('ppo',32,args.max_seconds,'4b');items=fixtures()
    contract=interface(config);contract.update(settings_sha256=digest([i['settings'] for i in items]),
        scenario_plan=[dict(name=i['name'],settings=i['settings'],train=i['train'],heldout=i['heldout']) for i in items],
        loop='two fixed training fixtures repeated alternately; fresh on-policy RNG seeds per group')
    old_contract=json.loads((source/'interface.json').read_text())
    if digest(old_contract)!=saved['interface_sha256']:raise ValueError('Source interface fingerprint mismatch')
    migration=compatible_controller_repair(old_contract,contract);interface_sha=digest(contract)
    manifest.update(config=config,fixtures=items,interface_sha256=interface_sha,controller_migration=migration,
        resume_source=str(source.relative_to(ROOT)),resume_checkpoint=str(boundary.relative_to(ROOT)),
        prior_completed_groups=30,prior_optimizer_steps=60,initial_success_and_failure_observed=old['initial_success_and_failure_observed'])
    atomic_json(output/'interface.json',contract)
    manifest['source_sha256']=archive_sources(output/'workspace-source.zip',source_files())
    atomic_json(output/'manifest.json',manifest)
    policy=HFPolicy(config['policy'],SEED,trainable=True,with_value_head=True)
    optimizer=torch.optim.AdamW(trainable_parameters(policy),lr=config['optimizer']['learning_rate'])
    # Authenticate the original interface here; only the explicitly checked
    # controller repair above migrates the interface for newly collected data.
    start=restore_checkpoint(boundary,policy,optimizer,config,saved['interface_sha256'])
    saved_optimizer=torch.load(boundary/'optimizer.pt',map_location='cpu',weights_only=True)
    saved_rng=torch.load(boundary/'rng.pt',map_location='cpu',weights_only=True)
    if not equal_state(optimizer.state_dict(),saved_optimizer) or not equal_state(rng_state(),saved_rng):
        raise ValueError('Optimizer moments or RNG did not restore exactly')
    atomic_json(output/'resume-verification.json',dict(next_group=start,policy_version=policy.version,
        actor_sha256=saved['artifacts_sha256']['adapter/adapter_model.safetensors'],
        critic_sha256=saved['artifacts_sha256']['adapter/value_head.pt'],
        optimizer_sha256=saved['artifacts_sha256']['optimizer.pt'],rng_sha256=saved['artifacts_sha256']['rng.pt'],
        optimizer_state_exact=True,rng_state_exact=True,source_interface_sha256=saved['interface_sha256'],
        new_interface_sha256=interface_sha,controller_migration=migration))
    checkpoint=output/'checkpoint-resume';save_checkpoint(checkpoint,policy,optimizer,config,interface_sha,start)
    manifest.update(policy=policy.metadata,initial_checkpoint=str(checkpoint.relative_to(ROOT)))
    # Reuse measured base evaluations, never replay them as training samples.
    for e in old['evaluations']:
        if e['phase']!='before':continue
        original=source/Path(e['directory']).name;dest=output/original.name
        shutil.copytree(original,dest,ignore=shutil.ignore_patterns('server'))
        entry=copy.deepcopy(e);entry.update(directory=str(dest.relative_to(ROOT)),inherited_from=str(original.relative_to(ROOT)))
        manifest['evaluations'].append(entry)
    rows=[];training_deadline=deadline_epoch-600
    for group in range(start,32):
        if time.time()+380>=training_deadline:raise TimeoutError('Insufficient budget for a complete remaining group')
        item=items[group%len(items)];directory=output/f'group-{group+1:04d}';directory.mkdir()
        manifest.update(status='training',active_group=group+1);atomic_json(output/'manifest.json',manifest)
        atomic_json(directory/'scene.private.json',item['train']);before=policy.version
        episodes=collect_group(directory,config,item['settings'],item['train'],checkpoint/'adapter',before,group,training_deadline,interface_sha)
        validate_group(episodes,4);behavior_check(policy,episodes,directory/'behavior-check.json')
        critic=critic_diagnostics(episodes,config['algorithm']);atomic_json(directory/'critic-diagnostics.json',critic)
        update=update_group(policy,optimizer,episodes,config['optimizer'],time.monotonic()+max(0,training_deadline-time.time()),config['algorithm'],SEED+group)
        atomic_json(directory/'update.json',update);updates=update['updates'];rewards=[e['reward'] for e in episodes]
        row=dict(group=group+1,scene=item['name'],algorithm='ppo',policy_version_before=before,policy_version_after=policy.version,
            optimizer_steps=update['optimizer_steps'],reward_mean=statistics.mean(rewards),reward_min=min(rewards),reward_max=max(rewards),reward_std=statistics.pstdev(rewards),
            success_rate=statistics.mean(e['success'] for e in episodes),deaths=sum(e['score']['deaths'] for e in episodes),
            kills=sum(sum(e['score']['kills_by_type'].values()) for e in episodes),health_lost=sum(e['score']['health_lost'] for e in episodes),
            advantages=update['advantages'],loss=statistics.mean(u['actor_loss'] for u in updates),value_loss=statistics.mean(u['value_loss'] for u in updates),
            value_explained_variance=update.get('old_value_explained_variance'),critic=critic,
            gradient_norm=max(u['gradient_norm'] for u in updates),approx_kl=statistics.mean(u['approx_kl'] for u in updates),
            clip_fraction=statistics.mean(u['clip_fraction'] for u in updates),elapsed_seconds=args.max_seconds-(deadline_epoch-time.time()))
        rows.append(row);write_metrics(output,rows)
        checkpoint=output/f'checkpoint-{group+1:04d}';save_checkpoint(checkpoint,policy,optimizer,config,interface_sha,group+1)
        manifest['groups'].append(row);manifest['latest_checkpoint']=str(checkpoint.relative_to(ROOT));atomic_json(output/'manifest.json',manifest)
        print(json.dumps(dict(event='group_complete',**row)),flush=True)
    manifest.update(status='post_evaluation',final_policy_version=policy.version,training_stop_reason='completed_original_groups_31_32')
    atomic_json(output/'manifest.json',manifest)
    evaluation(output,'after',config,items,checkpoint,policy.version,interface_sha,deadline_epoch,manifest)
    manifest.update(status='complete',optimizer_steps=sum(r['optimizer_steps'] for r in rows),total_optimizer_steps=policy.version,
        total_training_groups=32,total_training_episodes=128,
        actor_changed=hashlib.sha256((checkpoint/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()!=saved['artifacts_sha256']['adapter/adapter_model.safetensors'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'runs/interrupt-simple-ppo-4b-20261111-v1')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--max-seconds',type=int,default=3600)
    args=parser.parse_args();args.source=args.source.resolve();args.output=args.output.resolve()
    if args.output.parent!=ROOT/'runs' or args.source.parent!=ROOT/'runs' or not 1800<=args.max_seconds<=3600:
        parser.error('Fresh run path and 1800..3600 seconds required')
    preflight=gpu_idle();args.output.mkdir(exist_ok=False);deadline=time.time()+args.max_seconds
    manifest=dict(status='restoring',training=True,algorithm='ppo',model_size='4b',started_at=utc(),deadline_epoch=deadline,
        deadline_utc=datetime.fromtimestamp(deadline,timezone.utc).isoformat(),gpu_preflight=preflight,groups=[],evaluations=[],
        planned_groups=32,maximum_new_training_episodes=8,maximum_new_evaluation_episodes=8,
        limitations=['Only two evaluation seeds per layout','Minecraft entity RNG is not reset','Controller timeout repair is an explicit interface migration'])
    atomic_json(args.output/'manifest.json',manifest)
    def stop(signum,frame):raise TimeoutError('Continuation hard deadline or cancellation')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(args.max_seconds)
    try:run(args,manifest,deadline)
    except BaseException as error:manifest.update(status='failed',error=traceback.format_exc(),applied_optimizer_steps_on_failure=getattr(error,'applied_optimizer_steps',0))
    finally:
        signal.alarm(0);manifest['finished_at']=utc();atomic_json(args.output/'manifest.json',manifest)
    return 0 if manifest['status']=='complete' else 1


if __name__=='__main__':raise SystemExit(main())
