"""Bounded native-token GRPO/PPO for real generated Minecraft interrupt episodes.

One coordinator owns the only optimizer. Two isolated collector processes load
an immutable adapter snapshot per group. Every member resets the SAME scene,
uses a different policy RNG seed, and records unwarped completion likelihoods.
"""
import argparse
import asyncio
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback

from harness.game_tools import TOOLS
from harness.runner import SWITCH_TOOL
from scripts.experiments.interrupt_screen import case, PROMPT, CONTROL_VERSION
from scripts.server_control import server_lock
from training.config import ROOT, bounded, local_path, object_keys, read_algorithm, read_policy
from training.interrupt_eval import WEIGHTS, REWARD_VERSION, decision_transitions
from training.objective import PPO_CREDIT_VERSION
from training.interrupt_metrics import atomic_json, write_metrics
from training.interrupt_scenarios import digest, generate, read_settings
from training.interrupt_worker import ScenarioRuntime

SAMPLING_VERSION = 'interrupt-sampling-v3-group-scoring-barrier'


def utc():
    return datetime.now(timezone.utc).isoformat()


def read_config(path):
    config=json.loads(Path(path).read_text())
    object_keys(config,'schema_version role policy scenarios reward_source seed workers group_size episode_seconds max_turns game_port algorithm optimizer','interrupt GRPO')
    if config['schema_version'] != 1 or config['role'] != 'interrupt': raise ValueError('Unsupported interrupt training config')
    for key,lo,hi in [('seed',0,2**31-1),('workers',1,4),('group_size',1,16),('episode_seconds',30,600),('max_turns',1,64),('game_port',1024,65530)]:
        bounded(config[key],lo,hi,key,True)
    if config['workers']>config['group_size']: raise ValueError('Too many workers')
    config['policy']=read_policy(config['policy'])
    if config['policy']['model'] not in ('Qwen/Qwen3.5-0.8B','Qwen/Qwen3.5-2B','Qwen/Qwen3.5-4B') or config['policy']['quantization']!='none':
        raise ValueError('Interrupt experiments support only registered 0.8B/2B/4B BF16 policies')
    config['algorithm']=read_algorithm(config['algorithm'],config['group_size'])
    optimizer=config['optimizer']
    object_keys(optimizer,'learning_rate clip_range kl_beta epochs_per_group max_grad_norm','optimizer')
    for key,lo,hi in [('learning_rate',1e-8,1e-3),('clip_range',.01,.5),('kl_beta',0,1),('max_grad_norm',.01,10)]:
        bounded(optimizer[key],lo,hi,key)
    bounded(optimizer['epochs_per_group'],1,8,'epochs_per_group',True)
    read_settings(json.loads(local_path(config['scenarios']).read_text()))
    if config['reward_source']!='training/interrupt_eval.py': raise ValueError('Unexpected reward implementation')
    return config


def interface(config):
    tools=[t for t in TOOLS if t['name'] in ('observe','navigate','equip','attack_entity','ranged_attack')]+[SWITCH_TOOL]
    return dict(prompt=config.get('prompt',PROMPT),tools=tools,policy=config['policy'],settings_sha256=digest(json.loads(local_path(config['scenarios']).read_text())),
                reward_source_sha256=hashlib.sha256(local_path(config['reward_source']).read_bytes()).hexdigest(),
                generator_sha256=hashlib.sha256((ROOT/'training/interrupt_scenarios.py').read_bytes()).hexdigest(),
                controller_version=CONTROL_VERSION,
                controller_sha256=hashlib.sha256((ROOT/'scripts/experiments/interrupt_screen.py').read_bytes()).hexdigest(),
                likelihood_scoring=dict(version=SAMPLING_VERSION,when='after_all_collectors_finish_gameplay',
                    policy_sha256=hashlib.sha256((ROOT/'training/policy.py').read_bytes()).hexdigest()),
                credit_assignment=PPO_CREDIT_VERSION if config['algorithm']['name']=='ppo' else 'episode-grpo-v1',
                reward_version=REWARD_VERSION,terminal='first_death_or_exit_check_or_finite_episode_budget',
                kill_counter_source='server_first_death_tick_latched_stats',
                finite_horizon=dict(seconds=config['episode_seconds'],decisions=config['max_turns'],bootstrap=0.0),
                weights=WEIGHTS,missing_required_kill_penalty=-.2,followup_seconds=30,
                observation='game observation and tool results; no privileged population or scene metadata')


class NativeClient:
    def __init__(self,policy,reference,deadline):
        self.policy,self.reference,self.deadline=policy,reference,deadline
        self.steps=[];self.seed=None

    def reset_case(self,seed):
        self.seed=seed;self.steps=[]

    async def complete(self,messages,tools):
        # Synchronous GPU work belongs to this collector process. No cancellable
        # background thread can continue generating after an episode is closed.
        remaining=self.deadline-time.monotonic()
        if remaining<=0: raise TimeoutError('Policy deadline reached before sampling')
        native=[dict(type='function',function=t) for t in tools]
        sample=self.policy.sample(self.policy.encode(messages,native),native,
                                  seed=self.seed+len(self.steps),reference=self.reference,max_time=min(20,remaining),
                                  defer_scoring=True)
        self.steps.append(dict(messages=copy.deepcopy(messages),sample=sample))
        return dict(message=sample['message'],resolved_model=self.policy.config['model'],
                    usage=dict(prompt_tokens=len(sample['prompt_ids']),completion_tokens=len(sample['completion_ids'])))

    def score_episode(self, deadline):
        # Called only after case() completes its passive check and closes GameClient.
        # Collector weights stay immutable throughout the group.
        for step in self.steps:
            if time.monotonic() >= deadline:
                raise TimeoutError('Collection budget exhausted before deferred likelihood scoring')
            self.policy.score_sample(step['sample'])


def episode_record(record,steps,spec,policy,interface_sha,episode_id,directory):
    if record['status']!='finished' or record['cleanup_errors'] or not steps:
        raise RuntimeError('Incomplete/invalid rollout cannot enter a GRPO group: '+str(record.get('error',record['status'])))
    if len(steps)!=len(record['decisions']): raise ValueError('Unmatched policy sample/decision')
    if any(step['sample'].get('scoring_pending') for step in steps):
        raise ValueError('Unscored interrupt samples cannot enter training')
    if record.get('event_gap') or (not record['final_observation']['connected'] and record['final_observation'].get('observer_end') is None):
        raise ValueError('Incomplete damage events or unexplained disconnect cannot train')
    verification=json.loads((directory/'private-setup-verification.json').read_text())
    initial_check=json.loads((directory/'initial-state-check.json').read_text())
    if not verification['exact_positions_verified'] or verification['actual_counts']!=spec['spawn_counts'] or initial_check['actual']!=record['initial_observation']:
        raise ValueError('Missing live initializer evidence')
    scene_sha=digest(spec)
    if record.get('reward_version')!=REWARD_VERSION:
        raise ValueError('Interrupt reward boundary differs; recollect the rollout')
    transitions=decision_transitions(record)
    for step,transition in zip(steps,transitions):
        step['transition']=transition
    is_ppo=policy.value_head is not None
    if is_ppo and any('old_value' not in step['sample'] for step in steps):
        raise ValueError('PPO rollout is missing the saved critic estimate')
    episode=dict(role='interrupt',episode_id=episode_id,task_id=spec['id'],fixture_id=spec['id'],fixture_sha256=scene_sha,
                 scenario_sha256=scene_sha,split=spec['split'],policy_version=policy.version,
                 interface_sha256=interface_sha,initial_state_verified=True,initial_observation=record['initial_observation'],
                 final_observation=record['final_observation'],steps=steps,reward=record['score']['reward'],success=record['score']['success'],
                 score=record['score'],terminated=record['ending'] in ('death','death_after_exit','left_interrupt'),
                 truncated=record['ending'] in ('time_budget','turn_budget'),reason=record['ending'],terminal_for_learning=True,bootstrap_value=0.0,
                 credit_assignment=('frozen-evaluation' if spec['split']=='eval' else
                     PPO_CREDIT_VERSION if is_ppo else 'episode-grpo-v1'),reward_version=REWARD_VERSION,
                 terminal_event_seq=record['terminal_event_seq'],score_end_ms=record['score_end_ms'])
    if not (episode['terminated'] or episode['truncated']): raise ValueError('Unrecognized episode ending')
    return episode


async def scoring_barrier(payload, output, deadline):
    """No collector may score while a peer can still generate in this group."""
    identity = dict(scene_sha256=digest(payload['scene']), policy_version=payload['policy_version'],
                    interface_sha256=payload['interface_sha256'])
    atomic_json(output/'collection-complete.json', dict(worker=payload['index'], **identity))
    while True:
        complete = True
        for index in range(payload['config'].get('workers', 1)):
            peer = output.parent/f'worker-{index:02d}' if payload['config'].get('workers', 1)>1 else output
            failed = peer/'worker-result.json'
            if failed.exists() and json.loads(failed.read_text()).get('status') != 'complete':
                raise RuntimeError('Peer collection failed before group scoring; pending samples preserved')
            marker = peer/'collection-complete.json'
            if not marker.exists():
                complete = False
                continue
            if json.loads(marker.read_text()) != dict(worker=index, **identity):
                raise ValueError('Collector scoring barrier identity mismatch')
        if time.monotonic() >= deadline:
            raise TimeoutError('Group collection barrier deadline; no likelihood scoring started')
        if complete:
            return
        await asyncio.sleep(.05)


async def worker_async(payload,output,deadline,summary):
    import torch
    torch.set_num_threads(2)
    from training.policy import HFPolicy
    runtime=ScenarioRuntime(output,deadline,payload['index'],payload['game_port'],0,payload['settings'])
    runtime.episode_seconds=payload['config']['episode_seconds'];runtime.max_turns=payload['config']['max_turns']
    try:
        policy=HFPolicy(payload['config']['policy'],payload['config']['seed'],trainable=False,adapter_dir=payload['adapter'],
                        with_value_head=payload['config']['algorithm']['name']=='ppo' and not payload['config'].get('evaluation',False))
        if policy.version!=payload['policy_version']: raise ValueError('Collector policy version mismatch')
        atomic_json(output/'policy-metadata.json',policy.metadata)
        client=NativeClient(policy,payload['config']['optimizer']['kl_beta']>0,deadline)
        await runtime.start_server();summary['server_ready_at']=time.time()
        pending=[]
        for member in payload['members']:
            if time.monotonic()+runtime.episode_seconds+35>=deadline:
                raise TimeoutError('Insufficient budget for a complete rollout and escape check')
            runtime.sampling_seed=member['sampling_seed']
            directory=output/f'member-{member["index"]:02d}'
            prompt_options={'prompt':payload['config']['prompt']} if 'prompt' in payload['config'] else {}
            record=await case(runtime,payload['scene'],client,directory,deadline,**prompt_options)
            # Actions and the entire 30-second check finish before either scoring
            # pass. Preserve pending/partial evidence even if scoring fails.
            atomic_json(directory/'policy-samples.json',client.steps)
            if record['status']!='finished' or record['cleanup_errors']:
                raise RuntimeError('Incomplete game collection; pending samples preserved')
            pending.append((member, directory, record))
            summary['collected_members']=len(pending)
            atomic_json(output/'progress.json',summary)
        # The policy remains immutable. Store tokens on disk while peers play;
        # reloading them avoids retaining every episode's full history in RAM.
        await scoring_barrier(payload,output,deadline)
        summary['scoring_started_at']=time.time()
        for member,directory,record in pending:
            client.steps=json.loads((directory/'policy-samples.json').read_text())
            try:
                client.score_episode(deadline)
            finally:
                atomic_json(directory/'policy-samples.json',client.steps)
            episode=episode_record(record,client.steps,payload['scene'],policy,payload['interface_sha256'],member['index'],directory)
            if payload['config'].get('evaluation',False):
                episode.update(evaluation=True,credit_assignment='frozen-evaluation')
            atomic_json(directory/'episode.json',episode)
            summary['episodes'].append(str((directory/'episode.json').relative_to(ROOT)))
            atomic_json(output/'progress.json',summary)
        summary['status']='complete'
    finally:
        runtime.close();summary['cleanup_errors']=runtime.cleanup_errors;summary['server_stopped_at']=time.time()


def worker(path):
    payload=json.loads(Path(path).read_text());output=local_path(payload['output'])
    deadline=time.monotonic()+max(0,payload['deadline_epoch']-time.time())
    summary=dict(status='running',episodes=[],cleanup_errors=[],worker=payload['index'],nine_b_loaded=False)
    def stop(signum,frame): raise TimeoutError('Collector cancelled')
    signal.signal(signal.SIGTERM,stop)
    try:
        with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{payload["game_port"]}.lock'):
            with socket.socket() as probe: probe.bind(('127.0.0.1',payload['game_port']))
            asyncio.run(worker_async(payload,output,deadline,summary))
    except BaseException:
        summary.update(status='failed',error=traceback.format_exc())
    atomic_json(output/'worker-result.json',summary)
    return 0 if summary['status']=='complete' and not summary['cleanup_errors'] else 1


def collect_group(directory,config,settings,scene,adapter,version,group,deadline_epoch,interface_sha):
    processes=[]
    try:
        for index in range(config['workers']):
            output=directory/f'worker-{index:02d}';output.mkdir()
            members=[dict(index=m,sampling_seed=(config['seed']+100000*group+1000*m)%(2**31-100)) for m in range(index,config['group_size'],config['workers'])]
            payload=dict(index=index,output=str(output.relative_to(ROOT)),game_port=config['game_port']+index,
                         config=config,settings=settings,scene=scene,adapter=str(adapter.relative_to(ROOT)) if adapter is not None else None,policy_version=version,
                         members=members,deadline_epoch=deadline_epoch,interface_sha256=interface_sha)
            path=output/'payload.json';atomic_json(path,payload)
            with (output/'worker.log').open('x') as stream:
                proc=subprocess.Popen([sys.executable,'-m','training.interrupt_grpo','worker','--payload',str(path)],cwd=ROOT,
                                      stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append((proc,output))
        while any(proc.poll() is None for proc,_ in processes):
            if time.time()>=deadline_epoch: raise TimeoutError('Global training deadline reached during collection')
            if any(proc.poll() not in (None,0) for proc,_ in processes): raise RuntimeError('Collector failed; group discarded; inspect worker-result.json')
            time.sleep(.5)
        episodes=[]
        for proc,output in processes:
            result=json.loads((output/'worker-result.json').read_text())
            if proc.returncode or result['status']!='complete' or result['cleanup_errors']:
                raise RuntimeError('Collector did not finish cleanly')
            episodes.extend(json.loads(local_path(path).read_text()) for path in result['episodes'])
        if len(episodes)!=config['group_size']: raise ValueError('Incomplete group')
        return sorted(episodes,key=lambda episode:episode['episode_id'])
    finally:
        # Cancel only process groups created here. Give Java its normal save first.
        for proc,_ in processes:
            if proc.poll() is None: proc.terminate()
        end=time.monotonic()+45
        while any(p.poll() is None for p,_ in processes) and time.monotonic()<end: time.sleep(.2)
        for proc,_ in processes:
            if proc.poll() is None: os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)


def gpu_idle():
    device=Path('/sys/class/drm/card1/device');render=Path('/sys/class/drm/renderD128/device')
    if device.resolve()!=render.resolve(): raise RuntimeError('Unexpected exposed GPU mapping')
    users=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            for fd in (proc/'fd').iterdir():
                try: target=os.readlink(fd)
                except OSError: continue
                if target in ('/dev/kfd','/dev/dri/renderD128'):
                    users.append(dict(pid=int(proc.name),command=(proc/'comm').read_text().strip(),device=target));break
        except (OSError,PermissionError): continue
    result=dict(vram_bytes=int((device/'mem_info_vram_used').read_text()),busy=int((device/'gpu_busy_percent').read_text()),users=users,checked_at=utc())
    if result['vram_bytes']>64*1024**2 or result['busy'] or users: raise RuntimeError('GPU is occupied: '+json.dumps(result))
    return result


def run(args):
    config=read_config(args.config);config.update(max_groups=args.max_groups,max_run_seconds=args.max_seconds)
    bounded(args.max_groups,1,8,'max_groups',True);bounded(args.max_seconds,300,3600,'max_seconds',True)
    output=args.output.resolve()
    if output.parent!=ROOT/'runs': raise ValueError('Use a fresh direct child of runs/')
    output.mkdir(exist_ok=False)
    settings=read_settings(json.loads(local_path(config['scenarios']).read_text()))
    contract=interface(config);interface_sha=digest(contract)
    manifest=dict(status='preflight',started_at=utc(),training=True,nine_b_loaded=False,config=config,interface_sha256=interface_sha,
                  gradient_boundary=('text LoRA and shared-backbone value head; base/vision frozen'
                    if config['algorithm']['name']=='ppo' else 'text LoRA only; base/vision frozen; no value head'),groups=[],checkpoints=[])
    atomic_json(output/'interface.json',contract);atomic_json(output/'manifest.json',manifest)
    rows=[];write_metrics(output,rows)
    from scripts.workspace import archive_sources,source_files
    manifest['source_sha256']=archive_sources(output/'workspace-source.zip',source_files())
    started=time.time();deadline_epoch=started+args.max_seconds;deadline=time.monotonic()+args.max_seconds
    manifest.update(deadline_epoch=deadline_epoch,deadline_utc=datetime.fromtimestamp(deadline_epoch,timezone.utc).isoformat())
    def stop(signum,frame): raise TimeoutError('Training hard deadline or cancellation')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(args.max_seconds)
    try:
        # This check happens immediately before model initialization, not at planning time.
        manifest['gpu_preflight']=gpu_idle()
        from training.policy import HFPolicy
        from training.algorithms import trainable_parameters,update_group
        from training.checkpoint import save_checkpoint
        from training.rollout import validate_group
        import torch
        torch.set_num_threads(2)
        policy=HFPolicy(config['policy'],config['seed'],trainable=True,with_value_head=config['algorithm']['name']=='ppo')
        optimizer=torch.optim.AdamW(trainable_parameters(policy),lr=config['optimizer']['learning_rate'])
        manifest.update(status='running',policy=policy.metadata)
        checkpoint=output/'checkpoint-initial';save_checkpoint(checkpoint,policy,optimizer,config,interface_sha,0)
        manifest['checkpoints'].append(str(checkpoint.relative_to(ROOT)));atomic_json(output/'manifest.json',manifest)
        for group in range(args.max_groups):
            # Never start an incomplete group to squeeze into the remaining budget.
            waves=math.ceil(config['group_size']/config['workers'])
            reserve=waves*(config['episode_seconds']+40)+180
            if time.time()+reserve>=deadline_epoch:
                manifest.update(status='budget_stopped',stop_reason='insufficient_time_for_full_group');break
            directory=output/f'group-{group+1:04d}';directory.mkdir()
            scene=generate(settings,config['seed'],group,'train');atomic_json(directory/'scene.private.json',scene)
            before=policy.version
            atomic_json(output/'progress.json',dict(stage='collecting',group=group+1,policy_version=before,at=utc()))
            episodes=collect_group(directory,config,settings,scene,checkpoint/'adapter',before,group,deadline_epoch,interface_sha)
            validate_group(episodes,config['group_size'])
            # Compare freshly loaded immutable collector snapshots to the coordinator
            # before any gradients are applied. BF16 forward paths allow small noise.
            from training.objective import completion_statistics
            errors=[];value_errors=[]
            with torch.no_grad():
                for episode in episodes:
                    for step in episode['steps']:
                        sample=step['sample']
                        scored,value=completion_statistics(policy.model,sample['prompt_ids'],sample['completion_ids'],policy.value_head)
                        errors.append(float((scored-torch.tensor(sample['old_logprobs'],device=scored.device)).abs().max()))
                        if value is not None:value_errors.append(abs(float(value)-sample['old_value']))
            atomic_json(directory/'behavior-check.json',dict(max_abs_logprob_error=max(errors),sample_errors=errors,tolerance=.05,
                max_abs_value_error=max(value_errors,default=None),value_errors=value_errors))
            if max(errors)>.05 or max(value_errors,default=0)>.05:
                raise ValueError('Behavior/critic snapshot differs from the optimizer policy')
            atomic_json(output/'progress.json',dict(stage='optimizing',group=group+1,policy_version=before,at=utc()))
            update=update_group(policy,optimizer,episodes,config['optimizer'],deadline,config['algorithm'],config['seed']+group)
            atomic_json(directory/'update.json',update)
            rewards=[e['reward'] for e in episodes];updates=update.get('updates',[])
            row=dict(group=group+1,algorithm=config['algorithm']['name'],policy_version_before=before,policy_version_after=policy.version,
                     reward_mean=statistics.mean(rewards),reward_min=min(rewards),reward_max=max(rewards),reward_std=statistics.pstdev(rewards),
                     success_rate=statistics.mean(e['success'] for e in episodes),deaths=sum(e['score']['deaths'] for e in episodes),
                     kills=sum(sum(e['score']['kills_by_type'].values()) for e in episodes),health_lost=sum(e['score']['health_lost'] for e in episodes),
                     loss=statistics.mean(u['actor_loss'] for u in updates) if updates else None,optimizer_steps=update['optimizer_steps'],
                     value_loss=statistics.mean(u['value_loss'] for u in updates) if updates and config['algorithm']['name']=='ppo' else None,
                     value_explained_variance=update.get('old_value_explained_variance'),
                     gradient_norm=max((u['gradient_norm'] for u in updates),default=None),
                     approx_kl=statistics.mean(u['approx_kl'] for u in updates) if updates else None,
                     clip_fraction=statistics.mean(u['clip_fraction'] for u in updates) if updates else None,
                     elapsed_seconds=time.time()-started,rewards=rewards,advantages=update['advantages'],scene_id=scene['id'])
            rows.append(row)
            with (output/'metrics.jsonl').open('a') as stream: stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
            write_metrics(output,rows)
            checkpoint=output/f'checkpoint-{group+1:04d}';save_checkpoint(checkpoint,policy,optimizer,config,interface_sha,group+1)
            manifest['checkpoints'].append(str(checkpoint.relative_to(ROOT)));manifest['groups'].append(row)
            atomic_json(output/'manifest.json',manifest)
            print(json.dumps(dict(event='group_complete',**row)),flush=True)
        else: manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=traceback.format_exc(),applied_optimizer_steps_on_failure=getattr(error,'applied_optimizer_steps',0),
                        update_state_uncertain=getattr(error,'update_state_uncertain',False))
    finally:
        signal.alarm(0);manifest['finished_at']=utc();manifest['elapsed_seconds']=time.time()-started
        atomic_json(output/'manifest.json',manifest)
        atomic_json(output/'progress.json',dict(stage=manifest['status'],completed_groups=len(rows),at=utc()))
    return 0 if manifest['status'] in ('complete','budget_stopped') else 1


def evaluate(args):
    """Use common eval scenes/seeds for base, GRPO and PPO actor checkpoints."""
    config=read_config(args.config);config['evaluation']=True
    bounded(args.max_scenes,1,64,'max_scenes',True)
    bounded(args.max_seconds,300,3600,'max_seconds',True)
    adapter=None;version=0;checkpoint_record=None
    if args.checkpoint is not None:
        checkpoint=local_path(str(args.checkpoint))
        checkpoint_record=json.loads((checkpoint/'checkpoint.json').read_text())
        if checkpoint_record['config']['policy']!=config['policy']:
            raise ValueError('Evaluation checkpoint uses a different policy profile')
        adapter=checkpoint/'adapter';version=checkpoint_record['policy_version']
    output=args.output.resolve()
    if output.parent!=ROOT/'runs':raise ValueError('Use a fresh direct child of runs/')
    output.mkdir(exist_ok=False)
    settings=read_settings(json.loads(local_path(config['scenarios']).read_text()))
    contract=interface(config);interface_sha=digest(contract)
    manifest=dict(status='preflight',started_at=utc(),training=False,nine_b_loaded=False,
        split='eval',config=config,interface_sha256=interface_sha,checkpoint=checkpoint_record,
        actor=str(adapter.relative_to(ROOT)) if adapter is not None else 'fresh_base',
        value_head_loaded=False,groups=[])
    atomic_json(output/'interface.json',contract);atomic_json(output/'manifest.json',manifest)
    from scripts.workspace import archive_sources,source_files
    manifest['source_sha256']=archive_sources(output/'workspace-source.zip',source_files())
    started=time.time();deadline_epoch=started+args.max_seconds
    manifest['deadline_epoch']=deadline_epoch
    def stop(signum,frame):raise TimeoutError('Evaluation hard deadline or cancellation')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(args.max_seconds)
    try:
        manifest['gpu_preflight']=gpu_idle()
        manifest['status']='running';atomic_json(output/'manifest.json',manifest)
        for index in range(args.max_scenes):
            waves=math.ceil(config['group_size']/config['workers'])
            if time.time()+waves*(config['episode_seconds']+40)+60>=deadline_epoch:
                manifest['status']='budget_stopped';break
            directory=output/f'group-{index+1:04d}';directory.mkdir()
            scene=generate(settings,config['seed'],index,'eval')
            atomic_json(directory/'scene.private.json',scene)
            episodes=collect_group(directory,config,settings,scene,adapter,version,index,deadline_epoch,interface_sha)
            from training.rollout import validate_group
            validate_group(episodes,config['group_size'])
            if any(e['split']!='eval' or e['credit_assignment']!='frozen-evaluation' for e in episodes):
                raise ValueError('Evaluation collector did not remain frozen on eval scenes')
            row=dict(scene_id=scene['id'],scene=index+1,episodes=len(episodes),
                rewards=[e['reward'] for e in episodes],successes=sum(e['success'] for e in episodes),
                kills=sum(sum(e['score']['kills_by_type'].values()) for e in episodes),
                deaths=sum(e['score']['deaths'] for e in episodes))
            manifest['groups'].append(row);atomic_json(output/'manifest.json',manifest)
            print(json.dumps(dict(event='evaluation_scene_complete',**row)),flush=True)
        else:manifest['status']='complete'
        rewards=[r for g in manifest['groups'] for r in g['rewards']]
        manifest['summary']=dict(episodes=len(rewards),reward_mean=statistics.mean(rewards) if rewards else None,
            successes=sum(g['successes'] for g in manifest['groups']),
            optimizer_steps=0,policy_version=version)
    except BaseException:
        manifest.update(status='failed',error=traceback.format_exc())
    finally:
        signal.alarm(0);manifest['finished_at']=utc();manifest['elapsed_seconds']=time.time()-started
        atomic_json(output/'manifest.json',manifest)
    return 0 if manifest['status'] in ('complete','budget_stopped') else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    train=sub.add_parser('run');train.add_argument('--config',type=Path,default=ROOT/'configs/interrupt/grpo-08b.json')
    train.add_argument('--output',type=Path,required=True);train.add_argument('--max-groups',type=int,required=True);train.add_argument('--max-seconds',type=int,required=True)
    child=sub.add_parser('worker');child.add_argument('--payload',type=Path,required=True)
    evaluate_parser=sub.add_parser('evaluate',help='Frozen base/checkpoint evaluation on fixed eval scenes; no optimizer')
    evaluate_parser.add_argument('--config',type=Path,default=ROOT/'configs/interrupt/grpo-08b.json')
    evaluate_parser.add_argument('--checkpoint',type=Path,help='Complete checkpoint directory; omit for fresh base')
    evaluate_parser.add_argument('--output',type=Path,required=True)
    evaluate_parser.add_argument('--max-scenes',type=int,required=True)
    evaluate_parser.add_argument('--max-seconds',type=int,required=True)
    args=parser.parse_args()
    if args.command=='evaluate':return evaluate(args)
    return worker(args.payload) if args.command=='worker' else run(args)


if __name__=='__main__': raise SystemExit(main())
