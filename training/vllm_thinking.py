"""Thinking PPO with separate compiled-vLLM collection and HF update processes.

One behavior version collects all worlds before external scoring or PPO. No
inference engine survives into the optimizer process. Native sampled-token
logprobs remain PPO's behavior likelihoods; HF supplies the pre-decision critic.
"""
import argparse
import asyncio
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from harness.runner import HarnessError, Mode
from training.config import ROOT, local_path, bounded
from training.fragments import WorldBoundary
from training.parallel_survival import collect_round, close, write
from training.survival import (SurvivalWorld, interface, validate_config,
    initialize_stage, stage_checkpoint)
from training.thinking_segments import (configured_scorer, retained_episode,
    ADVANCEMENT_MODE, score_retained_episode, NoTrainablePrefix)
from training.vllm_policy import VLLMPolicies, inference_settings, inference_policy
from training.world_workers import worker_locks, lock_for, concurrency
from training.world_checkpoints import (BRANCH_SECONDS, CheckpointStore,
    rollout_start_batches, settings as checkpoint_settings)


def load_config(path):
    c = validate_config(json.loads(Path(path).read_text()))
    if c['role'] != 'survival-thinking':
        raise ValueError('This entry collects terminal Thinking prefixes')
    c['inference'] = inference_settings(c.get('inference'))
    bounded(c['optimizer'].get('completion_chunk_tokens',128), 1, 2048, 'completion_chunk_tokens', True)
    if c['inference']['backend'] != 'vllm':
        raise ValueError('Select the vLLM sampling backend')
    # PPO consumes raw behavior likelihoods. Keep the existing unfiltered
    # sampling contract instead of silently training against another density.
    if any(c['policy'][k] != v for k,v in dict(temperature=1., top_p=1., top_k=0).items()):
        raise ValueError('Thinking PPO requires unfiltered behavior sampling')
    for key in ('policy', 'task_policy', 'interrupt_policy'):
        c[key] = inference_policy(c[key], c['inference'])
    for key, default in (('rounds', 3), ('collect_timeout_seconds', 2700),
                         ('update_timeout_seconds', 3600)):
        c.setdefault(key, default)
        if type(c[key]) is not int or c[key] < 1: raise ValueError('Invalid '+key)
    if c.get('world_checkpoints') is not None:
        c['world_checkpoints'] = checkpoint_settings(c['world_checkpoints'])
    if c.get('initial_checkpoint'):
        stage_checkpoint(c['initial_checkpoint'], c, interface(c))
    return c


def sampling_config(c):
    result = copy.deepcopy(c)
    result.update(policy=c['task_policy'], thinking_policy=c['policy'],
        thinking_adapter=(str(Path(c['initial_checkpoint'])/'adapter')
            if c.get('initial_checkpoint') else None))
    return result


class CollectionWorld(SurvivalWorld):
    def make_collector(self, options):
        collector = super().make_collector(options)
        collector.defer_behavior_scoring = True
        collector.pause_between_fragments = False
        collector.finish_action_after_time_budget = True
        collector.generation_budget = lambda: max(.001, min(110,
            self.deadline-time.monotonic()-120))
        return collector


async def collect_worlds(c, policies, out, manifest, contract, deadline, locks):
    checkpoint_config = c.get('world_checkpoints')
    store = CheckpointStore(checkpoint_config) if checkpoint_config else None

    async def one(index, start):
        world = CollectionWorld(c, policies, out/f'world-{index:04d}', index,
            deadline, contract, lock_fd=lock_for(locks, index % concurrency(c)))
        if store:
            world.start, world.checkpoint_store = start, store
        entry = dict(world_index=index, world_seed=world.world_seed(), status='collecting')
        if store:
            entry.update(start=start.provenance(), world_budget_seconds=(
                BRANCH_SECONDS if start.checkpoint else c['episode_seconds']))
        manifest['worlds'].append(entry)
        write(out/'manifest.json', manifest)
        try:
            await world.open()
            while True:
                try:
                    fragment = await world.collector.collect()
                    write(world.directory/f"fragment-{fragment['fragment_index']:04d}.json", fragment)
                    if world.collector.world_done: break
                except WorldBoundary as error:
                    entry['collection_reason'] = str(error); break
                except HarnessError as error:
                    if error.code != 'run_budget': raise
                    entry['collection_reason'] = 'run_budget'
                    world.collector.tasks.finish('world_truncated', 'run_budget'); break
            entry.setdefault('collection_reason', world.collector.stop_reason or 'world_finished')
            world.collector.retain_thinking_tail()
            # Select before close/finalize events, preserving the existing
            # completed-Task prefix contract and excluding an unfinished tail.
            episode = retained_episode(world.collector, collection_reason=entry['collection_reason'])
            if store:
                episode.update(start=entry['start'], world_budget_seconds=entry['world_budget_seconds'])
            write(world.directory/'episode.json', episode)
            entry.update(status='collected', decisions=len(episode['steps']),
                reward=None, retained_seconds=episode['game_seconds'],
                game_seconds=world.collector.clock.now(), episode=str((world.directory/'episode.json').relative_to(ROOT)),
                final_observation=world.collector.observation, selection=episode['selection'])
        except NoTrainablePrefix as error:
            entry.update(status='no_trainable_data', error=repr(error))
        except BaseException as error:
            entry.update(status='failed', error=repr(error))
            if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt)): raise
        finally:
            if world.collector:
                write(world.directory/'raw-segment.json', dict(eligible_for_update=False,
                    steps=world.collector.thinking_steps, fragment=world.collector.fragment,
                    harness=world.collector.runtime.snapshot(), logical_tasks=world.collector.tasks.records,
                    raw_progress_events=world.collector.tasks.raw_progress_events,
                    decision_evidence=world.collector.decision_evidence))
            try: await close(world)
            except BaseException as error:
                entry.update(status='failed', cleanup_error=repr(error))
                if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt)): raise
            if world.final_progress: entry['final_progress'] = world.final_progress
            write(out/'manifest.json', manifest)
        return entry

    # Freeze the archive view for the whole sampling batch, even if available
    # server capacity requires multiple dispatches to play those starts.
    capacity = concurrency(c)
    for offset, starts in rollout_start_batches(c, c['max_worlds'], capacity, store=store):
        for dispatch in range(0, len(starts), capacity):
            results = await collect_round([one(offset+i, starts[i])
                for i in range(dispatch, min(dispatch+capacity, len(starts)))])
            for result in results:
                if isinstance(result, BaseException): raise result


async def collect(c, out):
    deadline = time.monotonic()+c['collect_timeout_seconds']
    contract = interface(c)
    manager = VLLMPolicies(c['inference'], log=lambda kind,data: print(json.dumps(dict(type=kind,data=data)),flush=True))
    manifest = dict(status='loading', worlds=[], config=c, interface_sha256=contract['sha256'],
        collection_boundary=dict(world_freeze=False, fragment_clock_pause=False,
            episode_cutoff='finish current model generation and tool; admit no new generation'),
        started_at_utc=datetime.now(timezone.utc).isoformat())
    write(out/'manifest.json', manifest)
    try:
        with worker_locks(c) as locks:
            policies = await manager.load(sampling_config(c))
            policies[Mode.THINKING].record_logprobs = True
            manifest.update(status='collecting', policies={m.value:p.metadata for m,p in policies.items()},
                behavior_version=policies[Mode.THINKING].version)
            write(out/'manifest.json', manifest)
            await collect_worlds(c,policies,out,manifest,contract,deadline,locks)
        manifest['failed_worlds'] = sum(w['status']=='failed' for w in manifest['worlds'])
        if not any(w['status']=='collected' for w in manifest['worlds']):
            raise NoTrainablePrefix('No world produced an eligible Thinking prefix')
        manifest['status'] = 'completed'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error)); raise
    finally:
        try: manager.close()
        finally:
            manifest['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
            write(out/'manifest.json', manifest)


async def score_episodes(c, collection, out, scorer):
    source = json.loads((collection/'manifest.json').read_text())
    if source['status'] not in ('completed','failed'):
        raise ValueError('Collection is still active; wait for all workers to drain')
    episodes = []
    for entry in sorted(source['worlds'], key=lambda w:w['world_index']):
        if entry['status'] != 'collected': continue
        episode = json.loads(local_path(entry['episode']).read_text())
        directory = out/f"world-{entry['world_index']:04d}"; directory.mkdir()
        write(directory/'episode.json', episode)
        scoring = dict(c, episode_seconds=episode['world_budget_seconds']) if 'world_budget_seconds' in episode else c
        await score_retained_episode(episode, scoring, scorer, directory, write)
        write(directory/'episode.json',episode)
        episodes.append(episode)
    if not episodes: raise NoTrainablePrefix('No retained trajectories to update')
    return episodes


def score_behavior(policy, episodes):
    for episode in episodes:
        if episode['policy_version'] != policy.version: raise ValueError('Behavior version differs from update policy')
        for step in episode['steps']:
            sample = step['sample']
            if 'behavior_logprobs' not in sample: raise ValueError('Missing native vLLM behavior likelihoods')
            policy.score_sample(sample)


def update(c, collection, out):
    # External scoring finishes before any GPU model or optimizer is created.
    scorer = configured_scorer(c)
    source=json.loads((collection/'manifest.json').read_text())
    phase = 'advancement_scoring' if c.get('thinking_reward_source') == ADVANCEMENT_MODE else 'external_scoring'
    manifest = dict(status=phase, groups=[], optimizer_steps=0, config=c,
        collection=str(collection.relative_to(ROOT)), collection_status=source['status'],
        excluded_worlds=[copy.deepcopy(w) for w in source['worlds'] if w['status']!='collected'],
        started_at_utc=datetime.now(timezone.utc).isoformat())
    write(out/'manifest.json',manifest)
    started = time.monotonic()
    applied=0
    try:
        episodes = asyncio.run(score_episodes(c,collection,out,scorer))
        manifest['status'] = 'behavior_scoring'; write(out/'manifest.json',manifest)
        import torch
        from training.policy import HFPolicy
        from training.algorithms import trainable_parameters, update_group
        from training.checkpoint import save_checkpoint
        contract = interface(c)
        c = copy.deepcopy(c); c['role_interface_sha256'] = contract['role_sha256']
        policy = HFPolicy(c['policy'],c['seed'],trainable=True,with_value_head=True,enable_thinking=True)
        optimizer = torch.optim.AdamW(trainable_parameters(policy),lr=c['optimizer']['learning_rate'])
        if c.get('initial_checkpoint'):
            manifest['initialization'] = initialize_stage(c['initial_checkpoint'],policy,optimizer,c,contract)
        version = policy.version
        score_behavior(policy,episodes)
        group = out/'group-0000'; group.mkdir()
        write(group/'episodes.json',episodes)
        manifest['status']='ppo_update'; write(out/'manifest.json',manifest)
        result = update_group(policy,optimizer,episodes,c['optimizer'],
            started+c['update_timeout_seconds'],c['algorithm'],seed=c['seed'])
        applied=result['optimizer_steps']
        result.update(group=0, trajectories=len(episodes), decisions=sum(len(e['steps']) for e in episodes),
            rewards=[e['reward'] for e in episodes], policy_version_before=version,
            policy_version_after=policy.version, checkpoint_status='saving')
        write(group/'result.json',result)
        save_checkpoint(group,policy,optimizer,c,contract['sha256'],1)
        result['checkpoint_status']='complete'; write(group/'result.json',result)
        manifest.update(status='completed', groups=[result], optimizer_steps=result['optimizer_steps'],
            policy_version_final=policy.version, checkpoint=str(group.relative_to(ROOT)),
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        print(json.dumps(result),flush=True)
    except BaseException as error:
        manifest.update(status='failed',error=repr(error),
            applied_optimizer_steps_before_error=getattr(error,'applied_optimizer_steps',applied),
            update_state_uncertain=getattr(error,'update_state_uncertain',False))
        raise
    finally:
        manifest.update(wall_seconds=time.monotonic()-started,finished_at_utc=datetime.now(timezone.utc).isoformat())
        write(out/'manifest.json',manifest)


def launch(command, timeout):
    from training.alternating import launch_stage
    launch_stage(['timeout','--signal=INT','--kill-after=90s',str(timeout)+'s',*command],cwd=ROOT,check=True)


def train(c, out, *, run=launch, initial_collection=None):
    configured_scorer(c)  # Runtime credential read, never printed or archived.
    from scripts.workspace import archive_sources, source_files
    hashes=archive_sources(out/'workspace-source.zip',source_files())
    manifest=dict(status='running',config=c,source_sha256=hashes,rounds=[],
        initial_checkpoint=c.get('initial_checkpoint'),checkpoint=c.get('initial_checkpoint'),
        started_at_utc=datetime.now(timezone.utc).isoformat())
    write(out/'resolved-config.json',c); write(out/'manifest.json',manifest)
    deadline=time.monotonic()+c['max_run_seconds']
    try:
        for index in range(c['rounds']):
            stage=copy.deepcopy(c)
            stage.update(initial_checkpoint=manifest['checkpoint'],
                world_seed_start=c['world_seed_start']+index*c['max_worlds'])
            directory=out/f'round-{index:04d}'; directory.mkdir()
            config_path=directory/'config.json'; write(config_path,stage)
            entry=dict(index=index,status='collecting',initial_checkpoint=stage['initial_checkpoint'],
                config=str(config_path.relative_to(ROOT)))
            collection=directory/'collect'
            if index==0 and initial_collection is not None:
                collection=local_path(str(initial_collection))
                from training.checkpoint import digest
                source=json.loads((collection/'manifest.json').read_text())
                if source['status'] not in ('completed','failed'):
                    raise ValueError('Initial collection is still active')
                # Reward accounting is performed after collection and may be
                # repaired without regenerating actions. Preserve both source
                # interfaces; require the same actor and actual task instead.
                for key in ('policy','initial_checkpoint','goal'):
                    if source['config'].get(key)!=stage.get(key):
                        raise ValueError('Initial collection uses a different '+key)
                entry.update(reused_collection=str(collection.relative_to(ROOT)),
                    collection_manifest_sha256=digest(collection/'manifest.json'),
                    collection_source_status=source['status'],
                    collection_interface_sha256=source['interface_sha256'],
                    update_interface_sha256=interface(stage)['sha256'])
            manifest['rounds'].append(entry); write(out/'manifest.json',manifest)
            for phase,limit in (('collect',c['collect_timeout_seconds']),('update',c['update_timeout_seconds'])):
                if phase=='collect' and index==0 and initial_collection is not None: continue
                command=[sys.executable,'-u','-B','-m','training.vllm_thinking',phase,
                    '--config',str(config_path),'--output',str(directory/phase)]
                if phase=='update': command.extend(['--collection',str(collection)])
                entry['status']=phase; write(out/'manifest.json',manifest)
                remaining=int(deadline-time.monotonic())
                if remaining<=0: raise TimeoutError('Training run budget exhausted')
                run(command,min(limit,remaining))
                result=json.loads((directory/phase/'manifest.json').read_text())
                if result['status']!='completed': raise RuntimeError(phase+' did not complete')
            entry.update(status='completed',checkpoint=result['checkpoint'],
                optimizer_steps=result['optimizer_steps'],policy_version=result['policy_version_final'])
            manifest['checkpoint']=result['checkpoint']; write(out/'manifest.json',manifest)
        manifest['status']='completed'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        manifest['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        write(out/'manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('validate','train','collect','update'))
    parser.add_argument('--config',required=True)
    parser.add_argument('--output')
    parser.add_argument('--collection')
    args=parser.parse_args()
    source = json.loads(Path(args.config).read_text())
    if source.get('split') == 'eval':
        if args.command != 'collect': raise ValueError('Eval split only supports frozen collection')
        if not args.output: raise ValueError('--output is required')
        from training.survival_eval import thinking_evaluation_config, run as frozen_run
        result = frozen_run(thinking_evaluation_config(source, source.get('initial_checkpoint')), args.output)
        if result['status'] != 'completed': raise RuntimeError('Frozen evaluation did not complete')
        return
    c=load_config(args.config)
    if args.command=='validate':
        print(json.dumps(dict(valid=True,config=c),indent=2)); return
    if not args.output: raise ValueError('--output is required')
    out=local_path(args.output)
    if out==ROOT/'runs' or not out.is_relative_to(ROOT/'runs'): raise ValueError('Use a fresh runs/ output')
    out.mkdir(exist_ok=False)
    if args.command=='train': train(c,out,initial_collection=args.collection)
    elif args.command=='collect': asyncio.run(collect(c,out))
    else:
        if not args.collection: raise ValueError('--collection is required')
        update(c,local_path(args.collection),out)


if __name__=='__main__': main()
