"""On-policy multi-world collection with a barrier before every shared update.

The game collectors overlap. HF inference remains serialized by HFPolicy's
process-wide execution lock; this module does not create model replicas.
"""
import asyncio
import copy
import json
import subprocess
import time

from harness.runner import HarnessError, Mode, TransportError
from training.fragments import WorldBoundary
from training.thinking_segments import (NoTrainablePrefix, require_scorer,
    score_behavior_samples, retained_episode, scoring_request, apply_scores)
from training.world_workers import concurrency, lock_for


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


async def finish(task, *, propagate_cancel=True):
    """Drain owned cleanup even when the caller receives repeated cancellation."""
    cancelled = False
    while not task.done():
        try: await asyncio.shield(task)
        except asyncio.CancelledError: cancelled = True
    result = task.result()
    if cancelled and propagate_cancel: raise asyncio.CancelledError()
    return result


async def close(world):
    await finish(asyncio.create_task(world.close()))


async def collect_round(calls):
    tasks = [asyncio.create_task(call) for call in calls]
    try:
        # A failed world does not cancel an independent world's tool or model
        # request. All owned requests have drained before the barrier returns.
        return await asyncio.gather(*tasks, return_exceptions=True)
    except BaseException:
        for task in tasks: task.cancel()
        await finish(asyncio.ensure_future(asyncio.gather(*tasks, return_exceptions=True)), propagate_cancel=False)
        raise


def partial(world, error):
    if not world.collector: return
    world.collector.tasks.finish('infrastructure_failure', getattr(error, 'code', type(error).__name__))
    write(world.directory/'interrupted-state.json', dict(eligible_for_update=False,
        resumable_checkpoint=False, error=repr(error), fragment=world.collector.fragment,
        harness=world.collector.runtime.snapshot(), task=world.collector.tasks.current,
        logical_tasks=world.collector.tasks.records, raw_progress_events=world.collector.tasks.raw_progress_events))


async def train(c, policies, optimizer, out, manifest, contract, deadline, *, lock_fd=None, scorer=None):
    from training.survival import SurvivalWorld, update_group, save_checkpoint
    thinking = c['role'] == 'survival-thinking'
    mode = Mode.THINKING if thinking else Mode.TASK
    if thinking: require_scorer(scorer)
    policy = policies[mode]
    slots, next_world, group = {}, 0, 0
    def save(): write(out/'manifest.json', manifest)
    manifest['sampling'] = dict(world_concurrency=concurrency(c), policy_barrier=True,
        update_unit='one batch of at most one trajectory per active world',
        hf_execution='serialized model execution; concurrent game collectors')

    async def task_fragment(world):
        if world.collector is None: await world.open()
        await world.resume()
        try: return await world.collector.collect()
        except WorldBoundary as boundary:
            write(world.directory/'partial-fragment.json', dict(eligible_for_update=False,
                reason=str(boundary), fragment=world.collector.fragment,
                harness=world.collector.runtime.snapshot()))
            return None

    async def thinking_segment(world):
        error = None
        try:
            await world.open()
            while True:
                try:
                    await world.resume()
                    fragment = await world.collector.collect()
                    write(world.directory/f"fragment-{fragment['fragment_index']:04d}.json", fragment)
                    if world.collector.world_done: break
                except WorldBoundary as boundary:
                    world.entry['collection_reason'] = str(boundary); break
                except (TransportError, subprocess.SubprocessError) as caught:
                    error = caught
                    world.entry['collection_reason'] = getattr(caught, 'code', type(caught).__name__)
                    world.collector.tasks.finish('infrastructure_failure', world.entry['collection_reason']); break
                except HarnessError as caught:
                    if caught.code != 'run_budget': raise
                    world.entry['collection_reason'] = 'run_budget'
                    world.collector.tasks.finish('world_truncated', 'run_budget'); break
            world.entry.setdefault('collection_reason', world.collector.stop_reason or 'world_finished')
            world.collector.retain_thinking_tail()
        finally:
            await close(world)
            if world.collector: world.collector.clock.pause()
        if world.final_progress:
            world.collector.tasks.progress_events(world.final_progress.get('events', []))
        if error is not None:
            world.entry['collection_error'] = repr(error)
        write(world.directory/'raw-segment.json', dict(eligible_for_update=False,
            collection_reason=world.entry['collection_reason'], collection_error=repr(error) if error else None,
            steps=world.collector.thinking_steps, fragment=world.collector.fragment,
            harness=world.collector.runtime.snapshot(), logical_tasks=world.collector.tasks.records,
            task=world.collector.tasks.current, raw_progress_events=world.collector.tasks.raw_progress_events,
            decision_evidence=world.collector.decision_evidence, final_progress=world.final_progress))
        return world

    applied = 0
    error_active = False
    try:
        while group < c['max_groups'] and time.monotonic()+300 < deadline:
            for slot in range(concurrency(c)):
                if slot not in slots and next_world < c['max_worlds']:
                    # Index modulo capacity maps each world to its configured
                    # slot. Replacements use the free slot explicitly.
                    index = next_world; next_world += 1
                    world = SurvivalWorld(c, policies, out/f'world-{index:04d}', index,
                        deadline, contract, lock_fd=lock_for(lock_fd, slot))
                    if getattr(world, 'worker', None) is not None:
                        from training.world_workers import workers
                        world.worker = workers(c)[slot]
                    world.entry = dict(world_index=index, slot=slot, status='collecting', policy_version=policy.version)
                    manifest.setdefault('worlds', []).append(world.entry)
                    slots[slot] = world
            if not slots: break
            save()
            current = list(slots.items())
            version = policy.version
            results = await collect_round([(thinking_segment if thinking else task_fragment)(w) for _,w in current])
            episodes, accepted, fatal = [], [], []
            # All model workers are idle here. Scoring and PPO may now access
            # shared weights without racing another world's generate().
            for (slot,world), result in zip(current, results):
                if isinstance(result, BaseException):
                    world.entry.update(status='failed', error=repr(result)); partial(world, result)
                    if not isinstance(result, (TransportError, subprocess.SubprocessError, NoTrainablePrefix)):
                        fatal.append(result)
                    await close(world); slots.pop(slot)
                    continue
                try:
                    if thinking:
                        score_behavior_samples(world.collector)
                        write(world.directory/'behavior-samples.json', world.collector.thinking_steps)
                        episode = retained_episode(world.collector, collection_reason=world.entry['collection_reason'])
                        evidence = world.directory/f'update-{group:04d}'; evidence.mkdir()
                        request = scoring_request(episode,c,scorer)
                        write(evidence/'reward-input.json', request)
                        try: scores = await scorer.score(copy.deepcopy(request))
                        except BaseException as error:
                            write(evidence/'reward-error.json', dict(error=repr(error))); raise
                        finally:
                            if getattr(scorer,'last_audit',None) is not None:
                                write(evidence/'reward-scorer-audit.json', scorer.last_audit)
                        write(evidence/'reward-output.json', scores)
                        apply_scores(episode,request,scores)
                        write(evidence/'reward-accounting.json', episode['reward_accounting'])
                    else: episode = result
                    if episode is not None:
                        if episode['policy_version'] != version or policy.version != version:
                            raise ValueError('Policy changed during parallel sampling round')
                        episodes.append(episode); accepted.append(world)
                        write(world.directory/f'episode-{group:04d}.json', episode)
                    if thinking or episode is None or world.collector.world_done:
                        await close(world); slots.pop(slot)
                        world.entry['status'] = 'collected'
                except NoTrainablePrefix as error:
                    world.entry.update(status='no_trainable_data', error=repr(error))
                    slots.pop(slot, None)
            if fatal: raise fatal[0]
            if not episodes:
                save(); continue
            directory = out/f'group-{group:04d}'; directory.mkdir()
            write(directory/'episodes.json', episodes)
            update = update_group(policy,optimizer,episodes,c['optimizer'],deadline,c['algorithm'],seed=c['seed']+group)
            applied = update['optimizer_steps']
            result = dict(group=group, world_indices=[w.entry['world_index'] for w in accepted],
                trajectories=len(episodes), policy_version_before=version, policy_version_after=policy.version,
                checkpoint_status='saving', **update)
            manifest['groups'].append(result); manifest['optimizer_steps'] += applied; save()
            write(directory/'result.json', result)
            if not thinking:
                write(directory/'continuations.json', {str(slot):world.snapshot() for slot,world in slots.items()})
            save_checkpoint(directory,policy,optimizer,c,contract['sha256'],group+1)
            result['checkpoint_status'] = 'complete'; applied = 0
            for world in accepted: world.entry['policy_version_after'] = policy.version
            group += 1; save()
    except BaseException as error:
        error_active = True
        manifest['applied_optimizer_steps_before_error'] = getattr(error,'applied_optimizer_steps',applied)
        manifest['update_state_uncertain'] = getattr(error,'update_state_uncertain',False)
        manifest['policy_version_after_error'] = policy.version
        raise
    finally:
        cleanup = asyncio.ensure_future(asyncio.gather(
            *(close(world) for world in slots.values()), return_exceptions=True))
        cancelled = False
        try: results = await finish(cleanup, propagate_cancel=not error_active)
        except asyncio.CancelledError:
            results = cleanup.result(); cancelled = True
        errors = [repr(result) for result in results if isinstance(result, BaseException)]
        if errors: manifest['cleanup_errors'] = errors
        for world in slots.values():
            if world.entry['status'] == 'collecting': world.entry['status'] = 'stopped'
        manifest['policy_version_final'] = policy.version
        manifest['failed_worlds'] = sum(entry['status']=='failed' or 'collection_error' in entry
            for entry in manifest.get('worlds', []))
        save()
        if cancelled: raise asyncio.CancelledError()
    if manifest.get('cleanup_errors'):
        raise RuntimeError('Parallel world cleanup failed: '+repr(manifest['cleanup_errors']))
    if manifest.get('failed_worlds') and not manifest['groups']:
        raise RuntimeError('No parallel world produced a trainable batch; see world failures')
    if not manifest['groups'] and any(entry['status']=='no_trainable_data' for entry in manifest.get('worlds', [])):
        raise NoTrainablePrefix('No parallel world produced an eligible Thinking prefix')
