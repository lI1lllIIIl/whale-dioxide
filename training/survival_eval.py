"""Frozen three-role natural-survival evaluation, with the training harness contract."""
import argparse
import asyncio
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

from harness.runner import ControllerTransition, HarnessError, HarnessState, Mode, run_harness
from training.config import ROOT, local_path
from training.fragments import GameClock, TaskLifecycle, forced_task_return, generate_task_return_note
from training.generation import output_error, normalize_finish
from training.interface import model_tools
from training.policy import HFPolicy
from training.survival import SurvivalWorld, interface, prepare_server
from harness.local_map import settings as map_settings
from harness.coordinates import COORDINATE_VERSION, coordinate_contract
from harness.runtime_hints import settings as hint_settings, CONTEXT_CHARS
from harness.model_coordinates import model_request, resolve_model_message, unresolved_model_message
from training.vllm_policy import inference_policy, inference_settings
from training.world_workers import workers, concurrency, worker_locks, lock_for
from training.world_checkpoints import (BRANCH_SECONDS, Checkpoint, CheckpointStore, RolloutStart,
    rollout_start_batches, settings as checkpoint_settings)
from training.parallel_survival import collect_round, close as close_world


def validate_evaluation(c):
    c.setdefault('world_concurrency', 1)
    concurrency(c)
    if 'runtime_hints' in c: c['runtime_hints'] = hint_settings(c['runtime_hints'])
    c['inference'] = inference_settings(c.get('inference'))
    context_chars = c.get('max_context_chars', 24000)
    if type(context_chars) is not int or not 1 <= context_chars <= 1000000:
        raise ValueError('evaluation.max_context_chars must be an integer from 1 to 1000000')
    for key in ('max_run_seconds', 'episode_seconds', 'max_turns'):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError('evaluation.'+key+' must be a positive integer')
    if type(c['seed']) is not int: raise ValueError('evaluation.seed must be an integer')
    held_out = c.get('held_out_world_checkpoints')
    capture = c.get('held_out_world_checkpoint_output')
    if held_out:
        if capture:
            raise ValueError('Capture held-out checkpoints from fresh evaluation worlds')
        for path in held_out:
            held_out_checkpoint(path)
    else:
        if capture:
            c['held_out_world_checkpoint_output'] = checkpoint_settings(capture)
        if not isinstance(c['world_seeds'],list) or not c['world_seeds'] or any(
                type(seed) is not int for seed in c['world_seeds']):
            raise ValueError('evaluation.world_seeds must be a nonempty list of integers')


def held_out_checkpoint(path):
    checkpoint = Checkpoint.read(path)
    if checkpoint.state['partition'] != 'held_out':
        raise ValueError('Held-out evaluation requires held-out checkpoint inputs')
    return checkpoint


def evaluation_config(c, checkpoints):
    result = copy.deepcopy(c['training'])
    result.update(copy.deepcopy(c['evaluation']))
    result['local_map'] = map_settings(c['training'].get('local_map'))
    result.update(role='survival-evaluation', split='eval', policy=c['roles']['task']['policy'],
        thinking_policy=c['roles']['thinking']['policy'], interrupt_policy=c['roles']['interrupt']['policy'],
        checkpoints=copy.deepcopy(checkpoints))
    for role in ('task','thinking','interrupt'):
        result[role+'_adapter'] = str(Path(checkpoints[role])/'adapter') if checkpoints[role] else None
    return result


def thinking_evaluation_config(training, checkpoint):
    """Translate the phased experiment's eval split to the frozen harness."""
    if training.get('split') != 'eval' or not checkpoint:
        raise ValueError('Frozen Thinking evaluation requires split=eval and the final checkpoint')
    result = copy.deepcopy(training)
    result.update(role='survival-evaluation', policy=copy.deepcopy(training['task_policy']),
        thinking_policy=copy.deepcopy(training['policy']), thinking_adapter=str(local_path(checkpoint)/'adapter'),
        checkpoints=dict(thinking=checkpoint, task=None, interrupt=None),
        world_seeds=list(range(training['world_seed_start'], training['world_seed_start']+training['max_worlds'])))
    for role in ('task', 'interrupt'): result.setdefault(role+'_adapter', None)
    validate_evaluation(result)
    return result


class EvaluationBoundary(Exception):
    pass


class FrozenRollout:
    """Harness adapter for frozen sampling and the same logical Task budgets."""
    def __init__(self, options, policies, c, *, clock=None):
        if any(policy.trainable for policy in policies.values()):
            raise ValueError('Evaluation requires all three policies to be frozen')
        self.options, self.policies, self.c = options, policies, c
        self.clock = clock or GameClock()
        self.tasks = TaskLifecycle(self.clock,c['task_max_decisions'],c['task_max_seconds'],goal=c['goal'],
                                   runtime_hints=c.get('runtime_hints'), log=options.log)
        if self.tasks.hints.enabled: options.context_reserve_chars = CONTEXT_CHARS
        options.prepare_entry = self.tasks.prepare_entry
        self.runtime = HarnessState()
        self.world_done = False
        self.progress = None
        self.sample_index = 0
        self.task_decision = None
        self.task_ppo_steps = [] if c.get('record_task_ppo') else None
        self.task_ppo_candidate = None
        if self.task_ppo_steps is not None:
            options.before_task_return = self.poll_task_return_progress
        self.generations = {m.value:0 for m in Mode}
        self.transitions = []
        self.tool_results = 0
        self.tool_failures = 0
        self.base_log, self.base_progress = options.log, options.progress
        options.log, options.progress = self.log, self.read_progress
        owner = self
        class Model:
            def __init__(self, mode): self.mode = mode
            async def prepare_cancellation(self):
                prepare = getattr(owner.policies[self.mode], 'prepare_cancellation', None)
                if prepare: await prepare()
            async def complete(self, messages, tools):
                return await owner.complete(self.mode,messages,tools)
            async def admit_controller_action(self, messages, tools):
                await owner.admit_decision(self.mode)
            async def empty_return_note(self, messages):
                if owner.clock.now() >= owner.c['episode_seconds']: return None
                return await generate_task_return_note(owner.tasks, owner.options, owner.runtime,
                    owner.policies[self.mode], messages, 'task_empty_reply', owner.c['seed']+owner.sample_index,
                    min(110, max(.001, owner.run_deadline-time.monotonic())), owner.base_log)
            def accept(self):
                if owner.task_decision is not None:
                    owner.task_decision['decisions'] += 1
                    owner.task_decision = None
                if owner.task_ppo_candidate is not None:
                    owner.task_ppo_steps.append(owner.task_ppo_candidate)
                    owner.task_ppo_candidate = None
            def discard(self):
                owner.task_decision = owner.task_ppo_candidate = None
        for mode, profile in options.modes.items(): profile.model = Model(mode)

    def log(self, kind, data):
        if kind == 'harness_transition':
            self.tasks.transition(data)
            self.transitions.append(copy.deepcopy(data))
        elif kind == 'harness_tool_result':
            self.tasks.record(data['result'])
            self.tool_results += 1
            self.tool_failures += data['result'].get('status') == 'failed'
        step = self.task_ppo_candidate or (self.task_ppo_steps[-1] if self.task_ppo_steps else None)
        if step and data.get('mode') == 'task':
            if step['harness_turn'] == data.get('turn'):
                if kind == 'harness_tool_result':
                    result = data['result']
                    step['environment_results'].append(copy.deepcopy(result))
                    code = result.get('error', {}).get('code')
                    if code:
                        step['invalid_reasons'].append(code)
                elif kind in ('harness_model_output_error','harness_generation_limit'):
                    step['invalid_reasons'].append(data['error']['code'])
        self.base_log(kind,data)

    async def read_progress(self):
        self.progress = await self.base_progress()
        self.tasks.latest_progress = self.progress
        self.tasks.progress_events(self.progress.get('events', []))
        return self.progress

    async def poll_task_return_progress(self):
        progress = await self.read_progress()
        if progress.get('reward') or progress.get('events'):
            self.base_log('global_reward', copy.deepcopy(progress))
        if self.tasks.pending_death:
            await self.tasks.observe(await self.options.modes[Mode.TASK].observe())

    def check_time_budget(self, *, include_episode=True):
        if time.monotonic() >= getattr(self, 'run_deadline', float('inf')):
            raise EvaluationBoundary('evaluation_time_budget')
        if include_episode and self.clock.now() >= self.c['episode_seconds']:
            raise EvaluationBoundary('world_time_budget')

    async def admit_decision(self, mode):
        self.task_decision = self.task_ppo_candidate = None
        await self.tasks.observe(self.runtime.pending_request['observation'])
        if self.progress and 'kill_dragon' in self.progress.get('completed',[]):
            raise EvaluationBoundary('kill_dragon')
        self.check_time_budget()
        if self.runtime.turns - getattr(self, 'turn_start', 0) >= self.c['max_turns']:
            raise EvaluationBoundary('world_turn_budget')

    async def complete(self, mode, messages, tools):
        await self.admit_decision(mode)
        task = self.tasks.current
        reason = forced_task_return(self.tasks) if mode == Mode.TASK else None
        if reason:
            payload = None
            if reason != 'task_death':
                payload = await generate_task_return_note(self.tasks, self.options, self.runtime,
                    self.policies[mode], messages, reason, self.c['seed']+self.sample_index,
                    min(110, max(.001, self.run_deadline-time.monotonic())), self.base_log)
            self.check_time_budget()
            raise ControllerTransition(Mode.THINKING, payload, reason)
        messages = await self.tasks.context(messages, mode, session=self.runtime.sessions.get(mode))
        self.runtime.pending_request['messages'] = copy.deepcopy(messages)
        decision, model_messages = None, messages
        if self.options.coordinate_binding:
            decision, model_messages = model_request(messages, log=self.base_log,
                mode=mode.value, turn=self.runtime.turns, identifiers=self.runtime.identifiers)
        policy = self.policies[mode]
        sample_seed = self.c['seed']+self.sample_index
        self.sample_index += 1
        sample = await policy.sample_async(policy.encode(model_messages,model_tools(tools)),model_tools(tools),
            sample_seed,reference=False,defer_scoring=True,
            max_time=min(110,max(.001,self.run_deadline-time.monotonic())))
        self.generations[mode.value] += 1
        if mode == Mode.TASK and task:
            self.task_decision = task
            observation = self.runtime.pending_request['observation']
            task['progress'] = {k:copy.deepcopy(observation[k]) for k in ('inventory','position','health','dimension')
                                if k in observation}
        normalize_finish(sample)
        self.base_log('generation',dict(coordinate_version=COORDINATE_VERSION,coordinate_space='world',mode=mode.value,sample=sample,eligible_for_update=False,
            task_id=task['task_id'] if task else None))
        self.check_time_budget(include_episode=False)
        if self.task_decision is not None and self.task_ppo_steps is not None and sample['completion_ids']:
            self.task_ppo_candidate = dict(decision_id=uuid.uuid4().hex, harness_turn=self.runtime.turns,
                logical_task_id=task['task_id'], sample=sample, environment_results=[], invalid_reasons=[],
                observation_before=copy.deepcopy(self.runtime.pending_request['observation']))
        error = output_error(sample, allow_text=self.options.controller_assistance and mode == Mode.TASK)
        if error:
            if error.code in ('generation_revoked', 'world_time_budget', 'generation_failure'):
                self.task_decision = self.task_ppo_candidate = None
                if error.code != 'world_time_budget': raise error
                raise EvaluationBoundary(error.code)
            if sample.get('native_message'):
                # A rejected generation is retained as provider history, never
                # resolved or dispatched as a world action.
                error.model_message = (unresolved_model_message(
                    self.runtime.identifiers.resolve_message(sample['message'])) if decision else
                                       copy.deepcopy(sample['message']))
            raise error
        try:
            message = resolve_model_message(decision, sample['message']) if decision else sample['message']
        except HarnessError as error:
            if sample.get('native_message'):
                error.model_message = unresolved_model_message(
                    self.runtime.identifiers.resolve_message(sample['message']))
            raise
        return dict(message=message)

    def task_ppo_record(self, reason, behavior, contract, world_id):
        from training.reward_evidence import boundary_progress
        from training.task_ppo import ROLLOUT_VERSION
        return dict(version=ROLLOUT_VERSION, reason=reason, world_id=world_id,
            behavior=behavior, interface_sha256=contract['sha256'], steps=self.task_ppo_steps,
            capture_start_turn=self.task_ppo_start_turn, tasks=self.tasks.records, final_progress=boundary_progress(self.progress),
            progress_rewards=contract['progress_rewards'], raw_progress_events=self.tasks.raw_progress_events)

    async def evaluate(self):
        self.task_ppo_start_turn = self.runtime.turns
        self.run_deadline = time.monotonic()+self.options.run_timeout_seconds
        end_reason = 'infrastructure_failure'
        try:
            result = await run_harness(self.options,self.c['goal'],state=self.runtime)
            end_reason = result['reason']
            return result
        except EvaluationBoundary as boundary:
            end_reason = str(boundary)
            return dict(reason=str(boundary),mode=self.runtime.mode.value,
                        turns=self.runtime.turns,switches=self.runtime.switches)
        except HarnessError as error:
            if error.code != 'run_budget': raise
            # Only the independent run deadline cancels an in-flight action;
            # the episode window is checked between complete actions.
            reason = 'evaluation_time_budget'
            end_reason = reason
            return dict(reason=reason,mode=self.runtime.mode.value,
                        turns=self.runtime.turns,switches=self.runtime.switches)
        finally:
            self.tasks.finish('world_completed' if end_reason == 'kill_dragon' else
                'infrastructure_failure' if end_reason == 'infrastructure_failure' else 'world_truncated', end_reason)
            self.world_done = True
            self.clock.pause()

    def metrics(self):
        transitions = self.transitions
        return dict(generations=self.generations,tool_results=self.tool_results,tool_failures=self.tool_failures,
            game_seconds=self.clock.now(),mode_switches=self.runtime.switches,
            task_entries=sum(t['to']=='task' and t['from']!='interrupt' for t in transitions),
            task_returns=sum(t['to']=='thinking' and t['from'] in ('task','interrupt') for t in transitions),
            interrupt_entries=sum(t['to']=='interrupt' for t in transitions),
            automatic_interrupts=sum(t.get('reason')=='event_interrupt' for t in transitions),
            interrupt_returns=sum(t['from']=='interrupt' for t in transitions),
            task_state=copy.deepcopy(self.tasks.current), logical_tasks=copy.deepcopy(self.tasks.records),
            raw_progress_events=copy.deepcopy(self.tasks.raw_progress_events),
            runtime_hints=self.tasks.hints.snapshot(),
            external_reward_status='not_connected')


class EvaluationWorld(SurvivalWorld):
    def world_seed(self):
        return self.start.checkpoint.state['world_seed'] if self.start.checkpoint else self.c['world_seeds'][self.index]

    def prepare_world(self, seed):
        # Repeated evaluation seeds need fresh level directories each round.
        # Existing evaluation worlds remain available for inspection.
        return prepare_server(seed,level_name='evaluation-'+uuid.uuid4().hex,lock_fd=self.lock_fd,
                              instance=self.worker['instance'],port=self.worker['port'],checkpoint=self.start.checkpoint)

    def make_collector(self, options):
        options.max_turns = self.c['max_turns']+1
        options.max_context_chars = self.c.get('max_context_chars', 24000)
        # The play window stops admission at a decision boundary. Keep the
        # independent evaluation deadline for draining an already-started turn.
        options.run_timeout_seconds = max(.001,self.deadline-time.monotonic())
        episode_seconds = BRANCH_SECONDS if self.start.kind in ('advancement', 'bottleneck') else self.c['episode_seconds']
        return FrozenRollout(options,self.policies,dict(self.c,seed=self.c['seed']+self.index*100000,
                                                       episode_seconds=episode_seconds))


async def evaluate_worlds(c, policies, out, manifest, contract, deadline, *, lock_fd=None):
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    queue = asyncio.Queue()
    held_out = c.get('held_out_world_checkpoints') or []
    capture = c.get('held_out_world_checkpoint_output')
    checkpoint_store = None
    if c.get('record_task_ppo'):
        if held_out or capture:
            raise ValueError('Task PPO collection and held-out evaluation require separate rollouts')
        if c.get('world_checkpoints'):
            checkpoint_store = CheckpointStore(checkpoint_settings(c['world_checkpoints']))
    if held_out:
        starts = [RolloutStart('held_out_checkpoint', held_out_checkpoint(path)) for path in held_out]
        seeds = [start.checkpoint.state['world_seed'] for start in starts]
        batches = [(0, starts)]
    else:
        seeds = c['world_seeds']
        batches = (rollout_start_batches(c, len(seeds), concurrency(c), store=checkpoint_store)
                   if checkpoint_store else [(0, [RolloutStart() for _ in seeds])])
    save_store = checkpoint_store or (CheckpointStore(capture, partition='held_out') if capture else None)
    resources = workers(c)
    manifest['world_workers'] = resources
    async def worker(slot):
        while not queue.empty() and time.monotonic() < deadline:
            index, start = queue.get_nowait()
            seed = start.checkpoint.state['world_seed'] if start.checkpoint else seeds[index]
            world = EvaluationWorld(c,policies,out/f'world-{index:04d}',index,deadline,contract,
                                    lock_fd=lock_for(lock_fd,slot))
            world.worker = resources[slot]
            episode = dict(world_index=index,world_seed=seed,worker=world.worker,status='running',eligible_for_update=False)
            if save_store or held_out:
                world.start, world.checkpoint_store = start, save_store
                episode['start'] = start.provenance()
            manifest['episodes'].append(episode); save()
            try:
                await world.open()
                if capture and capture.get('initial_only'):
                    checkpoint = await world.capture_world_checkpoint(world.collector.runtime, initial=True)
                    episode['initial_checkpoint'] = str(checkpoint.directory)
                    world.collector.options.settled_action = None
                    world.collector.clock.elapsed = 0.
                    world.collector.clock.started = time.monotonic()
                if c.get('record_task_ppo'):
                    death_log = Path(world.worker['server_directory'])/'logs/latest.log'
                    death_offset = death_log.stat().st_size
                episode['ending'] = await world.collector.evaluate()
                episode.update(final_observation=await world.game.observe(),metrics=world.collector.metrics(),
                               level_name=world.level)
                episode['status'] = ('incomplete' if episode['ending']['reason']=='evaluation_time_budget' else 'completed')
                if c.get('record_task_ppo') and episode['status'] == 'completed':
                    from training.task_ppo import COMPLETE_WORLD_REASONS, death_ledger
                    if episode['ending']['reason'] not in COMPLETE_WORLD_REASONS:
                        raise ValueError('Task PPO requires a complete recorded world boundary')
                    record = world.collector.task_ppo_record(episode['ending']['reason'],
                        manifest['task_ppo_behavior'], contract, world.level)
                    record['start'] = start.provenance()
                    with death_log.open() as stream:
                        stream.seek(death_offset)
                        record['deaths'] = death_ledger(record['raw_progress_events'], stream,
                                                       episode['final_observation']['username'])
                    with (world.directory/'events.jsonl').open() as events:
                        record['progress_events'] = [
                            event for line in events
                            if (event := json.loads(line))['type'] in
                            ('global_reward','harness_tool_result','harness_transition')]
            except BaseException as error:
                episode.update(status='failed',error=repr(error))
                if world.collector:
                    world.collector.tasks.finish('infrastructure_failure', getattr(error, 'code', type(error).__name__))
                    episode['metrics'] = world.collector.metrics()
                if isinstance(error,(asyncio.CancelledError,KeyboardInterrupt)): raise
            finally:
                try: await close_world(world)
                except Exception as error:
                    episode.update(status='failed',cleanup_error=repr(error))
                finally:
                    episode['global_progress'] = world.final_progress
                    episode['success'] = 'kill_dragon' in (world.final_progress or {}).get('completed',[])
                    if world.directory.exists():
                        if c.get('record_task_ppo') and episode['status'] == 'completed':
                            (world.directory/'task-ppo-rollout.json').write_text(json.dumps(record, ensure_ascii=False)+'\n')
                        (world.directory/'result.json').write_text(json.dumps(episode,indent=2,ensure_ascii=False)+'\n')
                    save(); queue.task_done()
    for offset, starts in batches:
        if time.monotonic() >= deadline:
            break
        for index, start in enumerate(starts, offset):
            queue.put_nowait((index, start))
        results = await collect_round([worker(slot) for slot in range(min(concurrency(c),len(starts)))])
        for result in results:
            if isinstance(result,BaseException): raise result
    episodes = manifest['episodes']
    episodes.sort(key=lambda e:e['world_index'])
    completed = sum(e['status']=='completed' for e in episodes)
    manifest['summary'] = dict(worlds=len(episodes),completed_worlds=completed,
        reward=sum((e.get('global_progress') or {}).get('total_reward',0.) for e in episodes),
        deaths=sum((e.get('global_progress') or {}).get('deaths',0) for e in episodes),
        successes=sum(e.get('success',False) for e in episodes),
        game_seconds=sum(e.get('metrics',{}).get('game_seconds',0.) for e in episodes))
    manifest['status'] = 'completed' if completed==len(seeds) else 'incomplete'


def run(c, out):
    out = Path(out).resolve()
    if out==ROOT/'runs' or not out.is_relative_to(ROOT/'runs'): raise ValueError('Use a fresh runs/ output')
    behavior = None
    if c.get('record_task_ppo'):
        from training.task_ppo import checkpoint_identity
        settings = inference_settings(c.get('inference'))
        if not c.get('task_adapter') or (settings['backend'] == 'api' and 'task' in settings['api_models']):
            raise ValueError('Task PPO recording requires a local Task actor and critic checkpoint')
        behavior, _ = checkpoint_identity(local_path(c['task_adapter']).parent)
    out.mkdir(exist_ok=False)
    (out/'resolved-config.json').write_text(json.dumps(c,indent=2)+'\n')
    from scripts.workspace import archive_sources, source_files
    hashes = archive_sources(out/'workspace-source.zip',source_files())
    contract = interface(c)
    kind = 'frozen-survival-evaluation'
    if behavior is not None:
        kind = 'frozen-task-ppo-collection'
    elif c.get('held_out_world_checkpoints'):
        kind = 'frozen-held-out-checkpoint-evaluation'
    elif c.get('held_out_world_checkpoint_output'):
        kind = 'frozen-held-out-fresh-evaluation'
    manifest = dict(status='preparing',kind=kind,eligible_for_update=False,
        started_at_utc=datetime.now(timezone.utc).isoformat(),config=c,interface=contract,
        source_sha256=hashes,episodes=[])
    if behavior is not None:
        manifest['task_ppo_behavior'] = behavior
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save(); started=time.monotonic(); deadline=started+c['max_run_seconds']
    try:
        from scripts.server_control import server_lock
        with worker_locks(c) as lock_fd:
            async def evaluate():
                runtime = None
                api_policies = {}
                try:
                    settings = inference_settings(c.get('inference'))
                    manifest['inference'] = settings; save()
                    if settings['backend']=='vllm':
                        from training.vllm_policy import VLLMPolicies
                        def log(kind,data):
                            manifest.setdefault('inference_events',[]).append(
                                dict(kind=kind,elapsed_seconds=time.monotonic()-started,**data)); save()
                        runtime = VLLMPolicies(settings,log)
                        policies = await runtime.load(c)
                    else:
                        if settings['backend'] == 'api':
                            from training.api_policy import APIPolicy
                            api_policies = {Mode(role): APIPolicy(options)
                                            for role, options in settings['api_models'].items()}
                            # Verify the selected cancellation guarantee before
                            # loading local peers or opening a game world.
                            if c.get('interrupts', {}).get('enabled'):
                                for policy in api_policies.values(): await policy.prepare_cancellation()
                        policies = {mode:HFPolicy(c['policy' if mode==Mode.TASK else mode.value+'_policy'],c['seed'],
                            trainable=False,enable_thinking=mode in (Mode.THINKING, Mode.TASK),
                            adapter_dir=local_path(c[mode.value+'_adapter']) if c[mode.value+'_adapter'] else None)
                            for mode in Mode if mode not in api_policies}
                        for policy in policies.values():
                            policy.config = inference_policy(policy.config, settings)
                            policy.metadata['max_context_tokens'] = policy.config['max_context_tokens']
                        if any(p.requires_grad for policy in policies.values() for p in policy.model.parameters()):
                            raise ValueError('Evaluation policies must have no gradients')
                        policies.update(api_policies)
                    if behavior is not None:
                        from training.task_ppo import verify_policy
                        verify_policy(policies[Mode.TASK], behavior)
                        if settings['backend'] == 'vllm':
                            policies[Mode.TASK].record_logprobs = True
                    manifest.update(status='running',policies={m.value:p.metadata for m,p in policies.items()},
                                    policy_versions={m.value:p.version for m,p in policies.items()}); save()
                    await evaluate_worlds(c,policies,out,manifest,contract,deadline,lock_fd=lock_fd)
                finally:
                    for policy in api_policies.values(): await policy.close()
                    if runtime: runtime.close()
            asyncio.run(evaluate())
    except BaseException as error:
        manifest.update(status='interrupted' if isinstance(error,(KeyboardInterrupt,asyncio.CancelledError)) else 'failed',
                        error=repr(error))
        raise
    finally:
        manifest.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started)
        save()
    return manifest


def main():
    from training.alternating import load_config
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('validate','evaluate'))
    p.add_argument('--config',required=True)
    p.add_argument('--set',dest='overrides',action='append',default=[])
    p.add_argument('--output')
    p.add_argument('--thinking-experiment', action='store_true')
    p.add_argument('--record-task-ppo', action='store_true')
    p.add_argument('--pure-model', action='store_true', help='Disable combat reflexes and automatic empty Task returns')
    args=p.parse_args()
    if args.thinking_experiment:
        if args.overrides: raise ValueError('Thinking experiment uses its saved configuration')
        source = json.loads(Path(args.config).read_text())
        c = thinking_evaluation_config(source, source.get('initial_checkpoint'))
    else:
        shared=load_config(args.config,args.overrides,for_evaluation=True)
        c=evaluation_config(shared,{r:e['checkpoint'] for r,e in shared['roles'].items()})
    if args.pure_model:
        c['controller_assistance'] = False
    if args.record_task_ppo:
        c['record_task_ppo'] = True
    if args.command=='validate':
        print(json.dumps(dict(valid=True,config=c,interface=interface(c)),indent=2)); return
    if not args.output: raise ValueError('--output is required')
    result=run(c,args.output)
    if result['status']!='completed': raise SystemExit('Frozen evaluation stopped: '+result['status'])


if __name__=='__main__': main()
