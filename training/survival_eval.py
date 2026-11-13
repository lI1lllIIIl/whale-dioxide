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
from training.fragments import GameClock, TaskLifecycle
from training.interface import model_tools
from training.policy import HFPolicy
from training.survival import SurvivalWorld, interface, prepare_server
from harness.local_map import settings as map_settings


def validate_evaluation(c):
    for key in ('max_run_seconds', 'episode_seconds', 'max_turns'):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError('evaluation.'+key+' must be a positive integer')
    if type(c['seed']) is not int: raise ValueError('evaluation.seed must be an integer')
    if not isinstance(c['world_seeds'],list) or not c['world_seeds'] or any(
            type(seed) is not int for seed in c['world_seeds']):
        raise ValueError('evaluation.world_seeds must be a nonempty list of integers')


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


class EvaluationBoundary(Exception):
    pass


class FrozenRollout:
    """Harness adapter for frozen sampling and the same logical Task budgets."""
    def __init__(self, options, policies, c, *, clock=None):
        if any(policy.trainable for policy in policies.values()):
            raise ValueError('Evaluation requires all three policies to be frozen')
        self.options, self.policies, self.c = options, policies, c
        self.clock = clock or GameClock()
        self.tasks = TaskLifecycle(self.clock,c['task_max_decisions'],c['task_max_seconds'])
        self.runtime = HarnessState()
        self.world_done = False
        self.progress = None
        self.sample_index = 0
        self.task_decision = None
        self.generations = {m.value:0 for m in Mode}
        self.transitions = []
        self.tool_results = 0
        self.tool_failures = 0
        self.base_log, self.base_progress = options.log, options.progress
        options.log, options.progress = self.log, self.read_progress
        owner = self
        class Model:
            def __init__(self, mode): self.mode = mode
            async def complete(self, messages, tools):
                return await owner.complete(self.mode,messages,tools)
            def accept(self):
                if owner.task_decision is not None:
                    owner.task_decision['decisions'] += 1
                    owner.task_decision = None
            def discard(self): owner.task_decision = None
        for mode, profile in options.modes.items(): profile.model = Model(mode)

    def log(self, kind, data):
        if kind == 'harness_transition':
            self.tasks.transition(data)
            self.transitions.append(copy.deepcopy(data))
        elif kind == 'harness_tool_result':
            self.tasks.record(data['result'])
            self.tool_results += 1
            self.tool_failures += data['result'].get('status') == 'failed'
        self.base_log(kind,data)

    async def read_progress(self):
        self.progress = await self.base_progress()
        return self.progress

    async def complete(self, mode, messages, tools):
        self.task_decision = None
        if self.progress and 'kill_dragon' in self.progress.get('completed',[]):
            raise EvaluationBoundary('kill_dragon')
        if self.clock.now() >= self.c['episode_seconds']:
            raise EvaluationBoundary('world_time_budget')
        if self.runtime.turns >= self.c['max_turns']:
            raise EvaluationBoundary('world_turn_budget')
        task = self.tasks.current
        if mode == Mode.TASK and self.tasks.expired():
            payload = json.dumps(dict(overall_goal=self.c['goal'],task_id=task['task_id'],
                outcome='budget_expired',confirmed_progress=task['progress'],recent_results=task['last_results']),
                ensure_ascii=False)
            raise ControllerTransition(Mode.THINKING,payload,'task_budget_expired')
        messages = self.tasks.context(messages)
        self.runtime.pending_request['messages'] = copy.deepcopy(messages)
        policy = self.policies[mode]
        sample_seed = self.c['seed']+self.sample_index
        self.sample_index += 1
        sample = await policy.sample_async(policy.encode(messages,model_tools(tools)),model_tools(tools),
            sample_seed,reference=False,defer_scoring=True,
            max_time=min(110,max(.001,self.c['episode_seconds']-self.clock.now())))
        self.generations[mode.value] += 1
        if mode == Mode.TASK and task:
            self.task_decision = task
            observation = self.runtime.pending_request['observation']
            task['progress'] = {k:copy.deepcopy(observation[k]) for k in ('inventory','position','health')
                                if k in observation}
        self.base_log('generation',dict(mode=mode.value,sample=sample,eligible_for_update=False,
            task_id=task['task_id'] if task else None))
        if sample['parse_error'] or not sample['message'].get('tool_calls'):
            raise HarnessError('invalid_model_output','Emit one complete function call. No action was executed; '+
                (sample['parse_error'] or 'Generation ended without a function call.'))
        return dict(message=sample['message'])

    async def evaluate(self):
        try:
            return await run_harness(self.options,self.c['goal'],state=self.runtime)
        except EvaluationBoundary as boundary:
            return dict(reason=str(boundary),mode=self.runtime.mode.value,
                        turns=self.runtime.turns,switches=self.runtime.switches)
        except HarnessError as error:
            if error.code != 'run_budget': raise
            # Remember which budget limited this run, even if cancellation
            # cleanup finishes after both deadlines have passed.
            reason = ('evaluation_time_budget' if self.options.run_timeout_seconds < self.c['episode_seconds']
                      else 'world_time_budget')
            return dict(reason=reason,mode=self.runtime.mode.value,
                        turns=self.runtime.turns,switches=self.runtime.switches)
        finally:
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
            task_state=copy.deepcopy(self.tasks.current))


class EvaluationWorld(SurvivalWorld):
    def world_seed(self): return self.c['world_seeds'][self.index]

    def prepare_world(self, seed):
        # Repeated evaluation seeds need fresh level directories each round.
        # Existing evaluation worlds remain available for inspection.
        return prepare_server(seed,level_name='evaluation-'+uuid.uuid4().hex,lock_fd=self.lock_fd)

    def make_collector(self, options):
        options.max_turns = self.c['max_turns']+1
        options.run_timeout_seconds = max(.001,min(self.c['episode_seconds'],self.deadline-time.monotonic()))
        return FrozenRollout(options,self.policies,dict(self.c,seed=self.c['seed']+self.index*100000))


async def evaluate_worlds(c, policies, out, manifest, contract, deadline, *, lock_fd=None):
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    for index, seed in enumerate(c['world_seeds']):
        if time.monotonic() >= deadline: break
        world = EvaluationWorld(c,policies,out/f'world-{index:04d}',index,deadline,contract,lock_fd=lock_fd)
        episode = dict(world_seed=seed,status='running',eligible_for_update=False)
        manifest['episodes'].append(episode); save()
        try:
            await world.open()
            episode['ending'] = await world.collector.evaluate()
            episode.update(final_observation=await world.game.observe(),metrics=world.collector.metrics(),
                           level_name=world.level)
        except BaseException as error:
            episode.update(status='failed',error=repr(error))
            raise
        finally:
            try: await world.close()
            except BaseException as error:
                episode.update(status='failed',cleanup_error=repr(error))
                raise
            finally:
                episode['global_progress'] = world.final_progress
                save()
        episode['status'] = ('incomplete' if episode['ending']['reason']=='evaluation_time_budget' else 'completed')
        episode['success'] = 'kill_dragon' in (world.final_progress or {}).get('completed',[])
        (world.directory/'result.json').write_text(json.dumps(episode,indent=2,ensure_ascii=False)+'\n')
        save()
        if episode['status']=='incomplete': break
    episodes = manifest['episodes']
    completed = sum(e['status']=='completed' for e in episodes)
    manifest['summary'] = dict(worlds=len(episodes),completed_worlds=completed,
        reward=sum((e['global_progress'] or {}).get('total_reward',0.) for e in episodes),
        deaths=sum((e['global_progress'] or {}).get('deaths',0) for e in episodes),
        successes=sum(e['success'] for e in episodes),
        game_seconds=sum(e['metrics']['game_seconds'] for e in episodes))
    manifest['status'] = 'completed' if completed==len(c['world_seeds']) else 'incomplete'


def run(c, out):
    out = Path(out).resolve()
    if out==ROOT/'runs' or not out.is_relative_to(ROOT/'runs'): raise ValueError('Use a fresh runs/ output')
    out.mkdir(exist_ok=False)
    (out/'resolved-config.json').write_text(json.dumps(c,indent=2)+'\n')
    from scripts.workspace import archive_sources, source_files
    hashes = archive_sources(out/'workspace-source.zip',source_files())
    contract = interface(c)
    manifest = dict(status='preparing',kind='frozen-survival-evaluation',eligible_for_update=False,
        started_at_utc=datetime.now(timezone.utc).isoformat(),config=c,interface=contract,
        source_sha256=hashes,episodes=[])
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save(); started=time.monotonic(); deadline=started+c['max_run_seconds']
    try:
        from scripts.server_control import server_lock
        with server_lock(lock_path=ROOT/'.runtime/minecraft-control-10.lock') as lock_fd:
            policies = {mode:HFPolicy(c['policy' if mode==Mode.TASK else mode.value+'_policy'],c['seed'],
                trainable=False,enable_thinking=mode==Mode.THINKING,
                adapter_dir=local_path(c[mode.value+'_adapter']) if c[mode.value+'_adapter'] else None)
                for mode in Mode}
            if any(p.requires_grad for policy in policies.values() for p in policy.model.parameters()):
                raise ValueError('Evaluation policies must have no gradients')
            manifest.update(status='running',policies={m.value:p.metadata for m,p in policies.items()},
                            policy_versions={m.value:p.version for m,p in policies.items()}); save()
            asyncio.run(evaluate_worlds(c,policies,out,manifest,contract,deadline,lock_fd=lock_fd))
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
    args=p.parse_args()
    shared=load_config(args.config,args.overrides,for_evaluation=True)
    c=evaluation_config(shared,{r:e['checkpoint'] for r,e in shared['roles'].items()})
    if args.command=='validate':
        print(json.dumps(dict(valid=True,config=c,interface=interface(c)),indent=2)); return
    if not args.output: raise ValueError('--output is required')
    result=run(c,args.output)
    if result['status']!='completed': raise SystemExit('Frozen evaluation stopped: '+result['status'])


if __name__=='__main__': main()
