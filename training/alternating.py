"""Explicit alternating Task/Thinking stages; validate never loads a model or game."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from training.config import ROOT, local_path, read_policy
from training.checkpoint import digest, sft_actor_checkpoint, require_world_checkpoint
from training.survival import validate_config, interface, stage_checkpoint
from training.survival_eval import evaluation_config, validate_evaluation
from harness.local_map import settings as map_settings
from training.thinking_segments import configured_scorer
from training.reward_scorer import settings as scorer_settings


def load_config(path, overrides=(), *, for_evaluation=False):
    c = json.loads(Path(path).read_text())
    c['roles']['task'].setdefault('initial_actor_checkpoint', None)
    c['training']['local_map'] = map_settings(c['training'].get('local_map'))
    c['training']['thinking_reward_model'] = scorer_settings(c['training'].get('thinking_reward_model'))
    for override in overrides:
        key, separator, raw = override.partition('=')
        if not separator: raise ValueError('Use --set path.to.field=value')
        target = c
        parts = key.split('.')
        for part in parts[:-1]:
            if not isinstance(target, dict) or part not in target:
                raise ValueError('Unknown configuration field: '+key)
            target = target[part]
        if not isinstance(target, dict) or parts[-1] not in target:
            raise ValueError('Unknown configuration field: '+key)
        try: value = json.loads(raw)
        except json.JSONDecodeError: value = raw
        target[parts[-1]] = value
    c['training']['local_map'] = map_settings(c['training'].get('local_map'))
    c['training']['thinking_reward_model'] = scorer_settings(c['training'].get('thinking_reward_model'))
    if c['schema_version'] != 1: raise ValueError('Expected alternating configuration schema 1')
    for key in ('rounds', 'max_run_seconds'):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(key+' must be a positive integer')
    for key in ('seed', 'world_seed_start'):
        if type(c[key]) is not int: raise ValueError(key+' must be an integer')
    validate_evaluation(c['evaluation'])
    for role in ('task', 'thinking', 'interrupt'):
        c['roles'][role]['policy'] = read_policy(c['roles'][role]['policy'])
    actor_source = c['roles']['task']['initial_actor_checkpoint']
    if actor_source is not None and c['roles']['task']['checkpoint'] is not None:
        raise ValueError('Task SFT actor initialization and PPO checkpoint are mutually exclusive')
    if actor_source is not None:
        if for_evaluation:
            raise ValueError('initial_actor_checkpoint is training-only; evaluation requires roles.task.checkpoint')
        sft_actor_checkpoint(actor_source, c['roles']['task']['policy'])
    # Check both stage configurations without inventing future checkpoint paths.
    for role in ('task', 'thinking'):
        validate_config(stage_config(c, role, {r:None for r in c['roles']}, 0, c['world_seed_start']))
    for role, entry in c['roles'].items():
        if entry['checkpoint'] is None: continue
        directory = local_path(entry['checkpoint'])
        record = json.loads((directory/'checkpoint.json').read_text())
        require_world_checkpoint(record)
        if record['config']['policy'] != entry['policy']:
            raise ValueError(role+' checkpoint policy differs from configuration')
        weights = directory/'adapter/adapter_model.safetensors'
        if digest(weights) != record['artifacts_sha256'].get('adapter/adapter_model.safetensors'):
            raise ValueError(role+' checkpoint adapter checksum differs')
        if role != 'interrupt' and record['config']['role'] != 'survival-'+role:
            raise ValueError(role+' checkpoint belongs to a different role')
        if role != 'interrupt' and not for_evaluation:
            stage = validate_config(stage_config(c,role,{r:None for r in c['roles']},0,c['world_seed_start']))
            stage_checkpoint(directory,stage,interface(stage))
    return c


def stage_config(c, role, checkpoints, index, world_seed):
    stage = copy.deepcopy(c['training'])
    stage.update(copy.deepcopy(c['stages'][role]))
    stage.update(role='survival-'+role, policy=c['roles'][role]['policy'],
        seed=c['seed']+index, world_seed_start=world_seed,
        initial_checkpoint=checkpoints[role],
        initial_actor_checkpoint=(c['roles']['task'].get('initial_actor_checkpoint')
            if role == 'task' and not checkpoints[role] else None),
        interrupt_policy=c['roles']['interrupt']['policy'],
        interrupt_adapter=(str(Path(checkpoints['interrupt'])/'adapter') if checkpoints['interrupt'] else None))
    peer = 'thinking' if role == 'task' else 'task'
    stage[peer+'_policy'] = c['roles'][peer]['policy']
    stage[peer+'_adapter'] = str(Path(checkpoints[peer])/'adapter') if checkpoints[peer] else None
    return stage


def stage_plan(c):
    world_seed = c['world_seed_start']
    result = []
    for cycle in range(c['rounds']):
        for role in ('task', 'thinking'):
            limits = c['stages'][role]
            result.append(dict(index=len(result), round=cycle+1, role=role,
                max_groups=limits['max_groups'], max_run_seconds=limits['max_run_seconds'],
                world_seed_start=world_seed, max_worlds=limits['max_worlds']))
            world_seed += limits['max_worlds']
        result.append(dict(index=len(result),round=cycle+1,role='evaluation',
            max_run_seconds=c['evaluation']['max_run_seconds'],world_seeds=c['evaluation']['world_seeds']))
    return result


def launch_stage(command, *, cwd, check):
    # subprocess.run kills its child on KeyboardInterrupt. Let the training
    # entry's finally blocks stop/save the owned game server before exiting.
    with subprocess.Popen(command,cwd=cwd) as child:
        try: code = child.wait()
        except KeyboardInterrupt:
            if child.poll() is None: child.send_signal(signal.SIGINT)
            while child.poll() is None:
                try: child.wait()
                except KeyboardInterrupt: pass
            raise
    if check and code: raise subprocess.CalledProcessError(code,command)


def run(c, out, *, launch=launch_stage):
    """Each child owns its models/server; successful stages hand off exact checkpoints."""
    # Check the later Thinking stage before starting the first Task child.
    # Preflight RM configuration/tokenizer/key before the first Task child.
    # No RM request is made; validate remains read-only.
    configured_scorer(stage_config(c, 'thinking', {r:e['checkpoint'] for r,e in c['roles'].items()},
                                  0, c['world_seed_start']))
    out = Path(out).resolve()
    if out == ROOT/'runs' or not out.is_relative_to(ROOT/'runs'):
        raise ValueError('Use a fresh runs/ output')
    out.mkdir(exist_ok=False)
    (out/'resolved-config.json').write_text(json.dumps(c,indent=2)+'\n')
    from scripts.workspace import archive_sources, source_files
    hashes = archive_sources(out/'workspace-source.zip',source_files())
    manifest = dict(status='running', started_at_utc=datetime.now(timezone.utc).isoformat(),
        config=c, source_sha256=hashes, stages=[],
        checkpoints={r:entry['checkpoint'] for r,entry in c['roles'].items()})
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    started = time.monotonic()
    deadline = started+c['max_run_seconds']
    save()
    try:
        for item in stage_plan(c):
            remaining = int(deadline-time.monotonic())
            if remaining <= 0:
                manifest['status'] = 'budget_exhausted'
                break
            role, index = item['role'], item['index']
            evaluating = role == 'evaluation'
            stage = (evaluation_config(c,manifest['checkpoints']) if evaluating else
                     stage_config(c,role,manifest['checkpoints'],index,item['world_seed_start']))
            stage['max_run_seconds'] = min(stage['max_run_seconds'], remaining)
            if not evaluating: stage = validate_config(stage)
            name = f'stage-{index:04d}-{role}'
            config_path = out/(name+'.json')
            saved_config = stage
            if evaluating:
                # The evaluation entry reads the shared configuration, with
                # the completed round's exact checkpoint selection.
                saved_config = copy.deepcopy(c)
                for r, checkpoint in manifest['checkpoints'].items():
                    saved_config['roles'][r]['checkpoint'] = checkpoint
                saved_config['roles']['task']['initial_actor_checkpoint'] = None
                saved_config['evaluation']['max_run_seconds'] = stage['max_run_seconds']
            config_path.write_text(json.dumps(saved_config,indent=2)+'\n')
            directory = out/name
            entry = dict(item, status='running', max_run_seconds=stage['max_run_seconds'],
                         config=str(config_path.relative_to(ROOT)),
                         output=str(directory.relative_to(ROOT)),
                         initial_checkpoint=stage.get('initial_checkpoint'),
                         initial_actor_checkpoint=stage.get('initial_actor_checkpoint'),
                         frozen_checkpoints={r:p for r,p in manifest['checkpoints'].items() if r != role})
            manifest['stages'].append(entry); save()
            result_path = directory/'manifest.json'
            try:
                launch([sys.executable,'-B','-m',
                        'training.survival_eval' if evaluating else 'training.survival',
                        'evaluate' if evaluating else 'train','--config',str(config_path),
                        '--output',str(directory)],cwd=ROOT,check=True)
            except subprocess.CalledProcessError:
                if not evaluating or not result_path.is_file(): raise
                result = json.loads(result_path.read_text())
                if result['status']!='incomplete': raise
            else:
                result = json.loads(result_path.read_text())
            if evaluating and result['status']=='incomplete':
                entry.update(status='incomplete',summary=result['summary'])
                manifest['status']='incomplete'
                break
            if result['status'] != 'completed': raise RuntimeError(name+' did not complete')
            if evaluating:
                entry.update(status='completed',summary=result['summary'],
                             policy_versions=result['policy_versions'])
                save()
                continue
            groups = result['groups']
            if not groups or len(groups) != stage['max_groups']:
                entry.update(status='incomplete', completed_groups=len(groups))
                manifest['status'] = 'incomplete'
                break
            checkpoint = directory/f'group-{len(groups)-1:04d}'
            record = json.loads((checkpoint/'checkpoint.json').read_text())
            if (groups[-1]['checkpoint_status'] != 'complete' or
                    record['config']['role'] != stage['role'] or
                    record['policy_version'] != result['policy_version_final']):
                raise RuntimeError(name+' has no matching complete checkpoint')
            manifest['checkpoints'][role] = str(checkpoint.relative_to(ROOT))
            entry.update(status='completed', checkpoint=manifest['checkpoints'][role],
                         policy_version=record['policy_version'], completed_groups=len(groups))
            save()
        else:
            manifest['status'] = 'completed'
    except BaseException as error:
        manifest.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed', error=repr(error))
        if manifest['stages'] and manifest['stages'][-1]['status'] == 'running':
            manifest['stages'][-1]['status'] = manifest['status']
        raise
    finally:
        manifest.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                        wall_seconds=time.monotonic()-started)
        save()
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('validate','train'))
    p.add_argument('--config',required=True)
    p.add_argument('--set',dest='overrides',action='append',default=[],metavar='KEY=VALUE')
    p.add_argument('--output')
    args = p.parse_args()
    c = load_config(args.config,args.overrides)
    if args.command == 'validate':
        print(json.dumps(dict(valid=True,config=c,stages=stage_plan(c)),indent=2)); return
    if not args.output: raise ValueError('--output is required')
    result = run(c,args.output)
    if result['status'] != 'completed':
        raise SystemExit('Alternating training stopped: '+result['status'])


if __name__ == '__main__': main()
