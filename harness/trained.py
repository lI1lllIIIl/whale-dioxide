"""Run the trained stage-one task policy in an existing Overworld game session.

This entrypoint preserves the training policy's prompt, tool contract and context
encoding. A thinking request is a terminal handoff until that mode is trained.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import inspect

from .context import ContextMemory
from .game import GameClient, ROOT
from .game_tools import TOOLS
from .runner import HarnessError, TransportError, validate_message
from training.config import local_path, read_policy
from training.interface import interface_manifest, sample_decision


def read_config(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) != {'schema_version', 'environment', 'policy', 'seed', 'max_turns', 'max_run_seconds'}:
        raise ValueError('Invalid trained harness configuration fields')
    if type(config['schema_version']) is not int or config['schema_version'] != 1:
        raise ValueError('Expected trained harness schema v1')
    for key, minimum, maximum in [('seed', 0, 2**31-1), ('max_turns', 1, 1000), ('max_run_seconds', 1, 86400)]:
        if type(config[key]) is not int or not minimum <= config[key] <= maximum:
            raise ValueError('Invalid ' + key)
    environment_path = local_path(config['environment'])
    subprocess.run(['node', str(ROOT/'src/cli.ts'), 'validate', '--config', str(environment_path)],
                   cwd=ROOT, capture_output=True, text=True, check=True)
    environment = json.loads(environment_path.read_text(encoding='utf-8'))
    if environment['runtime']['run_timeout_ms'] < config['max_run_seconds'] * 1000:
        raise ValueError('Environment run timeout is shorter than trained harness budget')
    policy = read_policy(config['policy'])
    stage1 = json.loads(subprocess.check_output(['node', str(ROOT/'scripts/tool_contract.ts'), 'spec-stage1'], cwd=ROOT, text=True))
    specs = [{'type': 'function', 'function': spec} for spec in TOOLS]
    specs.extend(spec for spec in stage1 if spec['function']['name'] == 'switch_mode')
    return config, environment_path, environment, policy, specs, interface_manifest(policy, specs)


def feedback(message):
    return {'role': 'user', 'content': message}


async def run_task(policy, game, goal, specs, *, seed, max_turns, deadline, log, stop_check=None, action_guard=None):
    """One task episode using the same sample_decision path as training."""
    history, memory, seen = [], ContextMemory(), set()
    observation = await game.observe()
    available = {spec['function']['name'] for spec in specs}
    async def stop_reason(state):
        if not stop_check:
            return None
        value = stop_check(state)
        return await value if inspect.isawaitable(value) else value
    for turn in range(max_turns):
        reason = await stop_reason(observation)
        if reason:
            return {'reason': 'safety_' + reason, 'turns': turn, 'final_observation': observation}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {'reason': 'wall_budget', 'turns': turn, 'final_observation': observation}
        # HFPolicy.sample is synchronous. It has its own generation time limit;
        # no game action can start until this call has returned and been checked.
        decision = sample_decision(policy, goal, observation, specs, seed + turn,
                                   history=history, memory=memory, max_time=remaining)
        messages, sample = decision['messages'], decision['sample']
        log('model_decision', {'turn': turn, 'messages': messages, 'sample': sample})
        reply = sample['message']
        calls = validate_message(reply)
        if sample.get('parse_error'):
            followup = [feedback(json.dumps({'tool_error': sample['parse_error'], 'hint': 'Use one complete native function call.'}))]
        elif not sample.get('eos_reached', True) and not calls:
            followup = [feedback('Your response was cut off. Emit one complete function call concisely; no action was executed.')]
        elif len(calls) > 1:
            followup = [{'role': 'tool', 'tool_call_id': call['id'],
                         'content': json.dumps({'error': 'multiple_calls', 'executed': False})} for call in calls]
        elif not calls:
            return {'reason': 'model_finished', 'turns': turn + 1, 'text': reply.get('content'),
                    'final_observation': observation}
        else:
            call = calls[0]
            name = call['function']['name']
            arguments = None
            try:
                if call['id'] in seen:
                    raise HarnessError('duplicate_call_id', 'Duplicate call ID; no action was executed')
                seen.add(call['id'])
                if name not in available:
                    raise HarnessError('unknown_tool', 'Tool is unavailable')
                arguments = json.loads(call['function']['arguments'])
                json.dumps(arguments, allow_nan=False)
                if not isinstance(arguments, dict):
                    raise HarnessError('invalid_arguments', 'Expected a JSON object')
                if name == 'switch_mode':
                    if set(arguments) != {'mode', 'payload'} or arguments['mode'] != 'thinking' or not (
                            arguments['payload'] is None or isinstance(arguments['payload'], str) and len(arguments['payload']) <= 8192):
                        raise HarnessError('invalid_arguments', 'Only a thinking request is available in stage one')
                    return {'reason': 'thinking_requested', 'turns': turn + 1, 'payload': arguments['payload'],
                            'final_observation': observation}
                if deadline - time.monotonic() <= 0:
                    return {'reason': 'wall_budget', 'turns': turn + 1, 'final_observation': observation}
                if stop_check:
                    observation = await game.observe()
                    reason = await stop_reason(observation)
                    if reason:
                        return {'reason': 'safety_' + reason, 'turns': turn + 1, 'final_observation': observation}
                if action_guard:
                    await action_guard(call, arguments, observation)
                result = await game.execute(call, arguments)
                observation = await game.observe()
            except TransportError:
                raise
            except (ValueError, TypeError, KeyError, HarnessError) as error:
                result = {'call_id': call['id'], 'tool': name, 'status': 'failed',
                          'error': {'code': getattr(error, 'code', 'invalid_arguments'), 'message': str(error)}}
            log('tool_result', {'turn': turn, 'result': result})
            memory.record(result, arguments)
            followup = [{'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(result, ensure_ascii=False)}]
        history.append([messages[-1], reply, *followup])
        history = history[-policy.config['history_turns']:]
    return {'reason': 'turn_budget', 'turns': max_turns, 'final_observation': observation}


async def run(config_path, goal, output, adapter=None, *, explore=False, max_waypoints=6):
    config, environment_path, environment, policy_config, specs, contract = read_config(config_path)
    if not explore and (not isinstance(goal, str) or not goal.strip()):
        raise ValueError('--input must be nonempty')
    if type(max_waypoints) is not int or not 1 <= max_waypoints <= 1000:
        raise ValueError('--waypoints must be between 1 and 1000')
    directory = Path(output).resolve()
    if not directory.is_relative_to(ROOT/'runs') or directory == ROOT/'runs':
        raise ValueError('--output must be a new directory under runs/')
    adapter_path = local_path(str(adapter)) if adapter is not None else None
    directory.mkdir(parents=True, exist_ok=False)
    result = {'status': 'failed', 'reason': 'not_started', 'task_success_evaluated': False}
    game = None
    started = datetime.now(timezone.utc).isoformat()
    try:
        from training.policy import HFPolicy
        from training.interface import policy_interface
        policy = HFPolicy(policy_config, config['seed'], trainable=False, adapter_dir=adapter_path)
        if policy_interface(policy, specs)['sha256'] != contract['sha256']:
            raise ValueError('Policy interface changed during startup')
        snapshot = {'config': config, 'policy': policy.metadata, 'interface_sha256': contract['sha256'], 'goal': goal}
        (directory/'config.json').write_text(json.dumps(snapshot, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        with (directory/'events.jsonl').open('x', encoding='utf-8') as events:
            def log(kind, data):
                events.write(json.dumps({'timestamp': datetime.now(timezone.utc).isoformat(), 'type': kind,
                                         'data': data}, ensure_ascii=False)+'\n')
                events.flush()
            game = await GameClient.start(environment_path, directory/'game-events.jsonl', timeout=max(
                environment['runtime']['connect_timeout_ms'], environment['runtime']['tool_timeout_ms'])/1000 + 10)
            live = (await game.rpc('spec'))['tools']
            if live != [spec['function'] for spec in specs if spec['function']['name'] != 'switch_mode']:
                raise ValueError('Game tool registry differs from trained policy interface')
            await game.rpc('connect')
            deadline = time.monotonic()+config['max_run_seconds']
            if explore:
                from .overworld import run_exploration
                ending = await run_exploration(policy, game, specs, seed=config['seed'],
                    max_turns=config['max_turns'], deadline=deadline, max_waypoints=max_waypoints, log=log)
            else:
                ending = await run_task(policy, game, goal, specs, seed=config['seed'], max_turns=config['max_turns'],
                                        deadline=deadline, log=log)
            result.update(status='finished', **ending)
    except Exception as error:
        result.update(reason=getattr(error, 'code', 'execution_error'), error=str(error))
    finally:
        errors = []
        if game is not None:
            try: await game.close()
            except Exception as error: errors.append(str(error))
        result.update(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(), cleanup_errors=errors)
        (directory/'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['validate', 'run', 'explore'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--input')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--waypoints', type=int, default=6, help='Maximum waypoint attempts in explore mode')
    args = parser.parse_args()
    if args.command == 'validate':
        _, _, _, _, _, contract = read_config(args.config)
        print('OK trained task harness; interface_sha256=' + contract['sha256'])
        return
    if args.output is None or args.command == 'run' and args.input is None:
        parser.error('run requires --input and --output; explore requires --output')
    result = asyncio.run(run(args.config, args.input, args.output, args.adapter,
                             explore=args.command == 'explore', max_waypoints=args.waypoints))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result['status'] != 'finished' or result['cleanup_errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
