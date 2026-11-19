"""Offline validation or explicitly started Python harness against an existing server."""
import argparse
import asyncio
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
from .config import read_config
from .game import GameClient, ROOT
from .model import ChatModel
from .runner import ControllerTransition, HarnessError, HarnessOptions, HarnessState, Mode, ModeOptions, SWITCH_PAYLOAD_MAX_CHARS, run_harness
from .interrupts import configured_manager
from .local_map import LOCAL_MAP_VERSION
from .coordinates import coordinate_contract
from .model_coordinates import WorldCoordinateModel, world_model_interface_sha256


def feedback(result, automatic_observation):
    value = copy.deepcopy(result)
    if automatic_observation and isinstance(value.get('data'), dict):
        value['data'] = ({'observation_in_current_state': True} if value['tool'] in ('observe', 'inspect_inventory')
                         else {'result': value['data'].get('result')})
    return value


def manage_cli_tasks(options, runtime, goal):
    from training.fragments import GameClock, TaskLifecycle, forced_task_return, task_return_note, task_return_note_messages
    tasks = TaskLifecycle(GameClock(), goal=goal)
    base_log, progress = options.log, options.progress

    def log(kind, data):
        if kind == 'harness_transition':
            tasks.transition(data)
        base_log(kind, data)

    async def read_progress():
        value = await progress()
        tasks.latest_progress = value
        tasks.progress_events(value.get('events', []))
        return value

    class Model:
        def __init__(self, mode, inner):
            self.mode, self.inner, self.candidate = mode, inner, None

        def __getattr__(self, name):
            return getattr(self.inner, name)

        async def admit_controller_action(self, messages, tools):
            await tasks.observe(runtime.pending_request['observation'])

        async def empty_return_note(self, messages, reason='task_empty_reply'):
            messages = await task_return_note_messages(tasks, messages, reason)
            if messages is None: return None
            try:
                reply = await self.inner.complete(messages, [])
            except HarnessError as error:
                if error.code not in ('generation_time_limit', 'generation_token_limit', 'invalid_model_output'): raise
                return None
            if reply['message'].get('tool_calls'): return None
            note = task_return_note(reply['message'].get('content'))
            payload = json.dumps(dict(note=note), ensure_ascii=False) if note else None
            return payload if payload and len(payload) <= SWITCH_PAYLOAD_MAX_CHARS else None

        async def complete(self, messages, tools):
            if self.mode == Mode.TASK and tasks.current is None:
                tasks.transition({'from': None, 'to': 'task', 'payload': runtime.sessions[self.mode].entry_payload})
            await self.admit_controller_action(messages, tools)
            reason = forced_task_return(tasks) if self.mode == Mode.TASK else None
            if reason:
                payload = await self.empty_return_note(messages, reason) if reason != 'task_death' else None
                raise ControllerTransition(Mode.THINKING, payload, reason)
            self.candidate = tasks.current if self.mode == Mode.TASK else None
            return await self.inner.complete(await tasks.context(messages, self.mode, session=runtime.sessions[self.mode]), tools)

        def accept(self):
            if self.candidate is not None:
                self.candidate['decisions'] += 1
                self.candidate = None

        def discard(self):
            self.candidate = None

    for mode, profile in options.modes.items():
        profile.model = Model(mode, profile.model)
    options.prepare_entry, options.log, options.progress = tasks.prepare_entry, log, read_progress
    async def before_return():
        value = await read_progress()
        if value.get('reward') or value.get('events'): log('global_reward', value)
        if tasks.pending_death:
            await tasks.observe(await options.modes[Mode.TASK].observe())
    options.before_task_return = before_return
    if options.interrupts: options.interrupts.context = tasks.interrupt_context
    return tasks


async def run(config_path, payload, output):
    config, environment_path, environment, prompts, specs = read_config(config_path)
    directory = Path(output).resolve()
    if not directory.is_relative_to(ROOT/'runs') or directory == ROOT/'runs':
        raise ValueError('--output must be a new directory under runs/')
    if not isinstance(payload, str) or not payload.strip():
        raise ValueError('--input must be nonempty')
    models = {mode: ChatModel(config['modes'][mode.value]['model']) for mode in Mode}
    directory.mkdir(exist_ok=False)
    result = {'status': 'failed', 'reason': 'not_started', 'task_success_evaluated': False}
    game = None
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, task.cancel)
    started = datetime.now(timezone.utc).isoformat()
    try:
        with (directory/'events.jsonl').open('x') as events:
            def log(kind, data):
                events.write(json.dumps({'timestamp': datetime.now(timezone.utc).isoformat(), 'type': kind, 'data': data}, ensure_ascii=False)+'\n')
                events.flush()
            snapshot = {'config': config, 'environment': environment, 'prompts': {m.value: p for m, p in prompts.items()},
                        'local_map_format': LOCAL_MAP_VERSION, 'coordinates': coordinate_contract(),
                        'model_interface_sha256': world_model_interface_sha256(),
                        'model_cancellation': {m.value: model.cancellation_metadata() for m, model in models.items()}}
            (directory/'config.json').write_text(json.dumps(snapshot, indent=2, ensure_ascii=False)+'\n')
            if config.get('interrupts', {}).get('enabled'):
                for model in models.values(): await model.prepare_cancellation()
            from .native_item_predicates import prepare
            await prepare()
            game = await GameClient.start(environment_path, directory/'game-events.jsonl', timeout=max(
                environment['runtime']['connect_timeout_ms'], environment['runtime']['tool_timeout_ms'])/1000 + 10,
                local_map=config['local_map'])

            async def session():
                await game.rpc('connect')
                runtime = HarnessState()
                modes = {}
                for mode in Mode:
                    profile = config['modes'][mode.value]

                    async def execute(call, args, automatic=profile['observe']):
                        raw = await game.execute(call, args)
                        log('game_tool_result', raw)
                        return feedback(raw, automatic)

                    modes[mode] = ModeOptions(model=WorldCoordinateModel(models[mode], mode=mode.value, log=log,
                        identifiers=runtime.identifiers), prompt=prompts[mode],
                        tools=[spec for spec in specs if spec['name'] in profile['tools']], execute=execute,
                        observe=game.observe if profile['observe'] else None)
                options = HarnessOptions(modes=modes, initial_mode=Mode(config['initial_mode']),
                    max_turns=config['max_turns'], history_turns=config['history_turns'],
                    max_context_chars=config['max_context_chars'],
                    run_timeout_seconds=environment['runtime']['run_timeout_ms']/1000, log=log, progress=game.progress,
                    coordinate_binding=True, controller_assistance=config['controller_assistance'])
                options.interrupts = configured_manager(game, config.get('interrupts'), log=log)
                manage_cli_tasks(options, runtime, payload)
                ending = await run_harness(options, payload, state=runtime)
                final_progress = await game.progress(finalize=True)
                if final_progress.get('reward') or final_progress.get('events'):
                    log('global_reward', final_progress)
                return {**ending, 'global_progress': final_progress, 'final_observation': await game.observe()}

            ending = await asyncio.wait_for(session(), environment['runtime']['run_timeout_ms']/1000)
            result.update(status='finished', **ending)
    except asyncio.CancelledError:
        result.update(status='interrupted', reason='operator_cancelled')
    except asyncio.TimeoutError:
        result.update(reason='run_budget')
    except Exception as error:
        result.update(reason=getattr(error, 'code', 'execution_error'), error=str(error))
    finally:
        errors = []
        if game:
            try:
                await game.close()
            except Exception as error:
                errors.append(str(error))
        for model in models.values():
            try:
                await model.close()
            except Exception as error:
                errors.append(str(error))
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)
        result.update(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(), cleanup_errors=errors)
        (directory/'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['validate', 'run'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--input')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'validate':
            read_config(args.config)
            print('OK Python three-mode harness configuration; no model request or game connection')
            return
        if args.input is None or args.output is None:
            parser.error('run requires --input and a fresh --output')
        result = asyncio.run(run(args.config, args.input, args.output))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if result['status'] != 'finished' or result['cleanup_errors']:
            raise SystemExit(1)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
