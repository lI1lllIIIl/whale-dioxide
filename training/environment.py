"""Synchronous training client for the native game worker and snapshot controller."""
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import uuid
from scripts.server_control import ROOT, server_lock


class InfrastructureError(RuntimeError):
    """Invalid rollout evidence: fail the group, never assign policy reward."""


class MinecraftEnv:
    def __init__(self, config_path, tasks_path, output_dir, rpc_timeout=310):
        self.output_dir = Path(output_dir)
        self.config_path = Path(config_path)
        self.tasks_path = Path(tasks_path)
        self.rpc_timeout = rpc_timeout
        self.process = None
        self.lock = server_lock()
        self.lock_fd = self.lock.__enter__()
        self.stderr = None
        self.closed = False
        self.responses = queue.Queue()
        self.episode_id = None
        self.started_server = False
        self.peer = None
        try:
            self.stderr = (self.output_dir / 'environment-events.jsonl').open('x')
            self.process = subprocess.Popen(['node', str(ROOT / 'src/rl/worker.ts'), str(self.config_path), str(self.tasks_path)],
                cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True, bufsize=1)
            def receive():
                for line in self.process.stdout:
                    self.responses.put(line)
                self.responses.put(None)
            threading.Thread(target=receive, daemon=True).start()
            self.spec = self.rpc('spec')
            self.tasks = {task['id']: task for task in self.spec['tasks']}
        except BaseException:
            self.close(); raise

    def rpc(self, method, **kwargs):
        if self.process.poll() is not None:
            raise InfrastructureError('Game worker exited; inspect environment-events.jsonl')
        request_id = uuid.uuid4().hex
        try:
            self.process.stdin.write(json.dumps({'id': request_id, 'method': method, **kwargs}) + '\n')
            self.process.stdin.flush()
            line = self.responses.get(timeout=self.rpc_timeout)
            if line is None:
                raise InfrastructureError('Game worker closed stdout')
            result = json.loads(line)
            if result.get('id') != request_id or 'error' in result:
                raise InfrastructureError('Game RPC failed: ' + json.dumps(result))
            return result['result']
        except (OSError, queue.Empty, ValueError) as error:
            raise InfrastructureError('Game RPC transport failed') from error

    def control(self, action, fixture):
        try:
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/rl_fixture.py'), action,
                '--fixture', fixture, '--lock-fd', str(self.lock_fd)], cwd=ROOT,
                pass_fds=(self.lock_fd,), capture_output=True, text=True, timeout=180, check=True)
            return json.loads(result.stdout)
        except (subprocess.SubprocessError, ValueError) as error:
            raise InfrastructureError('Fixture control failed: ' + str(getattr(error, 'stderr', error))) from error

    def reset(self, task_id, split, scenario_seed=None):
        if split not in ['train', 'eval'] or task_id not in self.tasks:
            raise ValueError('Unknown task or split')
        self.rpc('close')
        if self.peer: self.peer.close(); self.peer = None
        fixture = self.tasks[task_id]['fixtures'][split]
        scenario = self.tasks[task_id].get('scenario')
        generated = bool(scenario and scenario.startswith('stage1-'))
        setup = None
        override = {}
        if generated:
            from stage1.generator import generate, task
            setup = generate(scenario.removeprefix('stage1-'), split, 0 if scenario_seed is None else scenario_seed)
            override = {'task_override': task(setup['family'], split=split, spec=setup)}
        self.started_server = True
        restored = self.control('restore', fixture)
        manifest = json.dumps(restored['manifest'], sort_keys=True, separators=(',', ':')).encode()
        self.episode_id = uuid.uuid4().hex
        initial = self.rpc('connect', task_id=task_id, split=split, defer_start=bool(scenario), **override)
        # Verify the restored snapshot actually produced the promised live initial state.
        state = initial['observation']; spawn = restored['manifest']['spawn']
        if not state['connected'] or state['inventory'] or state['health'] != 20 or state['food'] != 20 or any(
                abs(state['position'][key] - spawn[key]) > 0.1 for key in ['x', 'y', 'z']):
            self.rpc('close'); raise InfrastructureError('Live initial player state does not match the clean fixture')
        if scenario:
            from scripts.actor_scenarios import scene, scene_hash
            from scripts.actor_control import apply_scene, Peer, verify_initial
            if not generated: setup = scene(scenario, split)
            # Reject a stale generated task catalogue before running any scenario commands.
            if not generated and setup['variant'] != self.tasks[task_id]['variants'][split]: raise InfrastructureError('Scenario generator and task catalogue differ')
            (self.output_dir / ('scenario-'+self.episode_id+'.json')).write_text(json.dumps(setup,indent=2)+'\n')
            apply_scene(setup)
            if setup['peer']:
                self.peer = Peer(self.output_dir / ('peer-'+self.episode_id+'.log'))
                self.peer.place(setup['peer']['position'])
            initial = self.rpc('begin')
            verify_initial(setup, initial['observation'])
            if generated:
                from stage1.runtime import verify_entities, activate
                verify_entities(setup, initial['observation'])
                activate(setup)
            manifest = json.dumps({'fixture':restored['manifest'],'scenario_sha256':scene_hash(setup)},sort_keys=True,separators=(',',':')).encode()
        return {**initial, 'episode_id': self.episode_id, 'fixture_id': fixture,
                'fixture_sha256': hashlib.sha256(manifest).hexdigest(), 'split': split,
                **({'scenario_sha256':scene_hash(setup)} if setup else {}),
                **({'instance_id':setup['instance_id'],'scenario_seed':setup['seed'],'family':setup['family']} if generated else {})}

    def step(self, tool, arguments, call_id=None):
        return self.rpc('step', call_id=call_id or uuid.uuid4().hex, tool=tool, args=arguments)

    def reject(self, reason, call_id=None):
        return self.rpc('step', call_id=call_id or uuid.uuid4().hex, tool='__invalid__', args={}, reject_reason=reason)

    def finish(self):
        return self.step('__finish__', {})

    def close(self):
        if self.closed: return
        self.closed = True
        self.rpc_timeout = min(self.rpc_timeout, 5)
        errors = []
        if self.peer:
            try: self.peer.close()
            except Exception as error: errors.append(str(error))
            self.peer = None
        if self.process:
            if self.process.poll() is None:
                try: self.rpc('close')
                except Exception as error: errors.append(str(error))
                try: self.process.stdin.close()
                except OSError as error: errors.append(str(error))
                try: self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try: self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired: self.process.kill(); self.process.wait()
        if self.started_server:
            try: self.control('stop', 'rl-resources-train-v2')
            except Exception as error: errors.append(str(error))
        if getattr(self, 'stderr', None): self.stderr.close()
        self.lock.__exit__(None, None, None)
        if errors:
            (self.output_dir / 'cleanup-errors.json').write_text(json.dumps(errors, indent=2) + '\n')
