"""Decision-boundary collection independent of logical Task lifetimes.

The harness and game remain alive between calls. The caller owns scheduling,
world freezing, optimization and durable model checkpoints.
"""
import copy
import json
import math
import time
import uuid

from harness.runner import ControllerTransition, HarnessError, HarnessState, Mode, run_harness
from harness.local_coordinates import model_request, resolve_model_message
from .interface import model_tools


class FragmentBoundary(Exception):
    pass


class WorldBoundary(Exception):
    """A world stopped without a semantically valid next decision for bootstrap."""


class GameClock:
    def __init__(self, elapsed=0., *, clock=time.monotonic):
        self.clock, self.elapsed, self.started = clock, elapsed, clock()
        self.paused = False

    def now(self):
        return self.elapsed + (0. if self.paused else self.clock() - self.started)

    def pause(self):
        if not self.paused:
            self.elapsed = self.now(); self.paused = True

    def resume(self):
        if self.paused:
            self.started = self.clock(); self.paused = False


class TaskLifecycle:
    def __init__(self, clock, max_decisions=64, max_seconds=600):
        self.clock, self.max_decisions, self.max_seconds = clock, max_decisions, max_seconds
        self.current = None

    def transition(self, event):
        source, target = event['from'], event['to']
        if target == 'task':
            if source == 'interrupt' and self.current and self.current['status'] == 'suspended':
                self.current['status'] = 'active'
                return
            self.current = dict(task_id=uuid.uuid4().hex, contract=event['payload'], status='active',
                started_game_seconds=self.clock.now(), decisions=0, progress={}, last_results=[],
                max_decisions=self.max_decisions, max_seconds=self.max_seconds)
            try: contract = json.loads(event['payload'])
            except (TypeError, ValueError): contract = {}
            budget = contract.get('budget', {}) if isinstance(contract, dict) else {}
            if isinstance(budget, dict):
                for name in ('max_decisions', 'max_seconds'):
                    requested = budget.get(name)
                    if type(requested) is int and requested > 0:
                        self.current[name] = min(requested, self.current[name])
        elif self.current and source == 'task' and target == 'interrupt':
            self.current['status'] = 'suspended'
        elif self.current and target == 'thinking' and source in ('task', 'interrupt'):
            self.current.update(status='returned', return_reason=event.get('reason', 'model_handoff'),
                                return_payload=event['payload'])
            # A model's outcome label is not environment-verified success.

    def expired(self):
        task = self.current
        return bool(task and task['status'] == 'active' and
            (task['decisions'] >= task['max_decisions'] or
             self.clock.now() - task['started_game_seconds'] >= task['max_seconds']))

    def context(self, messages):
        messages = copy.deepcopy(messages)
        task = self.current
        if not task: return messages
        for message in reversed(messages):
            if message['role'] != 'user': continue
            try: value = json.loads(message['content'])
            except (TypeError, ValueError): continue
            if isinstance(value, dict) and value.get('kind') == 'observation':
                value['logical_task'] = {k: copy.deepcopy(task[k]) for k in ('task_id', 'contract', 'status', 'progress')}
                value['logical_task'].update(decisions=task['decisions'],
                    decisions_remaining=max(0, task['max_decisions']-task['decisions']),
                    seconds_remaining=max(0., task['max_seconds']-(self.clock.now()-task['started_game_seconds'])))
                message['content'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                break
        return messages

    def record(self, result):
        if self.current and self.current['status'] in ('active', 'suspended'):
            self.current['last_results'] = [*self.current['last_results'], copy.deepcopy(result)][-8:]


class FragmentCollector:
    def __init__(self, options, policies, mode, goal, interface_sha256, *, decisions=8,
                 world_id='natural-survival', seed=0, task_max_decisions=64, task_max_seconds=600,
                 stop=None, pause=None, clock=None, generation_budget=None):
        self.options, self.policies, self.mode = options, policies, Mode(mode)
        if self.mode not in (Mode.TASK, Mode.THINKING) or type(decisions) is not int or decisions < 1:
            raise ValueError('Collect Task or Thinking fragments with a positive decision limit')
        if any(peer is policies[self.mode] for name, peer in policies.items() if name != self.mode):
            raise ValueError('The updating role cannot share its policy object with a frozen peer')
        self.goal, self.interface_sha256, self.limit = goal, interface_sha256, decisions
        self.world_id, self.seed = world_id, seed
        self.clock = clock or GameClock()
        self.tasks = TaskLifecycle(self.clock, task_max_decisions, task_max_seconds)
        self.runtime = HarnessState()
        self.stop, self.pause = stop or (lambda: None), pause
        self.generation_budget = generation_budget or (lambda: 110)
        self.reward, self.observation, self.progress = 0., None, None
        self.fragment, self.index, self.sample_index = None, 0, 0
        self.world_done, self.stop_reason = False, None
        self.candidate = None
        self.base_log, self.base_progress = options.log, options.progress
        options.log, options.progress = self.log, self.read_progress
        owner = self

        class Model:
            def __init__(self, mode): self.mode = mode
            async def complete(self, messages, tools):
                return await owner.complete(self.mode, messages, tools)
            def accept(self): owner.candidate = None
            def discard(self): owner.discard_candidate()

        for name, config in options.modes.items():
            config.model = Model(name)
        if options.interrupts and any(not callable(getattr(policy, 'sample_async', None)) for policy in policies.values()):
            raise ValueError('Interrupt-enabled collection requires cancellable async policies')

    def discard_candidate(self):
        if self.candidate is None: return
        previous, reward_before, transition, sample, task = self.candidate
        if self.fragment['steps'] and self.fragment['steps'][-1]['sample'] is sample:
            self.fragment['steps'].pop()
            if previous is not None:
                previous.pop('transition', None)
                if transition is not None: previous['transition'] = transition
                if reward_before is not None: previous['_reward_before'] = reward_before
        if task is not None: task['decisions'] -= 1
        self.base_log('generation_discarded', dict(policy_version=sample['policy_version'],
            sampling_seed=sample.get('sampling_seed'), reason='event_before_dispatch', eligible_for_update=False))
        self.candidate = None

    def log(self, kind, data):
        if kind == 'harness_transition': self.tasks.transition(data)
        if kind == 'harness_tool_result': self.tasks.record(data['result'])
        self.base_log(kind, data)

    async def read_progress(self):
        self.progress = await self.base_progress() if self.base_progress else dict(reward=0.)
        self.reward += self.progress['reward']
        return self.progress

    def _finish_previous(self, *, terminal=False, reason='next_decision', game_seconds=None):
        if not self.fragment['steps'] or 'transition' in self.fragment['steps'][-1]: return
        previous = self.fragment['steps'][-1]
        reward = self.reward - previous.pop('_reward_before')
        previous['transition'] = dict(reward=reward, observation=copy.deepcopy(self.observation),
            components=dict(global_progress_delta=reward), terminated=terminal, truncated=False,
            reason=reason, success=reason == 'kill_dragon',
            game_seconds=(self.clock.now() if game_seconds is None else game_seconds)-previous['game_seconds_before'])

    async def _boundary(self, messages, tools, *, terminal, reason):
        # Freeze before the final reward poll and bootstrap. Re-render the fresh
        # observation in the exact request retained for continuation.
        if self.options.interrupts: await self.options.interrupts.suspend()
        if self.pause: await self.pause()
        self.clock.pause()
        observer = self.options.modes[Mode(self.runtime.pending_request['mode'])].observe
        if observer: self.observation = await observer()
        await self.read_progress()
        if self.tasks.current:
            self.tasks.current['progress'] = {k: copy.deepcopy(self.observation[k])
                for k in ('inventory', 'position', 'health', 'dimension') if k in self.observation}
        messages = copy.deepcopy(messages)
        for message in reversed(messages):
            if message['role'] != 'user': continue
            try: value = json.loads(message['content'])
            except (TypeError, ValueError): continue
            if isinstance(value, dict) and value.get('kind') == 'observation':
                from harness.context import clean
                value['state'] = clean(self.observation)
                # The polling delta is an event, not a stable part of the state.
                value['global_progress'] = clean({k: v for k, v in self.progress.items() if k not in ('reward', 'events')})
                message['content'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                break
        messages = self._task_context(messages)
        self.runtime.pending_request.update(messages=copy.deepcopy(messages), observation=copy.deepcopy(self.observation),
                                            bootstrap_ready=True)
        self.runtime.global_progress = copy.deepcopy({k: v for k, v in self.progress.items() if k not in ('reward', 'events')})
        self._finish_previous(terminal=terminal, reason=reason)
        # Score complete accepted samples while the world is frozen, before
        # changing the behavior policy version. Interrupt/frozen peers stay out.
        for step in self.fragment['steps']:
            if step['sample'].get('scoring_pending'):
                self.policies[self.mode].score_sample(step['sample'])
        if self.fragment['steps']:
            self.fragment['steps'][-1]['transition']['truncated'] = not terminal
        bootstrap = 0.
        if not terminal:
            policy = self.policies[self.mode]
            model_messages = messages
            if self.options.local_coordinates:
                _, model_messages = model_request(messages, log=self.base_log,
                    mode=self.runtime.mode.value, turn=self.runtime.turns)
            ids = policy.encode(model_messages, model_tools(tools))
            bootstrap = policy.value(ids)
            if not math.isfinite(bootstrap): raise ValueError('Nonfinite boundary value')
            self.fragment.update(bootstrap_messages=copy.deepcopy(model_messages), bootstrap_prompt_ids=ids)
        self.fragment.update(reward=sum(step['transition']['reward'] for step in self.fragment['steps']),
            terminated=terminal, truncated=not terminal, terminal_for_learning=terminal, bootstrap_value=bootstrap,
            reason=reason, success=reason == 'kill_dragon', final_observation=copy.deepcopy(self.observation),
            task_state=copy.deepcopy(self.tasks.current), global_progress=copy.deepcopy(self.progress),
            harness_turns=self.runtime.turns, mode_switches=self.runtime.switches,
            world_done=self.world_done, game_seconds=self.clock.now())
        self.index += 1
        self.base_log('training_fragment_boundary', dict(index=self.index, mode=self.mode.value,
            task_id=self.fragment.get('logical_task_id'), reason=reason, terminal=terminal,
            decisions=len(self.fragment['steps']), policy_version=self.fragment['policy_version']))
        raise FragmentBoundary()

    def _task_context(self, messages):
        return self.tasks.context(messages)

    async def complete(self, mode, messages, tools):
        self.observation = copy.deepcopy(self.runtime.pending_request['observation'])
        task = self.tasks.current
        task_ended = self.mode == Mode.TASK and task and task['status'] == 'returned'
        stop = self.stop()
        success = self.progress and 'kill_dragon' in self.progress.get('completed', [])
        if stop or success:
            self.world_done, self.stop_reason = True, 'kill_dragon' if success else stop
        if not self.world_done and mode == Mode.TASK and self.tasks.expired():
            payload = json.dumps(dict(overall_goal=self.goal, task_id=task['task_id'], outcome='budget_expired',
                confirmed_progress=task['progress'], recent_results=task['last_results']), ensure_ascii=False)
            raise ControllerTransition(Mode.THINKING, payload, 'task_budget_expired')
        if self.fragment['steps']:
            if success or task_ended:
                await self._boundary(messages, tools, terminal=True,
                    reason='kill_dragon' if success else 'task_returned')
            if mode == self.mode:
                if stop or len(self.fragment['steps']) >= self.limit:
                    await self._boundary(messages, tools, terminal=False, reason=stop or 'collection_cutoff')
            elif stop:
                # An in-flight high-level option has no next Thinking request.
                # Preserve it, rather than fabricating a terminal or bootstrap.
                raise WorldBoundary(self.stop_reason)
        elif self.world_done:
            raise WorldBoundary(self.stop_reason)
        policy = self.policies[mode]
        if not self.runtime.pending_request.get('bootstrap_ready'):
            messages = self._task_context(messages)
        self.runtime.pending_request['messages'] = copy.deepcopy(messages)
        decision, model_messages = None, messages
        if self.options.local_coordinates:
            decision, model_messages = model_request(messages, log=self.base_log,
                mode=mode.value, turn=self.runtime.turns)
        ids = policy.encode(model_messages, model_tools(tools))
        before = self.clock.now()
        sample_seed = self.seed+self.sample_index
        self.sample_index += 1
        if self.options.interrupts:
            sample = await policy.sample_async(ids, model_tools(tools), sample_seed,
                reference=False, max_time=self.generation_budget(), defer_scoring=True)
        else:
            sample = policy.sample(ids, model_tools(tools), sample_seed,
                reference=False, max_time=self.generation_budget())
        if mode == Mode.TASK and task:
            task['decisions'] += 1
            task['progress'] = {k: copy.deepcopy(self.observation[k]) for k in ('inventory', 'position', 'health', 'dimension') if k in self.observation}
        if mode == self.mode:
            previous = self.fragment['steps'][-1] if self.fragment['steps'] else None
            reward_before = previous.get('_reward_before') if previous is not None else None
            transition = copy.deepcopy(previous.get('transition')) if previous is not None else None
            self._finish_previous(game_seconds=before)
            if not self.fragment['steps']:
                self.fragment['initial_observation'] = copy.deepcopy(self.observation)
                if mode == Mode.TASK:
                    if not task: raise ValueError('Task collection requires a logical task contract')
                    self.fragment.update(task_id=task['task_id'], logical_task_id=task['task_id'],
                                         task_contract=task['contract'])
            self.fragment['steps'].append(dict(messages=copy.deepcopy(model_messages), sample=sample,
                _reward_before=self.reward, game_seconds_before=before,
                logical_task_id=task['task_id'] if task else None))
            self.candidate = (previous, reward_before, transition, sample, task if mode == Mode.TASK else None)
        elif mode == Mode.TASK and task:
            # Frozen Task decisions still consume the same logical-task budget;
            # a reply revoked before dispatch must undo that count as well.
            self.candidate = (None, None, None, sample, task)
        self.base_log('generation', dict(mode=mode.value, sample=sample, task_id=task['task_id'] if task else None))
        if sample['parse_error'] or not sample['message'].get('tool_calls'):
            raise HarnessError('invalid_model_output', 'Emit one complete function call. No action was executed; '+
                               (sample['parse_error'] or 'Generation ended without a function call.'))
        return dict(message=resolve_model_message(decision, sample['message']) if decision else sample['message'])

    async def collect(self):
        if self.world_done: raise WorldBoundary(self.stop_reason)
        policy = self.policies[self.mode]
        self.fragment = dict(role='survival-'+self.mode.value, episode_id=uuid.uuid4().hex,
            task_id=self.goal, fixture_id=self.world_id, fixture_sha256=self.world_id,
            split='train', policy_version=policy.version, interface_sha256=self.interface_sha256,
            fragment_index=self.index, steps=[], reward=0.,
            **{'frozen_'+name.value+'_policy_version': peer.version
               for name, peer in self.policies.items() if name != self.mode})
        try:
            result = await run_harness(self.options, self.goal, state=self.runtime)
        except FragmentBoundary:
            return self.fragment
        self.world_done, self.stop_reason = True, result['reason']
        raise WorldBoundary(self.stop_reason)

    def snapshot(self):
        if not self.clock.paused or not self.runtime.pending_request:
            raise ValueError('Save continuation only at a paused decision boundary')
        return copy.deepcopy(dict(schema_version=1, interface_sha256=self.interface_sha256,
            world_id=self.world_id, mode=self.mode.value, policy_versions={m.value:p.version for m,p in self.policies.items()},
            harness=self.runtime.snapshot(), task=self.tasks.current, game_seconds=self.clock.now(),
            reward=self.reward, progress=self.progress, index=self.index, sample_index=self.sample_index))

    def restore(self, value, *, live_observation):
        if value.get('schema_version') != 1 or value['interface_sha256'] != self.interface_sha256:
            raise ValueError('Continuation interface differs')
        if value['world_id'] != self.world_id or value['mode'] != self.mode.value:
            raise ValueError('Continuation world or training role differs')
        if value['policy_versions'] != {m.value:p.version for m,p in self.policies.items()}:
            raise ValueError('Continuation behavior versions differ')
        saved_observation = value['harness']['pending_request']['observation']
        for key in ('dimension', 'position', 'inventory', 'health', 'food', 'time_of_day'):
            if key not in live_observation or live_observation[key] != saved_observation[key]:
                raise ValueError('Continuation world state differs: '+key)
        for key in ('inventory_items','equipment','held_item','saturation','oxygen','effects','on_fire','xp_level','xp_progress'):
            if live_observation.get(key) != saved_observation.get(key):
                raise ValueError('Continuation world state differs: '+key)
        self.runtime = HarnessState.restore(value['harness'])
        self.clock.elapsed, self.clock.paused = value['game_seconds'], True
        self.tasks.current = copy.deepcopy(value['task'])
        self.reward, self.progress = value['reward'], copy.deepcopy(value['progress'])
        self.index, self.sample_index = value['index'], value['sample_index']
