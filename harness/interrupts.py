"""Event-triggered interrupts with one suspended context and owned cancellation.

Events are facts, not sampled actions. Predicates are registered by the caller;
only explicitly attributed combat events are enabled by ``combat_manager``.
"""
import asyncio
import copy
from dataclasses import dataclass
import json
import time

from .runner import ControllerTransition, HarnessError, Mode, TransportError
from .context import clean
from .local_map import without_local_map


class InterruptRequested(Exception):
    def __init__(self, phase, *, result=None, started=False):
        self.phase, self.result, self.started = phase, result, started


@dataclass(frozen=True)
class Trigger:
    name: str
    matches: object
    priority: int = 0


class InterruptManager:
    def __init__(self, *, read_events=None, stop=None, context=None, poll_seconds=.2,
                 drain_seconds=5., quiet_seconds=2., log=lambda *_: None, clock=time.monotonic):
        if any(type(n) not in (int, float) or not 0 < n < float('inf')
               for n in (poll_seconds, drain_seconds)) or type(quiet_seconds) not in (int, float) or not 0 <= quiet_seconds < float('inf'):
            raise ValueError('Invalid interrupt timing')
        self.read_events, self.stop = read_events, stop
        self.context = context or (lambda: None)
        self.poll_seconds, self.drain_seconds, self.quiet_seconds = poll_seconds, drain_seconds, quiet_seconds
        self.log, self.clock = log, clock
        self.triggers = []
        self.pending, self.frame = [], None
        self.cursor = None
        self.epoch = 0
        self.entered_at = None
        self.last_event = None
        self.failure = None
        self.wake = asyncio.Event()
        self.poll_lock = asyncio.Lock()
        self.monitor = None
        self.paused = False
        self.last_event_seq = 0
        self.replan_grace_until = 0.0
        self.replan_grace_started = 0.0
        self.replan_grace_breakable = True
        self.consecutive_interrupt_deaths = 0

    def register(self, name, matches, *, priority=0):
        if not isinstance(name, str) or not name or not callable(matches) or type(priority) is not int:
            raise ValueError('Invalid interrupt trigger')
        if any(t.name == name for t in self.triggers):
            raise ValueError('Duplicate interrupt trigger: '+name)
        self.triggers.append(Trigger(name, matches, priority))

    def feed(self, event):
        """Publish a raw event; repeated sequence IDs never trigger twice."""
        identity = event.get('seq')
        if identity is not None:
            if identity <= self.last_event_seq: return False
            self.last_event_seq = identity
        matching = [t for t in self.triggers if t.matches(event)]
        if not matching: return False
        trigger = max(matching, key=lambda t: t.priority)
        normalized = _normalize_combat_event(event)
        item = dict(trigger=trigger.name, priority=trigger.priority, event=normalized, count=1)
        self.last_event = self.clock()
        target = self.frame['events'] if self.frame else self.pending
        for index, previous in enumerate(target):
            if previous['trigger'] == trigger.name:
                item['count'] += previous['count']
                target[index] = item
                break
        else:
            target.append(item)
        if not self.frame and self.replan_grace_breakable and self.clock() < self.replan_grace_until:
            ev_hp = normalized.get('health')
            # Wave-39F: Break post-respawn grace on the 1st live combat hit (hp<=17 after 2.5s) instead of waiting until
            # half HP (<=10) is already gone (fixes world-01 taking 3 spear hits 20->15->11.8->9.5 before interrupt entered!).
            if (
                normalized.get('type') == 'hurt'
                and isinstance(ev_hp, (int, float))
                and 0 < float(ev_hp) <= 17.0
                and (self.clock() - self.replan_grace_started) >= 2.5
            ):
                self.replan_grace_until = 0.0
        if not self.frame and self.clock() >= self.replan_grace_until: self.wake.set()
        self.log('interrupt_event', copy.deepcopy(item))
        return True

    async def poll(self):
        if not self.read_events: return
        async with self.poll_lock:
            if self.paused: return
            while True:
                batch = await self.read_events(self.cursor)
                for event in batch['events']:
                    self.feed(event)
                self.cursor = batch['last_seq']
                if not batch.get('has_more'): return

    async def _monitor(self):
        try:
            while True:
                await self.poll()
                if self.pending and self.replan_grace_until and self.clock() >= self.replan_grace_until:
                    self.wake.set()
                await asyncio.sleep(self.poll_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.failure = error
            self.wake.set()

    async def start(self, saved=None):
        if self.monitor is not None: raise RuntimeError('Interrupt monitor already running')
        if saved is not None: self.restore(saved)
        self.paused = False
        await self.poll()
        self.monitor = asyncio.create_task(self._monitor())

    async def close(self):
        if self.monitor is not None:
            self.monitor.cancel()
            try: await self.monitor
            except asyncio.CancelledError: pass
            self.monitor = None

    def grant_replan_grace(self, seconds, *, breakable=True):
        now = self.clock()
        self.replan_grace_started = now
        self.replan_grace_until = now + seconds
        self.replan_grace_breakable = bool(breakable)
        self.wake.clear()

    def finish_replan(self):
        if self.clock() < self.replan_grace_until:
            self.pending.clear()
            self.wake.clear()
        self.replan_grace_until = 0.0
        self.replan_grace_started = 0.0
        self.replan_grace_breakable = True

    def check(self, mode):
        if self.failure: raise self.failure
        if Mode(mode) == Mode.THINKING and self.clock() < self.replan_grace_until:
            return False
        return bool(self.pending and Mode(mode) != Mode.INTERRUPT)

    async def suspend(self):
        """Park monitoring before freezing the world for a boundary/update."""
        async with self.poll_lock:
            if self.failure: raise self.failure
            if self.pending: raise InterruptRequested('boundary')
            self.paused = True

    async def _stop(self):
        if self.stop:
            try: await asyncio.wait_for(self.stop(), self.drain_seconds)
            except Exception as error:
                self.failure = TransportError('interrupt_stop_failed', 'Could not confirm the old tool chain stopped')
                raise self.failure from error

    async def _drain(self, operation, phase):
        if phase == 'generation': operation.cancel()
        await self._stop()
        done, _ = await asyncio.wait([operation], timeout=self.drain_seconds)
        if not done:
            self.failure = TransportError('interrupt_drain_timeout', 'Old '+phase+' did not exit; handoff refused')
            # Generation is joined in guard's finally block. A tool that cannot
            # settle still needs its eventual exception retrieved.
            if phase != 'generation':
                operation.add_done_callback(lambda task: None if task.cancelled() else task.exception())
            raise self.failure
        try: return operation.result()
        except (asyncio.CancelledError, ControllerTransition): return None

    async def guard(self, factory, *, mode, phase, on_start=None):
        """Race one owned operation with events, and drain before handing off."""
        if self.check(mode):
            await self._stop()
            self.log('interrupt_operation_skipped', dict(mode=Mode(mode).value, phase=phase, eligible_for_update=False))
            raise InterruptRequested(phase)
        if on_start: on_start()
        if phase == 'tool' and Mode(mode) == Mode.INTERRUPT and self.frame and 'first_action_admitted_at' not in self.frame:
            self.frame['first_action_admitted_at'] = self.clock()
            self.log('interrupt_first_action_admitted', dict(id=self.frame['id']))
        operation = asyncio.create_task(factory())
        alert = asyncio.create_task(self.wake.wait())
        draining = False
        try:
            await asyncio.wait([operation, alert], return_when=asyncio.FIRST_COMPLETED)
            if self.failure or self.check(mode):
                draining = True
                started = self.clock()
                result = await self._drain(operation, phase)
                self.log('interrupt_operation_drained', dict(mode=Mode(mode).value, phase=phase,
                    drain_seconds=self.clock()-started, eligible_for_update=phase == 'tool'))
                if self.failure: raise self.failure
                raise InterruptRequested(phase, result=result, started=True)
            return await operation
        except InterruptRequested:
            raise
        except BaseException:
            if not draining and not operation.done(): await self._drain(operation, phase)
            elif not operation.done() and phase != 'generation':
                operation.add_done_callback(lambda task: None if task.cancelled() else task.exception())
            raise
        finally:
            alert.cancel()
            if phase == 'generation' and not operation.done():
                operation.cancel()
                # A timeout refuses handoff, but does not stop a GPU thread.
                # Keep ownership through repeated outer cancellation until the
                # adapter has finished its actual generation cleanup.
                while not operation.done():
                    try: await asyncio.shield(operation)
                    except asyncio.CancelledError: pass
            # Outer cancellation can win the wait in the same event-loop
            # turn that the model finishes with a budget-boundary exception.
            # Retrieve that completed task even when it needed no draining.
            if operation.done() and not operation.cancelled(): operation.exception()
            try: await alert
            except asyncio.CancelledError: pass

    @staticmethod
    def task_summary(task):
        if task is None: return None
        return copy.deepcopy({key: task[key] for key in ('task_id', 'contract', 'status', 'progress',
            'max_decisions', 'max_seconds', 'started_game_seconds', 'decisions', 'budget_expired') if key in task})

    def enter(self, source, observation, *, phase, result=None, payload=None, fallback_context=None):
        target_ids = []
        if payload is not None:
            try:
                request = json.loads(payload)
            except ValueError:
                request = None
            if isinstance(request, dict) and 'kill_entity_ids' in request:
                ids = request['kill_entity_ids']
                if not isinstance(ids, list) or any(type(value) is not int or value < 1 for value in ids):
                    raise HarnessError('invalid_arguments', 'kill_entity_ids must contain positive integer entity IDs')
                target_ids = list(dict.fromkeys(ids))
                nearby = {item['id'] for item in observation.get('nearby_entities', [])
                          if item.get('type') in ('hostile', 'animal') and item.get('health') != 0
                          and item.get('line_of_sight') is True}
                if any(identity not in nearby for identity in target_ids):
                    raise HarnessError('target_not_visible', 'Requested kill target is absent from the current encounter')
        if self.frame: raise HarnessError('interrupt_nested', 'An interrupt is already active')
        self.epoch += 1
        events = sorted(self.pending, key=lambda item: -item['priority'])
        self.pending = []
        self.wake.clear()
        self.entered_at = self.last_event = self.clock()
        self.frame = dict(id=self.epoch, source=Mode(source).value, phase=phase,
            task=self.task_summary(self.context() or fallback_context), events=events, request=payload,
            kill_entity_ids=target_ids,
            interrupted_result=copy.deepcopy(result), entry_observation=copy.deepcopy(observation))
        self.log('interrupt_entered', copy.deepcopy(self.frame))
        return json.dumps(clean(without_local_map(dict(kind='interrupt_entry', **self.frame))), ensure_ascii=False)

    def active_context(self):
        if not self.frame: return None
        return copy.deepcopy(dict(id=self.frame['id'], source=self.frame['source'], events=self.frame['events'],
            kill_entity_ids=self.frame.get('kill_entity_ids', []), task_id=(self.frame['task'] or {}).get('task_id')))

    def exit(self, target, report, observation, *, native_reason=None):
        if not self.frame: raise HarnessError('interrupt_missing_context', 'No suspended interrupt context')
        if self.failure: raise self.failure
        entry_death = (self.frame.get('entry_observation') or {}).get('last_death')
        cur_death = observation.get('last_death') if isinstance(observation, dict) else None
        died_since_entry = bool(cur_death and cur_death != entry_death)
        death_t = cur_death.get('t') if isinstance(cur_death, dict) else None
        post_death_event = any(
            isinstance((item.get('event') or {}).get('t'), (int, float)) and item['event']['t'] > death_t
            for item in self.frame.get('events', [])
        ) if isinstance(death_t, (int, float)) else True
        quiet_bypass = (died_since_entry and not post_death_event and isinstance(observation, dict)
                        and observation.get('alive') is not False and observation.get('health', 1) > 0)
        if self.clock()-self.last_event < self.quiet_seconds and not (quiet_bypass or native_reason):
            raise HarnessError('interrupt_not_quiet', 'Recent combat events: remain in interrupt and observe or act')
        target = Mode(target)
        if target not in (Mode.TASK, Mode.THINKING): raise HarnessError('invalid_arguments', 'Return to task or thinking')
        task = self.context()
        reason = native_reason or 'requested_return'
        if target == Mode.TASK:
            invalid = (self.frame['source'] != 'task' or not observation.get('connected', True)
                or observation.get('alive') is False or observation.get('health', 1) <= 0
                or observation.get('dimension') != self.frame['entry_observation'].get('dimension')
                or observation.get('last_death') != self.frame['entry_observation'].get('last_death'))
            if task and (task.get('status') == 'returned' or task.get('budget_expired')): invalid = True
            if invalid: target, reason = Mode.THINKING, 'suspended_task_invalid'
        payload = json.dumps(clean(without_local_map(dict(kind='interrupt_return', interrupt_id=self.frame['id'],
            reason=reason, source=self.frame['source'], task=self.task_summary(task or self.frame['task']),
            events=self.frame['events'], interrupted_result=self.frame['interrupted_result'],
            report=report, report_verified=False, observation=observation))), ensure_ascii=False)
        return target, payload

    def finish(self, target):
        self.log('interrupt_exited', dict(id=self.frame['id'], target=Mode(target).value))
        self.frame = None

    def abort_entry(self):
        if self.frame:
            self.pending = self.frame['events']
            self.frame = None
            if self.pending: self.wake.set()

    def snapshot(self, *, diagnostic=False):
        if self.failure and not diagnostic: raise self.failure
        return copy.deepcopy(dict(version=1, cursor=self.cursor, epoch=self.epoch, last_event_seq=self.last_event_seq,
            pending=self.pending, frame=self.frame, replan_remaining=max(0., self.replan_grace_until-self.clock()),
            **({'interrupt_elapsed': self.clock()-self.entered_at} if self.frame else {}),
            failure=dict(code=getattr(self.failure, 'code', 'monitor_failure'), message=str(self.failure)) if self.failure else None,
            quiet_remaining=max(0., self.quiet_seconds-(self.clock()-self.last_event)) if self.last_event is not None else 0.))

    def restore(self, value):
        if value.get('version') != 1: raise ValueError('Incompatible interrupt snapshot')
        if value.get('failure'): raise ValueError('Failed interrupt diagnostic state cannot be resumed')
        self.cursor, self.epoch = value['cursor'], value['epoch']
        self.last_event_seq = value['last_event_seq']
        self.pending, self.frame = copy.deepcopy((value['pending'], value['frame']))
        self.entered_at = self.clock()-value.get('interrupt_elapsed', 0.) if self.frame else None
        self.last_event = self.clock()-(self.quiet_seconds-value['quiet_remaining'])
        self.wake.clear()
        remaining = value.get("replan_remaining", 0.)
        self.replan_grace_until = self.clock() + remaining if remaining else 0.
        if self.pending and not remaining: self.wake.set()


def settings(value):
    if value is None: return None
    if not isinstance(value, dict) or set(value) != {'enabled', 'poll_ms', 'drain_ms', 'quiet_ms', 'triggers'}:
        raise ValueError('Invalid interrupt settings fields')
    if type(value['enabled']) is not bool: raise ValueError('Interrupt enabled must be boolean')
    for name in ('poll_ms', 'drain_ms', 'quiet_ms'):
        if type(value[name]) is not int or value[name] < (0 if name == 'quiet_ms' else 1):
            raise ValueError('Invalid interrupt '+name)
    selected = value['triggers']
    if (not isinstance(selected, list) or not selected or any(name not in ('entity_damage', 'hostile_hurt') for name in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError('Select unique supported interrupt triggers')
    return copy.deepcopy(value)


def configured_manager(game, value, **kwargs):
    value = settings(value)
    if not value or not value['enabled']: return None
    return combat_manager(read_events=game.interrupt_events, stop=game.stop_action,
        poll_seconds=value['poll_ms']/1000, drain_seconds=value['drain_ms']/1000,
        quiet_seconds=value['quiet_ms']/1000, triggers=value['triggers'], **kwargs)


COMBAT_DAMAGE_SOURCES = frozenset({
    'mob_attack',
    'mob_attack_no_aggro',
    'mob_projectile',
    'arrow',
    'trident',
    'player_attack',
    'player_explosion',
    'explosion',
    'fireball',
    'unattributed_fireball',
    'wither_skull',
    'sonic_boom',
    'indirect_magic',
    'magic',
    'thorns',
    'sting',
    'spit',
    'wind_charge',
})

NON_COMBAT_DAMAGE_SOURCES = frozenset({
    'fall',
    'starve',
    'drown',
    'in_wall',
    'cramming',
    'cactus',
    'sweet_berry_bush',
    'freeze',
    'hot_floor',
    'on_fire',
    'in_fire',
    'lava',
    'dry_out',
    'fly_into_wall',
    'stalagmite',
    'falling_block',
    'falling_anvil',
    'falling_stalactite',
    'out_of_world',
    'generic',
})


def _event_source(event):
    src = event.get('source')
    if not isinstance(src, str):
        return ''
    return src.strip().lower().removeprefix('minecraft:')


def _is_entity_damage_event(event):
    etype = event.get('type')
    if etype == 'damage_source' and event.get('responsible_entity_id') is not None:
        return True
    if etype == 'hurt':
        src_ent = event.get('source_entity')
        if isinstance(src_ent, dict) and src_ent.get('id') is not None:
            return True
        if _event_source(event) in COMBAT_DAMAGE_SOURCES:
            return True
    return False


def _is_hostile_hurt_event(event):
    if event.get('type') != 'hurt':
        return False
    if event.get('monster_damage') is True:
        return True
    attacker = event.get('likely_attacker')
    if isinstance(attacker, dict) and attacker.get('name'):
        if _event_source(event) not in NON_COMBAT_DAMAGE_SOURCES:
            return True
    return False


def _normalize_combat_event(event):
    out = copy.deepcopy(event)
    if out.get('type') == 'hurt':
        src_ent = out.get('source_entity')
        if isinstance(src_ent, dict):
            if src_ent.get('id') is not None and out.get('responsible_entity_id') is None:
                out['responsible_entity_id'] = src_ent['id']
            if src_ent.get('name') and not out.get('attacker_name'):
                out['attacker_name'] = src_ent['name']
        attacker = out.get('likely_attacker')
        if isinstance(attacker, dict):
            if attacker.get('name') and not out.get('attacker_name'):
                out['attacker_name'] = attacker['name']
            if attacker.get('id') is not None and out.get('responsible_entity_id') is None:
                out['responsible_entity_id'] = attacker['id']
            if attacker.get('dist') is not None and out.get('attacker_distance') is None:
                out['attacker_distance'] = attacker['dist']
    return out


def combat_manager(*, triggers=None, **kwargs):
    manager = InterruptManager(**kwargs)
    selected = ['entity_damage', 'hostile_hurt'] if triggers is None else triggers
    if 'entity_damage' in selected:
        manager.register('entity_damage', _is_entity_damage_event, priority=100)
    if 'hostile_hurt' in selected:
        manager.register('hostile_hurt', _is_hostile_hurt_event, priority=90)
    return manager
