"""Bounded Overworld exploration around the trained task policy.

Each waypoint is an atomic navigation goal, so the policy's training prompt and
tool interface remain unchanged. Direction changes are deliberate and logged.
"""
import math
import time
from .runner import HarnessError


DIRECTIONS = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
NAMES = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')


def position(state):
    value = state.get('position') if isinstance(state, dict) else None
    if not isinstance(value, dict) or any(type(value.get(axis)) not in (int, float) or
                                           not math.isfinite(value[axis]) for axis in ('x', 'y', 'z')):
        raise ValueError('Observation has no finite position')
    return value


def safety_reason(state):
    if not isinstance(state, dict) or state.get('connected') is False:
        return 'body_disconnected'
    if state.get('dimension') != 'overworld':
        return 'dimension_changed' if isinstance(state.get('dimension'), str) else 'dimension_unknown'
    if type(state.get('health')) not in (int, float) or not math.isfinite(state['health']):
        return 'health_unknown'
    if state['health'] <= 8:
        return 'low_health'
    if type(state.get('food')) not in (int, float) or not math.isfinite(state['food']):
        return 'food_unknown'
    if state['food'] <= 4:
        return 'low_food'
    here = position(state)
    for entity in state.get('nearby_entities', []):
        if not isinstance(entity, dict) or entity.get('category') != 'Hostile mobs':
            continue
        place = entity.get('position')
        if isinstance(place, dict) and all(type(place.get(axis)) in (int, float) for axis in ('x', 'z')):
            if math.hypot(place['x']-here['x'], place['z']-here['z']) <= 10:
                return 'nearby_hostile'
    return None


def portal_readiness(state):
    """Report only facts available in the current observation, never claim a built portal."""
    inventory = state.get('inventory') if isinstance(state, dict) else None
    if not isinstance(inventory, dict):
        return {'phase': 'inventory_unknown'}
    obsidian = inventory.get('obsidian', 0)
    ignition = inventory.get('flint_and_steel', 0)
    if type(obsidian) is not int or type(ignition) is not int:
        return {'phase': 'inventory_unknown'}
    missing = {}
    if obsidian < 10: missing['obsidian'] = 10 - obsidian
    if ignition < 1: missing['flint_and_steel'] = 1
    return {'phase': 'materials_missing', 'basis': 'inventory_only_new_frame', 'missing': missing} if missing else {
        'phase': 'site_and_ignition_unverified', 'basis': 'inventory_only_new_frame', 'missing': {}}


async def exploration_guard(game, call, arguments, state):
    name = call['function']['name']
    if name not in ('observe', 'inspect_inventory', 'find_blocks', 'navigate'):
        raise HarnessError('exploration_tool_restricted', 'Only observation and navigation tools are allowed during exploration')
    if name != 'navigate':
        return
    target = arguments.get('position')
    if not isinstance(target, dict) or any(type(target.get(axis)) not in (int, float) or
                                           not math.isfinite(target[axis]) for axis in ('x', 'y', 'z')):
        raise HarnessError('invalid_arguments', 'Navigation target must have finite coordinates')
    here = position(state)
    dx, dz = target['x']-here['x'], target['z']-here['z']
    if math.hypot(dx, dz) > 24:
        raise HarnessError('exploration_target_too_far', 'Explore in waypoints no farther than 24 blocks')
    if not callable(getattr(game, 'probe', None)) or abs(dx)+abs(dz) < 1:
        return
    probe = await game.probe()
    if not isinstance(probe, dict):
        return
    angle = math.atan2(dx, -dz)
    heading = NAMES[round(angle/(math.pi/4)) % 8]
    reading = probe.get('directions', {}).get(heading, {})
    if isinstance(reading, dict) and reading.get('status') in ('water', 'lava', 'blocked', 'drop'):
        raise HarnessError('exploration_route_hazard', f'Observed {reading["status"]} ahead in {heading}; choose another route')


async def exploration_stop_reason(game, state):
    reason = safety_reason(state)
    if reason and reason not in ('low_health', 'low_food'):
        return reason
    if callable(getattr(game, 'probe', None)):
        probe = await game.probe()
        if isinstance(probe, dict) and probe.get('in_water') is True:
            return 'in_water'
    return reason


class Explorer:
    def __init__(self, step=12, cell=12, heading=0):
        if type(step) is not int or not 1 <= step <= 24 or type(cell) is not int or cell < 1 or heading not in range(8):
            raise ValueError('Invalid exploration parameters')
        self.step, self.cell, self.heading = step, cell, heading
        self.visited, self.failed = set(), set()
        self.pending = None
        self.safe_positions = []
        self.failed_streak = 0
        self.failure_positions = []
        self.recovery_attempted = set()
        self.stall_reason = 'exploration_stalled'

    def sector(self, point):
        return (math.floor(point['x']/self.cell), math.floor(point['z']/self.cell))

    def propose(self, state, probe=None):
        if self.pending is not None:
            raise ValueError('Resolve the current waypoint before proposing another')
        here = position(state)
        if not self.safe_positions:
            self.safe_positions.append(dict(here))
        self.visited.add(self.sector(here))
        if self.failed_streak >= 2:
            for previous in reversed(self.safe_positions):
                key = (round(here['x']), round(here['z']), round(previous['x']), round(previous['z']))
                if key not in self.recovery_attempted and math.hypot(previous['x']-here['x'], previous['z']-here['z']) >= 4:
                    self.recovery_attempted.add(key)
                    self.pending = {'start': dict(here), 'target': {axis: round(previous[axis]) for axis in ('x', 'y', 'z')},
                                    'sector': self.sector(previous), 'requested_direction': NAMES[self.heading],
                                    'chosen_direction': 'BACKTRACK', 'direction_index': self.heading,
                                    'reason': 'backtrack_after_repeated_failure', 'purpose': 'recovery'}
                    return dict(self.pending)
        order = [self.heading, *[(self.heading + offset) % 8 for offset in (1, -1, 2, -2, 3, -3, 4)]]
        readings = probe.get('directions', {}) if isinstance(probe, dict) else {}
        in_water = probe.get('in_water') is True if isinstance(probe, dict) else False
        collided = probe.get('horizontal_collision') is True if isinstance(probe, dict) else False
        chosen = None
        for acceptable in (('dry',), ('unknown',)):
            for index in order:
                reading = readings.get(NAMES[index], {})
                status = reading.get('status', 'unknown') if isinstance(reading, dict) else 'unknown'
                if collided and index == self.heading:
                    continue
                if status not in acceptable or in_water and status != 'dry':
                    continue
                dx, dz = DIRECTIONS[index]
                target = {'x': round(here['x'] + dx*self.step), 'y': round(here['y']),
                          'z': round(here['z'] + dz*self.step)}
                sector = self.sector(target)
                if sector not in self.visited and sector not in self.failed:
                    chosen = (index, target, sector)
                    break
            if chosen: break
        if chosen is None:
            if in_water:
                self.stall_reason = 'water_escape_unavailable'
            elif len(self.failure_positions) >= 4 and len({item[1] for item in self.failure_positions[-4:]}) >= 3 and all(
                    math.hypot(item[0]['x']-here['x'], item[0]['z']-here['z']) <= 3 for item in self.failure_positions[-4:]):
                self.stall_reason = 'suspected_enclosed_trap'
            else:
                self.stall_reason = 'exploration_stalled'
            return None
        index, target, sector = chosen
        requested = readings.get(NAMES[self.heading], {})
        requested_status = requested.get('status') if isinstance(requested, dict) else None
        if in_water:
            reason = 'seek_dry_shore'
        elif collided and index != self.heading:
            reason = 'horizontal_collision_detour'
        elif index == self.heading:
            reason = 'continue'
        elif requested_status in ('water', 'lava', 'blocked', 'drop'):
            reason = 'avoid_' + requested_status
        else:
            reason = 'detour_to_unvisited_sector'
        self.pending = {'start': dict(here), 'target': target, 'sector': sector,
                        'requested_direction': NAMES[self.heading], 'chosen_direction': NAMES[index],
                        'direction_index': index, 'reason': reason, 'purpose': 'exploration'}
        self.heading = index
        return dict(self.pending)

    def record(self, state, outcome):
        if self.pending is None:
            raise ValueError('No active waypoint')
        current = self.pending
        self.pending = None
        end = position(state)
        before = len(self.visited)
        self.visited.add(self.sector(end))
        new_sector = len(self.visited) > before
        distance = math.hypot(end['x']-current['target']['x'], end['z']-current['target']['z'])
        reached = distance <= 2 and abs(end['y']-current['target']['y']) <= 3
        interrupted = outcome == 'wall_budget' or outcome.startswith('safety_')
        if interrupted:
            pass
        elif reached:
            self.failed_streak = 0
            self.safe_positions.append(dict(end))
            self.safe_positions = self.safe_positions[-8:]
        else:
            self.failed_streak += 1
            self.failure_positions.append((dict(end), current['chosen_direction']))
            self.failure_positions = self.failure_positions[-8:]
            self.failed.add(current['sector'])
            self.heading = (current['direction_index'] + 2) % 8
        return {**current, 'end': dict(end), 'outcome': outcome, 'reached': reached,
                'new_sector': new_sector if current['purpose'] == 'exploration' and not interrupted else False,
                'recovery_succeeded': reached if current['purpose'] == 'recovery' else None,
                'next_direction': NAMES[self.heading],
                'change_reason': 'interrupted' if interrupted else 'requested_replan' if outcome == 'thinking_requested' else
                                 'waypoint_not_reached' if not reached else current['reason']}


async def run_exploration(policy, game, specs, *, seed, max_turns, deadline, max_waypoints, log,
                          task_runner=None):
    from .trained import run_task
    task_runner = task_runner or run_task
    explorer = Explorer()
    records = []
    for index in range(max_waypoints):
        state = await game.observe()
        reason = safety_reason(state)
        if reason and reason not in ('low_health', 'low_food'):
            return {'reason': reason, 'waypoints': records, 'final_observation': state,
                    'portal_readiness': portal_readiness(state)}
        if time.monotonic() >= deadline:
            return {'reason': 'wall_budget', 'waypoints': records, 'final_observation': state,
                    'portal_readiness': portal_readiness(state)}
        probe = await game.probe() if callable(getattr(game, 'probe', None)) else None
        if probe is not None:
            log('navigation_probe', {'index': index, 'probe': probe})
        if isinstance(probe, dict) and probe.get('in_water') is True and callable(getattr(game, 'recover', None)):
            recovery = await game.recover('shore')
            state = await game.observe()
            log('navigation_recovery', {'index': index, 'result': recovery, 'observation': state})
            if recovery.get('status') != 'succeeded':
                return {'reason': 'water_escape_unavailable', 'waypoints': records,
                        'recovery': recovery, 'final_observation': state,
                        'portal_readiness': portal_readiness(state)}
            records.append({'purpose': 'recovery', 'reason': 'seek_dry_shore', 'result': recovery})
            continue
        if reason:
            return {'reason': reason, 'waypoints': records, 'final_observation': state,
                    'portal_readiness': portal_readiness(state)}
        waypoint = explorer.propose(state, probe)
        if waypoint is None:
            return {'reason': explorer.stall_reason, 'waypoints': records, 'final_observation': state,
                    'portal_readiness': portal_readiness(state)}
        log('exploration_waypoint', {'index': index, **waypoint})
        if waypoint['purpose'] == 'recovery' and callable(getattr(game, 'recover', None)):
            recovery = await game.recover('backtrack', waypoint['target'])
            state = await game.observe()
            record = explorer.record(state, 'recovery_succeeded' if recovery.get('status') == 'succeeded' else 'recovery_failed')
            records.append({**record, 'result': recovery})
            log('navigation_recovery', {'index': index, 'result': recovery, 'progress': record})
            if recovery.get('status') != 'succeeded' or not record['reached']:
                return {'reason': 'recovery_failed', 'waypoints': records, 'final_observation': state,
                        'portal_readiness': portal_readiness(state)}
            continue
        target = waypoint['target']
        goal = (f'Reach within 2 blocks of the coordinate ({target["x"]}, {target["y"]}, {target["z"]}) '
                'in the Overworld. Use current observations and do not attack players.')
        task = await task_runner(policy, game, goal, specs, seed=seed+index*max_turns,
                                 max_turns=max_turns, deadline=deadline, log=log,
                                 stop_check=lambda latest: exploration_stop_reason(game, latest),
                                 action_guard=lambda call, arguments, latest: exploration_guard(game, call, arguments, latest))
        # The model may have spent time thinking after its last tool result;
        # progress must use a fresh world observation, not its cached snapshot.
        state = await game.observe()
        post_reason = safety_reason(state)
        if post_reason and not task['reason'].startswith('safety_'):
            task = {**task, 'reason': 'safety_' + post_reason}
        record = explorer.record(state, task['reason'])
        records.append(record)
        log('exploration_progress', {'index': index, **record})
        if task['reason'] == 'thinking_requested':
            log('exploration_handoff', {'index': index, 'payload': task.get('payload'),
                                        'handling': 'bounded_waypoint_replan'})
            continue
        if task['reason'] == 'safety_in_water':
            recovery = await game.recover('shore') if callable(getattr(game, 'recover', None)) else None
            state = await game.observe()
            log('navigation_recovery', {'index': index, 'result': recovery, 'observation': state})
            if not isinstance(recovery, dict) or recovery.get('status') != 'succeeded':
                return {'reason': 'water_escape_unavailable', 'waypoints': records,
                        'recovery': recovery, 'final_observation': state,
                        'portal_readiness': portal_readiness(state)}
            records.append({'purpose': 'recovery', 'reason': 'seek_dry_shore', 'result': recovery})
            continue
        if task['reason'] == 'wall_budget' or task['reason'].startswith('safety_'):
            return {'reason': task['reason'], 'waypoints': records, 'final_observation': state,
                    'portal_readiness': portal_readiness(state)}
    state = await game.observe()
    reason = safety_reason(state)
    return {'reason': 'safety_' + reason if reason else 'waypoint_budget', 'waypoints': records, 'final_observation': state,
            'portal_readiness': portal_readiness(state)}
