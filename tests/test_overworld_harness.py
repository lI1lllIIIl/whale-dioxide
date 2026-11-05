"""Model-free behavior checks for adaptive Overworld exploration."""
import asyncio
import time
import unittest

from harness.overworld import Explorer, exploration_guard, exploration_stop_reason, portal_readiness, run_exploration, safety_reason
from harness.runner import HarnessError


def state(x=0, z=0, *, health=20, food=20, dimension='overworld', inventory=None, entities=None):
    return {'connected': True, 'dimension': dimension, 'position': {'x': x, 'y': 70, 'z': z},
            'health': health, 'food': food, 'inventory': inventory or {},
            'nearby_entities': entities or []}


class MutableGame:
    def __init__(self, observation, probe=None):
        self.observation = observation
        self.navigation_probe = probe

    async def observe(self):
        return self.observation

    async def probe(self):
        return self.navigation_probe


class OverworldTests(unittest.TestCase):
    def test_failed_heading_changes_and_records_reason(self):
        explorer = Explorer()
        first = explorer.propose(state())
        self.assertEqual(first['chosen_direction'], 'N')
        failure = explorer.record(state(), 'model_finished')
        self.assertFalse(failure['reached'])
        self.assertEqual(failure['change_reason'], 'waypoint_not_reached')
        second = explorer.propose(state())
        self.assertNotEqual(second['chosen_direction'], 'N')
        self.assertNotEqual(second['target'], first['target'])

    def test_moving_only_in_old_sector_is_not_new_progress(self):
        explorer = Explorer(step=12, cell=12)
        explorer.propose(state(1, 1))
        record = explorer.record(state(3, 2), 'model_finished')
        self.assertFalse(record['reached'])
        self.assertFalse(record['new_sector'])

    def test_water_and_wall_probe_change_direction_with_reason(self):
        probe = {'in_water': False, 'directions': {'N': {'status': 'water'},
                 'NE': {'status': 'blocked'}, 'E': {'status': 'dry'}}}
        explorer = Explorer()
        planned = explorer.propose(state(), probe)
        self.assertEqual(planned['chosen_direction'], 'E')
        self.assertEqual(planned['reason'], 'avoid_water')
        self.assertEqual(planned['requested_direction'], 'N')

    def test_horizontal_collision_detours_even_when_probe_is_dry(self):
        explorer = Explorer()
        planned = explorer.propose(state(), {'horizontal_collision': True,
            'directions': {'N': {'status': 'dry'}, 'NE': {'status': 'dry'}}})
        self.assertEqual(planned['chosen_direction'], 'NE')
        self.assertEqual(planned['reason'], 'horizontal_collision_detour')

    def test_repeated_failure_backtracks_to_known_position(self):
        explorer = Explorer()
        explorer.propose(state())
        explorer.record(state(0, -12), 'model_finished')
        explorer.propose(state(0, -12))
        explorer.record(state(0, -12), 'model_finished')
        explorer.propose(state(0, -12))
        explorer.record(state(0, -12), 'model_finished')
        recovery = explorer.propose(state(0, -12))
        self.assertEqual(recovery['purpose'], 'recovery')
        self.assertEqual(recovery['reason'], 'backtrack_after_repeated_failure')
        self.assertEqual(recovery['target']['z'], 0)
        result = explorer.record(state(), 'model_finished')
        self.assertTrue(result['recovery_succeeded'])
        self.assertFalse(result['new_sector'])

    def test_water_without_observed_dry_route_stops(self):
        explorer = Explorer()
        readings = {name: {'status': 'water'} for name in ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')}
        self.assertIsNone(explorer.propose(state(), {'in_water': True, 'directions': readings}))
        self.assertEqual(explorer.stall_reason, 'water_escape_unavailable')

    def test_trap_requires_repeated_failures_in_distinct_directions(self):
        explorer = Explorer()
        self.assertIsNotNone(explorer.propose(state()))
        for attempt in range(8):
            explorer.record(state(), 'model_finished')
            if attempt < 7:
                self.assertIsNotNone(explorer.propose(state()))
        self.assertIsNone(explorer.propose(state()))
        self.assertEqual(explorer.stall_reason, 'suspected_enclosed_trap')

    def test_safety_stops_and_unknowns_are_explicit(self):
        self.assertEqual(safety_reason(state(health=7)), 'low_health')
        self.assertEqual(safety_reason(state(food=4)), 'low_food')
        self.assertEqual(safety_reason(state(dimension='the_nether')), 'dimension_changed')
        self.assertEqual(safety_reason(state(entities=[{'category': 'Hostile mobs',
            'position': {'x': 3, 'y': 70, 'z': 2}}])), 'nearby_hostile')
        invalid = state(); invalid.pop('health')
        self.assertEqual(safety_reason(invalid), 'health_unknown')

    def test_portal_materials_do_not_claim_construction_readiness(self):
        self.assertEqual(portal_readiness(state(inventory={'obsidian': 7}))['missing'],
                         {'obsidian': 3, 'flint_and_steel': 1})
        self.assertEqual(portal_readiness(state(inventory={'obsidian': 10,
                         'flint_and_steel': 1}))['phase'], 'site_and_ignition_unverified')


class ExplorationLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_water_during_a_waypoint_triggers_recovery(self):
        class WaterGame(MutableGame):
            def __init__(self):
                super().__init__(state())
                self.in_water = False
                self.recovered = False

            async def probe(self):
                return {'in_water': self.in_water, 'directions': {}}

            async def recover(self, mode, target=None):
                self.assert_mode = mode
                self.in_water = False
                self.recovered = True
                return {'status': 'succeeded'}
        game = WaterGame()
        async def task_runner(_policy, _game, _goal, _specs, **_kwargs):
            game.in_water = True
            return {'reason': 'safety_in_water', 'final_observation': game.observation}
        result = await run_exploration(None, game, [], seed=1, max_turns=2,
            deadline=time.monotonic()+10, max_waypoints=1, log=lambda *_: None, task_runner=task_runner)
        self.assertEqual(result['reason'], 'waypoint_budget')
        self.assertTrue(game.recovered)
        self.assertEqual(game.assert_mode, 'shore')
        self.assertEqual(result['waypoints'][-1]['reason'], 'seek_dry_shore')

    async def test_stop_reason_detects_water_from_private_probe(self):
        game = MutableGame(state(), {'in_water': True, 'directions': {}})
        self.assertEqual(await exploration_stop_reason(game, game.observation), 'in_water')
        self.assertEqual(await exploration_stop_reason(game, state(health=5)), 'in_water')

    async def test_water_recovery_runs_without_model_and_records_result(self):
        class WaterGame(MutableGame):
            def __init__(self, succeeds):
                super().__init__(state())
                self.in_water = True
                self.succeeds = succeeds
                self.calls = []

            async def probe(self):
                return {'in_water': self.in_water, 'directions': {}}

            async def recover(self, mode, target=None):
                self.calls.append((mode, target))
                if self.succeeds:
                    self.in_water = False
                    self.observation = state(3, 0)
                return {'status': 'succeeded' if self.succeeds else 'failed'}
        async def forbidden(*_args, **_kwargs):
            self.fail('Recovery must not ask the model to act')
        success = WaterGame(True)
        result = await run_exploration(None, success, [], seed=1, max_turns=2,
            deadline=time.monotonic()+10, max_waypoints=1, log=lambda *_: None, task_runner=forbidden)
        self.assertEqual(result['reason'], 'waypoint_budget')
        self.assertEqual(result['waypoints'][0]['reason'], 'seek_dry_shore')
        self.assertEqual(success.calls, [('shore', None)])
        failure = WaterGame(False)
        result = await run_exploration(None, failure, [], seed=1, max_turns=2,
            deadline=time.monotonic()+10, max_waypoints=1, log=lambda *_: None, task_runner=forbidden)
        self.assertEqual(result['reason'], 'water_escape_unavailable')

    async def test_low_health_in_water_recovers_then_stops_exploration(self):
        class WaterGame(MutableGame):
            def __init__(self):
                super().__init__(state(health=5))
                self.in_water = True
                self.recoveries = 0

            async def probe(self):
                return {'in_water': self.in_water, 'directions': {}}

            async def recover(self, mode, target=None):
                self.recoveries += 1
                self.in_water = False
                return {'status': 'succeeded'}
        game = WaterGame()
        async def forbidden(*_args, **_kwargs):
            self.fail('Low health must stop exploration after shore recovery')
        result = await run_exploration(None, game, [], seed=1, max_turns=2,
            deadline=time.monotonic()+10, max_waypoints=1, log=lambda *_: None, task_runner=forbidden)
        self.assertEqual(game.recoveries, 1)
        self.assertEqual(result['reason'], 'safety_low_health')

    async def test_repeated_navigation_failure_uses_body_backtrack(self):
        class BacktrackGame(MutableGame):
            def __init__(self):
                super().__init__(state())
                self.calls = []

            async def recover(self, mode, target=None):
                self.calls.append((mode, target))
                self.observation = state(target['x'], target['z'])
                return {'status': 'succeeded'}
        game = BacktrackGame()
        goals = []
        async def task_runner(_policy, _game, goal, _specs, **_kwargs):
            goals.append(goal)
            if len(goals) == 1:
                game.observation = state(0, -12)
            return {'reason': 'model_finished', 'final_observation': game.observation}
        result = await run_exploration(None, game, [], seed=1, max_turns=2,
            deadline=time.monotonic()+10, max_waypoints=4, log=lambda *_: None, task_runner=task_runner)
        self.assertEqual(result['reason'], 'waypoint_budget')
        self.assertEqual(len(goals), 3)
        self.assertEqual(game.calls[0][0], 'backtrack')
        self.assertTrue(result['waypoints'][-1]['recovery_succeeded'])

    async def test_thinking_request_replans_bounded_navigation_without_thinking_model(self):
        game = MutableGame(state())
        goals, events = [], []
        async def task_runner(_policy, _game, goal, _specs, **_kwargs):
            goals.append(goal)
            return {'reason': 'thinking_requested', 'payload': 'path blocked',
                    'final_observation': game.observation}
        result = await run_exploration(None, game, [], seed=1, max_turns=2,
            deadline=time.monotonic()+10, max_waypoints=2,
            log=lambda kind, data: events.append((kind, data)), task_runner=task_runner)
        self.assertEqual(result['reason'], 'waypoint_budget')
        self.assertEqual(len(goals), 2)
        self.assertNotEqual(goals[0], goals[1])
        self.assertEqual(result['waypoints'][0]['change_reason'], 'requested_replan')
        self.assertEqual([data['payload'] for kind, data in events if kind == 'exploration_handoff'],
                         ['path blocked', 'path blocked'])

    async def test_guard_rejects_unrelated_actions_and_observed_water(self):
        game = MutableGame(state(), {'directions': {'N': {'status': 'water'}}})
        with self.assertRaisesRegex(HarnessError, 'Only observation and navigation'):
            await exploration_guard(game, {'function': {'name': 'collect_blocks'}}, {}, state())
        with self.assertRaisesRegex(HarnessError, 'water ahead'):
            await exploration_guard(game, {'function': {'name': 'navigate'}},
                                    {'position': {'x': 0, 'y': 70, 'z': -12}}, state())
        await exploration_guard(game, {'function': {'name': 'observe'}}, {}, state())

    async def test_two_waypoints_produce_actual_progress_records(self):
        game = MutableGame(state())
        goals, events = [], []
        async def task_runner(_policy, _game, goal, _specs, **kwargs):
            goals.append(goal)
            # The fake policy reaches the first target, then fails the next.
            if len(goals) == 1:
                game.observation = state(0, -12)
            return {'reason': 'model_finished', 'final_observation': game.observation}
        result = await run_exploration(None, game, [], seed=101, max_turns=3,
            deadline=time.monotonic()+10, max_waypoints=2,
            log=lambda kind, data: events.append((kind, data)), task_runner=task_runner)
        self.assertEqual(result['reason'], 'waypoint_budget')
        self.assertTrue(result['waypoints'][0]['reached'])
        self.assertTrue(result['waypoints'][0]['new_sector'])
        self.assertFalse(result['waypoints'][1]['reached'])
        self.assertEqual(result['waypoints'][1]['change_reason'], 'waypoint_not_reached')
        self.assertEqual(len([event for event in events if event[0] == 'exploration_progress']), 2)

    async def test_progress_uses_fresh_observation_after_model_returns(self):
        game = MutableGame(state())
        async def task_runner(_policy, _game, _goal, _specs, **_kwargs):
            game.observation = state(0, -12)
            return {'reason': 'model_finished', 'final_observation': state()}
        result = await run_exploration(None, game, [], seed=1, max_turns=2,
            deadline=time.monotonic()+10, max_waypoints=1, log=lambda *_: None, task_runner=task_runner)
        self.assertTrue(result['waypoints'][0]['reached'])

    async def test_final_observation_hazard_beats_waypoint_budget(self):
        game = MutableGame(state())
        async def task_runner(_policy, _game, _goal, _specs, **_kwargs):
            game.observation = state(0, -12, dimension='the_nether')
            return {'reason': 'model_finished', 'final_observation': state()}
        result = await run_exploration(None, game, [], seed=1, max_turns=2,
            deadline=time.monotonic()+10, max_waypoints=1, log=lambda *_: None, task_runner=task_runner)
        self.assertEqual(result['reason'], 'safety_dimension_changed')
        self.assertEqual(result['waypoints'][0]['change_reason'], 'interrupted')

    async def test_hazard_prevents_any_model_decision(self):
        game = MutableGame(state(health=5))
        async def forbidden(*_args, **_kwargs):
            self.fail('Model must not be called')
        result = await run_exploration(None, game, [], seed=101, max_turns=3,
            deadline=time.monotonic()+10, max_waypoints=2, log=lambda *_: None, task_runner=forbidden)
        self.assertEqual(result['reason'], 'low_health')
        self.assertEqual(result['waypoints'], [])


if __name__ == '__main__':
    unittest.main()
