import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave22And23PeacefulWaterAndHostileDefense(unittest.TestCase):
    def test_try_scoop_water_allows_low_hp_when_no_hostiles_nearby(self):
        ex = object.__new__(HybridSkillExecutor)
        ex._unreachable_liquid_coords = set()
        ex._nearest_hostile_dist = lambda ctx: 99.0
        async def _noop(*a, **k): return True
        ex._safe_auto_eat = _noop
        ex._refresh_obs = _noop

        ctx = FakeCtx({
            'position': {'x': -82.5, 'y': 66.0, 'z': -315.7},
            'health': 0.22,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
        })
        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [{'name': 'water', 'position': {'x': -83, 'y': 65, 'z': -316}, 'properties': {'level': 0}}], {}
            if tool == 'interact_with_item':
                c.obs['inventory']['bucket'] = 0
                c.obs['inventory']['water_bucket'] = 1
                return True, {'changed': True}, {}
            return True, {}, {}
        ex._substep = fake_substep

        ok = asyncio.run(ex._try_scoop_water_bucket(ctx, radius=48))
        self.assertTrue(ok)
        self.assertEqual(ctx.inventory().get('water_bucket'), 1)

        ex._nearest_hostile_dist = lambda ctx: 10.0
        ctx2 = FakeCtx({
            'position': {'x': -82.5, 'y': 66.0, 'z': -315.7},
            'health': 2.0,
            'inventory': {'bucket': 1},
        })
        self.assertFalse(asyncio.run(ex._try_scoop_water_bucket(ctx2, radius=48)))

    def test_hostile_near_zero_climb_seals_wall_escapes_and_never_digs_tunnel(self):
        # Hostile creeper 7.5m north in open cave: MUST seal 2-block cover, call _run_escape_and_heal,
        # NEVER call dig_tunnel, and abort cleanly if hostile stays <= 12m!
        ctx = FakeCtx({
            'position': {'x': 162.5, 'y': 11.0, 'z': -180.5},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'inventory': {'bucket': 1, 'iron_pickaxe': 1, 'diamond_pickaxe': 1, 'cobblestone': 16},
            'nearby_entities': [
                {'name': 'creeper', 'type': 'hostile', 'position': {'x': 162.5, 'y': 11.0, 'z': -188.0}},
            ],
        })
        world = {
            (162, 10, -182): 'stone',
            (162, 11, -182): 'air',
            (162, 12, -182): 'air',
        }
        dig_calls = []
        placed_cells = []
        escape_calls = []

        class FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _run_escape_and_heal(self, c, args):
                escape_calls.append(dict(args))
                return True, {'retreated': False}
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'dig_tunnel':
                    dig_calls.append(args)
                    return True, {}, {}
                if tool == 'inspect_block':
                    p = args['position']
                    return True, {'name': world.get((p['x'], p['y'], p['z']), 'air')}, {}
                if tool == 'place_block':
                    ref = args['reference_position']
                    deltas = {'up': (0, 1, 0), 'down': (0, -1, 0), 'east': (1, 0, 0), 'west': (-1, 0, 0), 'south': (0, 0, 1), 'north': (0, 0, -1)}
                    dx, dy, dz = deltas[args['face']]
                    tgt = (ref['x'] + dx, ref['y'] + dy, ref['z'] + dz)
                    world[tgt] = args['item']
                    placed_cells.append(tgt)
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_ascend(direction, steps=8): return 0
        async def fake_local(radius_water=16, radius_ice=12): return False
        builder._ascend_staircase_steps = fake_ascend
        builder._try_acquire_local_water = fake_local

        ok = asyncio.run(builder._ensure_water_bucket())
        self.assertFalse(ok)
        self.assertEqual(dig_calls, [], 'MUST NEVER call dig_tunnel with unsealed hostile <= 16m!')
        self.assertIn((162, 11, -182), placed_cells)
        self.assertIn((162, 12, -182), placed_cells)
        self.assertEqual(len(escape_calls), 1)

    def test_hostile_seal_and_successful_escape_resumes_climb(self):
        # Hostile skeleton 8m east -> seals doorway + escapes out to 20m -> resumes climb & scoops water!
        ctx = FakeCtx({
            'position': {'x': 10.5, 'y': 20.0, 'z': 5.5},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'inventory': {'bucket': 1, 'stone_pickaxe': 1, 'cobblestone': 10},
            'nearby_entities': [
                {'name': 'skeleton', 'type': 'hostile', 'position': {'x': 18.5, 'y': 20.0, 'z': 5.5}},
            ],
        })
        world = {
            (11, 19, 5): 'stone',
            (11, 20, 5): 'air',
            (11, 21, 5): 'air',
            (10, 21, 4): 'stone',
            (10, 21, 6): 'stone',
        }
        dig_calls = []
        escaped = {'done': False}

        class FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _run_escape_and_heal(self, c, args):
                escaped['done'] = True
                c.obs['nearby_entities'] = [
                    {'name': 'skeleton', 'type': 'hostile', 'position': {'x': 35.5, 'y': 20.0, 'z': 5.5}},
                ]
                return True, {'retreated': True}
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'dig_tunnel':
                    dig_calls.append(args)
                    return True, {}, {}
                if tool == 'inspect_block':
                    p = args['position']
                    return True, {'name': world.get((p['x'], p['y'], p['z']), 'air')}, {}
                if tool == 'place_block':
                    ref = args['reference_position']
                    deltas = {'up': (0, 1, 0), 'down': (0, -1, 0), 'east': (1, 0, 0), 'west': (-1, 0, 0), 'south': (0, 0, 1), 'north': (0, 0, -1)}
                    dx, dy, dz = deltas[args['face']]
                    tgt = (ref['x'] + dx, ref['y'] + dy, ref['z'] + dz)
                    world[tgt] = args['item']
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_ascend(direction, steps=8):
            if not escaped['done']:
                return 0
            ctx.obs['position']['y'] = 64.0
            return 8
        async def fake_local(radius_water=16, radius_ice=12):
            if ctx.obs['position']['y'] >= 60.0:
                ctx.obs['inventory']['bucket'] = 0
                ctx.obs['inventory']['water_bucket'] = 1
                return True
            return False
        async def fake_shore(): return True
        builder._ascend_staircase_steps = fake_ascend
        builder._try_acquire_local_water = fake_local
        builder._escape_surface_water_to_shore = fake_shore

        ok = asyncio.run(builder._ensure_water_bucket())
        self.assertTrue(ok)
        self.assertTrue(escaped['done'])
        self.assertEqual(dig_calls, [])

    def test_no_hostile_zero_climb_still_runs_protected_dig_tunnel(self):
        # Overhead gravel/water with NO hostile within 16m: normal protected dig_tunnel breakout runs!
        ctx = FakeCtx({
            'position': {'x': 162.5, 'y': 11.0, 'z': -180.5},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'inventory': {'bucket': 1, 'stone_pickaxe': 1, 'cobblestone': 8},
            'nearby_entities': [],
        })
        dig_calls = []

        class FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'dig_tunnel':
                    dig_calls.append(args)
                    c.obs['inventory']['bucket'] = 0
                    c.obs['inventory']['water_bucket'] = 1
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_ascend(direction, steps=8): return 0
        async def fake_local(radius_water=16, radius_ice=12):
            return int(ctx.inventory().get('water_bucket', 0)) > 0
        async def fake_reloc(*a, **k): return True
        builder._ascend_staircase_steps = fake_ascend
        builder._try_acquire_local_water = fake_local
        builder._relocate_for_descent = fake_reloc

        ok = asyncio.run(builder._ensure_water_bucket())
        self.assertTrue(ok)
        self.assertGreaterEqual(len(dig_calls), 1)
        self.assertTrue(dig_calls[0].get('protected'))

    def test_night_aquifer_tunnel_aborts_on_nearby_hostile_without_dig_tunnel(self):
        ctx = FakeCtx({
            'position': {'x': 10.5, 'y': 44.0, 'z': 5.5},
            'time': {'is_day': False, 'time_of_day': 18000},
            'is_day': False,
            'inventory': {'bucket': 1, 'stone_pickaxe': 1, 'cobblestone': 8},
            'nearby_entities': [
                {'name': 'zombie', 'type': 'hostile', 'position': {'x': 17.5, 'y': 44.0, 'z': 5.5}},
            ],
        })
        dig_calls = []
        escape_calls = []

        class FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _run_escape_and_heal(self, c, args):
                escape_calls.append(args)
                return True, {'retreated': False}
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [], {}
                if tool == 'dig_tunnel':
                    dig_calls.append(args)
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_local(radius_water=16, radius_ice=12): return False
        builder._try_acquire_local_water = fake_local

        ok = asyncio.run(builder._ensure_water_bucket())
        self.assertFalse(ok)
        self.assertEqual(dig_calls, [])
        self.assertEqual(len(escape_calls), 1)


if __name__ == '__main__':
    unittest.main()
