import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave22PeacefulWaterAndHostileBreakout(unittest.TestCase):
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

    def test_zero_climb_breakout_tunnels_away_from_nearby_hostile(self):
        ctx = FakeCtx({
            'position': {'x': 162.5, 'y': 11.0, 'z': -180.5},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'inventory': {'bucket': 1, 'iron_pickaxe': 1, 'diamond_pickaxe': 1},
            'nearby_entities': [
                {'name': 'creeper', 'type': 'hostile', 'position': {'x': 162.5, 'y': 11.0, 'z': -188.0}},
            ],
        })
        tunnel_dirs = []

        class FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'dig_tunnel':
                    tunnel_dirs.append(args['direction'])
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
        self.assertEqual(tunnel_dirs[0], 'south')


if __name__ == '__main__':
    unittest.main()
