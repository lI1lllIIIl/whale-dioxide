import asyncio
import unittest

from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave26NightAquiferBelow(unittest.TestCase):
    def test_night_aquifer_below_descends_staircase_underground_and_scoops(self):
        ctx = FakeCtx({
            'position': {'x': -179.5, 'y': 48.0, 'z': -342.5},
            'time': {'is_day': False, 'time_of_day': 18000},
            'is_day': False,
            'health': 20.0,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1, 'stone_pickaxe': 1, 'cobblestone': 16},
            'nearby_entities': [],
        })
        stair_calls = []

        class FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks' and args.get('block') == 'water':
                    return True, [{'name': 'water', 'position': {'x': -180, 'y': 40, 'z': -343}, 'properties': {'level': 0}}], {}
                if tool == 'dig_staircase':
                    stair_calls.append(dict(args))
                    c.obs['position']['y'] -= float(args.get('steps', 4))
                    return True, {'steps_completed': args.get('steps', 4)}, {}
                return False, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_local(radius_water=10, radius_ice=8):
            if ctx.obs['position']['y'] <= 41.0:
                ctx.obs['inventory']['bucket'] = 0
                ctx.obs['inventory']['water_bucket'] = 1
                return True
            return False
        async def fake_reloc(*a, **k): return True
        b._try_acquire_local_water = fake_local
        b._relocate_for_descent = fake_reloc

        ok = asyncio.run(b._ensure_water_bucket())
        self.assertTrue(ok)
        self.assertGreaterEqual(len(stair_calls), 2, f'Expected staircase descent to Y=40 aquifer, got {stair_calls}')
        self.assertLessEqual(ctx.obs['position']['y'], 44.0)


if __name__ == '__main__':
    unittest.main()
