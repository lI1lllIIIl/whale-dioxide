import asyncio
import unittest

from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave16FastTunnelAndFullAscent(unittest.TestCase):
    def test_tunnel_dig_tool_prefers_iron_to_preserve_diamond_durability(self):
        ctx = FakeCtx({
            'held_item': 'stone_pickaxe',
            'inventory': {'stone_pickaxe': 2, 'iron_pickaxe': 1, 'diamond_pickaxe': 1},
        })
        builder = NetherPortalBuilder(object(), ctx)
        self.assertEqual(builder._tunnel_dig_tool(), 'iron_pickaxe')

        # If no iron pickaxe left, still protect diamond_pickaxe with stone_pickaxe; only use diamond when alone
        ctx2 = FakeCtx({'inventory': {'stone_pickaxe': 1, 'diamond_pickaxe': 1}})
        self.assertEqual(NetherPortalBuilder(object(), ctx2)._tunnel_dig_tool(), 'stone_pickaxe')
        ctx3 = FakeCtx({'inventory': {'diamond_pickaxe': 1}})
        self.assertEqual(NetherPortalBuilder(object(), ctx3)._tunnel_dig_tool(), 'diamond_pickaxe')

    def test_ensure_water_bucket_reaches_surface_from_y_minus_54_in_one_call(self):
        ctx = FakeCtx({
            'position': {'x': -128.5, 'y': -54.0, 'z': -242.5},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
        })
        bursts = [0]

        class FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_ascend(direction, steps=8):
            bursts[0] += 1
            # 5.5 blocks per burst -> 16 bursts would stall at Y=+34, 24 bursts reaches Y=+64!
            ctx.obs['position']['y'] += 6.0
            return 6
        async def fake_local(radius_water=16, radius_ice=12):
            if ctx.obs['position']['y'] >= 62.0:
                ctx.obs['inventory']['bucket'] = 0
                ctx.obs['inventory']['water_bucket'] = 1
                return True
            return False
        async def fake_reloc(*a, **k): return True
        builder._ascend_staircase_steps = fake_ascend
        builder._try_acquire_local_water = fake_local
        builder._relocate_for_descent = fake_reloc

        ok = asyncio.run(builder._ensure_water_bucket())
        self.assertTrue(ok)
        self.assertGreater(bursts[0], 16)
        self.assertLessEqual(bursts[0], 24)


if __name__ == '__main__':
    unittest.main()
