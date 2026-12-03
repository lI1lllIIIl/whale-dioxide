import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class FakeGame:
    async def wait_action(self, sec):
        return None


class TestWave21WaterBreachPlug(unittest.TestCase):
    def test_try_scoop_water_plugs_1block_breach_hole_right_after_scooping(self):
        ex = object.__new__(HybridSkillExecutor)
        ex._unreachable_liquid_coords = set()
        ex._nearest_hostile_dist = lambda ctx: 99.0
        async def _noop(*a, **k): return True
        ex._safe_auto_eat = _noop
        ex._refresh_obs = _noop

        ctx = FakeCtx({
            'position': {'x': -194.5, 'y': 37.0, 'z': -324.5},
            'health': 20.0,
            'held_item': 'stone_pickaxe',
            'inventory': {'bucket': 1, 'stone_pickaxe': 1, 'cobblestone': 32},
        })
        placed = []
        interact_calls = [0]

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [{'name': 'water', 'position': {'x': -195, 'y': 38, 'z': -322}, 'properties': {'level': 0}}], {}
            if tool == 'interact_with_item':
                interact_calls[0] += 1
                if interact_calls[0] == 1:
                    return True, {'changed': False}, {}
                c.obs['inventory']['bucket'] = 0
                c.obs['inventory']['water_bucket'] = 1
                return True, {'changed': True}, {}
            if tool == 'inspect_block':
                return True, {'name': 'stone'}, {}
            if tool == 'dig_block':
                return True, {'dug': 'stone'}, {}
            if tool == 'place_block':
                placed.append(args)
                return True, {'placed': args['item']}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ok = asyncio.run(ex._try_scoop_water_bucket(ctx, radius=10))
        self.assertTrue(ok)
        self.assertEqual(ctx.inventory().get('water_bucket'), 1)
        # Must immediately plug the breached wall block with cobblestone!
        self.assertEqual(len(placed), 1)
        self.assertEqual(placed[0]['item'], 'cobblestone')

    def test_relocate_plugs_overhead_water_spill_before_tunneling(self):
        ctx = FakeCtx({
            'position': {'x': -194.5, 'y': 37.0, 'z': -324.5},
            'inventory': {'cobblestone': 32, 'stone_pickaxe': 1},
        })
        plugged = []
        water_alive = [True]

        class FakeEx:
            game = FakeGame()
            _last_water_breach_pos = None
            async def _refresh_obs(self, c): return True
            async def _plug_water_breach_hole(self, c, hole_pos=None):
                plugged.append(hole_pos)
                water_alive[0] = False
                return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'dig_tunnel':
                    if water_alive[0]:
                        return False, {'code': 'liquid_at_cut', 'details': {'block': 'water'}}, {}
                    c.obs['position']['x'] += 4.0
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_inspect(pos):
            if pos == (-195, 39, -324) and water_alive[0]:
                return 'water'
            return 'stone'
        builder._inspect = fake_inspect

        ok = asyncio.run(builder._relocate_for_descent(last_err_msg='liquid_at_cut: water', attempt=0))
        self.assertTrue(ok)
        self.assertIn((-195, 39, -324), plugged)


if __name__ == '__main__':
    unittest.main()
