import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave19WaterApproachAndDawnBreakout(unittest.TestCase):
    def test_approach_liquid_rejects_water_above_underground_ceiling(self):
        ex = object.__new__(HybridSkillExecutor)
        stepwise_called = []
        async def fake_stepwise(*a, **k):
            stepwise_called.append(True)
            return True
        ex._stepwise_move = fake_stepwise

        ctx = FakeCtx({'position': {'x': -123.5, 'y': 48.0, 'z': -318.5}, 'inventory': {'bucket': 1}})
        # Water at Y=58 (10 blocks above stone ceiling!) must NOT trigger 2D _stepwise_move!
        ok = asyncio.run(ex._approach_liquid_safely(ctx, {'x': -132, 'y': 58, 'z': -308}))
        self.assertFalse(ok)
        self.assertEqual(stepwise_called, [])

    def test_breach_wall_uses_iron_pickaxe_and_steps_within_3_blocks(self):
        ex = object.__new__(HybridSkillExecutor)
        async def _noop(*a, **k): return True
        ex._refresh_obs = _noop

        ctx = FakeCtx({
            'position': {'x': -139.5, 'y': 49.0, 'z': -269.5},
            'held_item': 'diamond_pickaxe',
            'inventory': {'bucket': 1, 'iron_pickaxe': 1, 'diamond_pickaxe': 1},
        })
        digs = []
        navs = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                pos = args['position']
                if pos['y'] == 48:
                    return True, {'name': 'stone'}, {}
                if pos['y'] in (49, 50):
                    return True, {'name': 'granite'}, {}
                return True, {'name': 'stone'}, {}
            if tool == 'dig_block':
                digs.append(args)
                return True, {'dug': 'granite'}, {}
            if tool == 'navigate_1321':
                navs.append(args)
                c.obs['position'] = {'x': float(args['position']['x']) + 0.5, 'y': float(args['position']['y']), 'z': float(args['position']['z']) + 0.5}
                return True, {}, {}
            return False, {}, {}

        ex._substep = fake_substep
        # Water at (-141, 50, -266) is dist=3.9 > 3.0 from (-139.5, 49, -269.5)!
        ok = asyncio.run(ex._try_breach_1block_wall_to_water(ctx, {'x': -141, 'y': 50, 'z': -266}))
        self.assertTrue(ok)
        # Must prefer iron_pickaxe over diamond_pickaxe
        self.assertTrue(all(d.get('tool') == 'iron_pickaxe' for d in digs))
        # Must dig companion 1x2 block and step into the dry breach!
        self.assertEqual(len(digs), 2)
        self.assertEqual(len(navs), 1)

    def test_dawn_breakout_rotates_blocked_headings_and_keeps_local_radius_below_y58(self):
        ctx = FakeCtx({
            'position': {'x': -143.5, 'y': 46.0, 'z': -274.5},
            'time': {'is_day': False, 'time_of_day': 23900},
            'is_day': False,
            'inventory': {'bucket': 1, 'iron_pickaxe': 1},
        })
        radii_by_y = []
        headings_tried = []

        class FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [], {}
                if tool == 'dig_tunnel':
                    # Dawn arrives right after first night tunnel!
                    c.obs['time']['is_day'] = True
                    c.obs['is_day'] = True
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_ascend(direction, steps=8):
            headings_tried.append(direction)
            if direction == 'north':
                return 0  # Blocked wall on first heading -> MUST rotate to east!
            ctx.obs['position']['y'] += 6.0
            return 6
        async def fake_local(radius_water=16, radius_ice=12):
            y_now = ctx.obs['position']['y']
            radii_by_y.append((y_now, radius_water))
            if y_now >= 58.0 and radius_water >= 48:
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
        # Rotated past blocked 'north' to 'east'!
        self.assertIn('east', headings_tried)
        # Never used radius>10 while Y<58!
        for y_val, rw in radii_by_y:
            if y_val < 58.0:
                self.assertLessEqual(rw, 10, f'Used radius={rw} at underground Y={y_val}!')


if __name__ == '__main__':
    unittest.main()
