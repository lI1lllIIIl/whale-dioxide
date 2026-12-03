import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave30TablePickupAndShortObsidianNav(unittest.TestCase):
    def test_30a_reclaim_crafting_table_frees_slot_and_steps_onto_drop_when_gained_empty(self):
        ex = object.__new__(HybridSkillExecutor)
        ex._nearest_hostile_dist = lambda ctx: 99.0
        async def _noop(*a, **k): return True
        ex._refresh_obs = _noop
        dropped = []
        navs = []

        async def fake_drop(c, **k):
            dropped.append(dict(k))
            return 1
        ex._drop_junk_if_full = fake_drop

        async def fake_pickup(c, max_dist=5.5, targets=None):
            return 0
        ex._pickup_valuable_drops = fake_pickup

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'crafting_table':
                return True, [{'position': {'x': 174, 'y': -54, 'z': -26}}], {}
            if tool == 'dig_block':
                return True, {'dug': 'crafting_table', 'gained': {}}, {}
            if tool == 'navigate_1321':
                navs.append(dict(args))
                if args.get('range') == 0.8:
                    c.obs['inventory']['crafting_table'] = 1
                return True, {}, {}
            return True, {}, {}
        ex._substep = fake_substep

        ctx = FakeCtx({
            'position': {'x': 174.5, 'y': -54.0, 'z': -24.5},
            'health': 20.0,
            'inventory': {'stone_axe': 1},
        })
        ok = asyncio.run(ex._reclaim_nearby_crafting_table(ctx))
        self.assertTrue(ok)
        self.assertEqual(ctx.inventory().get('crafting_table'), 1)
        self.assertGreaterEqual(len(dropped), 1)
        self.assertTrue(any(n.get('range') == 0.8 for n in navs))

    def test_30b_underground_obsidian_uses_bounded_2500ms_nav_not_stepwise_move(self):
        ctx = FakeCtx({
            'position': {'x': -128.5, 'y': -54.0, 'z': -248.5},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 0, 'water_bucket': 0},
            'nearby_entities': [],
        })
        stepwise_calls = []
        nav_calls = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _stepwise_move(self, *a, **k):
                stepwise_calls.append(True)
                return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks' and args.get('block') == 'obsidian':
                    return True, [{'name': 'obsidian', 'position': {'x': -128, 'y': -55, 'z': -240}}], {}
                if tool == 'navigate_1321':
                    nav_calls.append(dict(args))
                    return False, {'code': 'timeout'}, {}
                return True, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        async def zero_obs(*a, **k): return 0
        async def stop_wb(): return False
        b._mine_safe_obsidian_nearby = zero_obs
        b._ensure_water_bucket = stop_wb

        asyncio.run(b._collect_obsidian(10))
        self.assertEqual(stepwise_calls, [])
        self.assertEqual(len(nav_calls), 1)
        self.assertLessEqual(nav_calls[0].get('timeout', 9999), 2500)


if __name__ == '__main__':
    unittest.main()
