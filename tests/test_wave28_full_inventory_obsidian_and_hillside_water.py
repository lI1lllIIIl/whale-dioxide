import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave28FullInventoryObsidianAndHillsideWater(unittest.TestCase):
    def test_28a_drop_junk_trims_448_cobbled_deepslate_down_to_64_and_frees_slots(self):
        ex = object.__new__(HybridSkillExecutor)
        async def _noop(*a, **k): return True
        ex._refresh_obs = _noop

        ctx = FakeCtx({
            'empty_slots': 0,
            'inventory': {
                'cobbled_deepslate': 448,
                'leaf_litter': 5,
                'sand': 1,
                'diamond_pickaxe': 1,
                'water_bucket': 1,
                'raw_iron': 12,
                'gravel': 15,
            },
        })
        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'drop_item':
                item = args['item']
                if args.get('all'):
                    c.obs['inventory'][item] = 0
                elif 'count' in args:
                    c.obs['inventory'][item] = max(0, int(c.obs['inventory'][item]) - int(args['count']))
                return True, {}, {}
            return False, {}, {}
        ex._substep = fake_substep

        n_dropped = asyncio.run(ex._drop_junk_if_full(ctx, min_empty_slots=5, max_drops=8))
        self.assertGreaterEqual(n_dropped, 3)
        self.assertEqual(ctx.inventory().get('leaf_litter'), 0)
        self.assertEqual(ctx.inventory().get('sand'), 0)
        self.assertEqual(ctx.inventory().get('cobbled_deepslate'), 64)
        self.assertEqual(ctx.inventory().get('gravel'), 15)

    def test_28a_mine_safe_obsidian_calls_drop_junk_before_digging(self):
        called = []
        class FakeEx:
            async def _drop_junk_if_full(self, c, **k):
                called.append(dict(k))
                return 3
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [], {}
                return True, {}, {}

        ctx = FakeCtx({'position': {'x': 0, 'y': -54, 'z': 0}, 'empty_slots': 0, 'inventory': {'diamond_pickaxe': 1, 'obsidian': 0}})
        b = NetherPortalBuilder(FakeEx(), ctx)
        asyncio.run(b._mine_safe_obsidian_nearby(10))
        self.assertGreaterEqual(len(called), 1)

    def test_28b_hillside_y61_blocks_long_approach_to_y56_water_and_staircase_backtrack(self):
        ex = object.__new__(HybridSkillExecutor)
        async def _noop(*a, **k): return True
        ex._refresh_obs = _noop
        ex._find_dry_bank_beside = lambda c, p: asyncio.sleep(0, result=None)
        nav_called = []
        async def fake_stepwise(c, *a, **k):
            nav_called.append(True)
            return True
        ex._stepwise_move = fake_stepwise

        ctx = FakeCtx({'position': {'x': 210.5, 'y': 61.0, 'z': -134.5}, 'inventory': {'bucket': 1}})
        ok = asyncio.run(ex._approach_liquid_safely(ctx, {'x': 224, 'y': 56, 'z': -134}))
        self.assertFalse(ok)
        self.assertEqual(nav_called, [])


if __name__ == '__main__':
    unittest.main()
