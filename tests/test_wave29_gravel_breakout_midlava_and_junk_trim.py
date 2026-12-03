import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave29GravelBreakoutMidLavaAndJunkTrim(unittest.TestCase):
    def test_29a_zero_climb_breakout_skips_heading_with_gravel_above_roof(self):
        # Reproduces Wave-28 world-02 at [129, -32, -147] with gravel at [129, -29, -148] (north)!
        ctx = FakeCtx({
            'position': {'x': 129.5, 'y': -32.0, 'z': -147.5},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'iron_pickaxe': 1, 'cobblestone': 16},
            'nearby_entities': [],
        })
        tunnels = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'inspect_block':
                    p = args['position']
                    if (p['x'], p['y'], p['z']) == (129, -29, -149):
                        return True, {'name': 'gravel'}, {}
                    return True, {'name': 'deepslate'}, {}
                if tool == 'dig_tunnel':
                    tunnels.append(args['direction'])
                    return True, {}, {}
                return False, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        res = asyncio.run(b._handle_zero_climb_breakout(0))  # heading_idx=0 -> 'north' first
        self.assertEqual(res, 'continue')
        self.assertEqual(tunnels, ['east'], f'Must skip north under gravel [129,-29,-148], got {tunnels}')

    def test_29b_skips_1block_midlevel_lava_drip_at_y33_and_descends_to_real_lake(self):
        ctx = FakeCtx({
            'position': {'x': -144.5, 'y': 33.0, 'z': -402.5},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'water_bucket': 1, 'obsidian': 0, 'cobblestone': 16},
            'nearby_entities': [],
        })
        bank_select_calls = []
        descend_calls = []

        class FakeGame:
            async def wait_action(self, sec): return None

        class FakeEx:
            game = FakeGame()
            _rejected_portal_lava = set()
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                return False, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        calls = {'n': 0}
        async def fake_find_lava(**k):
            calls['n'] += 1
            if calls['n'] == 1:
                # 1-block mid-cave lava drip at Y=33 -> MUST BE SKIPPED!
                return [{'name': 'lava', 'position': {'x': -144, 'y': 33, 'z': -403}, 'properties': {'level': 0}}]
            return []
        async def fake_sel(lava, exclude=None):
            bank_select_calls.append(len(lava))
            return None
        async def fake_desc(heading, steps=8):
            descend_calls.append((heading, steps))
            ctx.obs['position']['y'] -= 8.0
            return True, {'steps_completed': 8}, {}

        b._find_lava_pool = fake_find_lava
        b._select_lava_casting_bank = fake_sel
        b._safe_descend_staircase = fake_desc
        async def zero_obs(*a, **k): return 0
        async def ok_wb(): return True
        b._mine_safe_obsidian_nearby = zero_obs
        b._ensure_water_bucket = ok_wb

        asyncio.run(b._collect_obsidian(10))
        self.assertEqual(bank_select_calls, [], 'Must NOT cast water on a 1-block mid-cave lava drip at Y=33!')
        self.assertGreaterEqual(len(descend_calls), 1, 'Must descend past 1-block Y=33 drip toward deep lava sea!')

    def test_29c_drop_junk_trims_433_cobbled_deepslate_FIRST_before_small_items(self):
        ex = object.__new__(HybridSkillExecutor)
        async def _noop(*a, **k): return True
        ex._refresh_obs = _noop
        drop_order = []

        ctx = FakeCtx({
            'empty_slots': 0,
            'inventory': {
                'sand': 1, 'andesite': 12, 'tuff': 23,
                'cobbled_deepslate': 433, 'cobblestone': 145,
                'diamond_pickaxe': 1, 'water_bucket': 1,
            },
        })
        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'drop_item':
                drop_order.append(dict(args))
                item = args['item']
                if 'count' in args:
                    c.obs['inventory'][item] -= int(args['count'])
                elif args.get('all'):
                    c.obs['inventory'][item] = 0
                return True, {}, {}
            return False, {}, {}
        ex._substep = fake_substep

        asyncio.run(ex._drop_junk_if_full(ctx, min_empty_slots=5, max_drops=4))
        self.assertEqual(drop_order[0]['item'], 'cobbled_deepslate')
        self.assertEqual(drop_order[0]['count'], 433 - 64)
        self.assertEqual(ctx.inventory().get('cobbled_deepslate'), 64)


if __name__ == '__main__':
    unittest.main()
