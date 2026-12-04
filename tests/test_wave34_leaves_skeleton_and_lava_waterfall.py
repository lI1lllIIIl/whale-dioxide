import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []
        self.seq = 0
        self.call_id = 'test-w34'
        self.frame = None
        self.initial_inv = dict(obs.get('inventory') or {})

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


async def _noop(*args, **kwargs):
    return False


class TestWave34Fixes(unittest.TestCase):
    def test_34a_carve_alcove_clears_spruce_leaves_by_hand(self):
        """Wave-34A (world-04): _carve_alcove_and_place must clear spruce_leaves by hand when pick is None."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        ctx = FakeCtx({
            'position': {'x': -315.4, 'y': 66.0, 'z': 5.5},
            'health': 20.0, 'food': 20.0,
            'inventory': {'crafting_table': 1, 'spruce_planks': 12, 'stick': 8},
            'nearby_entities': [],
        })
        dug = []
        placed = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                pos = args.get('position') or {}
                y = pos.get('y')
                if y == 65:
                    return True, {'name': 'dirt'}, {}
                if y in (66, 67):
                    return True, {'name': 'spruce_leaves'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'dig_block':
                dug.append(args)
                return True, {'dug': 'spruce_leaves'}, {}
            if tool == 'place_block':
                placed.append(args)
                return True, {'placed': args.get('item'), 'position': args.get('position')}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ok, _ = asyncio.run(ex._carve_alcove_and_place(ctx, 'crafting_table'))
        self.assertTrue(ok, 'Expected _carve_alcove_and_place to clear spruce_leaves by hand and place crafting_table!')
        self.assertGreaterEqual(len(dug), 1)
        self.assertEqual(len(placed), 1)

    def test_34b_distant_skeleton_steers_away_instead_of_deadlock(self):
        """Wave-34B (world-03): 11.2m distant cave skeleton at HP=20 with open hallway must steer away instead of step_count=0 abort."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._maintain_and_place_torch = _noop
        ex._reclaim_nearby_crafting_table = _noop
        ex._escape_water_to_dry_ground = _noop
        ex._ensure_cover_blocks = _noop
        ex._craft_and_equip_diamond_boots = _noop

        ctx = FakeCtx({
            'position': {'x': 140.5, 'y': 15.0, 'z': -763.3},
            'health': 20.0, 'food': 20.0,
            'inventory': {'iron_pickaxe': 2, 'stone_pickaxe': 1, 'crafting_table': 1, 'cobblestone': 64, 'stick': 6},
            'nearby_entities': [{'type': 'hostile', 'name': 'skeleton', 'dist': 11.2, 'position': {'x': 130.2, 'y': 15, 'z': -767.4}}],
        })
        mine_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'air'}, {}
            if tool == 'mine_diamonds_step':
                mine_calls.append(args)
                return True, {'diamonds_mined': 0, 'direction': args['direction'], 'steps_completed': 4}, {}
            return True, {}, {}

        ex._substep = fake_substep
        asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 1}))
        self.assertEqual(len(mine_calls), 1, 'Expected distant 11.2m skeleton at HP=20 to steer away instead of aborting!')
        self.assertEqual(mine_calls[0]['direction'], 'east', 'Skeleton is west (x=130 vs 140), so bot must steer east (away)!')
        self.assertEqual(mine_calls[0]['max_steps'], 4)

    def test_34c_skip_flowing_lava_waterfall_at_y_minus_43(self):
        """Wave-34C (world-01): flowing-only lava waterfall (level=2, src_lava_cnt=0) at Y=-43 must be skipped."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        ex._safe_auto_eat = _noop
        ctx = FakeCtx({
            'position': {'x': -135.3, 'y': -43.0, 'z': -246.5},
            'health': 16.0, 'food': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'water_bucket': 1, 'cobblestone': 64},
            'nearby_entities': [],
        })
        nb = NetherPortalBuilder(ex, ctx)
        selected_called = []
        async def fake_select(*a, **kw):
            selected_called.append(True)
            return None
        nb._select_lava_casting_bank = fake_select
        nb._safe_descend_staircase = lambda *a, **kw: asyncio.sleep(0, result=(False, {'code': 'route_blocked'}, {}))
        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'lava':
                return True, [{'position': {'x': -135, 'y': -42, 'z': -247}, 'properties': {'level': 2}}], {}
            return True, [], {}
        ex._substep = fake_substep
        ok, res = asyncio.run(nb._collect_obsidian(target_obsidian=10, max_segments=1))
        self.assertFalse(ok)
        self.assertEqual(selected_called, [], 'Must NOT select a casting bank on a pure flowing-lava waterfall (level!=0)!')


if __name__ == '__main__':
    unittest.main()
