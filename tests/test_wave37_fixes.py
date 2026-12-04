"""Unit tests for Wave-37 fixes (blocked water reclaim, wooden_pickaxe priority, peak escape, lava abort)."""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


class TestWave37Fixes(unittest.TestCase):
    def test_37a_blocked_water_reclaim_digs_obstructing_cobble_and_scoops(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 227.3, 'y': -54.0, 'z': -403.3},
            'health': 20.0, 'food': 20, 'is_day': True,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}},
        })
        ex._recover_cached_water_pit = AsyncMock(return_value=False)
        ex._try_scoop_water_bucket = AsyncMock(return_value=False)
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        dug = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [{'name': 'water', 'position': {'x': 229, 'y': -54, 'z': -405}, 'properties': {'level': 0}}], None
            if tool == 'dig_block':
                dug.append(args['position'])
                return True, {'dug': 'cobblestone'}, None
            if tool == 'interact_with_item' and args.get('item') == 'bucket':
                if dug:
                    c.obs['inventory'].pop('bucket', None)
                    c.obs['inventory']['water_bucket'] = 1
                    return True, {'changed': True}, None
                return True, {'changed': False}, None
            return True, {}, None

        ex._substep = AsyncMock(side_effect=fake_substep)
        npb = NetherPortalBuilder(ex, ctx)
        npb._inspect = AsyncMock(return_value='cobblestone')
        npb._is_safe_to_dig = AsyncMock(return_value=True)

        ok = asyncio.run(npb._try_acquire_local_water(radius_water=10, radius_ice=8))
        self.assertTrue(ok)
        self.assertEqual(ctx.obs['inventory'].get('water_bucket'), 1)
        self.assertTrue(len(dug) >= 1)

    def test_37b_gather_wood_never_crafts_sword_when_missing_pickaxe(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 10.0, 'y': 64.0, 'z': 10.0},
            'health': 20.0, 'food': 20, 'is_day': True, 'time_of_day': 3000,
            'in_water': False, 'submerged': False, 'nearby_entities': [],
            'nearby_blocks': {'names': ['grass_block']},
            'inventory': {'crafting_table': 1, 'oak_planks': 2, 'stick': 3},
            'equipment': {},
        })
        ex._escape_water_to_dry_ground = AsyncMock(return_value=False)
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._substep = AsyncMock(return_value=(False, {'code': 'no_candidates'}, None))
        ex._ensure_planks = AsyncMock(return_value=False)
        ex._reclaim_nearby_crafting_table = AsyncMock(return_value=True)
        ex._equip_best_weapon = AsyncMock(return_value=None)
        ex._run_surface_food_patrol = AsyncMock(return_value=None)
        ex._safe_auto_eat = AsyncMock(return_value=None)
        crafted_calls = []

        async def fake_craft(c, item, cnt):
            crafted_calls.append(item)
            return False, {'code': 'missing_ingredients'}

        ex._safe_craft = AsyncMock(side_effect=fake_craft)
        ok, _ = asyncio.run(ex._run_gather_wood_and_tools(ctx, {'target_logs': 6}))
        self.assertFalse(ok)
        self.assertNotIn('wooden_sword', crafted_calls)
        self.assertNotIn('wooden_axe', crafted_calls)

    def test_37d_stepwise_move_aborts_immediately_on_unsafe_route(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({'position': {'x': 0.0, 'y': -42.0, 'z': 0.0}})
        ex._substep = AsyncMock(return_value=(False, {'code': 'unsafe_route', 'message': 'Unsafe route: lava.'}, None))
        ok = asyncio.run(ex._stepwise_move(ctx, {'x': 20.0, 'y': -42.0, 'z': 0.0}))
        self.assertFalse(ok)
        self.assertEqual(ex._substep.await_count, 1)


if __name__ == '__main__':
    unittest.main()
