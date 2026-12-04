"""Unit tests for Wave-36 harness & mc-agent-api fixes."""
import asyncio
import inspect
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from harness.hybrid_skills import HybridSkillExecutor


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.calls = []
        self.steps = []
        self.errors = []

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


class TestWave36Fixes(unittest.TestCase):
    def test_36a1_smelt_uses_furnace_position_not_position(self):
        src = inspect.getsource(HybridSkillExecutor._run_smelt_iron_gear)
        self.assertNotIn("'position': fpos_b", src)
        self.assertIn("'furnace_position': fpos_b", src)

    def test_36a2_no_plank_times_two_stick_inflation(self):
        src = (REPO / 'harness/hybrid_skills.py').read_text()
        self.assertNotIn('PLANK_TYPES) * 2', src)
        self.assertIn('(PLANK_TYPES' if False else 'PLANK_TYPES) // 2) * 4', src)

    def test_36b_gather_wood_underground_single_plank_rejects_not_fake_success(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': -46.5, 'y': -54.0, 'z': -165.5},
            'health': 20.0, 'food': 20, 'is_day': False, 'time_of_day': 18000,
            'in_water': False, 'submerged': False, 'nearby_entities': [],
            'nearby_blocks': {'names': ['deepslate', 'cobbled_deepslate']},
            'inventory': {'crafting_table': 1, 'oak_planks': 1, 'diamond': 3, 'iron_pickaxe': 2},
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}},
        })
        ex._escape_water_to_dry_ground = AsyncMock(return_value=False)
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._substep = AsyncMock(return_value=(True, [], None))

        ok, details = asyncio.run(ex._run_gather_wood_and_tools(ctx, {'target_logs': 4}))
        self.assertFalse(ok)
        self.assertEqual(details.get('reason'), 'underground_no_trees')

    def test_36a4_surface_need_crafting_table_falls_back_to_gather_wood(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 197.5, 'y': 64.0, 'z': -400.5},
            'health': 20.0, 'food': 20, 'is_day': True, 'time_of_day': 3000,
            'in_water': False, 'submerged': False, 'nearby_entities': [],
            'nearby_blocks': {'names': ['grass_block', 'dirt']},
            'inventory': {'diamond': 4, 'iron_pickaxe': 1, 'stick': 2},
            'equipment': {'head': None, 'chest': None, 'legs': None, 'feet': None},
        })
        ex._escape_water_to_dry_ground = AsyncMock(return_value=False)
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._substep = AsyncMock(return_value=(True, [], None))
        ex._harvest_nearby_log = AsyncMock(return_value=False)

        async def fake_gather(c, args):
            c.obs['inventory']['oak_planks'] = 8
            c.obs['inventory']['crafting_table'] = 1
            return True, {'crafted_tools': []}

        async def fake_craft_boots(c):
            if c.obs['inventory'].get('crafting_table', 0) >= 1 and c.obs['inventory'].get('diamond', 0) >= 4:
                c.obs['inventory']['diamond'] -= 4
                c.obs['equipment']['feet'] = {'name': 'diamond_boots', 'count': 1, 'slot': 8}
                return True
            return False

        ex._run_gather_wood_and_tools = AsyncMock(side_effect=fake_gather)
        ex._craft_and_equip_diamond_boots = AsyncMock(side_effect=fake_craft_boots)
        ex._ensure_planks = AsyncMock(return_value=True)

        ok, details = asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_y': -54}))
        self.assertTrue(ok)
        self.assertTrue(details.get('diamond_boots'))
        ex._run_gather_wood_and_tools.assert_awaited()

    def test_36c_game_skills_forwards_allow_water(self):
        src = (REPO / 'harness/game_skills.py').read_text()
        self.assertIn("'allow_water'", src)


if __name__ == '__main__':
    unittest.main()
