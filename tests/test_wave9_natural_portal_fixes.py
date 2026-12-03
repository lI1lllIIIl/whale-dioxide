"""Wave-9 regression tests for natural-checkpoint portal completion: water blacklist reset, torch stick reserve, and daytime-only stick rescue."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []

    def inventory(self):
        inv = self.obs.get('inventory') or {}
        return dict(inv)


class Wave9NaturalPortalTests(unittest.TestCase):
    def test_ensure_water_bucket_clears_stale_water_blacklist(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ex._unreachable_liquid_coords = {('water', -175, -34, -172), ('lava', 10, -54, 10)}
        ctx = _FakeCtx({
            'position': {'x': -176.4, 'y': -33.0, 'z': -171.5},
            'health': 16.6,
            'food': 20,
            'is_day': True,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
            'nearby_entities': [],
        })
        b = NetherPortalBuilder(ex, ctx)

        async def fake_local_water(**kwargs):
            self.assertNotIn(('water', -175, -34, -172), ex._unreachable_liquid_coords)
            self.assertIn(('lava', 10, -54, 10), ex._unreachable_liquid_coords)
            ctx.obs['inventory']['water_bucket'] = 1
            return True

        async def run():
            with patch.object(b, '_try_acquire_local_water', side_effect=fake_local_water):
                ok = await b._ensure_water_bucket()
                self.assertTrue(ok)

        asyncio.run(run())

    def test_torch_crafting_preserves_sticks_for_diamond_pickaxe(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 10.5, 'y': -54.0, 'z': 10.5},
            'health': 20.0,
            'food': 20,
            'inventory': {'iron_pickaxe': 2, 'coal': 8, 'stick': 3, 'torch': 0},
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
            'nearby_entities': [],
        })
        craft_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'craft':
                craft_calls.append(dict(args))
            return True, [], None

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()):
                await ex._maintain_and_place_torch(ctx)

        asyncio.run(run())
        self.assertEqual(craft_calls, [], "Must NOT burn stick #3 on torches when diamond_pickaxe is still missing!")

    def test_need_sticks_for_diamond_pickaxe_never_surfaces_at_night(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 184.5, 'y': -57.0, 'z': -385.4},
            'health': 18.0,
            'food': 18,
            'is_day': False,
            'time_of_day': 16000,
            'inventory': {'iron_pickaxe': 1, 'diamond': 3, 'crafting_table': 1},
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
            'nearby_entities': [],
        })
        ascend_called = []

        async def fake_substep(c, tool, args, record_step=True):
            return True, [], None

        async def fake_ascend(self_b, direction, steps=8, **kwargs):
            ascend_called.append(direction)
            return 4

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()),                  patch.object(ex, '_craft_and_equip_diamond_boots', new=AsyncMock(return_value=True)),                  patch('harness.nether_portal.NetherPortalBuilder._ascend_staircase_steps', new=fake_ascend):
                ok, info = await ex._run_mine_diamond_boots(ctx, {'target_y': -54})
                self.assertFalse(ok)
                self.assertEqual(info.get('reason'), 'need_sticks_for_diamond_pickaxe')

        asyncio.run(run())
        self.assertEqual(ascend_called, [], "Must NEVER climb for sticks at night!")


if __name__ == '__main__':
    unittest.main()
