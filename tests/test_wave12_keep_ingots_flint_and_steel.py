"""Wave-12 regression tests: keep_ingots protects flint_and_steel/bucket iron from shield/sword spending, and stick uses fuel_count=2."""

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
        return dict(self.obs.get('inventory') or {})


class Wave12KeepIngotsTests(unittest.TestCase):
    def test_smelt_iron_gear_respects_keep_ingots_and_does_not_spend_on_shield_or_sword(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': -16.7, 'y': -21.0, 'z': -318.5},
            'health': 20.0,
            'food': 20,
            'held_item': 'diamond_pickaxe',
            'inventory': {
                'diamond_pickaxe': 1,
                'iron_ingot': 1,
                'obsidian': 10,
                'oak_planks': 12,
                'stick': 8,
                'crafting_table': 1,
                'water_bucket': 1,
                'bucket': 1,
            },
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
            'nearby_entities': [],
        })
        crafted = []

        async def fake_safe_craft(c, item, count=1):
            crafted.append(item)
            return True, {}

        async def run():
            with patch.object(ex, '_escape_water_to_dry_ground', new=AsyncMock()),                  patch.object(ex, '_refresh_obs', new=AsyncMock()),                  patch.object(ex, '_safe_craft', side_effect=fake_safe_craft),                  patch.object(ex, '_substep', new=AsyncMock(return_value=(True, [], None))),                  patch.object(ex, '_sync_bucket_state', new=AsyncMock(return_value={})),                  patch.object(ex, '_try_grab_one_gravel', new=AsyncMock()),                  patch.object(ex, '_maintain_and_place_torch', new=AsyncMock()),                  patch.object(ex, '_reclaim_nearby_crafting_table', new=AsyncMock()),                  patch.object(ex, '_equip_best_weapon', new=AsyncMock()),                  patch.object(ex, '_safe_auto_eat', new=AsyncMock()):
                await ex._run_smelt_iron_gear(ctx, {'target_ingots': 1, 'keep_ingots': 1})

        asyncio.run(run())
        self.assertNotIn('shield', crafted, "Must NOT spend reserved flint_and_steel iron on shield!")
        self.assertNotIn('iron_sword', crafted, "Must NOT spend reserved flint_and_steel iron on iron_sword!")
        self.assertEqual(ctx.inventory().get('iron_ingot'), 1)

    def test_ensure_flint_and_steel_uses_fuel_count_2_for_sticks(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': -22.0, 'y': -15.0, 'z': -318.0},
            'health': 20.0,
            'food': 20,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 10, 'raw_iron': 1, 'furnace': 1, 'stick': 6, 'flint': 1},
            'nearby_entities': [],
        })
        smelt_args = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'smelt':
                smelt_args.append(dict(args))
                c.obs['inventory']['raw_iron'] = 0
                c.obs['inventory']['iron_ingot'] = 1
                return True, {}, None
            return True, {}, None

        async def fake_safe_craft(c, item, count=1):
            if item == 'flint_and_steel':
                c.obs['inventory']['flint_and_steel'] = 1
            return True, {}

        b = NetherPortalBuilder(ex, ctx)

        async def run():
            with patch.object(ex, '_drop_junk_if_full', new=AsyncMock()),                  patch.object(ex, '_place_station_nearby', new=AsyncMock(return_value=(True, {'placed': 'furnace', 'pos': [-21, -15, -318], 'position': {'x': -21, 'y': -15, 'z': -318}}))),                  patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()),                  patch.object(ex, '_safe_craft', side_effect=fake_safe_craft):
                ok, err = await b._ensure_flint_and_steel()
                self.assertTrue(ok)
                self.assertIsNone(err)

        asyncio.run(run())
        self.assertEqual(len(smelt_args), 1)
        self.assertEqual(smelt_args[0]['fuel'], 'stick')
        self.assertEqual(smelt_args[0]['fuel_count'], 2)


if __name__ == '__main__':
    unittest.main()
