import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave25SafeObsidianScanAndWoodReserve(unittest.TestCase):
    def test_25a_underground_obsidian_scan_never_marches_46_blocks_into_cave(self):
        ctx = FakeCtx({
            'position': {'x': -182.5, 'y': -54.0, 'z': -234.6},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 0, 'water_bucket': 0},
            'nearby_entities': [],
        })
        scan_radii = []
        moves = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _stepwise_move(self, c, target, **k):
                moves.append(dict(target))
                return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks' and args.get('block') == 'obsidian':
                    scan_radii.append(args.get('radius'))
                    # Simulate a distant obsidian block 45.9 blocks away!
                    return True, [{'name': 'obsidian', 'position': {'x': -215, 'y': -55, 'z': -267}}], {}
                return True, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        async def zero_obs(*a, **k): return 0
        async def stop_wb(): return False
        b._mine_safe_obsidian_nearby = zero_obs
        b._ensure_water_bucket = stop_wb

        ok, meta = asyncio.run(b._collect_obsidian(10))
        self.assertFalse(ok)
        self.assertEqual(meta.get('reason'), 'need_water_bucket')
        self.assertEqual(scan_radii, [16], f'Underground obsidian scan radius must be capped to 16, got {scan_radii}')
        self.assertEqual(moves, [], f'Must NEVER march 46 blocks underground for distant obsidian: {moves}')

    def test_25a_night_obsidian_scan_skips_surface_ruined_portal(self):
        ctx = FakeCtx({
            'position': {'x': 10.5, 'y': 40.0, 'z': 10.5},
            'time': {'is_day': False, 'time_of_day': 18000},
            'is_day': False,
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 0, 'water_bucket': 0},
            'nearby_entities': [],
        })
        moves = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _stepwise_move(self, c, target, **k):
                moves.append(dict(target))
                return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks' and args.get('block') == 'obsidian':
                    return True, [{'name': 'obsidian', 'position': {'x': 12, 'y': 64, 'z': 12}}], {}
                return True, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        async def zero_obs(*a, **k): return 0
        async def stop_wb(): return False
        b._mine_safe_obsidian_nearby = zero_obs
        b._ensure_water_bucket = stop_wb

        asyncio.run(b._collect_obsidian(10))
        self.assertEqual(moves, [], 'Must NEVER walk to Y=64 surface obsidian at night!')

    def test_25b_underground_smelt_iron_gear_preserves_last_6_planks_over_shield(self):
        ex = object.__new__(HybridSkillExecutor)
        ex._visited_iron_cells = set()
        ex._nearest_hostile_dist = lambda ctx: 99.0
        async def _noop_true(*a, **k): return True
        async def _noop_dict(*a, **k): return {}
        ex._escape_water_to_dry_ground = _noop_true
        ex._refresh_obs = _noop_true
        ex._reclaim_nearby_crafting_table = _noop_true
        ex._sync_bucket_state = _noop_dict
        ex._try_grab_one_gravel = _noop_true
        ex._ensure_planks = _noop_true
        ex._ensure_cover_blocks = _noop_true

        crafted = []
        async def fake_craft(ctx, item, count=1):
            crafted.append(item)
            if item == 'shield':
                ctx.obs['inventory']['oak_planks'] -= 6
                ctx.obs['inventory']['iron_ingot'] -= 1
                ctx.obs['inventory']['shield'] = 1
            return True, {}
        ex._safe_craft = fake_craft
        async def fake_substep(ctx, tool, args, record_step=True): return False, {}, {}
        ex._substep = fake_substep

        # Reproduces AIMCTRN1_seed20269301_iron_ready underground at Y=30 with only 6 planks & 2 sticks!
        ctx = FakeCtx({
            'position': {'x': 85.5, 'y': 30.0, 'z': -85.4},
            'health': 20.0,
            'food': 20.0,
            'inventory': {
                'iron_pickaxe': 2, 'bucket': 1, 'iron_ingot': 2,
                'oak_planks': 6, 'stick': 2, 'cobblestone': 32,
            },
        })
        asyncio.run(ex._run_smelt_iron_gear(ctx, {'target_ingots': 3}))
        self.assertNotIn('shield', crafted, 'Must NOT burn last 6 planks underground on shield!')
        self.assertEqual(ctx.inventory().get('oak_planks'), 6)


if __name__ == '__main__':
    unittest.main()
