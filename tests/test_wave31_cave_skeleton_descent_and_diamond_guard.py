import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave31CaveSkeletonGuards(unittest.TestCase):
    def test_31a_descend_staircase_avoids_open_cave_skeleton_at_19_5m(self):
        # Reproduces Wave-30 world-01: skeleton@19.5m north in open cave air!
        ctx = FakeCtx({
            'position': {'x': -180.5, 'y': 39.0, 'z': -356.6},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'water_bucket': 1, 'cobblestone': 32},
            'nearby_entities': [
                {'name': 'skeleton', 'type': 'hostile', 'position': {'x': -180.5, 'y': 39.0, 'z': -376.1}},
            ],
        })
        stairs = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'inspect_block':
                    p = args['position']
                    # North is open cave air; south is solid stone!
                    if p['z'] < -357:
                        return True, {'name': 'air'}, {}
                    return True, {'name': 'stone'}, {}
                if tool == 'dig_staircase':
                    stairs.append(dict(args))
                    return True, {'steps_completed': args['steps']}, {}
                return False, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        ok, _, _ = asyncio.run(b._safe_descend_staircase('north', steps=8))
        self.assertTrue(ok)
        self.assertEqual(stairs[0]['direction'], 'south')
        self.assertLessEqual(stairs[0]['steps'], 4)

    def test_31b_mine_diamonds_steers_into_solid_rock_away_from_skeleton_at_9_3m(self):
        # Reproduces Wave-30 world-02: skeleton@9.3m + creeper@10.2m north!
        ex = object.__new__(HybridSkillExecutor)
        ex._visited_diamond_cells = set()
        ex._nearest_hostile_dist = lambda ctx: 9.3
        ex._nearest_same_level_hostile_dist = lambda ctx, max_dy=3.5: 9.3
        ex._is_dangerous_surface_night = lambda ctx: False
        ex._hot_stuff_done = lambda ctx: True
        async def _noop(*a, **k): return True
        ex._refresh_obs = _noop
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._maintain_and_place_torch = _noop
        ex._ensure_cover_blocks = _noop
        ex._reclaim_nearby_crafting_table = _noop
        ex._craft_and_equip_diamond_boots = _noop

        ctx = FakeCtx({
            'position': {'x': 139.5, 'y': -46.0, 'z': -73.5},
            'health': 20.0,
            'food': 20.0,
            'armor': {'feet': {'name': 'diamond_boots'}},
            'inventory': {
                'diamond_boots': 1, 'iron_pickaxe': 1, 'stone_pickaxe': 1,
                'crafting_table': 1, 'stick': 4, 'cobblestone': 32,
            },
            'nearby_entities': [
                {'name': 'skeleton', 'type': 'hostile', 'position': {'x': 139.5, 'y': -46.0, 'z': -82.8}},
            ],
        })
        md_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                p = args['position']
                if p['z'] < -74:
                    return True, {'name': 'air'}, {}
                return True, {'name': 'deepslate'}, {}
            if tool == 'mine_diamonds_step':
                md_calls.append(dict(args))
                c.obs['inventory']['diamond'] = 3
                c.obs['inventory']['diamond_pickaxe'] = 1
                return True, {'diamonds_mined': 3, 'steps_completed': 4, 'direction': args['direction']}, {}
            return True, {}, {}
        ex._substep = fake_substep

        ok, _ = asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 2, 'craft_diamond_pickaxe': True}))
        self.assertTrue(ok)
        self.assertEqual(md_calls[0]['direction'], 'south')
        self.assertEqual(md_calls[0]['max_steps'], 4)


if __name__ == '__main__':
    unittest.main()
