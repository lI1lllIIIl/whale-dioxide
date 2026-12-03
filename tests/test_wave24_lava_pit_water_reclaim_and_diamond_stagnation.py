import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave24Fixes(unittest.TestCase):
    def test_24a_water_reclaim_uses_level0_and_breaches_wall_and_skips_pit_sweep(self):
        ctx = FakeCtx({
            'position': {'x': -173.5, 'y': -57.0, 'z': -321.5},
            'health': 20.0,
            'food': 20.0,
            'inventory': {
                'diamond_pickaxe': 1, 'water_bucket': 1, 'bucket': 0,
                'obsidian': 9, 'flint_and_steel': 1, 'cobblestone': 16,
            },
        })
        find_water_calls = []
        breach_calls = []
        plug_calls = []
        nav_targets = []

        class FakeGame:
            async def wait_action(self, sec): return None

        class FakeEx:
            game = FakeGame()
            _rejected_portal_lava = set()
            async def _refresh_obs(self, c): return True
            async def _stepwise_move(self, *a, **k): return True
            async def _pickup_valuable_drops(self, c, **k): return 0
            async def _try_breach_1block_wall_to_water(self, c, wpos):
                breach_calls.append(dict(wpos))
                return True
            async def _plug_water_breach_hole(self, c):
                plug_calls.append(True)
                return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'interact_with_item':
                    if args['item'] == 'water_bucket':
                        c.obs['inventory']['water_bucket'] = 0
                        c.obs['inventory']['bucket'] = 1
                        return True, {'changed': True}, {}
                    if args['item'] == 'bucket':
                        if breach_calls and args['position'] == {'x': -174, 'y': -57, 'z': -322}:
                            c.obs['inventory']['bucket'] = 0
                            c.obs['inventory']['water_bucket'] = 1
                            return True, {'changed': True}, {}
                        return True, {'changed': False}, {}
                if tool == 'find_blocks' and args.get('block') == 'water':
                    find_water_calls.append(dict(args))
                    return True, [{'name': 'water', 'position': {'x': -174, 'y': -57, 'z': -322}, 'properties': {'level': 0}}], {}
                if tool == 'navigate_1321':
                    nav_targets.append(dict(args['position']))
                    return True, {}, {}
                return True, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_ensure_dpick(): return True
        async def fake_ensure_wb(): return True
        async def fake_find_lava(**k): return [{'name': 'lava', 'position': {'x': -171, 'y': -58, 'z': -322}}]
        async def fake_select_bank(lava, exclude=None):
            return {'stand': (-173, -57, -321), 'pour': (-173, -57, -321), 'bank': (-173, -58, -321), 'lava': (-171, -58, -322), 'carve': ()}
        async def fake_inspect(pos, **k):
            if pos == (-173, -58, -321):
                return 'deepslate'
            if pos == (-173, -57, -321):
                return 'air'
            return 'deepslate'
        async def fake_mine_obs(target_obs, **k):
            # Include a pit drop at Y=-59 (below lava Y=-58) that MUST be skipped!
            b._last_pending_obsidian = [(-171, -59, -320)]
            return 0
        async def fake_flint(): return False, 'stop_test'  # stop cleanly after obsidian loop

        b._ensure_diamond_pickaxe = fake_ensure_dpick
        b._ensure_water_bucket = fake_ensure_wb
        b._find_lava_pool = fake_find_lava
        b._select_lava_casting_bank = fake_select_bank
        b._inspect = fake_inspect
        b._mine_safe_obsidian_nearby = fake_mine_obs
        b._ensure_flint_and_steel = fake_flint

        # Run 1 cycle then bump obsidian to 10 so loop ends cleanly after testing reclaim+sweep
        orig_mine = b._mine_safe_obsidian_nearby
        async def one_cycle_mine(target_obs, **k):
            await orig_mine(target_obs, **k)
            ctx.obs['inventory']['obsidian'] = 9
            return 0
        b._mine_safe_obsidian_nearby = one_cycle_mine

        # Stop after cycle 0 via _find_lava_pool returning [] on 2nd call
        calls = {'n': 0}
        async def fake_find_lava_once(**k):
            calls['n'] += 1
            if calls['n'] == 1:
                return [{'name': 'lava', 'position': {'x': -171, 'y': -58, 'z': -322}}]
            return []
        b._find_lava_pool = fake_find_lava_once

        asyncio.run(b.run({'target_obsidian': 10, 'get_hot_stuff': False}))
        self.assertTrue(any((c.get('properties') or {}).get('level') == 0 for c in find_water_calls), 'Must pass properties level=0!')
        self.assertEqual(breach_calls, [{'x': -174, 'y': -57, 'z': -322}])
        self.assertEqual(len(plug_calls), 1)
        self.assertEqual(ctx.inventory().get('water_bucket'), 1)
        # Must NOT navigate down into the Y=-59 obsidian pit below lava Y=-58!
        self.assertFalse(any(p.get('y', 0) <= -59 for p in nav_targets), f'Dropped into Y=-59 pit: {nav_targets}')

    def test_24b_deep_lava_pit_ascends_instead_of_blacklisting_lava(self):
        ctx = FakeCtx({
            'position': {'x': -171.5, 'y': -59.0, 'z': -320.6},
            'health': 20.0,
            'food': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'water_bucket': 1, 'obsidian': 1, 'cobblestone': 16},
        })
        climbed_calls = []

        class FakeGame:
            async def wait_action(self, sec): return None

        class FakeEx:
            game = FakeGame()
            _rejected_portal_lava = set()
            async def _refresh_obs(self, c): return True
            async def _stepwise_move(self, *a, **k): return True
            async def _substep(self, c, tool, args, record_step=True): return True, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        async def ok_true(*a, **k): return True
        async def fake_find_lava(max_segments=4, exclude=None):
            lpos = (-171, -58, -320)
            if exclude and lpos in exclude:
                return []
            return [{'name': 'lava', 'position': {'x': lpos[0], 'y': lpos[1], 'z': lpos[2]}}]
        async def fake_select_bank(lava, exclude=None):
            if ctx.obs['position']['y'] <= -58.0:
                return None  # Trapped in Y=-59 pit!
            # Once climbed to Y=-56, lava MUST NOT have been blacklisted when trapped at Y=-59!
            self.assertNotIn((-171, -58, -320), exclude or set())
            ctx.obs['inventory']['obsidian'] = 10
            return {'stand': (-171, -56, -320), 'pour': (-171, -56, -320), 'bank': (-171, -57, -320), 'lava': (-171, -58, -320), 'carve': ()}
        async def fake_ascend(direction, steps=8):
            climbed_calls.append(direction)
            ctx.obs['position']['y'] += 3.0
            return 3
        async def stop_flint(): return False, 'stop_test'

        b._ensure_diamond_pickaxe = ok_true
        b._ensure_water_bucket = ok_true
        b._find_lava_pool = fake_find_lava
        b._select_lava_casting_bank = fake_select_bank
        b._ascend_staircase_steps = fake_ascend
        b._ensure_flint_and_steel = stop_flint

        ok, meta = asyncio.run(b.run({'target_obsidian': 10, 'get_hot_stuff': False}))
        self.assertGreaterEqual(len(climbed_calls), 1, 'Must climb UP out of Y=-59 pit!')
        self.assertNotEqual(meta.get('reason'), 'no_lava_pool_found')
        self.assertNotEqual(meta.get('reason'), 'no_safe_lava_bank')
        self.assertEqual(meta.get('reason'), 'stop_test', f'Expected _collect_obsidian success, got {meta}')

    def test_24d_smelt_iron_gear_reserves_ingot_for_flint_and_steel_after_diamond_pickaxe(self):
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

        crafted_items = []
        async def fake_safe_craft(ctx, item, count=1):
            costs = {'shield': 1, 'iron_sword': 2, 'iron_boots': 4, 'iron_helmet': 5, 'iron_leggings': 7, 'iron_chestplate': 8}
            c = costs.get(item, 0) * count
            if int(ctx.inventory().get('iron_ingot', 0)) < c:
                return False, {}
            ctx.obs['inventory']['iron_ingot'] -= c
            ctx.obs['inventory'][item] = int(ctx.obs['inventory'].get(item, 0)) + count
            crafted_items.append(item)
            return True, {}
        ex._safe_craft = fake_safe_craft
        async def fake_substep(ctx, tool, args, record_step=True):
            return False, {}, {}
        ex._substep = fake_substep

        ctx = FakeCtx({
            'position': {'x': -171.0, 'y': -59.0, 'z': -320.0},
            'health': 20.0,
            'food': 20.0,
            'inventory': {
                'diamond_pickaxe': 1, 'water_bucket': 1, 'iron_ingot': 3,
                'oak_planks': 12, 'stick': 8, 'cobblestone': 32,
            },
        })
        asyncio.run(ex._run_smelt_iron_gear(ctx, {'target_ingots': 3}))
        # MUST keep at least 1 iron_ingot for flint_and_steel!
        self.assertGreaterEqual(int(ctx.inventory().get('iron_ingot', 0)), 1, f'Spent all iron on {crafted_items}!')

    def test_24c_stagnant_diamond_mining_breaks_out_to_fresh_layer_with_stone_pickaxe(self):
        ex = object.__new__(HybridSkillExecutor)
        ex._visited_diamond_cells = set()
        ex._nearest_hostile_dist = lambda ctx: 99.0
        ex._nearest_same_level_hostile_dist = lambda ctx, max_dy=3.5: 99.0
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
            'position': {'x': 89.5, 'y': -54.0, 'z': -91.5},
            'health': 20.0,
            'food': 20.0,
            'armor': {'feet': {'name': 'diamond_boots'}},
            'inventory': {
                'diamond_boots': 1, 'iron_pickaxe': 1, 'stone_pickaxe': 2,
                'diamond': 1, 'crafting_table': 1, 'stick': 4, 'cobblestone': 32,
            },
        })
        tunnel_calls = []
        mine_ys = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_diamonds_step':
                mine_ys.append((args.get('target_y'), args.get('direction')))
                if len(mine_ys) <= 3:
                    # Simulate 4-block ping-pong at Y=-54
                    c.obs['position']['x'] = 85.5 if len(mine_ys) % 2 == 0 else 89.5
                    return True, {'diamonds_mined': 0, 'steps_completed': 12, 'direction': 'east'}, {}
                # After breaking out to fresh rock, succeed by finding diamonds!
                c.obs['inventory']['diamond'] = 3
                c.obs['inventory']['diamond_pickaxe'] = 1
                return True, {'diamonds_mined': 2, 'steps_completed': 12, 'direction': args.get('direction')}, {}
            if tool == 'dig_tunnel':
                tunnel_calls.append(dict(args))
                # Move 4 blocks into fresh solid rock per burst
                c.obs['position']['z'] += 4.0
                return True, {'steps_completed': 4, 'blocks_dug': 8}, {}
            return True, {}, {}
        ex._substep = fake_substep

        ok, res = asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 8, 'craft_diamond_pickaxe': True}))
        self.assertTrue(ok, f'Expected recovery from stagnant ping-pong, got {res}')
        self.assertGreaterEqual(len(tunnel_calls), 2, 'Must dig >=2 bursts (8 blocks) to escape old chamber!')
        # Strict user pickaxe rule: BEFORE owning diamond_pickaxe, MUST use stone_pickaxe, NEVER iron_pickaxe!
        self.assertTrue(all(t.get('tool') == 'stone_pickaxe' for t in tunnel_calls), f'Wrong pickaxe used: {tunnel_calls}')


if __name__ == '__main__':
    unittest.main()
