import asyncio
import unittest

from harness import game_tools
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave17FlintAndPortalSiteFixes(unittest.TestCase):
    def test_flint_gravel_search_never_ascends_above_y44_at_night(self):
        ctx = FakeCtx({
            'position': {'x': 0.5, 'y': 44.0, 'z': 0.5},
            'time': {'is_day': False, 'time_of_day': 16000},
            'is_day': False,
            'inventory': {'iron_ingot': 1, 'gravel': 0, 'flint': 0, 'iron_pickaxe': 1},
        })
        ascend_calls = []
        tunnel_calls = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'dig_tunnel':
                    tunnel_calls.append(args)
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def no_gravel(radius=64): return False
        async def fake_ascend(direction, steps=8, **k):
            ascend_calls.append((direction, steps))
            return steps
        builder._try_dig_nearby_gravel = no_gravel
        builder._ascend_staircase_steps = fake_ascend

        ok, err = asyncio.run(builder._ensure_flint_and_steel(max_ascend_segments=3))
        self.assertFalse(ok)
        self.assertEqual(err, 'need_flint')
        self.assertEqual(ascend_calls, [])
        self.assertEqual(len(tunnel_calls), 3)

    def test_flint_converts_log_to_planks_and_smelts_raw_iron_in_place(self):
        ctx = FakeCtx({
            'position': {'x': 0.5, 'y': -54.0, 'z': 0.5},
            'inventory': {'raw_iron': 3, 'birch_log': 2, 'furnace': 1, 'flint': 1},
        })
        crafted = []
        smelted = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _safe_craft(self, c, item, count):
                crafted.append((item, count))
                if item == 'birch_planks':
                    c.obs['inventory']['birch_log'] -= 1
                    c.obs['inventory']['birch_planks'] = c.obs['inventory'].get('birch_planks', 0) + 4
                elif item == 'flint_and_steel':
                    c.obs['inventory']['iron_ingot'] -= 1
                    c.obs['inventory']['flint'] -= 1
                    c.obs['inventory']['flint_and_steel'] = 1
                return True
            async def _place_station_nearby(self, c, station):
                # Exact real return tuple of HybridSkillExecutor._place_station_nearby!
                return True, {'placed': station, 'pos': [1, -54, 0], 'position': {'x': 1, 'y': -54, 'z': 0}}
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [], {}
                if tool == 'smelt':
                    # Strictly validate against real frozen game_tools smelt schema!
                    game_tools.validate(game_tools.BY_NAME['smelt']['parameters'], args)
                    smelted.append(args)
                    c.obs['inventory']['raw_iron'] -= 1
                    c.obs['inventory']['iron_ingot'] = c.obs['inventory'].get('iron_ingot', 0) + 1
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        ok, err = asyncio.run(builder._ensure_flint_and_steel())
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertIn(('birch_planks', 1), crafted)
        self.assertEqual(len(smelted), 1)
        self.assertEqual(smelted[0]['fuel'], 'birch_planks')
        self.assertEqual(ctx.inventory().get('flint_and_steel'), 1)

    def test_flint_carves_alcove_in_tight_tunnel_and_picks_up_flint(self):
        ctx = FakeCtx({
            'position': {'x': 0.5, 'y': -54.0, 'z': 0.5},
            'inventory': {'iron_ingot': 1, 'gravel': 5, 'iron_pickaxe': 1},
        })
        blocks = {
            (1, -54, 0): 'deepslate',
            (-1, -54, 0): 'deepslate',
            (0, -54, 1): 'deepslate',
            (0, -54, -1): 'deepslate',
            (2, -54, 0): 'deepslate',
            (-2, -54, 0): 'deepslate',
            (0, -54, 2): 'deepslate',
            (0, -54, -2): 'deepslate',
        }
        dug = []
        pickup_calls = [0]

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _safe_craft(self, c, item, count):
                if item == 'flint_and_steel':
                    c.obs['inventory']['flint_and_steel'] = 1
                return True
            async def _pickup_valuable_drops(self, c, *, max_dist=3.5, targets=None):
                pickup_calls[0] += 1
                if pickup_calls[0] >= 2:
                    c.obs['inventory']['flint'] = 1
                return 1
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'dig_block':
                    p = args['position']
                    tup = (p['x'], p['y'], p['z'])
                    dug.append((tup, args.get('tool')))
                    blocks[tup] = 'air'
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_inspect(pos):
            if pos[1] <= -55:
                return 'deepslate'
            return blocks.get(pos, 'air')
        async def fake_safe_dig(pos):
            return blocks.get(pos) == 'deepslate'
        async def fake_step_away(*a, **k): return True
        async def fake_place_at(item, pos, ref=None):
            blocks[pos] = item
            return True
        builder._inspect = fake_inspect
        builder._is_safe_to_dig = fake_safe_dig
        builder._step_away_from = fake_step_away
        builder._place_at = fake_place_at

        ok, err = asyncio.run(builder._ensure_flint_and_steel())
        self.assertTrue(ok)
        self.assertIsNone(err)
        # Carved (1, -54, 0) with iron_pickaxe first, then farmed gravel with hand!
        self.assertEqual(dug[0], ((1, -54, 0), 'iron_pickaxe'))
        self.assertGreaterEqual(pickup_calls[0], 2)

    def test_relocate_for_descent_never_ascends_above_y44_at_night(self):
        ctx = FakeCtx({
            'position': {'x': 0.5, 'y': 45.0, 'z': 0.5},
            'time': {'is_day': False, 'time_of_day': 17000},
            'is_day': False,
            'inventory': {'iron_pickaxe': 1},
        })
        ascend_calls = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_ascend(direction, steps=4):
            ascend_calls.append((direction, steps))
            return steps
        builder._ascend_staircase_steps = fake_ascend

        ok = asyncio.run(builder._relocate_for_descent(last_err_msg='water', attempt=0))
        self.assertFalse(ok)
        self.assertEqual(ascend_calls, [])

    def test_portal_site_retreats_into_dry_rock_when_initial_site_none(self):
        ctx = FakeCtx({
            'position': {'x': 0.5, 'y': -54.0, 'z': 0.5},
            'dimension': 'overworld',
            'inventory': {'obsidian': 10, 'flint_and_steel': 1, 'cobbled_deepslate': 32, 'iron_pickaxe': 1},
        })
        site_calls = [0]
        tunnel_calls = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [], {}
                if tool == 'dig_tunnel':
                    tunnel_calls.append(args)
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_collect(target, **k): return True, {'obsidian_mined': 0}
        async def fake_fas(): return True, None
        async def fake_select():
            site_calls[0] += 1
            if site_calls[0] == 1:
                return None  # Blocked by adjacent lava/water!
            return {'origin': (4, -55, 0), 'stand_cells': [(4, -54, 1)]}
        async def fake_build(layout, sc): return True, None
        async def fake_light(layout): return True, (5, -54, 0)
        async def fake_enter(pcell, exit_cell=None):
            ctx.obs['dimension'] = 'the_nether'
            return True
        builder._collect_obsidian = fake_collect
        builder._ensure_flint_and_steel = fake_fas
        builder._select_portal_site = fake_select
        builder._build_portal_frame = fake_build
        builder._light_portal = fake_light
        builder._enter_portal = fake_enter

        ok, meta = asyncio.run(builder.run({'enter_nether': True}))
        self.assertTrue(ok)
        self.assertTrue(meta.get('entered_nether'))
        self.assertEqual(len(tunnel_calls), 1)
        self.assertEqual(tunnel_calls[0].get('tool'), 'iron_pickaxe')


    def test_flint_crafts_furnace_and_reclaims_portable_crafting_table(self):
        ctx = FakeCtx({
            'position': {'x': 0.5, 'y': -54.0, 'z': 0.5},
            'inventory': {'raw_iron': 2, 'cobbled_deepslate': 16, 'coal': 2, 'flint': 1, 'crafting_table': 1},
        })
        events = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _ensure_crafting_table(self, c):
                events.append('place_table')
                return True
            async def _reclaim_nearby_crafting_table(self, c):
                events.append('reclaim_table')
                return True
            async def _safe_craft(self, c, item, count):
                events.append(f'craft:{item}')
                if item == 'furnace':
                    c.obs['inventory']['furnace'] = 1
                elif item == 'flint_and_steel':
                    c.obs['inventory']['flint_and_steel'] = 1
                return True
            async def _place_station_nearby(self, c, station):
                events.append(f'place:{station}')
                return True, {'placed': station, 'pos': [2, -54, 0], 'position': {'x': 2, 'y': -54, 'z': 0}}
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [], {}
                if tool == 'smelt':
                    game_tools.validate(game_tools.BY_NAME['smelt']['parameters'], args)
                    events.append('smelt')
                    c.obs['inventory']['iron_ingot'] = 1
                    return True, {}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        ok, err = asyncio.run(builder._ensure_flint_and_steel())
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertEqual(events, ['place_table', 'craft:furnace', 'reclaim_table', 'place:furnace', 'smelt', 'craft:flint_and_steel'])


if __name__ == '__main__':
    unittest.main()
