import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from harness.hybrid_skills import HybridSkillExecutor
from harness.mine_diamonds import mine_diamonds_step
from harness.mining import mine_ore_at
from harness.nether_portal import NetherPortalBuilder


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.errors = []
        self.steps = []
        self.gained = {}
        self.meta = {}

    def inventory(self):
        return self.obs.setdefault('inventory', {})


class Wave43FixesTest(unittest.TestCase):
    # --- W43-1B: need_crafting_table climbs safely underground up to Y=44 even at night & hp=10.7 ---
    def test_w43_1b_need_crafting_table_climbs_in_daylight_at_moderate_hp(self):
        ctx = _FakeCtx({
            'position': {'x': -18.5, 'y': -55.0, 'z': -103.5},
            'health': 10.7,
            'food': 18,
            'time': {'is_day': True, 'timeOfDay': 3000},
            'inventory': {'diamond': 4, 'iron_pickaxe': 1, 'stone_pickaxe': 2, 'cobblestone': 120},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        climbed_calls = [0]

        async def fake_substep(c, tool, args, record_step=True):
            return False, {'code': 'need_crafting_table'}, {}

        async def fake_ascend(self_np, d, steps=6):
            climbed_calls[0] += 1
            ctx.obs['position']['y'] = min(62.0, ctx.obs['position']['y'] + 24.0)
            return 6

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._safe_auto_eat = AsyncMock(return_value=False)
        ex._reclaim_nearby_crafting_table = AsyncMock(return_value=False)
        ex._craft_and_equip_diamond_boots = AsyncMock(return_value=False)

        with patch.object(NetherPortalBuilder, '_ascend_staircase_steps', fake_ascend):
            ok, meta = asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_diamonds': 4}))
        self.assertGreaterEqual(climbed_calls[0], 3, 'Must climb underground toward Y=44 instead of stalling at Y=-55!')
        self.assertEqual(ctx.obs['position']['y'], 62.0, 'Must climb to surface in daylight at hp=10.7 instead of stalling 36m!')

    # --- W43-2A: _try_acquire_local_water clears eye-level corner block (mx, py+1, mz) before scooping ---
    def test_w43_2a_local_water_clears_eye_level_corner_block(self):
        ctx = _FakeCtx({
            'position': {'x': 65.4, 'y': 49.0, 'z': 93.5},
            'health': 20.0,
            'inventory': {'bucket': 1, 'iron_pickaxe': 1},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        dug_cells = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [{'position': {'x': 64, 'y': 51, 'z': 93}, 'properties': {'level': 0}}], {}
            if tool == 'inspect_block':
                p = args['position']
                # Eye-level corner (64, 50, 93) is stone blocking water at (64, 51, 93)!
                if (p['x'], p['y'], p['z']) == (64, 50, 93):
                    return True, {'name': 'stone'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'dig_block':
                dug_cells.append((args['position']['x'], args['position']['y'], args['position']['z']))
                return True, {'dug': 'stone'}, {}
            if tool == 'interact_with_item' and args.get('item') == 'bucket':
                if (64, 50, 93) in dug_cells:
                    c.obs['inventory']['bucket'] = 0
                    c.obs['inventory']['water_bucket'] = 1
                    return True, {'changed': True}, {}
                return True, {'changed': False}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._try_scoop_water_bucket = AsyncMock(return_value=False)
        ex._recover_cached_water_pit = AsyncMock(return_value=False)

        b = NetherPortalBuilder(ex, ctx)
        b._is_safe_to_dig = AsyncMock(return_value=True)
        ok = asyncio.run(b._try_acquire_local_water(radius_water=10, radius_ice=8))
        self.assertTrue(ok)
        self.assertIn((64, 50, 93), dug_cells, 'Must clear eye-level stone corner (64, 50, 93) blocking water at (64, 51, 93)!')

    # --- W43-2C: _approach_liquid_safely retries allow_water=True on deep water unsafe_route ---
    def test_w43_2c_approach_liquid_retries_allow_water_on_deep_water_unsafe(self):
        ctx = _FakeCtx({
            'position': {'x': 61.5, 'y': 54.0, 'z': 95.2},
            'health': 20.0,
            'oxygen': 20.0,
            'submerged': False,
            'inventory': {'bucket': 1},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        nav_args_log = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'navigate_1321':
                nav_args_log.append(dict(args))
                if not args.get('allow_water'):
                    return False, {'code': 'unsafe_route', 'message': 'Unsafe route: deep water.'}, {}
                c.obs['position'] = {'x': 61.5, 'y': 54.0, 'z': 91.5}
                return True, {}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._find_dry_bank_beside = AsyncMock(return_value=None)

        ok = asyncio.run(ex._approach_liquid_safely(ctx, {'x': 61, 'y': 54, 'z': 89}))
        self.assertTrue(ok)
        self.assertTrue(any(a.get('allow_water') for a in nav_args_log), 'Must retry navigate_1321 with allow_water=True!')

    # --- W43-3: narrow cavern ledge bridges across open air onto solid wall when cobble>=24 ---
    def test_w43_3_cavern_ledge_bridges_onto_solid_wall(self):
        ctx = _FakeCtx({
            'position': {'x': -23.5, 'y': 8.0, 'z': -112.5},
            'health': 20.0,
            'food': 20,
            'inventory': {'iron_pickaxe': 2, 'stone_pickaxe': 2, 'cobblestone': 149, 'crafting_table': 2, 'stick': 8},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        placed_bridge = []
        step_calls = [0]

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_diamonds_step':
                step_calls[0] += 1
                if step_calls[0] == 1:
                    return False, {'code': 'stagnant_descent', 'message': 'All fresh horizontal bypass headings blocked'}, {}
                c.obs['inventory']['diamond'] = 4
                return True, {'mining': {'diamonds_mined': 4, 'position': {'x': -20, 'y': -54, 'z': -112}}}, {}
            if tool == 'dig_tunnel':
                return False, {'code': 'unsupported_floor', 'message': 'Refusing to bridge across deep cavern drop'}, {}
            if tool == 'find_blocks':
                if args.get('block') == 'stone':
                    return True, [{'position': {'x': -20, 'y': 7, 'z': -112}}], {}
                return True, [], {}
            if tool == 'inspect_block':
                p = args['position']
                # Open air at x=-23..-21 (y=7..9), solid stone floor at x=-20, y=7!
                if p['x'] == -20 and p['y'] == 7:
                    return True, {'name': 'stone'}, {}
                if p['y'] <= 6:
                    return True, {'name': 'air'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'place_block':
                placed_bridge.append((args['item'], args['reference_position'], args['face']))
                return True, {}, {}
            if tool == 'navigate_1321':
                p = args['position']
                if args.get('range') == 0.6:
                    c.obs['position'] = {'x': float(p['x']) + 0.5, 'y': float(p['y']), 'z': float(p['z']) + 0.5}
                    return True, {}, {}
                return False, {'code': 'path_not_found'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._escape_water_to_dry_ground = AsyncMock(return_value=False)
        ex._safe_craft = AsyncMock(return_value=(True, {}))
        ex._ensure_crafting_table = AsyncMock(return_value=True)
        ex._reclaim_nearby_crafting_table = AsyncMock(return_value=False)

        with patch.object(NetherPortalBuilder, '_ascend_staircase_steps', AsyncMock(return_value=0)):
            ok, meta = asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_diamonds': 4}))
        self.assertGreaterEqual(len(placed_bridge), 2, 'Must bridge across cavern gap onto solid wall at x=-20!')
        self.assertGreaterEqual(step_calls[0], 2, 'Must resume diamond descent after bridging onto solid wall!')

    # --- W43-4A: mine_diamonds_step keeps NEAREST visited cells even at negative X=-160 ---
    def test_w43_4a_visited_cells_keeps_nearest_negative_x_cells(self):
        game = AsyncMock()
        # Seed 450 visited cells from x=-160..+290; bot is at x=-160!
        old_cells = [[x, -55, -45] for x in range(-160, 290)]
        with (
            patch('harness.mine_diamonds.feet', AsyncMock(return_value=(-160, -55, -45))),
            patch('harness.mine_diamonds.equip_pick', AsyncMock(return_value='iron_pickaxe')),
            patch('harness.mine_diamonds._diamond_count', AsyncMock(return_value=4)),
        ):
            res = asyncio.run(mine_diamonds_step(game, {'target_y': -54, 'target_diamonds': 4, '_avoid_cells': old_cells}))
        kept = {tuple(c) for c in res['visited_cells']}
        self.assertIn((-159, -55, -45), kept, 'Nearest negative-X tunnel cells MUST NOT be dropped!')
        self.assertIn((-140, -55, -45), kept, 'Nearby negative-X tunnel cells MUST be retained!')
        self.assertNotIn((289, -55, -45), kept, 'Distant +289 cell should be evicted before local negative-X cells!')

    # --- W43-4B: mine_ore_at steps onto solid ore pocket when /dig collect=True missed drop ---
    def test_w43_4b_mine_ore_at_steps_onto_ore_pocket_to_collect_diamond(self):
        game = AsyncMock()
        moved_to = []
        inv_cnt = [0]

        async def fake_post(path, **kw):
            if path == '/dig':
                return {'dug': 'deepslate_diamond_ore', 'gained': {}}
            if path == '/get_block':
                return {'name': 'deepslate'}  # solid floor below ore!
            if path == '/move_to':
                moved_to.append(kw.get('pos'))
                if kw.get('pos') == [-91, -54, -99]:
                    inv_cnt[0] = 1
                return {'ok': True}
            return {}

        async def fake_req(method, path):
            if path == '/get_entities':
                return []
            if path == '/inventory':
                return {'items': [{'name': 'diamond', 'count': inv_cnt[0]}] if inv_cnt[0] else []}
            return {'pos': [-90.5, -54.0, -99.5], 'on_ground': True}

        game._post.side_effect = fake_post
        game._request.side_effect = fake_req
        pickups = []

        with (
            patch('harness.mining.check_cut_liquids', AsyncMock()),
            patch('harness.mining.equip_pick', AsyncMock(return_value='iron_pickaxe')),
            patch('harness.mining.feet', AsyncMock(return_value=(-90, -54, -99))),
        ):
            asyncio.run(mine_ore_at(game, (-91, -54, -99), 'deepslate_diamond_ore', 'diamond', (-90, -54, -99), pickups, require_diamond_pick=True))
        self.assertIn([-91, -54, -99], moved_to, 'Must step onto solid ore pocket to collect missed diamond drop!')
        self.assertEqual(pickups[0]['diamond'], 1)


if __name__ == '__main__':
    unittest.main()
