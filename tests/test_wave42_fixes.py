import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from harness.hybrid_skills import HybridSkillExecutor
from harness.mine_diamonds import mine_diamonds_step
from harness.mine_iron import mine_iron
from harness.mining import cover_opening
from harness.runner import HarnessError


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.errors = []
        self.steps = []
        self.gained = {}
        self.meta = {}

    def inventory(self):
        return self.obs.setdefault('inventory', {})


class Wave42FixesTest(unittest.TestCase):
    # --- W42-1A: mine_iron catches liquid_at_cut on iron_exposed & rotates away ---
    def test_w42_1a_mine_iron_rotates_away_from_liquid_backed_exposed_ore(self):
        game = AsyncMock()
        game._request = AsyncMock(return_value={'pos': [68.4, 3.0, 8.5]})
        dirs_called = []

        async def fake_cut(g, direction, descending, n, **kw):
            dirs_called.append(direction)
            if direction == 'east':
                return 'east', {
                    'steps_completed': 0,
                    'stopped': 'iron_exposed',
                    'ore': 'iron_ore',
                    'ore_position': {'x': 69, 'y': 4, 'z': 8},
                    'protected_landing': {'x': 69, 'y': 3, 'z': 8},
                }
            return direction, {
                'steps_completed': 1,
                'stopped': 'iron_exposed',
                'ore': 'iron_ore',
                'ore_position': {'x': 68, 'y': 4, 'z': 7},
                'protected_landing': {'x': 68, 'y': 3, 'z': 7},
            }

        async def fake_mine_at(g, pos, ore, stand, pickups, **kw):
            if tuple(pos) == (69, 4, 8):
                raise HarnessError('liquid_at_cut', 'liquid_at_cut at [70, 4, 8]: water')
            pickups.append({'ore': ore, 'position': {'x': pos[0], 'y': pos[1], 'z': pos[2]}, 'raw_iron': 1})
            return False

        with (
            patch('harness.mine_iron.feet', AsyncMock(return_value=(68, 3, 8))),
            patch('harness.mine_iron.equip_pick', AsyncMock(return_value='iron_pickaxe')),
            patch('harness.mine_iron.scan_face', AsyncMock(return_value=[])),
            patch('harness.mine_iron.cut_section', side_effect=fake_cut),
            patch('harness.mine_iron.mine_at', side_effect=fake_mine_at),
        ):
            res = asyncio.run(mine_iron(game, {'target_y': 3, 'count': 1, 'direction': 'east', 'max_steps': 12}))
        self.assertEqual(res['raw_iron_mined'], 1)
        self.assertEqual(dirs_called[0], 'east')
        self.assertNotEqual(dirs_called[1], 'east', 'Must rotate away from liquid-backed east heading!')

    # --- W42-1A negative: mine_iron raises route_blocked when all 4 headings are liquid-backed ---
    def test_w42_1a_mine_iron_raises_route_blocked_if_all_4_headings_liquid_backed(self):
        game = AsyncMock()
        async def fake_cut(g, direction, descending, n, **kw):
            return direction, {
                'steps_completed': 0,
                'stopped': 'iron_exposed',
                'ore': 'iron_ore',
                'ore_position': {'x': 69, 'y': 4, 'z': 8},
                'protected_landing': {'x': 69, 'y': 3, 'z': 8},
            }
        async def fake_mine_at(*a, **kw):
            raise HarnessError('liquid_at_cut', 'water behind ore')

        with (
            patch('harness.mine_iron.feet', AsyncMock(return_value=(68, 3, 8))),
            patch('harness.mine_iron.equip_pick', AsyncMock(return_value='iron_pickaxe')),
            patch('harness.mine_iron.scan_face', AsyncMock(return_value=[])),
            patch('harness.mine_iron.cut_section', side_effect=fake_cut),
            patch('harness.mine_iron.mine_at', side_effect=fake_mine_at),
        ):
            with self.assertRaises(HarnessError) as cm:
                asyncio.run(mine_iron(game, {'target_y': 3, 'count': 1, 'direction': 'east', 'max_steps': 12}))
        self.assertEqual(cm.exception.code, 'route_blocked')

    # --- W42-1A mirror: mine_diamonds_step rotates away from liquid-backed exposed diamond ---
    def test_w42_1a_mine_diamonds_rotates_away_from_liquid_backed_exposed_ore(self):
        game = AsyncMock()
        dirs_called = []

        async def fake_cut(g, direction, descending, n, **kw):
            dirs_called.append(direction)
            if direction == 'north':
                return 'north', {
                    'steps_completed': 0,
                    'stopped': 'ore_exposed',
                    'ore': 'deepslate_diamond_ore',
                    'ore_position': {'x': 0, 'y': -54, 'z': -1},
                    'protected_landing': {'x': 0, 'y': -54, 'z': -1},
                }
            return direction, {
                'steps_completed': 1,
                'stopped': 'ore_exposed',
                'ore': 'deepslate_diamond_ore',
                'ore_position': {'x': 1, 'y': -54, 'z': 0},
                'protected_landing': {'x': 1, 'y': -54, 'z': 0},
            }

        async def fake_mine_ore(g, pos, ore, drop, stand, pickups, **kw):
            if tuple(pos) == (0, -54, -1):
                raise HarnessError('liquid_at_cut', 'lava behind diamond')
            pickups.append({'ore': ore, 'position': {'x': pos[0], 'y': pos[1], 'z': pos[2]}, 'diamond': 1})
            return False

        diamond_cnt = [0]
        async def fake_dcount(g):
            return diamond_cnt[0]

        async def fake_mine_ore_wrap(g, pos, ore, drop, stand, pickups, **kw):
            res = await fake_mine_ore(g, pos, ore, drop, stand, pickups, **kw)
            diamond_cnt[0] += 1
            return res

        with (
            patch('harness.mine_diamonds.feet', AsyncMock(side_effect=[(0, -54, 0), (0, -54, 0), (0, -54, 0), (1, -54, 0)])),
            patch('harness.mine_diamonds.equip_pick', AsyncMock(return_value='iron_pickaxe')),
            patch('harness.mine_diamonds.equip_tunnel_pick', AsyncMock(return_value='iron_pickaxe')),
            patch('harness.mine_diamonds._diamond_count', side_effect=fake_dcount),
            patch('harness.mine_diamonds.scan_diamond_face', AsyncMock(return_value=[])),
            patch('harness.mine_diamonds.cut_section', side_effect=fake_cut),
            patch('harness.mine_diamonds.mine_ore_at', side_effect=fake_mine_ore_wrap),
        ):
            res = asyncio.run(mine_diamonds_step(game, {'target_y': -54, 'target_diamonds': 1, 'direction': 'north', 'max_steps': 8}))
        self.assertEqual(res['diamonds_mined'], 1)
        self.assertEqual(dirs_called[0], 'north')
        self.assertNotEqual(dirs_called[1], 'north')

    # --- W42-1B: _run_smelt_iron_gear relocates when mine_iron fails with liquid_at_cut ---
    def test_w42_1b_smelt_iron_gear_relocates_on_liquid_at_cut(self):
        ctx = _FakeCtx({
            'position': {'x': 68.4, 'y': 3.0, 'z': 8.5},
            'health': 20.0,
            'food': 20,
            'inventory': {
                'iron_ingot': 2, 'diamond_pickaxe': 1, 'stone_pickaxe': 1,
                'coal': 8, 'cobblestone': 32, 'crafting_table': 1, 'furnace': 1, 'stick': 4,
            },
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        mine_calls = [0]
        solid_fallbacks = [0]

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_iron':
                mine_calls[0] += 1
                if mine_calls[0] == 1:
                    return False, {'code': 'liquid_at_cut', 'message': 'liquid_at_cut at [70, 4, 8]: water'}, {}
                c.obs['inventory']['raw_iron'] = 2
                return True, {'raw_iron_mined': 2}, {}
            if tool == 'smelt':
                c.obs['inventory']['raw_iron'] = 0
                c.obs['inventory']['iron_ingot'] = c.obs['inventory'].get('iron_ingot', 0) + 2
                return True, {}, {}
            if tool in ('find_blocks', 'navigate_1321'):
                return False, {'code': 'path_not_found'}, {}
            return True, {}, {}

        async def fake_solid_fallback(c, max_steps=7):
            solid_fallbacks[0] += 1
            c.obs['position'] = {'x': 62.0, 'y': 3.0, 'z': 8.5}
            return True

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._escape_water_to_dry_ground = AsyncMock(return_value=False)
        ex._step_into_solid_rock_fallback = fake_solid_fallback
        ex._sync_bucket_state = AsyncMock(return_value={'hot_stuff': False})
        ex._try_grab_one_gravel = AsyncMock(return_value=False)
        ex._collect_dry_ore = AsyncMock(return_value=0)
        ex._safe_craft = AsyncMock(return_value=(True, {}))
        ex._place_station = AsyncMock(return_value={'x': 62, 'y': 3, 'z': 9})

        ok, meta = asyncio.run(ex._run_smelt_iron_gear(ctx, {'target_ingots': 3, 'keep_ingots': 3}))
        self.assertGreaterEqual(solid_fallbacks[0], 1, 'Must relocate into solid rock on liquid_at_cut!')
        self.assertGreaterEqual(mine_calls[0], 2, 'Must retry mine_iron after relocating away from liquid_at_cut!')

    # --- W42-2: cover_opening refuses deep cavern drop (>=2 air below) even with 64 cobble ---
    def test_w42_2_cover_opening_refuses_deep_cavern_drop_even_with_many_blocks(self):
        class _CavernGame:
            def __init__(self):
                self.placed = []
            async def _request(self, method, path):
                return {'items': [{'name': 'cobblestone', 'count': 64}]}
            async def _post(self, path, **kw):
                if path == '/get_block':
                    pos = tuple(kw['pos'])
                    if pos == (0, -6, 0):  # y-2 is air (deep cavern drop!)
                        return {'name': 'air'}
                    return {'name': 'stone'}
                if path == '/place':
                    self.placed.append(kw)
                    return {'ok': True}
                return {}

        g = _CavernGame()
        with self.assertRaises(HarnessError) as cm:
            asyncio.run(cover_opening(g, 0, -4, 0, 'north', False, {-5: 'air', -4: 'air', -3: 'air', -2: 'stone'}))
        self.assertEqual(cm.exception.code, 'unsupported_floor')
        self.assertEqual(g.placed, [], 'Must NOT bridge out into a deep cavern chasm!')

    # --- W42-2 negative/boundary: 1-block floor dip (y-2 is stone) IS allowed when cover >= 12 ---
    def test_w42_2_cover_opening_allows_1block_dip_with_sufficient_blocks(self):
        class _DipGame:
            def __init__(self):
                self.placed = []
                self.blocks = {(0, -5, 0): 'air', (0, -6, 0): 'stone'}
            async def _request(self, method, path):
                if path == '/inventory':
                    return {'items': [{'name': 'cobblestone', 'count': 20}]}
                return {'pos': [0.5, -4.0, 1.5], 'on_ground': True}
            async def _post(self, path, **kw):
                if path == '/get_block':
                    pos = tuple(kw['pos'])
                    return {'name': self.blocks.get(pos, 'stone')}
                if path == '/place':
                    pos = tuple(kw['pos'])
                    self.blocks[pos] = kw['item']
                    self.placed.append(pos)
                    return {'ok': True}
                return {}

        g = _DipGame()
        asyncio.run(cover_opening(g, 0, -4, 0, 'north', False, {-5: 'air', -4: 'air', -3: 'air', -2: 'stone'}))
        self.assertIn((0, -5, 0), g.placed, '1-block floor dip with >=12 cobble must be filled cleanly!')

    # --- W42-3A: _run_mine_diamond_boots recovers from unsupported_landing on surface ---
    def test_w42_3a_mine_diamond_boots_recovers_from_unsupported_landing_on_surface(self):
        ctx = _FakeCtx({
            'position': {'x': 10.5, 'y': 60.0, 'z': 10.5},
            'health': 20.0,
            'food': 20,
            'inventory': {'iron_pickaxe': 2, 'stone_pickaxe': 1, 'cobblestone': 32, 'crafting_table': 1, 'stick': 4},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        step_calls = [0]
        nav_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_diamonds_step':
                step_calls[0] += 1
                if step_calls[0] == 1:
                    return False, {'code': 'unsupported_landing', 'message': 'unsupported_landing at [10, 60, 10]'}, {}
                c.obs['inventory']['diamond'] = 4
                return True, {'mining': {'diamonds_mined': 4, 'position': {'x': 16, 'y': -54, 'z': 10}}}, {}
            if tool == 'navigate_1321':
                nav_calls.append(args.get('position'))
                p = args.get('position') or {}
                c.obs['position'] = {'x': float(p.get('x', 16)), 'y': 62.0, 'z': float(p.get('z', 10))}
                return True, {}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._escape_water_to_dry_ground = AsyncMock(return_value=False)
        ex._safe_craft = AsyncMock(return_value=(True, {}))
        ex._ensure_crafting_table = AsyncMock(return_value=True)
        ex._reclaim_nearby_crafting_table = AsyncMock(return_value=False)

        ok, meta = asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_diamonds': 4}))
        self.assertGreaterEqual(step_calls[0], 2, 'Must NOT abort after 1st unsupported_landing!')
        self.assertTrue(nav_calls, 'Must step inland via navigate_1321 on surface unsupported_landing!')

    # --- W42-3B: _climb_out_of_pit_with_blocks escapes Y=55 pit bare-handed using dirt ---
    def test_w42_3b_climb_out_of_pit_with_blocks_escapes_y55_barehanded(self):
        ctx = _FakeCtx({
            'position': {'x': 7.3, 'y': 55.0, 'z': 3.5},
            'health': 20.0,
            'food': 20,
            'submerged': False,
            'inventory': {'dirt': 87, 'gravel': 7},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        placed = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                pos = args['position']
                # Floor below current y is solid dirt, everything at/above current y is open air!
                cur_y = int(c.obs['position']['y'])
                if pos['y'] < cur_y:
                    return True, {'name': 'dirt'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'place_block':
                placed.append((args['item'], args['reference_position'], args['face']))
                c.obs['inventory']['dirt'] -= 1
                return True, {}, {}
            if tool == 'navigate_1321':
                p = args['position']
                c.obs['position'] = {'x': float(p['x']) + 0.5, 'y': float(p['y']), 'z': float(p['z']) + 0.5}
                return True, {}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)

        climbed = asyncio.run(ex._climb_out_of_pit_with_blocks(ctx, target_y=64.0, max_steps=10))
        self.assertEqual(climbed, 9, f'Expected to climb 9 blocks from Y=55 to Y=64, got {climbed}')
        self.assertGreaterEqual(ctx.obs['position']['y'], 64.0)
        self.assertGreaterEqual(len(placed), 9)


if __name__ == '__main__':
    unittest.main()
