"""Comprehensive positive + negative regression tests for Wave-41 harness fixes:
- W41-1A: _clear_path_and_pickup_obsidian clears safe headroom rock blocking obsidian drops (fixes w04 leaving 12 obsidian 1.8m away),
          while NEVER digging rock adjacent to lava!
- W41-1B: Water reclaim strictly queries level=0 sources instead of clicking 5 flowing water cells while drifting into lava (fixes w04 death)
- W41-1C: _try_acquire_local_water accepts dy=+3 within dist<=4.5m while still blacklisting failed coords on 1st miss
- W41-2:  _dig_1x1_safe_pit strictly enforces Manhattan D=1 (never D=2,3 shallow raycast clip!) & _safely_dump_lava emergency-rescoops foot-level spill (fixes w02 death)
- W41-3:  cover_opening refuses open-air cavern crossing when cover<8; _ensure_cover_blocks prefers stone_pickaxe over wooden_pickaxe;
          mine_diamond_boots carves into solid rock (0 cover blocks needed) / backtracks to _last_solid_anchor on stagnant_descent (fixes w01/w03 40m stalls)
- W41-4:  already_owned diamond_boots returns actionable diamond_pickaxe note; runner underground_unstuck_alert present
"""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from harness.hybrid_skills import HybridSkillExecutor
from harness.mining import cover_opening
from harness.nether_portal import NetherPortalBuilder
from harness.runner import HarnessError


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.initial_inv = dict(obs.get('inventory') or {})
        self.steps = []
        self.errors = []
        self.seq = 0
        self.call_id = 'test-w41'
        self.frame = None

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


class TestWave41Fixes(unittest.TestCase):
    # --- W41-1A Positive: clears safe headroom granite and picks up 12 obsidian ---
    def test_w41_1a_obsidian_pickup_clears_safe_headroom_granite_and_collects_drops(self):
        ctx = _FakeCtx({
            'position': {'x': 172.4, 'y': 40.0, 'z': -112.5},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 0},
            'nearby_entities': [
                {'id': 5145, 'type': 'other', 'name': 'item', 'item': 'obsidianx12', 'position': {'x': 173.9, 'y': 39.0, 'z': -112.9}},
            ],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        dug_cells = []
        ceiling_cleared = [False]

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if tup == (173, 41, -113) and not ceiling_cleared[0]:
                    return True, {'name': 'granite'}, {}
                if p['y'] <= 38:
                    return True, {'name': 'granite'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'dig_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                dug_cells.append(tup)
                if tup == (173, 41, -113):
                    ceiling_cleared[0] = True
                return True, {'dug': 'granite'}, {}
            if tool == 'navigate_1321':
                if not ceiling_cleared[0]:
                    return False, {'code': 'path_not_found'}, {}
                # Once ceiling lip cleared, bot walks over and collects all 12 obsidian!
                ctx.obs['inventory']['obsidian'] = 12
                ctx.obs['nearby_entities'] = []
                return True, {'pos': [173.5, 39.0, -112.9]}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        npb = NetherPortalBuilder(ex, ctx)
        got = asyncio.run(npb._clear_path_and_pickup_obsidian(10, max_dist=6.0))
        self.assertIn((173, 41, -113), dug_cells, f'Must clear blocking headroom granite! dug={dug_cells}')
        self.assertEqual(got, 12)
        self.assertEqual(ctx.inventory().get('obsidian'), 12)

    # --- W41-1A Negative: NEVER digs headroom granite adjacent to lava ---
    def test_w41_1a_negative_never_digs_headroom_adjacent_to_lava(self):
        ctx = _FakeCtx({
            'position': {'x': 172.4, 'y': 40.0, 'z': -112.5},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 0},
            'nearby_entities': [
                {'id': 5145, 'type': 'other', 'name': 'item', 'item': 'obsidianx3', 'position': {'x': 173.9, 'y': 39.0, 'z': -112.9}},
            ],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        dug_cells = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if tup == (173, 42, -113):
                    return True, {'name': 'lava'}, {}  # lava directly above granite!
                if tup == (173, 41, -113):
                    return True, {'name': 'granite'}, {}
                if p['y'] <= 38:
                    return True, {'name': 'granite'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'dig_block':
                dug_cells.append(args['position'])
                return True, {'dug': 'granite'}, {}
            if tool == 'navigate_1321':
                return False, {'code': 'path_not_found'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        npb = NetherPortalBuilder(ex, ctx)
        asyncio.run(npb._clear_path_and_pickup_obsidian(10, max_dist=6.0))
        self.assertEqual(dug_cells, [], f'Must NEVER dig rock adjacent to lava! dug={dug_cells}')

    # --- W41-1B: Water reclaim strictly clicks level=0 source, NEVER clicks flowing water (level>0)! ---
    def test_w41_1b_water_reclaim_skips_flowing_water_and_picks_level0_source(self):
        ctx = _FakeCtx({
            'position': {'x': 176.4, 'y': 40.0, 'z': -112.5},
            'health': 20.0,
            'in_water': False,
            'submerged': False,
            'inventory': {'water_bucket': 1, 'diamond_pickaxe': 1, 'obsidian': 0},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex._pickup_valuable_drops = AsyncMock(return_value=0)
        ex._stepwise_move = AsyncMock(return_value=True)
        ex.game = type('_G', (), {'wait_action': AsyncMock(return_value=None)})()
        bucket_clicks = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                blk = args.get('block')
                if blk == 'water':
                    return True, [
                        {'position': {'x': 177, 'y': 40, 'z': -115}, 'properties': {'level': 3}},  # flowing -> SKIP!
                        {'position': {'x': 176, 'y': 41, 'z': -113}, 'properties': {'level': 0}},  # source -> SCOOP!
                    ], {}
                return True, [], {}
            if tool == 'inspect_block':
                p = args['position']
                if (p['x'], p['y'], p['z']) == (177, 40, -115):
                    return True, {'name': 'air'}, {}
                if (p['x'], p['y'], p['z']) == (177, 39, -115):
                    return True, {'name': 'stone'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'interact_with_item':
                if args.get('item') == 'water_bucket':
                    ctx.obs['inventory']['water_bucket'] = 0
                    ctx.obs['inventory']['bucket'] = 1
                    return True, {'changed': True}, {}
                if args.get('item') == 'bucket':
                    p = args['position']
                    bucket_clicks.append((p['x'], p['y'], p['z']))
                    if (p['x'], p['y'], p['z']) == (176, 41, -113):
                        ctx.obs['inventory']['bucket'] = 0
                        ctx.obs['inventory']['water_bucket'] = 1
                        return True, {'changed': True}, {}
                    return True, {'changed': False}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        npb = NetherPortalBuilder(ex, ctx)
        npb._find_lava_pool = AsyncMock(return_value=[{'position': {'x': 177, 'y': 39, 'z': -116}}])
        npb._select_lava_casting_bank = AsyncMock(return_value={
            'stand': (176, 40, -113), 'pour': (177, 40, -115), 'bank': (177, 39, -115), 'lava': (177, 39, -116),
        })
        npb._mine_safe_obsidian_nearby = AsyncMock(return_value=0)
        # Only run 1 cycle (set obsidian=10 after 1st reclaim via side-effect)
        orig_clear = npb._clear_path_and_pickup_obsidian
        async def fake_clear(target, **kw):
            ctx.obs['inventory']['obsidian'] = 10
            return 10
        npb._clear_path_and_pickup_obsidian = fake_clear
        ok, meta = asyncio.run(npb._collect_obsidian(10, max_segments=1, get_hot_stuff=False))
        self.assertTrue(ok)
        self.assertTrue(meta['water_recovered'])
        # Attempt 0 tries pour (177,40,-115); Attempt 1 MUST click level=0 source (176,41,-113), NOT flowing neighbors!
        self.assertEqual(bucket_clicks, [(177, 40, -115), (176, 41, -113)], f'Unexpected clicks={bucket_clicks}')

    # --- W41-1C: _try_acquire_local_water accepts dy=+3 within dist<=4.5m and blacklists on 1st miss ---
    def test_w41_1c_local_water_allows_dy3_within_4_5m_and_blacklists(self):
        ctx = _FakeCtx({
            'position': {'x': 108.5, 'y': 13.0, 'z': -112.5},
            'health': 20.0,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        ex._try_scoop_water_bucket = AsyncMock(return_value=False)
        ex._try_melt_ice_for_water = AsyncMock(return_value=False)
        ex._recover_cached_water_pit = AsyncMock(return_value=False)
        interacted = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [
                    {'position': {'x': 108, 'y': 16, 'z': -113}},  # dy=+3, dist=3.1 -> TRY ONCE!
                    {'position': {'x': 108, 'y': 17, 'z': -113}},  # dy=+4 -> SKIP!
                ], {}
            if tool == 'inspect_block':
                return True, {'name': 'air'}, {}
            if tool == 'interact_with_item':
                interacted.append(args['position'])
                return True, {'changed': False}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        npb = NetherPortalBuilder(ex, ctx)
        asyncio.run(npb._try_acquire_local_water())
        asyncio.run(npb._try_acquire_local_water())  # 2nd call MUST NOT retry blacklisted coord!
        self.assertEqual(interacted, [{'x': 108, 'y': 16, 'z': -113}])

    # --- W41-2 Positive: _dig_1x1_safe_pit strictly digs D=1, NEVER D=2 or D=3 ---
    def test_w41_2_dig_1x1_safe_pit_strictly_distance_1_never_d2_or_d3(self):
        # Tunnel running north along x=-26: solid deepslate floor everywhere at y=-55;
        # side walls at (-27, -54, -12) and (-25, -54, -12) are solid; north (-26, -54, -13) is air!
        ctx = _FakeCtx({
            'position': {'x': -26.4, 'y': -54.0, 'z': -12.5},
            'health': 20.0,
            'inventory': {'lava_bucket': 1, 'stone_pickaxe': 2, 'wooden_pickaxe': 1},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        dug = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                p = args['position']
                # Tunnel air along x=-26, y in (-54,-53)
                if p['x'] == -26 and p['y'] in (-54, -53):
                    return True, {'name': 'air'}, {}
                return True, {'name': 'deepslate'}, {}
            if tool == 'dig_block':
                dug.append((args['position'], args.get('tool')))
                return True, {'dug': 'deepslate'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        pit = asyncio.run(ex._dig_1x1_safe_pit(ctx))
        self.assertIsNotNone(pit)
        manhattan = abs(pit['x'] - (-27)) + abs(pit['z'] - (-13))
        self.assertEqual(manhattan, 1, f'Pit MUST be strictly Manhattan D=1 (never D=2,3!), got pit={pit}')
        self.assertEqual(pit['y'], -55)
        self.assertEqual(dug[0][1], 'stone_pickaxe', 'Must prefer stone_pickaxe over wooden_pickaxe!')

    # --- W41-2 Negative: _safely_dump_lava emergency-rescoops accidental foot-level lava spill ---
    def test_w41_2_safely_dump_lava_rescoops_foot_level_spill(self):
        ctx = _FakeCtx({
            'position': {'x': -26.4, 'y': -54.0, 'z': -12.5},
            'health': 20.0,
            'inventory': {'lava_bucket': 1, 'stone_pickaxe': 2},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        ex._dig_1x1_safe_pit = AsyncMock(return_value={'x': -26, 'y': -55, 'z': -14})
        interactions = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'interact_with_item':
                interactions.append((args.get('item'), args.get('position')))
                if args.get('item') == 'lava_bucket':
                    ctx.obs['inventory']['lava_bucket'] = 0
                    ctx.obs['inventory']['bucket'] = 1
                elif args.get('item') == 'bucket':
                    ctx.obs['inventory']['bucket'] = 0
                    ctx.obs['inventory']['lava_bucket'] = 1
                return True, {'changed': True}, {}
            if tool == 'inspect_block':
                p = args['position']
                # Simulate accidental spill onto foot level y=-54!
                if p['y'] == -54 and p['x'] == -26 and p['z'] == -14:
                    return True, {'name': 'lava'}, {}
                return True, {'name': 'deepslate'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ok = asyncio.run(ex._safely_dump_lava(ctx))
        self.assertFalse(ok, 'Must report False after emergency re-scooping foot-level spill!')
        self.assertEqual(ctx.inventory().get('lava_bucket'), 1, 'Must have re-scooped spilled lava back into bucket!')
        self.assertEqual([it for it, _ in interactions], ['lava_bucket', 'bucket'])

    # --- W41-3: cover_opening refuses open-air cavern crossing when cover < 8 ---
    def test_w41_3_cover_opening_refuses_open_air_when_cover_lt_8(self):
        class _FakeGame:
            def __init__(self, cobble):
                self.cobble = cobble
                self.placed = []
            async def _request(self, method, path):
                return {'items': [{'name': 'cobblestone', 'count': self.cobble}]}
            async def _post(self, path, **kw):
                if path == '/get_block':
                    return {'name': 'stone'}
                if path == '/place':
                    self.placed.append(kw)
                    return {'ok': True}
                return {}

        g = _FakeGame(cobble=5)
        # column[y-1] is air (stepping out over open cavern!) -> must raise no_building_blocks BEFORE placing!
        with self.assertRaises(HarnessError) as cm:
            asyncio.run(cover_opening(g, 0, 6, 0, 'north', False, {5: 'air', 6: 'air', 7: 'air', 8: 'stone'}))
        self.assertEqual(cm.exception.code, 'no_building_blocks')
        self.assertEqual(g.placed, [], 'Must NOT place any block mid-air when cover < 8!')

    # --- W41-3: _ensure_cover_blocks prefers stone_pickaxe (or spare iron_pickaxe) over wooden_pickaxe ---
    def test_w41_3_ensure_cover_blocks_prefers_stone_or_spare_iron_pick(self):
        ctx = _FakeCtx({
            'position': {'x': 0.5, 'y': 10.0, 'z': 0.5},
            'health': 20.0,
            'inventory': {'wooden_pickaxe': 1, 'stone_pickaxe': 2, 'iron_pickaxe': 1},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        tools_used = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'stone'}, {}
            if tool == 'dig_block':
                tools_used.append(args.get('tool'))
                ctx.obs['inventory']['cobblestone'] = ctx.obs['inventory'].get('cobblestone', 0) + 12
                return True, {'dug': 'stone'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ok = asyncio.run(ex._ensure_cover_blocks(ctx, min_blocks=12))
        self.assertTrue(ok)
        self.assertEqual(tools_used, ['stone_pickaxe'], f'Must use stone_pickaxe over wooden_pickaxe, got {tools_used}')

    # --- W41-3: stagnant_descent carves directly into solid rock (0 cover blocks needed!) ---
    def test_w41_3_stagnant_descent_carves_solid_rock_with_zero_cover_blocks(self):
        ctx = _FakeCtx({
            'position': {'x': -52.5, 'y': -39.0, 'z': -59.5},
            'health': 20.0,
            'food': 20,
            'inventory': {'stone_pickaxe': 2, 'iron_pickaxe': 2, 'crafting_table': 1, 'stick': 8},  # cov=0!
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        carved = []
        step_calls = [0]

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_diamonds_step':
                step_calls[0] += 1
                if step_calls[0] == 1:
                    return False, {'code': 'stagnant_descent', 'message': 'All fresh horizontal bypass headings blocked'}, {}
                ctx.obs['inventory']['diamond'] = 4
                return True, {'mining': {'diamonds_mined': 4, 'position': {'x': -53, 'y': -40, 'z': -60}}}, {}
            if tool == 'dig_tunnel':
                return False, {'code': 'no_building_blocks', 'message': 'No dirt or stone remains'}, {}
            if tool == 'find_blocks':
                return True, [], {}
            if tool == 'inspect_block':
                p = args['position']
                # Ceiling at y>=-37 is lava (blocks climbing up!), while North (-53, -40..-38, -61) is solid deepslate!
                if p['y'] >= -37:
                    return True, {'name': 'lava'}, {}
                if p['x'] == -53 and p['z'] == -61 and p['y'] in (-40, -39, -38):
                    return True, {'name': 'deepslate'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'dig_block':
                carved.append(args['position'])
                ctx.obs['inventory']['cobbled_deepslate'] = ctx.obs['inventory'].get('cobbled_deepslate', 0) + 1
                return True, {'dug': 'deepslate'}, {}
            if tool == 'navigate_1321':
                p = args['position']
                ctx.obs['position'] = {'x': p['x'] + 0.5, 'y': float(p['y']), 'z': p['z'] + 0.5}
                return True, {'pos': [p['x'] + 0.5, p['y'], p['z'] + 0.5]}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._ensure_cover_blocks = AsyncMock(return_value=False)
        ex._safe_auto_eat = AsyncMock(return_value=False)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex._maintain_and_place_torch = AsyncMock(return_value=False)
        ex._safe_craft = AsyncMock(return_value=(True, {}))
        ex._reclaim_nearby_crafting_table = AsyncMock(return_value=True)
        asyncio.run(ex._run_mine_diamond_boots(ctx, {'max_segments': 2, 'craft_diamond_pickaxe': False}))
        self.assertGreaterEqual(len(carved), 2, f'Expected direct solid-rock carve with cov=0, got {carved}')
        self.assertGreaterEqual(step_calls[0], 2, 'Expected retry after carving into solid rock!')

    # --- W41-4: already_owned boots returns clear note guiding craft_diamond_pickaxe=true ---
    def test_w41_4_already_owned_boots_returns_actionable_pickaxe_note(self):
        ctx = _FakeCtx({
            'position': {'x': -5.5, 'y': -9.0, 'z': 8.4},
            'health': 20.0,
            'inventory': {'iron_pickaxe': 2},
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        ex._craft_and_equip_diamond_boots = AsyncMock(return_value=True)
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ok, meta = asyncio.run(ex._run_mine_diamond_boots(ctx, {'craft_diamond_pickaxe': False}))
        self.assertTrue(ok)
        self.assertTrue(meta.get('already_owned'))
        self.assertIn('craft_diamond_pickaxe=true', meta.get('note', ''))


if __name__ == '__main__':
    unittest.main()
