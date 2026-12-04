"""Comprehensive regression tests for Wave-40 harness fixes (reproducing 2026-12-04 4-world A/B audit bugs):
- P0-1: _ensure_cover_blocks breaks quickly on repeated unsafe_route failures (fixes w03 39m 520x dig_block stall)
        & _run_mine_diamond_boots hoists cover refill and enforces wall-clock budget / stagnant_cell_streak
- P0-2: Wave-35C suffocation rescue passes ignore_suffocation_hurt=True and clears stacked falling gravel (fixes w01 death)
        & game_tools.py strips/forwards ignore_suffocation_hurt cleanly
- P0-3: _quarry_for_stone uses hand on dirt, upgrades to stone_pickaxe at cobble>=3, stops immediately if pickaxe breaks
        (fixes w01 12m bare-hand stone loop), and strictly enforces stone_age 210s wall-clock deadline
- P0-4: _sync_bucket_state dumps lava back into pool when sole bucket has no water nearby;
        nether_portal Wave-37A skips & blacklists unreachable/high-ceiling water (fixes w01 322s 35x loop);
        _ascend_staircase_steps refuses multi-step open-cavern skybridges & _run_escape_and_heal forbids underground 2D navigate (fixes w02 fall)
- P0-5: _run_smelt_iron_gear respects 300s cap, prepares 2x stone_pickaxe, keeps 10m blocked_landings separation
- P1-1: gather_wood blacklists deep-water log types/patches after unsafe_route; _safe_craft places table proactively
- P1-2: equip_tunnel_pick uses iron_pickaxe on deepslate (Y<=0) when holding >=2 iron_pickaxe, falls back to stone_pickaxe on last iron pick
- P1-3: _run_mine_diamond_boots allows mining when close hostile is strictly behind a 2-block solid wall AND steers STRICTLY away (never breaches wall!),
        while STILL aborting cleanly when spider is exposed (half-wall/open) OR when creeper is <=4.5m behind wall
- P1-5: _maintain_and_place_torch treats "still torch"/"still wall_torch" as placed instead of burning all 4 torches
- Context/Runner: post-death factual gear-loss alert injected by run_harness when global_progress.completed has historical milestones
        but live inventory has 0 iron/diamond picks
"""
import asyncio
import copy
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from harness import game_tools
from harness.hybrid_skills import HybridSkillExecutor, _SkillCancelled
from harness.mining import equip_tunnel_pick
from harness.nether_portal import NetherPortalBuilder
from harness.runner import HarnessOptions, HarnessState, Mode, ModeOptions, run_harness


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.initial_inv = dict(obs.get('inventory') or {})
        self.steps = []
        self.errors = []
        self.seq = 0
        self.call_id = 'test-w40'
        self.frame = None

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


class TestWave40Fixes(unittest.TestCase):
    # --- P0-1: _ensure_cover_blocks must stop after 4 consecutive unsafe_route fails ---
    def test_p0_1_ensure_cover_blocks_stops_on_unsafe_route_streak(self):
        ctx = _FakeCtx({
            'position': {'x': -20.5, 'y': 6.0, 'z': -75.4},
            'health': 20.0,
            'inventory': {'iron_pickaxe': 3, 'stone_pickaxe': 2},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        dig_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'stone'}, {}
            if tool == 'find_blocks':
                return True, [{'position': {'x': -20 + i, 'y': 6, 'z': -75}} for i in range(1, 24)], {}
            if tool == 'dig_block':
                dig_calls.append(args)
                return False, {'code': 'unsafe_route', 'message': 'Unsafe route: deep water and lava.'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ok = asyncio.run(ex._ensure_cover_blocks(ctx, min_blocks=24))
        self.assertFalse(ok)
        self.assertLessEqual(len(dig_calls), 4, f'Expected fail_streak<=4 stop, got {len(dig_calls)} dig calls!')

    # --- P0-2: game_tools forwards ignore_suffocation_hurt & Wave-35C clears stacked gravel ---
    def test_p0_2_game_tools_forwards_ignore_suffocation_hurt(self):
        posted = []

        class _FakeGame:
            async def _post(self, path, **kwargs):
                posted.append((path, kwargs))
                return {'dug': 'gravel', 'gained': {}}

        asyncio.run(game_tools.execute(
            _FakeGame(), 'dig_block',
            {'position': {'x': 120, 'y': 46, 'z': -339}, 'collect': False, 'ignore_suffocation_hurt': True, 'tool': 'hand'},
        ))
        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0][0], '/dig')
        self.assertTrue(posted[0][1].get('ignore_suffocation_hurt'))
        self.assertEqual(posted[0][1].get('tool'), 'hand')

    def test_p0_2_wave35c_suffocation_rescue_passes_ignore_hurt_and_clears_stacked_gravel(self):
        ex = HybridSkillExecutor(base_execute=None, game=None)
        obs = {
            'position': {'x': 120.5, 'y': 45.0, 'z': -338.4},
            'health': 18.0,
            'oxygen': 20,
            'in_water': False,
            'submerged': False,
            'inventory': {'diamond_pickaxe': 1},
            'nearby_entities': [],
        }
        gravel_layers = [2]
        dig_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'gravel' if gravel_layers[0] > 0 else 'air'}, {}
            if tool == 'dig_block':
                dig_calls.append(dict(args))
                gravel_layers[0] -= 1
                return True, {'dug': 'gravel'}, {}
            return True, {}, {}

        async def fake_portal(c, args):
            raise _SkillCancelled({'error': {'code': 'interrupted', 'message': 'stopped because of hurt', 'details': {'cause': 'hurt'}}})

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)
        ex._safe_auto_eat = AsyncMock(return_value=False)
        ex._run_build_nether_portal = fake_portal
        res = asyncio.run(ex._execute_skill({'id': 'c1'}, 'skill_build_nether_portal', {}))
        self.assertEqual(res['status'], 'cancelled')
        self.assertEqual(len(dig_calls), 2, f'Must clear 2 stacked gravel layers, got {dig_calls}')
        for d in dig_calls:
            self.assertTrue(d.get('ignore_suffocation_hurt'))
            self.assertEqual(d.get('tool'), 'hand')

    # --- P0-3: _quarry_for_stone uses hand on dirt, upgrades at cobble>=3, stops if pick breaks, respects deadline ---
    def test_p0_3_quarry_uses_hand_on_dirt_and_never_bare_hands_stone(self):
        ctx = _FakeCtx({
            'position': {'x': -20.5, 'y': 66.0, 'z': -81.5},
            'health': 20.0,
            'in_water': False,
            'submerged': False,
            'inventory': {'cobblestone': 1},  # NO pickaxe and NO wood!
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        digs = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                y = args['position']['y']
                return True, {'name': 'dirt' if y >= 66 else 'stone'}, {}
            if tool == 'dig_block':
                digs.append(dict(args))
                return True, {'dug': 'dirt'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        asyncio.run(ex._quarry_for_stone(ctx, 16))
        # Must dig dirt with tool='hand', and STOP immediately before digging stone with 0 pickaxes!
        self.assertTrue(len(digs) >= 1)
        for d in digs:
            self.assertEqual(d.get('tool'), 'hand')
            self.assertGreaterEqual(d['position']['y'], 66, 'Must NEVER bare-hand dig stone when holding 0 pickaxes!')

    def test_p0_3_quarry_upgrades_to_stone_pickaxe_at_3_cobble_and_respects_deadline(self):
        ctx = _FakeCtx({
            'position': {'x': 0.5, 'y': 66.0, 'z': 0.5},
            'health': 20.0,
            'in_water': False,
            'submerged': False,
            'inventory': {'wooden_pickaxe': 1, 'cobblestone': 3, 'stick': 4, 'crafting_table': 1},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        crafted = []

        async def fake_safe_craft(c, item, count=1):
            crafted.append(item)
            ctx.obs['inventory'][item] = ctx.obs['inventory'].get(item, 0) + count
            return True, {}

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'stone'}, {}
            if tool == 'dig_block':
                ctx.obs['inventory']['cobblestone'] += 1
                return True, {'dug': 'stone'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._safe_craft = fake_safe_craft
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._reclaim_nearby_crafting_table = AsyncMock(return_value=True)
        asyncio.run(ex._quarry_for_stone(ctx, 16, deadline=time.monotonic() + 30.0))
        self.assertIn('stone_pickaxe', crafted, 'Must upgrade wooden_pickaxe -> stone_pickaxe mid-quarry once cobble>=3!')

        # Expired deadline must exit immediately with 0 digs
        dig_count = 0

        async def count_substep(c, tool, args, record_step=True):
            nonlocal dig_count
            if tool == 'dig_block':
                dig_count += 1
            return True, {'name': 'stone'}, {}

        ex._substep = count_substep
        ctx.obs['inventory']['cobblestone'] = 0
        asyncio.run(ex._quarry_for_stone(ctx, 16, deadline=time.monotonic() - 1.0))
        self.assertEqual(dig_count, 0)

    # --- P0-4A: _sync_bucket_state dumps lava back when sole bucket has no water nearby ---
    def test_p0_4a_sync_bucket_dumps_lava_back_so_sole_bucket_stays_empty(self):
        ctx = _FakeCtx({
            'position': {'x': 111.5, 'y': -54.0, 'z': -216.5},
            'health': 20.0,
            'inventory': {'bucket': 1},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        dumped = []

        async def fake_find_liq(c, bname, **kw):
            return [{'x': 109, 'y': -55, 'z': -217}] if bname == 'lava' else []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'interact_with_item' and args.get('item') == 'bucket':
                ctx.obs['inventory']['bucket'] = 0
                ctx.obs['inventory']['lava_bucket'] = 1
                return True, {'changed': True}, {}
            return True, {}, {}

        async def fake_dump(c, pool_pos=None, avoid_water_pos=None):
            dumped.append(pool_pos)
            ctx.obs['inventory']['lava_bucket'] = 0
            ctx.obs['inventory']['bucket'] = 1
            return True

        ex._find_liquid_sources = fake_find_liq
        ex._approach_liquid_safely = AsyncMock(return_value=True)
        ex._safely_dump_lava = fake_dump
        ex._recover_cached_water_pit = AsyncMock(return_value=False)
        ex._safe_auto_eat = AsyncMock(return_value=False)
        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)

        res = asyncio.run(ex._sync_bucket_state(ctx, radius_lava=12, radius_water=20, allow_ice_melt=False))
        self.assertTrue(res['hot_stuff'])
        self.assertEqual(len(dumped), 1, 'Must dump lava back into pool so sole bucket stays empty!')
        self.assertEqual(ctx.inventory().get('bucket', 0), 1)
        self.assertEqual(ctx.inventory().get('lava_bucket', 0), 0)

    # --- P0-4B: nether_portal Wave-37A skips ceiling water (wy > py+2) and blacklists failed water coords ---
    def test_p0_4b_nether_portal_wave37a_blacklists_unscoopable_and_skips_ceiling_water(self):
        ctx = _FakeCtx({
            'position': {'x': 88.5, 'y': 17.0, 'z': -307.5},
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
                    {'position': {'x': 89, 'y': 21, 'z': -308}},  # ceiling wy=21 > py+3 (20) -> SKIP!
                    {'position': {'x': 89, 'y': 18, 'z': -308}},  # valid height, but scoop yields no water_bucket -> BLACKLIST!
                ], {}
            if tool == 'inspect_block':
                return True, {'name': 'air'}, {}
            if tool == 'interact_with_item':
                interacted.append(args['position'])
                return True, {'block': 'water'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        npb = NetherPortalBuilder(ex, ctx)
        asyncio.run(npb._try_acquire_local_water())
        asyncio.run(npb._try_acquire_local_water())  # 2nd call MUST NOT retry blacklisted coord!
        self.assertEqual(interacted, [{'x': 89, 'y': 18, 'z': -308}], f'Must skip ceiling water and blacklist after 1st miss, got {interacted}')

    # --- P0-4D: _ascend_staircase_steps refuses open cavern skybridge + _run_escape_and_heal forbids underground 2D navigate ---
    def test_p0_4d_no_open_cavern_skybridge_and_no_underground_2d_navigate_escape(self):
        ctx = _FakeCtx({
            'position': {'x': 4.5, 'y': 10.0, 'z': -49.5},
            'health': 20.0,
            'inventory': {'cobblestone': 32, 'diamond_pickaxe': 1, 'stone_sword': 1},
            'nearby_entities': [{'id': 1, 'name': 'skeleton', 'type': 'hostile', 'position': {'x': 6.0, 'y': -8.0, 'z': -55.0}}],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        placed = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'air'}, {}
            if tool == 'place_block':
                placed.append(args)
                return True, {}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        npb = NetherPortalBuilder(ex, ctx)
        climbed = asyncio.run(npb._ascend_staircase_steps('north', steps=6))
        self.assertEqual(climbed, 0, 'Must NOT bridge into open air cavern with hostile skeleton within 24m!')
        self.assertEqual(len(placed), 0)

        # Underground _run_escape_and_heal MUST NOT call _stepwise_move (bare 2D navigate)
        stepwise_called = []
        nav_args_seen = []

        async def fake_substep2(c, tool, args, record_step=True):
            if tool == 'navigate_1321':
                nav_args_seen.append(dict(args))
                return False, {'code': 'timeout'}, {}
            return True, {}, {}

        async def fake_stepwise(*a, **kw):
            stepwise_called.append((a, kw))
            return True

        ex._substep = fake_substep2
        ex._stepwise_move = fake_stepwise
        asyncio.run(ex._run_escape_and_heal(ctx, {'min_safe_distance': 16}))
        self.assertEqual(len(stepwise_called), 0, 'Underground escape_and_heal must NEVER fall back to bare 2D navigate!')
        self.assertTrue(nav_args_seen and 'y' in nav_args_seen[0]['position'], 'Underground escape must preserve Y coordinate!')

    # --- P1-2: equip_tunnel_pick uses iron_pickaxe on deepslate when >=2 iron_pickaxe, keeps last iron pick safe ---
    def test_p1_2_equip_tunnel_pick_fast_deepslate_only_with_spare_iron_pick(self):
        class _FakeGame:
            def __init__(self, inv):
                self.inv = inv
                self.equipped = []
            async def _request(self, method, path):
                return {'items': [{'name': k, 'count': v} for k, v in self.inv.items()]}
            async def _post(self, path, **kw):
                self.equipped.append(kw)
                return {'ok': True}

        g2 = _FakeGame({'stone_pickaxe': 2, 'iron_pickaxe': 2})
        self.assertEqual(asyncio.run(equip_tunnel_pick(g2, prefer_iron=True)), 'iron_pickaxe')
        self.assertEqual(asyncio.run(equip_tunnel_pick(g2, prefer_iron=False)), 'stone_pickaxe')

        g1 = _FakeGame({'stone_pickaxe': 2, 'iron_pickaxe': 1})
        self.assertEqual(asyncio.run(equip_tunnel_pick(g1, prefer_iron=True)), 'stone_pickaxe')

    # --- P1-3: Walled-off close spider allows diamond mining ONLY away from the wall (never breaches wall!) ---
    def test_p1_3_walled_off_spider_steers_strictly_away_never_breaches_wall(self):
        # Spider is north at z=-15.3 behind solid 2-high stone wall at (3, 5, -14) & (3, 6, -14)
        ctx = _FakeCtx({
            'position': {'x': 3.4, 'y': 5.0, 'z': -13.5},
            'health': 20.0,
            'food': 20,
            'inventory': {'iron_pickaxe': 2, 'cobblestone': 32, 'crafting_table': 1, 'stick': 8},
            'nearby_entities': [
                {'id': 9, 'name': 'spider', 'type': 'hostile', 'position': {'x': 3.3, 'y': 4.1, 'z': -15.3}},
            ],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        mined_dirs = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'stone'}, {}
            if tool == 'mine_diamonds_step':
                mined_dirs.append(args['direction'])
                ctx.obs['inventory']['diamond'] = 4
                return True, {'mining': {'diamonds_mined': 4, 'position': {'x': 3, 'y': 5, 'z': -10}}}, {}
            if tool == 'find_blocks':
                return True, [], {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._safe_auto_eat = AsyncMock(return_value=False)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex._maintain_and_place_torch = AsyncMock(return_value=False)
        ex._safe_craft = AsyncMock(return_value=(True, {}))
        ex._reclaim_nearby_crafting_table = AsyncMock(return_value=True)
        # Start with cur_dir='north' (pointing straight AT the spider!) -> MUST NOT dig north!
        ex._diamond_heading_idx = 0
        asyncio.run(ex._run_mine_diamond_boots(ctx, {'max_segments': 1, 'craft_diamond_pickaxe': False}))
        self.assertEqual(len(mined_dirs), 1, f'Expected mining to proceed behind solid wall, got {mined_dirs}')
        self.assertNotEqual(mined_dirs[0], 'north', f'MUST NEVER dig north through wall toward spider! Got {mined_dirs[0]}')

    def test_p1_3_exposed_spider_or_close_creeper_still_aborts_safely(self):
        # Case A: Spider at north, ONLY half-wall (air at head y=6) -> NOT walled off -> MUST abort!
        ctx_open = _FakeCtx({
            'position': {'x': 3.4, 'y': 5.0, 'z': -13.5},
            'health': 20.0,
            'food': 20,
            'inventory': {'iron_pickaxe': 2, 'cobblestone': 32},
            'nearby_entities': [
                {'id': 9, 'name': 'spider', 'type': 'hostile', 'position': {'x': 3.3, 'y': 5.0, 'z': -15.3}},
            ],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        mined_dirs = []

        async def fake_substep_half_wall(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                y = args['position']['y']
                return True, {'name': 'stone' if y <= 5 else 'air'}, {}
            if tool == 'mine_diamonds_step':
                mined_dirs.append(args['direction'])
                return True, {'mining': {'diamonds_mined': 0}}, {}
            return True, [], {}

        ex._substep = fake_substep_half_wall
        ex._refresh_obs = AsyncMock(return_value=ctx_open.obs)
        ex._safe_auto_eat = AsyncMock(return_value=False)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex._maintain_and_place_torch = AsyncMock(return_value=False)
        st_open, res_open = asyncio.run(ex._run_mine_diamond_boots(ctx_open, {'max_segments': 1, 'craft_diamond_pickaxe': False}))
        self.assertFalse(st_open)
        self.assertEqual(res_open['reason'], 'hostile_or_low_health')
        self.assertEqual(mined_dirs, [])

        # Case B: Creeper within 4.5m even behind solid stone wall -> MUST abort!
        ctx_creeper = _FakeCtx({
            'position': {'x': 3.4, 'y': 5.0, 'z': -13.5},
            'health': 20.0,
            'food': 20,
            'inventory': {'iron_pickaxe': 2, 'cobblestone': 32},
            'nearby_entities': [
                {'id': 10, 'name': 'creeper', 'type': 'hostile', 'position': {'x': 3.3, 'y': 5.0, 'z': -15.3}},
            ],
        })

        async def fake_substep_solid(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'stone'}, {}
            if tool == 'mine_diamonds_step':
                mined_dirs.append(args['direction'])
                return True, {'mining': {'diamonds_mined': 0}}, {}
            return True, [], {}

        ex._substep = fake_substep_solid
        ex._refresh_obs = AsyncMock(return_value=ctx_creeper.obs)
        st_cr, res_cr = asyncio.run(ex._run_mine_diamond_boots(ctx_creeper, {'max_segments': 1, 'craft_diamond_pickaxe': False}))
        self.assertFalse(st_cr)
        self.assertEqual(res_cr['reason'], 'hostile_or_low_health')
        self.assertEqual(mined_dirs, [])

    # --- P1-5: _maintain_and_place_torch treats 'still torch' / 'still wall_torch' as placed ---
    def test_p1_5_torch_still_torch_stops_immediately(self):
        ctx = _FakeCtx({
            'position': {'x': 23.7, 'y': 21.0, 'z': -2.5},
            'health': 20.0,
            'inventory': {'torch': 4},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        place_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [], {}
            if tool == 'inspect_block':
                y = args['position']['y']
                return True, {'name': 'air' if y >= 21 else 'stone'}, {}
            if tool == 'place_block':
                place_calls.append(args)
                return False, {'code': 'place_failed', 'message': 'Server refused to place torch at (22, 21, -3): the block is still torch'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ok = asyncio.run(ex._maintain_and_place_torch(ctx))
        self.assertTrue(ok)
        self.assertEqual(len(place_calls), 1, 'Must stop after 1st already-placed torch instead of burning all 4!')

    # --- P1-1: _safe_craft proactively ensures crafting_table for 3x3 items & gather_wood blacklists deep-water log ---
    def test_p1_1_safe_craft_ensures_table_before_first_3x3_craft(self):
        ctx = _FakeCtx({
            'position': {'x': 0.5, 'y': 70.0, 'z': 0.5},
            'health': 20.0,
            'inventory': {'oak_planks': 8, 'stick': 4},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(base_execute=None, game=None)
        order = []

        async def fake_ensure_tbl(c, force_local=False):
            order.append('ensure_table')
            return True

        async def fake_substep(c, tool, args, record_step=True):
            order.append((tool, args.get('item')))
            return True, {'produced': 1}, {}

        ex._ensure_crafting_table = fake_ensure_tbl
        ex._substep = fake_substep
        ok, _ = asyncio.run(ex._safe_craft(ctx, 'wooden_pickaxe', 1))
        self.assertTrue(ok)
        self.assertEqual(order[0], 'ensure_table', 'Must ensure crafting_table BEFORE first 3x3 craft call!')
        self.assertEqual(order[1], ('craft', 'wooden_pickaxe'))

    # --- Context/Runner: real 1-turn run_harness injects post_death_recovery_alert ---
    def test_post_death_recovery_alert_triggered_in_runner(self):
        captured = []

        class _CaptureModel:
            async def complete(self, messages, tools):
                captured.append(copy.deepcopy(messages))
                return {'message': {'role': 'assistant', 'content': 'ok'}, 'usage': None}

        state = {
            'position': {'x': 0.5, 'y': 72.0, 'z': 0.5},
            'inventory': {'wooden_pickaxe': 1},
            'held_item': 'wooden_pickaxe',
            'time': {'is_day': True},
            'health': 20.0,
        }

        async def fake_observe():
            return copy.deepcopy(state)

        async def fake_progress():
            return {'deaths': 1, 'completed': ['iron_pickaxe', 'diamond_armor'], 'reward': 0, 'events': []}

        opts = HarnessOptions(
            modes={
                Mode.THINKING: ModeOptions(model=_CaptureModel(), prompt='thinking-sys', observe=fake_observe),
                Mode.TASK: ModeOptions(model=_CaptureModel(), prompt='task-sys'),
                Mode.INTERRUPT: ModeOptions(model=_CaptureModel(), prompt='interrupt-sys'),
            },
            initial_mode=Mode.THINKING,
            progress=fake_progress,
            max_turns=1,
        )
        asyncio.run(run_harness(opts))
        self.assertEqual(len(captured), 1)
        user_obs = json.loads(captured[0][-1]['content'])
        self.assertIn('post_death_recovery_alert', user_obs, f'Expected post_death_recovery_alert in Thinking obs, got keys={list(user_obs.keys())}')
        alert = user_obs['post_death_recovery_alert']
        self.assertEqual(alert['deaths'], 1)
        self.assertIn('skill_stone_age(target_cobblestone=16)', alert['hint'])
        self.assertIn('do NOT call skill_mine_diamond_boots', alert['hint'])


if __name__ == '__main__':
    unittest.main()
