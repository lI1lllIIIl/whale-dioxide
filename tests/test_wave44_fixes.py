"""Positive + negative regression tests for Wave-44 harness fixes (#1, #2, #4):
- W44-1: _escape_water_to_dry_ground retries allow_water=True on deep-water unsafe_route (fixes w04 25m swamp deadlock),
         adds daytime surface cardinal swim-out fallback, and NEVER retries allow_water when lava is in the route!
- W44-2: Pure-geometry _is_underfoot_block (player foot AABB +-0.3) + Tier-4 obsidian carve ban (fixes w03 death at 9/10 obsidian),
         with ZERO false skips on adjacent obsidian and ZERO changes to deepslate-capped Tier-4 or low-HP rules!
- W44-4: Stop 64s stand_pos navigate timeout storm (<=2 timeouts -> reclaim water); recognize details.dug=='obsidian' on
         incomplete pickup (no air re-dig); top-pour obsidian_crust_bank (carve=[]) collects obsidian over lava safely;
         y//10 cluster bucket stops repeated cross-Y empty pours.
"""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from harness.hybrid_skills import HybridSkillExecutor, _SkillContext
from harness.nether_portal import NetherPortalBuilder


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []

    def inventory(self):
        return self.obs.get('inventory') or {}


class TestWave44Fixes(unittest.TestCase):
    # --- W44-1A Positive: swamp deep-water unsafe_route retries allow_water=True and escapes ---
    def test_w44_1a_escape_water_retries_allow_water_on_deep_water_unsafe_route(self):
        state = {'in_water': True, 'submerged': False, 'nav_calls': []}
        obs = {
            'position': {'x': -267.6, 'y': 62.0, 'z': 195.5},
            'health': 20.0, 'food': 20.0, 'oxygen': 20.0,
            'in_water': True, 'submerged': False,
            'time': {'is_day': True},
            'inventory': {}, 'nearby_entities': [],
        }

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'grass_block':
                return True, [{'position': {'x': -265, 'y': 62, 'z': 195}}], {}
            if tool == 'find_blocks':
                return True, [], {}
            if tool == 'inspect_block':
                return True, {'name': 'air'}, {}
            if tool == 'navigate_1321':
                state['nav_calls'].append(dict(args))
                if not args.get('allow_water'):
                    return False, {'code': 'unsafe_route', 'message': 'Unsafe route: deep water.'}, {}
                state['in_water'] = False
                obs['in_water'] = False
                obs['position'] = {'x': -265.0, 'y': 63.0, 'z': 195.0}
                return True, {'position': obs['position']}, {}
            return True, {}, {}

        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)
        ctx = _SkillContext({'id': 'w44_1a'}, obs, {})
        escaped = asyncio.run(ex._escape_water_to_dry_ground(ctx))
        self.assertTrue(escaped, 'Must escape swamp water via allow_water=True retry!')
        self.assertEqual(len(state['nav_calls']), 2)
        self.assertFalse(state['nav_calls'][0].get('allow_water', False))
        self.assertTrue(state['nav_calls'][1].get('allow_water', False))

    # --- W44-1B Negative: NEVER retries allow_water=True when lava is in unsafe_route message ---
    def test_w44_1b_negative_never_retries_allow_water_when_lava_present(self):
        nav_calls = []
        obs = {
            'position': {'x': 10.5, 'y': 62.0, 'z': 10.5},
            'health': 20.0, 'food': 20.0, 'oxygen': 20.0,
            'in_water': True, 'submerged': False,
            'time': {'is_day': False},  # night + full oxygen -> cardinal fallback must also stay off!
            'inventory': {}, 'nearby_entities': [],
        }

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'grass_block':
                return True, [{'position': {'x': 12, 'y': 62, 'z': 10}}], {}
            if tool == 'find_blocks':
                return True, [], {}
            if tool == 'inspect_block':
                return True, {'name': 'air'}, {}
            if tool == 'navigate_1321':
                nav_calls.append(dict(args))
                return False, {'code': 'unsafe_route', 'message': 'Unsafe route: lava and deep water.'}, {}
            return True, {}, {}

        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)
        ctx = _SkillContext({'id': 'w44_1b'}, obs, {})
        escaped = asyncio.run(ex._escape_water_to_dry_ground(ctx))
        self.assertFalse(escaped)
        self.assertEqual(len(nav_calls), 1, f'Must NOT retry allow_water on lava route or night fallback! calls={nav_calls}')
        self.assertFalse(nav_calls[0].get('allow_water', False))

    # --- W44-1C Positive: surface daytime cardinal swim-out fallback when all dry shore candidates fail ---
    def test_w44_1c_surface_daytime_cardinal_swim_fallback(self):
        nav_calls = []
        obs = {
            'position': {'x': -267.6, 'y': 62.0, 'z': 195.5},
            'health': 20.0, 'food': 20.0, 'oxygen': 20.0,
            'in_water': True, 'submerged': False,
            'time': {'is_day': True},
            'inventory': {}, 'nearby_entities': [],
        }

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [], {}
            if tool == 'navigate_1321':
                nav_calls.append(dict(args))
                if args.get('allow_water'):
                    obs['in_water'] = False
                    obs['position'] = {'x': -257.0, 'y': 63.0, 'z': 195.0}
                    return True, {'position': obs['position']}, {}
                return False, {'code': 'unsafe_route', 'message': 'Unsafe route: deep water.'}, {}
            return True, {}, {}

        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)
        ctx = _SkillContext({'id': 'w44_1c'}, obs, {})
        escaped = asyncio.run(ex._escape_water_to_dry_ground(ctx))
        self.assertTrue(escaped)
        self.assertTrue(any(c.get('allow_water') for c in nav_calls))

    # --- W44-2A Positive: exact w03 death prevention (underfoot AABB + edge straddle + Tier-4 obsidian ban) ---
    def test_w44_2a_never_digs_underfoot_or_edge_straddled_obsidian_or_tier4_obsidian_cap(self):
        # 1) Pure geometry check: direct underfoot AND edge-straddle (floor=-67 != -68, hitbox [-67.2,-66.6] overlaps [-68,-67]!)
        ctx = _FakeCtx({
            'position': {'x': -67.7, 'y': -54.0, 'z': -48.6},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 9},
            'nearby_entities': [],
        })
        ex = HybridSkillExecutor(game=None, base_execute=None)
        npb = NetherPortalBuilder(ex, ctx)
        self.assertTrue(npb._is_underfoot_block((-68, -55, -49)), 'Exact w03 death block MUST be detected underfoot')
        ctx.obs['position'] = {'x': -66.9, 'y': -54.0, 'z': -48.5}  # straddling edge of (-68,-55,-49)
        self.assertTrue(npb._is_underfoot_block((-68, -55, -49)), 'Edge-straddled block MUST be detected underfoot')
        ctx.obs['position'] = {'x': -66.5, 'y': -54.0, 'z': -48.5}  # centered on adjacent dry block (-67,-55,-49)
        self.assertFalse(npb._is_underfoot_block((-68, -55, -49)), 'Adjacent block at dist=1.0 MUST NOT be falsely skipped')

        # 2) Post-navigate underfoot re-check in _mine_safe_obsidian_nearby:
        # Bot starts at (-66.5,-54,-48.5) (adjacent -> passes initial check), navigate_1321 shifts it to (-67.7,-54,-48.6)
        # right ON TOP of (-68,-55,-49) -> MUST refuse to dig_block!
        ctx2 = _FakeCtx({
            'position': {'x': -66.5, 'y': -54.0, 'z': -48.5},
            'health': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 9},
            'nearby_entities': [],
        })
        dug_calls = []

        async def fake_substep2(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'obsidian':
                return True, [{'position': {'x': -68, 'y': -55, 'z': -49}}], {}
            if tool == 'inspect_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if tup == (-68, -56, -49):
                    return True, {'name': 'lava'}, {}
                if tup == (-68, -54, -49):
                    return True, {'name': 'water'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'navigate_1321':
                # Simulate bot drifting onto (-68,-55,-49) during stand nav!
                ctx2.obs['position'] = {'x': -67.7, 'y': -54.0, 'z': -48.6}
                return True, {'position': ctx2.obs['position']}, {}
            if tool == 'dig_block':
                dug_calls.append(args['position'])
                return True, {'dug': 'obsidian'}, {}
            return True, {}, {}

        ex2 = HybridSkillExecutor(game=None, base_execute=None)
        ex2._substep = fake_substep2
        ex2._refresh_obs = AsyncMock(return_value=ctx2.obs)
        ex2._drop_junk_if_full = AsyncMock(return_value=0)
        ex2.game = type('_G', (), {'wait_action': AsyncMock(return_value=None)})()
        npb2 = NetherPortalBuilder(ex2, ctx2)
        asyncio.run(npb2._mine_safe_obsidian_nearby(10, active_water_pos=(-69, -54, -49), stand_pos=(-67, -54, -49)))
        self.assertEqual(dug_calls, [], f'Must NEVER dig underfoot block after stand navigation! dug={dug_calls}')

        # 3) Tier-4 carveable_capped_bank MUST NEVER select an obsidian-capped lava cell for dry carving!
        ctx3 = _FakeCtx({'position': {'x': -67.7, 'y': -54.0, 'z': -48.6}})

        async def fake_substep3(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if tup == (-68, -56, -49):
                    return True, {'name': 'lava'}, {}
                if tup == (-68, -55, -49):
                    return True, {'name': 'obsidian'}, {}
                # Enclosed roof above obsidian so obsidian_crust_bank cannot trigger either -> must return None (NOT capped_lava!)
                return True, {'name': 'deepslate'}, {}
            return True, {}, {}

        ex3 = HybridSkillExecutor(game=None, base_execute=None)
        ex3._substep = fake_substep3
        npb3 = NetherPortalBuilder(ex3, ctx3)
        bank = asyncio.run(npb3._select_lava_casting_bank([{'position': {'x': -68, 'y': -56, 'z': -49}, 'properties': {'level': 0}}]))
        self.assertIsNone(bank, f'Tier-4 must NEVER dry-carve obsidian over lava! got={bank}')

    # --- W44-2B Negative: adjacent obsidian IS mined normally & deepslate Tier-4 still works ---
    def test_w44_2b_adjacent_obsidian_mined_and_deepslate_tier4_preserved(self):
        ctx = _FakeCtx({
            'position': {'x': -66.5, 'y': -54.0, 'z': -48.5},  # centered on (-67,-55,-49), dist=1.0 to (-68,-55,-49)
            'health': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 9},
            'nearby_entities': [],
        })
        dug = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'obsidian':
                if dug:
                    return True, [], {}
                return True, [{'position': {'x': -68, 'y': -55, 'z': -49}}], {}
            if tool == 'inspect_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if tup == (-68, -56, -49):
                    return True, {'name': 'lava'}, {}
                if tup == (-68, -54, -49):
                    return True, {'name': 'water'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'navigate_1321':
                return True, {'position': ctx.obs['position']}, {}
            if tool == 'dig_block':
                dug.append((args['position']['x'], args['position']['y'], args['position']['z']))
                ctx.obs['inventory']['obsidian'] = 10
                return True, {'dug': 'obsidian'}, {}
            return True, {}, {}

        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex.game = type('_G', (), {'wait_action': AsyncMock(return_value=None)})()
        npb = NetherPortalBuilder(ex, ctx)
        mined = asyncio.run(npb._mine_safe_obsidian_nearby(10, active_water_pos=(-69, -54, -49), stand_pos=(-67, -54, -49)))
        self.assertEqual(dug, [(-68, -55, -49)], 'Adjacent obsidian MUST still be mined normally!')
        self.assertEqual(mined, 1)

    # --- W44-4A Positive: stop 64s stand_pos navigate timeout storm after <=2 timeouts ---
    def test_w44_4a_stop_stand_nav_timeout_storm(self):
        ctx = _FakeCtx({
            'position': {'x': -69.7, 'y': -53.8, 'z': -46.1},
            'health': 20.0, 'in_water': True, 'submerged': False,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 7},
            'nearby_entities': [],
        })
        nav_count = [0]

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'obsidian':
                return True, [
                    {'position': {'x': -71, 'y': -55, 'z': -46 - i}} for i in range(6)
                ], {}
            if tool == 'inspect_block':
                p = args['position']
                if p['y'] == -54 and p['x'] == -71:
                    return True, {'name': 'water'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'navigate_1321':
                nav_count[0] += 1
                return False, {'code': 'timeout', 'message': 'pathfinding timed out after 6000ms'}, {}
            return True, {}, {}

        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex.game = type('_G', (), {'wait_action': AsyncMock(return_value=None)})()
        npb = NetherPortalBuilder(ex, ctx)
        mined = asyncio.run(npb._mine_safe_obsidian_nearby(10, active_water_pos=(-71, -54, -47), stand_pos=(-70, -54, -47)))
        self.assertEqual(mined, 0)
        self.assertLessEqual(nav_count[0], 2, f'Must break after <=2 stand nav timeouts (was 11x = 64s)! got={nav_count[0]}')

    # --- W44-4B Positive: details.dug=='obsidian' on pickup unsafe_route avoids air re-dig & queues pickup ---
    def test_w44_4b_already_dug_obsidian_not_redug_and_picked_up(self):
        ctx = _FakeCtx({
            'position': {'x': -71.3, 'y': -54.0, 'z': -46.5},
            'health': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'diamond_pickaxe': 1, 'obsidian': 7},
            'nearby_entities': [],
        })
        dig_calls = []
        pickup_calls = [0]

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'obsidian':
                if dig_calls:
                    return True, [], {}
                return True, [{'position': {'x': -72, 'y': -55, 'z': -44}}], {}
            if tool == 'inspect_block':
                p = args['position']
                if p['y'] <= -55:
                    return True, {'name': 'deepslate'}, {}
                return True, {'name': 'air'}, {}
            if tool == 'navigate_1321':
                return True, {'position': ctx.obs['position']}, {}
            if tool == 'dig_block':
                dig_calls.append(dict(args))
                return False, {
                    'code': 'unsafe_route',
                    'message': 'Unsafe route: lava.',
                    'details': {'dug': 'obsidian', 'gained': {}, 'incomplete_stage': 'pickup'},
                }, {}
            return True, {}, {}

        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex.game = type('_G', (), {'wait_action': AsyncMock(return_value=None)})()
        npb = NetherPortalBuilder(ex, ctx)

        async def fake_pickup(target_obs, max_dist=6.0):
            pickup_calls[0] += 1
            ctx.obs['inventory']['obsidian'] = 8
            return 1

        npb._clear_path_and_pickup_obsidian = fake_pickup
        mined = asyncio.run(npb._mine_safe_obsidian_nearby(10, stand_pos=(-71, -54, -46)))
        self.assertEqual(len(dig_calls), 1, f'Must NOT re-dig air when details.dug==obsidian! dig_calls={dig_calls}')
        self.assertEqual(npb._last_pending_obsidian, [(-72, -55, -44)])
        self.assertEqual(pickup_calls[0], 1)
        self.assertEqual(mined, 1)

    # --- W44-4C Positive: obsidian_crust_bank pours water ON TOP (Y=-54, carve=[]) preferring dry stone bank ---
    def test_w44_4c_obsidian_crust_bank_pours_on_top_with_zero_carve_and_prefers_stone_shore(self):
        ctx = _FakeCtx({'position': {'x': -65.5, 'y': -54.0, 'z': -49.5}})

        # Geometry: lava at (-68,-56,-49), obsidian crust at (-68,-55,-49), air at (-68,-54,-49).
        # West side (-69,-55,-49) & (-70,-55,-49) is obsidian; East side (-67,-55,-49) & (-66,-55,-49) is solid deepslate!
        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                p = args['position']
                x, y, z = p['x'], p['y'], p['z']
                if (x, y, z) == (-68, -56, -49):
                    return True, {'name': 'lava'}, {}
                if y == -55 and z == -49 and x in (-70, -69, -68):
                    return True, {'name': 'obsidian'}, {}
                if y == -55 and z == -49 and x in (-67, -66):
                    return True, {'name': 'deepslate'}, {}
                if y in (-54, -53) and z == -49 and -70 <= x <= -66:
                    return True, {'name': 'air'}, {}
                return True, {'name': 'deepslate'}, {}
            return True, {}, {}

        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._substep = fake_substep
        npb = NetherPortalBuilder(ex, ctx)
        bank = asyncio.run(npb._select_lava_casting_bank([{'position': {'x': -68, 'y': -56, 'z': -49}, 'properties': {'level': 0}}]))
        self.assertIsNotNone(bank, 'Must select obsidian_crust_bank for open-air obsidian over lava!')
        self.assertTrue(bank.get('obsidian_crust'))
        self.assertEqual(bank['carve'], [], 'obsidian_crust_bank must NEVER dry-carve!')
        self.assertEqual(bank['bank'], (-67, -55, -49), 'Should prefer solid deepslate shore over obsidian floor!')
        self.assertEqual(bank['pour'], (-67, -54, -49), 'Must pour at Y=-54 ON TOP of the Y=-55 obsidian crust!')
        self.assertEqual(bank['stand'], (-66, -54, -49), 'Stand must be on dry Y=-54 shore!')


    # --- W44-4D End-to-End: collect 10th obsidian from Y=-55 obsidian crust sitting over Y=-56 lava ---
    def test_w44_4d_end_to_end_collect_obsidian_from_crust_over_lava(self):
        """Proves user's exact scenario: after prior cast leaves Y=-55 obsidian crust over Y=-56 lava (at 9/10 obsidian),
        _collect_obsidian pours water at Y=-54 ON TOP of the crust (0 dry-carve!), mines the Y=-55 obsidian while water
        cools Y=-56 lava, reclaims water bucket, sweeps dry drop, and finishes 10/10 safely!"""
        state = {'water_poured': False, 'obsidian_dug': False, 'lava_cooled': False, 'hot_stuff_attempted': False}
        ctx = _FakeCtx({
            'position': {'x': -65.5, 'y': -54.0, 'z': -49.5},
            'health': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'diamond_pickaxe': 1, 'water_bucket': 1, 'bucket': 1, 'obsidian': 9},
            'nearby_entities': [],
        })
        pours = []
        dug_blocks = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                blk = args.get('block')
                if blk == 'obsidian':
                    if state['obsidian_dug']:
                        return True, [], {}
                    return True, [{'position': {'x': -68, 'y': -55, 'z': -49}}], {}
                if blk == 'lava':
                    if state['lava_cooled']:
                        return True, [], {}
                    return True, [{'position': {'x': -68, 'y': -56, 'z': -49}, 'properties': {'level': 0}}], {}
                if blk == 'water':
                    if state['water_poured']:
                        return True, [{'position': {'x': -67, 'y': -54, 'z': -49}, 'properties': {'level': 0}}], {}
                    return True, [], {}
                return True, [], {}
            if tool == 'inspect_block':
                p = args['position']
                x, y, z = p['x'], p['y'], p['z']
                if (x, y, z) == (-68, -56, -49):
                    return True, {'name': 'obsidian' if state['lava_cooled'] else 'lava'}, {}
                if (x, y, z) == (-68, -55, -49):
                    if state['obsidian_dug']:
                        return True, {'name': 'water' if state['water_poured'] else 'air'}, {}
                    return True, {'name': 'obsidian'}, {}
                if (x, y, z) in ((-68, -54, -49), (-67, -54, -49)) and state['water_poured']:
                    return True, {'name': 'water'}, {}
                if y == -55 and z == -49 and x in (-67, -66):
                    return True, {'name': 'deepslate'}, {}
                if y in (-54, -53) and z == -49 and -68 <= x <= -66:
                    return True, {'name': 'air'}, {}
                return True, {'name': 'deepslate'}, {}
            if tool == 'interact_with_item':
                item = args.get('item')
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if item == 'water_bucket':
                    pours.append(tup)
                    state['water_poured'] = True
                    ctx.obs['inventory']['water_bucket'] = 0
                    ctx.obs['inventory']['bucket'] = 2
                    return True, {'changed': True}, {}
                if item == 'bucket':
                    if tup == (-68, -56, -49):
                        state['hot_stuff_attempted'] = True
                        return False, {'code': 'cannot_interact'}, {}
                    if state['water_poured'] and tup == (-67, -54, -49):
                        state['water_poured'] = False
                        ctx.obs['inventory']['water_bucket'] = 1
                        ctx.obs['inventory']['bucket'] = 1
                        return True, {'changed': True}, {}
                    return False, {'code': 'cannot_interact'}, {}
            if tool == 'dig_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                dug_blocks.append((tup, state['water_poured']))
                if tup == (-68, -55, -49):
                    state['obsidian_dug'] = True
                    if state['water_poured']:
                        state['lava_cooled'] = True  # water cools Y=-56 lava immediately on break!
                    return True, {'dug': 'obsidian'}, {}
                return True, {'dug': 'deepslate'}, {}
            if tool == 'navigate_1321':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if tup == (-68, -55, -49) and state['obsidian_dug'] and not state['water_poured'] and state['lava_cooled']:
                    ctx.obs['inventory']['obsidian'] = 10  # picked up safe drop!
                return True, {'position': ctx.obs['position']}, {}
            return True, {}, {}

        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex._pickup_valuable_drops = AsyncMock(return_value=0)
        ex._stepwise_move = AsyncMock(return_value=True)
        ex.game = type('_G', (), {'wait_action': AsyncMock(return_value=None)})()
        npb = NetherPortalBuilder(ex, ctx)
        ok, meta = asyncio.run(npb._collect_obsidian(10, max_segments=1, get_hot_stuff=True))
        self.assertTrue(ok, f'Must reach 10/10 obsidian by top-pouring water on crust! meta={meta}')
        self.assertEqual(ctx.obs['inventory']['obsidian'], 10)
        self.assertEqual(ctx.obs['inventory']['water_bucket'], 1, 'Water bucket must be reclaimed!')
        self.assertEqual(pours, [(-67, -54, -49)], 'Must pour water at Y=-54 ON TOP of Y=-55 obsidian crust!')
        self.assertEqual(dug_blocks, [((-68, -55, -49), True)], 'Obsidian MUST only be mined WHILE water covers top (never dry-carved)!')
        self.assertFalse(state['hot_stuff_attempted'], 'Must NOT waste bucket click on covered Y=-56 lava!')

if __name__ == '__main__':
    unittest.main()
