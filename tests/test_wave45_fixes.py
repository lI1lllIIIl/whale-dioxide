"""Positive + negative + static AST regression tests for Wave-45 harness fixes (#1-#5):
- W45-1: _escape_surface_water_to_shore drops illegal 'range' from 'navigate' (fixes 69x invalid_arguments in w02),
         retries navigate_1321 with allow_water=True (fixes 317x deep water), and NEVER retries allow_water on lava!
- W45-2: Wave-24B deep-pit climb ONLY fires in deep lava-sea pits (Y<=-48 below Y<=-46 lava), NEVER at mid-depths
         chasing overhead lava waterfalls (fixes w01 Y=17->33->12->41 yo-yo loop!), while preserving Y=-59 pit rescue.
- W45-3: No high-ledge water pour (cy > pour_y + 0.6), AND _try_acquire_local_water snapshots prior_unreach before
         _try_scoop_water_bucket so Wave-37A corner-clear rescue isn't self-blacklisted (fixes w02 Y=-53 lost_water_bucket!),
         while still respecting prior_unreach on 2nd call and never digging underfoot blocks.
- W45-4: Static AST schema check across ALL harness/*.py (penetrating _with_dig_tool wrappers!):
         0 dig_tunnel steps>4, 0 dig_staircase steps>8, 0 'navigate' calls with illegal 'range' or 'allow_water'.
- W45-5: _try_scoop_water_bucket caps failed attempts per 6x4x6 walled-off water patch at 3 and moves on to a fresh patch.
"""
import ast
import asyncio
import glob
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


class TestWave45Fixes(unittest.TestCase):
    # --- W45-1A Positive: valid 'navigate' (no 'range') + allow_water=True retry escapes shore ---
    def test_w45_1a_escape_surface_water_valid_navigate_and_allow_water_retry(self):
        nav_calls = []
        nav1321_calls = []
        obs = {
            'position': {'x': -33.7, 'y': 59.0, 'z': 15.5},
            'health': 20.0, 'food': 20.0, 'oxygen': 20.0,
            'in_water': True, 'submerged': False,
            'inventory': {'water_bucket': 1, 'diamond_pickaxe': 1},
            'nearby_entities': [],
        }
        ctx = _FakeCtx(obs)
        ex = HybridSkillExecutor(game=None, base_execute=None)

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'grass_block':
                return True, [{'position': {'x': -30, 'y': 62, 'z': 15}}], {}
            if tool == 'find_blocks':
                return True, [], {}
            if tool == 'inspect_block':
                p = args['position']
                if (p['x'], p['y'], p['z']) in ((-30, 63, 15), (-30, 64, 15)):
                    return True, {'name': 'air'}, {}
                return True, {'name': 'grass_block'}, {}
            if tool == 'navigate':
                nav_calls.append(dict(args))
                self.assertNotIn('range', args, f'navigate schema forbids range! args={args}')
                return False, {'code': 'unsafe_route', 'message': 'Unsafe route: deep water.'}, {}
            if tool == 'navigate_1321':
                nav1321_calls.append(dict(args))
                if args.get('allow_water'):
                    obs['in_water'] = False
                    obs['position'] = {'x': -30.0, 'y': 63.0, 'z': 15.0}
                    return True, {'position': obs['position']}, {}
                return False, {'code': 'unsafe_route', 'message': 'Unsafe route: deep water.'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)
        npb = NetherPortalBuilder(ex, ctx)
        ok = asyncio.run(npb._escape_surface_water_to_shore())
        self.assertTrue(ok, 'Must escape surface water via allow_water=True retry!')
        self.assertEqual(len(nav_calls), 1)
        self.assertEqual(len(nav1321_calls), 1)
        self.assertTrue(nav1321_calls[0].get('allow_water'))

    # --- W45-1B Negative: NEVER retries allow_water=True when lava is in error message ---
    def test_w45_1b_negative_never_retries_allow_water_on_lava(self):
        nav1321_calls = []
        obs = {
            'position': {'x': -33.7, 'y': 59.0, 'z': 15.5},
            'health': 20.0, 'food': 20.0, 'oxygen': 20.0,
            'in_water': True, 'submerged': False,
            'inventory': {'water_bucket': 1},
            'nearby_entities': [],
        }
        ctx = _FakeCtx(obs)
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._escape_water_to_dry_ground = AsyncMock(return_value=False)

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'grass_block':
                return True, [{'position': {'x': -30, 'y': 62, 'z': 15}}], {}
            if tool == 'find_blocks':
                return True, [], {}
            if tool == 'inspect_block':
                return True, {'name': 'air'}, {}
            if tool == 'navigate':
                return False, {'code': 'unsafe_route', 'message': 'Unsafe route: lava and deep water.'}, {}
            if tool == 'navigate_1321':
                nav1321_calls.append(dict(args))
                return False, {'code': 'unsafe_route', 'message': 'Unsafe route: lava.'}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)
        npb = NetherPortalBuilder(ex, ctx)
        npb._relocate_for_descent = AsyncMock(return_value=False)
        ok = asyncio.run(npb._escape_surface_water_to_shore())
        self.assertFalse(ok)
        self.assertEqual(nav1321_calls, [], f'Must NEVER retry allow_water when lava present! calls={nav1321_calls}')

    # --- W45-2A Positive: at Y=17 spotting overhead Y=31 flowing lava, NEVER climbs up (fixes w01 yo-yo!) ---
    def test_w45_2a_mid_depth_overhead_lava_descends_never_climbs_up(self):
        obs = {
            'position': {'x': -84.6, 'y': 17.0, 'z': 3.5},
            'health': 20.0, 'food': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'diamond_pickaxe': 1, 'water_bucket': 1, 'obsidian': 0},
            'nearby_entities': [],
        }
        ctx = _FakeCtx(obs)
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex._pickup_valuable_drops = AsyncMock(return_value=0)
        ex.game = type('_G', (), {'wait_action': AsyncMock(return_value=None)})()

        ascends = []
        descends = []
        calls = [0]

        async def fake_find_lava(max_segments=4, exclude=None):
            calls[0] += 1
            if calls[0] == 1:
                # Exact w01 L2886: overhead flowing lava at Y=31 while bot is at Y=17!
                return [{'position': {'x': -90, 'y': 31, 'z': 35}, 'properties': {'level': 8}}]
            return []

        async def fake_ascend(heading, steps=4):
            ascends.append((heading, steps))
            obs['position']['y'] += steps
            return steps

        async def fake_descend(heading, steps=8):
            descends.append((heading, steps))
            obs['position']['y'] -= steps
            return True, {'steps_completed': steps}, {}

        ex._substep = AsyncMock(return_value=(True, [], {}))
        ex._refresh_obs = AsyncMock(return_value=obs)
        npb = NetherPortalBuilder(ex, ctx)
        npb._mine_safe_obsidian_nearby = AsyncMock(return_value=0)
        npb._find_lava_pool = fake_find_lava
        npb._ascend_staircase_steps = fake_ascend
        npb._safe_descend_staircase = fake_descend
        npb._relocate_for_descent = AsyncMock(return_value=False)

        asyncio.run(npb._collect_obsidian(10, max_segments=1))
        self.assertEqual(ascends, [], f'Must NEVER climb upward at Y=17 chasing overhead Y=31 lava! ascends={ascends}')
        self.assertGreaterEqual(len(descends), 1, 'Must descend toward Y=-54 lava sea instead!')
        self.assertLess(obs['position']['y'], 17.0)

    # --- W45-2B Negative: deep lava-sea pit (Y=-59 below Y=-58 lava) STILL climbs up ---
    def test_w45_2b_deep_pit_below_lava_sea_still_climbs_up(self):
        obs = {
            'position': {'x': -50.5, 'y': -59.0, 'z': -50.5},
            'health': 20.0, 'food': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'diamond_pickaxe': 1, 'water_bucket': 1, 'obsidian': 0},
            'nearby_entities': [],
        }
        ctx = _FakeCtx(obs)
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex._pickup_valuable_drops = AsyncMock(return_value=0)
        ex.game = type('_G', (), {'wait_action': AsyncMock(return_value=None)})()

        ascends = []
        calls = [0]

        async def fake_find_lava(max_segments=4, exclude=None):
            calls[0] += 1
            if calls[0] == 1:
                return [{'position': {'x': -49, 'y': -58, 'z': -50}, 'properties': {'level': 0}}]
            return []

        async def fake_ascend(heading, steps=4):
            ascends.append((heading, steps))
            obs['position']['y'] += 4.0
            return 4

        ex._substep = AsyncMock(return_value=(True, [], {}))
        ex._refresh_obs = AsyncMock(return_value=obs)
        npb = NetherPortalBuilder(ex, ctx)
        npb._mine_safe_obsidian_nearby = AsyncMock(return_value=0)
        npb._find_lava_pool = fake_find_lava
        npb._select_lava_casting_bank = AsyncMock(return_value=None)
        npb._ascend_staircase_steps = fake_ascend

        asyncio.run(npb._collect_obsidian(10, max_segments=1))
        self.assertGreaterEqual(len(ascends), 1, 'Deep Y=-59 pit below Y=-58 lava MUST still climb up!')

    # --- W45-3A Positive: Wave-37A rescues step-lip blocked water even after _try_scoop_water_bucket blacklists it ---
    def test_w45_3a_try_acquire_local_water_rescues_freshly_blacklisted_step_lip_water(self):
        # Exact w02 L5362-5375 geometry: bot at (-35.6, -53, -16.5), water at (-34, -54, -17), lip at (-35, -54, -17)!
        obs = {
            'position': {'x': -35.6, 'y': -53.0, 'z': -16.5},
            'health': 20.0, 'food': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
            'nearby_entities': [],
        }
        ctx = _FakeCtx(obs)
        ex = HybridSkillExecutor(game=None, base_execute=None)
        dug_cells = []

        async def fake_scoop(c, radius=48):
            # Simulate _try_scoop_water_bucket failing without clearing Y=-54 lip and blacklisting (-34,-54,-17)!
            ex._unreachable_liquid_coords.add(('water', -34, -54, -17))
            return False

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'water':
                return True, [{'position': {'x': -34, 'y': -54, 'z': -17}, 'properties': {'level': 0}}], {}
            if tool == 'inspect_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if tup == (-35, -54, -17) and tup not in dug_cells:
                    return True, {'name': 'deepslate'}, {}
                if tup == (-36, -54, -17):
                    return True, {'name': 'deepslate'}, {}  # underfoot block!
                return True, {'name': 'air'}, {}
            if tool == 'dig_block':
                p = args['position']
                dug_cells.append((p['x'], p['y'], p['z']))
                return True, {'dug': 'deepslate'}, {}
            if tool == 'interact_with_item' and args.get('item') == 'bucket':
                if (-35, -54, -17) in dug_cells:
                    obs['inventory']['water_bucket'] = 1
                    obs['inventory']['bucket'] = 0
                    return True, {'changed': True}, {}
                return True, {'changed': False}, {}
            return True, {}, {}

        ex._try_scoop_water_bucket = fake_scoop
        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)
        npb = NetherPortalBuilder(ex, ctx)
        ok = asyncio.run(npb._try_acquire_local_water(radius_water=10, radius_ice=8))
        self.assertTrue(ok, 'Wave-37A MUST rescue water source behind Y=-54 step lip even if _try_scoop blacklisted it!')
        self.assertIn((-35, -54, -17), dug_cells, f'Must clear blocking step lip (-35,-54,-17)! dug={dug_cells}')
        self.assertNotIn((-36, -54, -17), dug_cells, 'Must NEVER dig underfoot block (-36,-54,-17)!')

    # --- W45-3B Negative: prior_unreach STILL skips water that failed Wave-37A in a previous call ---
    def test_w45_3b_prior_unreach_prevents_repeated_corner_clear_loop(self):
        obs = {
            'position': {'x': -35.6, 'y': -53.0, 'z': -16.5},
            'health': 20.0, 'food': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
            'nearby_entities': [],
        }
        ctx = _FakeCtx(obs)
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._unreachable_liquid_coords.add(('water', -34, -54, -17))  # ALREADY failed in prior call!
        ex._try_scoop_water_bucket = AsyncMock(return_value=False)
        digs = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'water':
                return True, [{'position': {'x': -34, 'y': -54, 'z': -17}, 'properties': {'level': 0}}], {}
            if tool == 'dig_block':
                digs.append(args['position'])
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)
        npb = NetherPortalBuilder(ex, ctx)
        ok = asyncio.run(npb._try_acquire_local_water(radius_water=10, radius_ice=8))
        self.assertFalse(ok)
        self.assertEqual(digs, [], 'Already prior_unreach water MUST be skipped on 2nd call!')

    # --- W45-3C Positive: _collect_obsidian refuses to pour from >=1 block ABOVE pour when stand is unreachable ---
    def test_w45_3c_never_pours_water_from_higher_ledge_above_pour(self):
        obs = {
            'position': {'x': -35.6, 'y': -53.0, 'z': -16.5},  # 1 block ABOVE pour Y=-54!
            'health': 20.0, 'food': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'diamond_pickaxe': 1, 'water_bucket': 1, 'obsidian': 0},
            'nearby_entities': [],
        }
        ctx = _FakeCtx(obs)
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._drop_junk_if_full = AsyncMock(return_value=0)
        ex._pickup_valuable_drops = AsyncMock(return_value=0)
        ex._stepwise_move = AsyncMock(return_value=True)
        ex.game = type('_G', (), {'wait_action': AsyncMock(return_value=None)})()
        pours = []
        calls = [0]

        async def fake_find_lava(max_segments=4, exclude=None):
            calls[0] += 1
            if calls[0] == 1:
                return [{'position': {'x': -33, 'y': -55, 'z': -17}, 'properties': {'level': 0}}]
            return []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'interact_with_item' and args.get('item') == 'water_bucket':
                pours.append(args['position'])
            if tool == 'inspect_block':
                return True, {'name': 'deepslate'}, {}  # stand not air -> bot stays at Y=-53!
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)
        npb = NetherPortalBuilder(ex, ctx)
        npb._mine_safe_obsidian_nearby = AsyncMock(return_value=0)
        npb._find_lava_pool = fake_find_lava
        npb._select_lava_casting_bank = AsyncMock(return_value={
            'lava': (-33, -55, -17), 'bank': (-34, -55, -17),
            'pour': (-34, -54, -17), 'stand': (-35, -54, -17), 'carve': [],
        })
        npb._safe_descend_staircase = AsyncMock(return_value=(False, {}, {}))

        asyncio.run(npb._collect_obsidian(10, max_segments=1))
        self.assertEqual(pours, [], f'Must NEVER pour water at Y=-54 while standing 1 block higher at Y=-53! pours={pours}')

    # --- W45-4 Static AST Schema Audit across ALL harness/*.py (including _with_dig_tool wrappers!) ---
    def test_w45_4_static_ast_tool_schema_compliance(self):
        violations = []
        for path in sorted(glob.glob(str(REPO / 'harness' / '*.py'))):
            src = Path(path).read_text(encoding='utf-8')
            tree = ast.parse(src, filename=path)
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and len(node.args) >= 3):
                    continue
                tname = node.args[1]
                if not (isinstance(tname, ast.Constant) and isinstance(tname.value, str)):
                    continue
                tool = tname.value
                arg_node = node.args[2]
                # Unwrap self._with_dig_tool({...}, ...)
                if (
                    isinstance(arg_node, ast.Call)
                    and isinstance(arg_node.func, ast.Attribute)
                    and arg_node.func.attr == '_with_dig_tool'
                    and arg_node.args
                ):
                    arg_node = arg_node.args[0]
                if not isinstance(arg_node, ast.Dict):
                    continue
                kv = {}
                for k, v in zip(arg_node.keys, arg_node.values):
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        kv[k.value] = v
                if tool == 'dig_tunnel' and 'steps' in kv and isinstance(kv['steps'], ast.Constant) and isinstance(kv['steps'].value, int):
                    if kv['steps'].value > 4 or kv['steps'].value < 1:
                        violations.append(f'{Path(path).name}:{node.lineno} dig_tunnel steps={kv["steps"].value} (schema [1,4])')
                if tool == 'dig_staircase' and 'steps' in kv and isinstance(kv['steps'], ast.Constant) and isinstance(kv['steps'].value, int):
                    if kv['steps'].value > 8 or kv['steps'].value < 1:
                        violations.append(f'{Path(path).name}:{node.lineno} dig_staircase steps={kv["steps"].value} (schema [1,8])')
                if tool == 'navigate':
                    for bad_k in ('range', 'allow_water', 'allow_partial'):
                        if bad_k in kv:
                            violations.append(f'{Path(path).name}:{node.lineno} navigate forbids {bad_k!r} (use navigate_1321!)')
        self.assertEqual(violations, [], f'Tool schema violations found: {violations}')

    # --- W45-5 Positive: _try_scoop_water_bucket caps walled-off 6x4x6 patch at 3 fails & skips to fresh patch ---
    def test_w45_5_try_scoop_water_caps_failed_patch_at_3_and_scoops_fresh_patch(self):
        obs = {
            'position': {'x': -33.5, 'y': 60.0, 'z': 15.5},
            'health': 20.0, 'food': 20.0, 'in_water': False, 'submerged': False,
            'inventory': {'bucket': 1},
            'nearby_entities': [],
        }
        ctx = _SkillContext({'id': 'w45_5'}, obs, {})
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._safe_auto_eat = AsyncMock(return_value=False)
        ex._approach_liquid_safely = AsyncMock(return_value=True)
        ex._try_breach_1block_wall_to_water = AsyncMock(return_value=False)
        clicked = []

        # 8 walled-off cells in patch (-6, 15, 2) + 1 fresh reachable cell in patch (-2, 15, 2)
        walled_cells = [
            {'position': {'x': -34 + (i % 3), 'y': 60 + (i // 6), 'z': 14 + ((i // 3) % 2)}, 'properties': {'level': 0}}
            for i in range(8)
        ]
        fresh_cell = {'position': {'x': -10, 'y': 62, 'z': 14}, 'properties': {'level': 0}}

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'water':
                return True, walled_cells + [fresh_cell], {}
            if tool == 'interact_with_item' and args.get('item') == 'bucket':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                clicked.append(tup)
                if tup == (-10, 62, 14):
                    obs['inventory']['water_bucket'] = 1
                    obs['inventory']['bucket'] = 0
                    return True, {'changed': True}, {}
                return True, {'changed': False}, {}
            return True, {}, {}

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=obs)

        # Call 1..3: patch fails at most 3 times total, then skips remaining walled cells and scoops (-10,62,14)!
        # First test with ONLY walled cells so patch hits cap=3 and stops (not clicking all 8!)
        saved_fresh = fresh_cell
        async def fake_substep_walled_only(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'water':
                return True, walled_cells, {}
            return await fake_substep(c, tool, args, record_step)

        ex._substep = fake_substep_walled_only
        ok1 = asyncio.run(ex._try_scoop_water_bucket(ctx, radius=24))
        self.assertFalse(ok1)
        self.assertEqual(len(clicked), 3, f'Must cap failed 6x4x6 water patch at 3 cells (not 8)! clicked={clicked}')

        # Next call with both walled + fresh: skips walled patch immediately and scoops fresh cell on 1st click!
        ex._substep = fake_substep
        ok2 = asyncio.run(ex._try_scoop_water_bucket(ctx, radius=32))
        self.assertTrue(ok2)
        self.assertEqual(clicked[-1], (-10, 62, 14))
        self.assertEqual(len(clicked), 4, f'Second call must skip capped patch and scoop fresh cell directly! clicked={clicked}')


if __name__ == '__main__':
    unittest.main()
