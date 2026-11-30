import unittest
from unittest.mock import AsyncMock

from harness.hybrid_skills import HybridSkillExecutor, _SkillContext
from harness.nether_portal import NetherPortalBuilder, compute_portal_layout
from harness.surface_explorer import SurfaceExplorer


def _mk_ctx(cid, obs):
    return _SkillContext({'id': cid}, obs, obs.get('inventory') or {})


class V136ExplorerBucketPortalTests(unittest.IsolatedAsyncioTestCase):
    # ------------------------------------------------------------------
    # 1. SurfaceExplorer OS-WAC heading lock & 360-degree trap classification
    # ------------------------------------------------------------------
    def test_surface_explorer_persistent_march_and_trap_classification(self):
        ex = SurfaceExplorer(cell_size=24, initial_heading=2)  # East
        # Persistent single-heading march across a treeless desert (never oscillates backward)
        x, z = 0.0, 0.0
        xs = []
        for _ in range(5):
            wp = ex.propose_waypoint(x, z, step=24)
            self.assertEqual(wp['dir_name'], 'E')
            ex.record_move(x, z, wp['x'], wp['z'], wp)
            x, z = float(wp['x']), float(wp['z'])
            xs.append(x)
        self.assertEqual(xs, [24.0, 48.0, 72.0, 96.0, 120.0])

        # High peak stall (Y=119 like world-07) -> right-hand turns -> high_peak_descend
        peak = SurfaceExplorer(cell_size=24, initial_heading=0)
        trap = None
        for _ in range(5):
            wp = peak.propose_waypoint(73.5, -15.5, step=18)
            peak.record_move(73.5, -15.5, 73.5, -15.5, wp, in_water=False)
            trap = peak.classify_trap(119.0, in_water=False)
            if trap:
                break
        self.assertEqual(trap, 'high_peak_descend')

        # Enclosed basin stall (Y=64) -> basin_climb_out
        basin = SurfaceExplorer(cell_size=24, initial_heading=0)
        trap_b = None
        for _ in range(5):
            wp = basin.propose_waypoint(0.0, 0.0, step=18)
            basin.record_move(0.0, 0.0, 0.0, 0.0, wp, in_water=False)
            trap_b = basin.classify_trap(64.0, in_water=False)
            if trap_b:
                break
        self.assertEqual(trap_b, 'basin_climb_out')

        # Tiny island surrounded by water -> island_swim + force_swim_out
        island = SurfaceExplorer(cell_size=24, initial_heading=0)
        trap_i = None
        for _ in range(5):
            wp = island.propose_waypoint(0.0, 0.0, step=18)
            island.record_move(0.0, 0.0, 0.0, 0.0, wp, in_water=True)
            trap_i = island.classify_trap(63.0, in_water=True)
            if trap_i:
                break
        self.assertEqual(trap_i, 'island_swim')
        self.assertTrue(island.force_swim_out)

    async def test_gather_wood_barren_peak_triggers_staircase_descent(self):
        pos = {'x': 73.5, 'y': 119.0, 'z': -15.5}
        dig_stair_calls = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(pos), 'health': 20, 'food': 20, 'is_day': True,
                    'inventory': {}, 'held_item': None, 'nearby_entities': [], 'nearby_blocks': {'names': ['stone']},
                }}}
            if name == 'dig_staircase':
                dig_stair_calls.append(args)
                pos['y'] -= 6.0
                pos['x'] += 6.0
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'collect_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'no_candidates', 'message': 'none'}}
            return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'path_not_found', 'message': 'cliff'}}

        g = AsyncMock()
        g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        await ex({'id': 'pk1', 'function': {'name': 'skill_gather_wood_and_tools'}}, {'target_logs': 8})
        self.assertTrue(dig_stair_calls, 'Barren Y=119 peak stall must trigger dig_staircase descent breakout')
        self.assertLess(pos['y'], 119.0)

    # ------------------------------------------------------------------
    # 2. Unified Bucket / Lava / Water State Machine (all 4 branches)
    # ------------------------------------------------------------------
    async def test_bucket_state_machine_empty_lava_and_water_locks_hot_stuff_then_fills_water(self):
        inv = {'bucket': 1}
        actions = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 20, 'z': 0}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                if args['block'] == 'lava':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'name': 'lava', 'position': {'x': 4, 'y': 20, 'z': 0}, 'properties': {'level': 0}},
                    ]}}
                if args['block'] == 'water':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'name': 'water', 'position': {'x': -4, 'y': 20, 'z': 0}, 'properties': {'level': 0}},
                    ]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'interact_with_item':
                actions.append((args['item'], args['position']))
                if args['item'] == 'bucket' and args['position']['x'] == 4:
                    inv['bucket'] -= 1
                    inv['lava_bucket'] = inv.get('lava_bucket', 0) + 1
                elif args['item'] == 'lava_bucket':
                    inv['lava_bucket'] -= 1
                    inv['bucket'] = inv.get('bucket', 0) + 1
                elif args['item'] == 'bucket' and args['position']['x'] == -4:
                    inv['bucket'] -= 1
                    inv['water_bucket'] = inv.get('water_bucket', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _mk_ctx('b1', {'position': {'x': 0, 'y': 20, 'z': 0}, 'health': 20, 'inventory': dict(inv), 'nearby_entities': []})
        res = await ex._sync_bucket_state(ctx)
        self.assertTrue(res['hot_stuff'])
        self.assertTrue(res['water_ready'])
        self.assertEqual(inv.get('water_bucket', 0), 1)
        self.assertEqual(inv.get('lava_bucket', 0), 0)
        self.assertEqual([a[0] for a in actions], ['bucket', 'lava_bucket', 'bucket'])

    async def test_bucket_state_machine_water_bucket_caches_in_1x1_pit_for_hot_stuff(self):
        inv = {'water_bucket': 1}
        pit_dug = []
        actions = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                if args['block'] == 'lava':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'name': 'lava', 'position': {'x': 4, 'y': -54, 'z': 0}, 'properties': {'level': 0}},
                    ]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                y = args['position']['y']
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'name': 'air' if y >= -54 else 'deepslate',
                }}}
            if name == 'dig_block':
                pit_dug.append(args['position'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            if name == 'interact_with_item':
                actions.append((args['item'], args['position']))
                if args['item'] == 'water_bucket':
                    inv['water_bucket'] -= 1
                    inv['bucket'] = inv.get('bucket', 0) + 1
                elif args['item'] == 'bucket' and args['position'] == {'x': 4, 'y': -54, 'z': 0}:
                    inv['bucket'] -= 1
                    inv['lava_bucket'] = inv.get('lava_bucket', 0) + 1
                elif args['item'] == 'lava_bucket':
                    inv['lava_bucket'] -= 1
                    inv['bucket'] = inv.get('bucket', 0) + 1
                elif args['item'] == 'bucket' and pit_dug and args['position'] == pit_dug[0]:
                    inv['bucket'] -= 1
                    inv['water_bucket'] = inv.get('water_bucket', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _mk_ctx('b2', {'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'inventory': dict(inv), 'nearby_entities': []})
        res = await ex._sync_bucket_state(ctx)
        self.assertTrue(res['hot_stuff'])
        self.assertTrue(res['water_ready'])
        self.assertEqual(len(pit_dug), 1)
        # Pit must be >=3 blocks away from lava at (4, -54, 0)
        self.assertGreaterEqual(((pit_dug[0]['x'] - 4) ** 2 + (pit_dug[0]['z'] - 0) ** 2) ** 0.5, 3.0)
        self.assertEqual([a[0] for a in actions], ['water_bucket', 'bucket', 'lava_bucket', 'bucket'])
        self.assertEqual(inv.get('water_bucket', 0), 1)
        self.assertEqual(inv.get('lava_bucket', 0), 0)

    async def test_bucket_ice_melt_creates_water_source_in_frozen_biome(self):
        inv = {'bucket': 1}
        ice_dug = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                if args['block'] == 'ice':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'name': 'ice', 'position': {'x': 3, 'y': 64, 'z': 0}},
                    ]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                ice_dug.append(args['position'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            if name == 'interact_with_item' and args['item'] == 'bucket':
                inv['bucket'] -= 1
                inv['water_bucket'] = inv.get('water_bucket', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _mk_ctx('ice1', {'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'inventory': dict(inv), 'nearby_entities': []})
        ok = await ex._try_melt_ice_for_water(ctx)
        self.assertTrue(ok)
        self.assertEqual(len(ice_dug), 1)
        self.assertEqual(inv.get('water_bucket', 0), 1)

    # ------------------------------------------------------------------
    # 3. Deep raw_iron=7 with ZERO fuel rescue (world-04 regression)
    # ------------------------------------------------------------------
    async def test_deep_raw_iron_zero_fuel_climbs_to_y0_for_coal_and_smelts(self):
        pos = {'x': 0.0, 'y': -51.0, 'z': 0.0}
        inv = {'raw_iron': 7, 'stick': 2, 'stone_pickaxe': 2, 'crafting_table': 1, 'furnace': 1, 'cobblestone': 32}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(pos), 'health': 20, 'food': 20, 'is_day': True,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                if pos['y'] >= 0.0 and inv.get('coal', 0) < 4:
                    inv['coal'] = inv.get('coal', 0) + 2
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            if name in ('navigate', 'navigate_1321'):
                tp = args.get('position') or {}
                if 'y' in tp:
                    pos['y'] = float(tp['y'])
                if 'x' in tp:
                    pos['x'] = float(tp['x'])
                if 'z' in tp:
                    pos['z'] = float(tp['z'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            if name == 'find_blocks':
                if args['block'] == 'coal_ore' and pos['y'] >= 0.0:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'name': 'coal_ore', 'position': {'x': int(pos['x']) + 2, 'y': int(pos['y']), 'z': int(pos['z'])}},
                    ]}}
                if args['block'] == 'furnace':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'name': 'furnace', 'position': {'x': int(pos['x']) + 1, 'y': int(pos['y']), 'z': int(pos['z'])}},
                    ]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'collect_blocks' and args.get('block') == 'coal_ore' and pos['y'] >= 0.0:
                inv['coal'] = inv.get('coal', 0) + 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'collected': 4}}}
            if name == 'place_nearby':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': int(pos['x']) + 1, 'y': int(pos['y']), 'z': int(pos['z'])}}}}
            if name == 'smelt':
                cnt = int(args['count'])
                inv['raw_iron'] -= cnt
                inv['coal'] = max(0, inv.get('coal', 0) - int(args.get('fuel_count', 1)))
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'produced': cnt}}}
            if name == 'craft':
                it = args['item']
                if it == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3 and inv.get('stick', 0) >= 2:
                    inv['iron_ingot'] -= 3
                    inv['stick'] -= 2
                    inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                elif it == 'bucket' and inv.get('iron_ingot', 0) >= 3:
                    inv['iron_ingot'] -= 3
                    inv['bucket'] = inv.get('bucket', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock()
        g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'w04', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 6})
        self.assertEqual(res['status'], 'succeeded')
        self.assertGreaterEqual(pos['y'], 0.0, 'Must climb to Y>=0 coal layer when holding raw_iron with 0 fuel at Y=-51')
        self.assertGreaterEqual(inv.get('iron_pickaxe', 0), 1)
        self.assertGreaterEqual(inv.get('bucket', 0), 1)

    # ------------------------------------------------------------------
    # 4. Nether Portal 4-corner scaffold placement & 0-water natural obsidian shortcut
    # ------------------------------------------------------------------
    async def test_portal_frame_builds_all_four_corners_and_uses_top_right_fallback(self):
        lay = compute_portal_layout((10, 63, 20), (1, 0, 0), (0, 0, 1))
        self.assertEqual(len(lay['bottom_corners']), 2)
        self.assertEqual(len(lay['top_corners']), 2)
        self.assertEqual(lay['top_corners'], [(10, 67, 20), (13, 67, 20)])

        world = {}
        for x in range(8, 16):
            for z in range(18, 24):
                world[(x, 62, z)] = 'stone'
                world[(x, 63, z)] = 'stone'
        # Make bottom_corners non-solid: short_grass on left bottom corner, air on right bottom corner!
        world[lay['bottom_corners'][0]] = 'short_grass'
        world[lay['bottom_corners'][1]] = 'air'

        inv = {'obsidian': 10, 'cobblestone': 8}
        placed_log = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 11, 'y': 64, 'z': 21}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                p = args['position']
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'name': world.get((p['x'], p['y'], p['z']), 'air'),
                }}}
            if name == 'dig_block':
                p = args['position']
                world[(p['x'], p['y'], p['z'])] = 'air'
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            if name == 'place_block':
                r = args['reference_position']
                face = args['face']
                fvec = {'up': (0, 1, 0), 'down': (0, -1, 0), 'east': (1, 0, 0), 'west': (-1, 0, 0), 'south': (0, 0, 1), 'north': (0, 0, -1)}[face]
                ref = (int(r['x']), int(r['y']), int(r['z']))
                tgt = (ref[0] + fvec[0], ref[1] + fvec[1], ref[2] + fvec[2])
                # Simulate top[1] failing when attaching to top[0], forcing fallback to top_right corner!
                if tgt == lay['top'][1] and ref == lay['top'][0]:
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'out_of_reach', 'message': 'far'}}
                if world.get(ref, 'air') in ('air', 'short_grass'):
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'no_support', 'message': 'non-solid ref'}}
                world[tgt] = args['item']
                inv[args['item']] = max(0, inv.get(args['item'], 0) - 1)
                placed_log.append((args['item'], tgt, ref))
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _mk_ctx('pf1', {'position': {'x': 11, 'y': 64, 'z': 21}, 'health': 20, 'inventory': dict(inv), 'nearby_entities': []})
        builder = NetherPortalBuilder(ex, ctx)
        ok, err = await builder._build_portal_frame(lay, 'cobblestone')
        self.assertTrue(ok, f'Portal frame failed: {err}')
        # All 4 corners must be solid cobblestone!
        for c in (*lay['bottom_corners'], *lay['top_corners']):
            self.assertEqual(world.get(c), 'cobblestone', f'Corner {c} should be cobblestone')
        # top[1] must have attached via top_right corner fallback!
        top1_entries = [e for e in placed_log if e[1] == lay['top'][1]]
        self.assertEqual(top1_entries[-1][2], lay['top_corners'][1])

    async def test_collect_obsidian_uses_64_block_ruined_portal_shortcut_with_zero_water_bucket(self):
        pos = {'x': 0.0, 'y': 64.0, 'z': 0.0}
        inv = {'diamond_pickaxe': 1, 'obsidian': 0}  # 0 bucket, 0 water_bucket!
        ruined_obs = {(35 + (i % 2), 64 + (i // 2), 0) for i in range(10)}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(pos), 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args.get('block') == 'obsidian':
                rad = float(args.get('radius', 16))
                out = []
                for ox, oy, oz in sorted(ruined_obs):
                    if ((ox - pos['x']) ** 2 + (oy - pos['y']) ** 2 + (oz - pos['z']) ** 2) ** 0.5 <= rad:
                        out.append({'name': 'obsidian', 'position': {'x': ox, 'y': oy, 'z': oz}})
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': out}}
            if name == 'inspect_block':
                p = args['position']
                t = (p['x'], p['y'], p['z'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'name': 'obsidian' if t in ruined_obs else ('stone' if p['y'] <= 63 else 'air'),
                }}}
            if name in ('navigate', 'navigate_1321'):
                tp = args.get('position') or {}
                if 'x' in tp:
                    pos['x'] = float(tp['x'])
                if 'z' in tp:
                    pos['z'] = float(tp['z'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True, 'position': dict(pos)}}}
            if name == 'dig_block':
                p = args['position']
                t = (p['x'], p['y'], p['z'])
                if t in ruined_obs:
                    ruined_obs.remove(t)
                    inv['obsidian'] = inv.get('obsidian', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _mk_ctx('ro1', {'position': dict(pos), 'health': 20, 'inventory': dict(inv), 'nearby_entities': []})
        builder = NetherPortalBuilder(ex, ctx)
        ok, meta = await builder._collect_obsidian(10)
        self.assertTrue(ok, meta)
        self.assertGreaterEqual(inv['obsidian'], 10)

    # ------------------------------------------------------------------
    # 5. v13.7 fixes: immediate _post cancellation on interrupt & respawn-safe stop_action
    # ------------------------------------------------------------------
    async def test_game_post_cancels_immediately_and_stop_action_tolerates_not_ready(self):
        import asyncio
        from harness.game import ACTION_SCOPE, GameClient
        from harness.runner import HarnessError

        game = GameClient.__new__(GameClient)
        game.active_scope = None
        calls = []

        async def fake_request(method, path, body=None):
            calls.append((method, path))
            if path == '/stop':
                raise HarnessError('not_ready', 'Bot is dead/respawning')
            return {'ok': True}

        game._request = fake_request

        # 1) Cancelled scope must immediately abort /get_block before hitting HTTP (prevents 5s drain timeout!)
        scope = {'cancelled': asyncio.Event(), 'done': asyncio.Event()}
        scope['cancelled'].set()
        tok = ACTION_SCOPE.set(scope)
        try:
            with self.assertRaises(HarnessError) as ctx_err:
                await game._post('/get_block', pos=[0, 64, 0])
            self.assertEqual(ctx_err.exception.code, 'interrupted')
            self.assertEqual(calls, [])
        finally:
            ACTION_SCOPE.reset(tok)

        # 2) stop_action must tolerate not_ready on instant creeper death and wait cleanly for scope['done']
        scope2 = {'cancelled': asyncio.Event(), 'done': asyncio.Event()}
        scope2['done'].set()
        game.active_scope = scope2
        await game.stop_action()
        self.assertTrue(scope2['cancelled'].is_set())
        self.assertEqual(calls, [('POST', '/stop')])

    # ------------------------------------------------------------------
    # 6. 3-tier Creeper Blast Shield reflex (inspired by bot_bridge/server.js)
    # ------------------------------------------------------------------
    async def test_creeper_blast_shield_places_block_closer_to_bot_and_retreats(self):
        placed = []
        navs = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'inspect_block':
                y = args['position']['y']
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'name': 'air' if y >= 64 else 'stone',
                }}}
            if name == 'place_block':
                placed.append(args)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            if name == 'navigate_1321':
                navs.append(args)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        obs = {
            'position': {'x': 0.5, 'y': 64.0, 'z': 0.5}, 'health': 20,
            'inventory': {'cobblestone': 8},
            'nearby_entities': [{'id': 77, 'name': 'creeper', 'type': 'hostile', 'position': {'x': 4.0, 'y': 64.0, 'z': 0.5}}],
        }
        ctx = _mk_ctx('cr1', obs)
        ok = await ex._creeper_blast_shield_reflex(ctx)
        self.assertTrue(ok)
        self.assertEqual(len(placed), 1)
        # Must place block directly adjacent to bot's feet at (1, 64, 0) on reference (1, 63, 0) face='up'
        self.assertEqual(placed[0]['item'], 'cobblestone')
        self.assertEqual(placed[0]['reference_position'], {'x': 1, 'y': 63, 'z': 0})
        self.assertEqual(placed[0]['face'], 'up')
        # Must step backward (negative X, away from creeper at X=4)
        self.assertTrue(navs and navs[0]['position']['x'] < 0)

    async def test_creeper_point_blank_with_shield_raises_shield_without_dropping_to_place_block(self):
        placed = []
        used = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'place_block':
                placed.append(args)
            elif name == 'use_item':
                used.append(args)
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        obs = {
            'position': {'x': 0.5, 'y': 64.0, 'z': 0.5}, 'health': 20,
            'inventory': {'cobblestone': 8, 'shield': 1}, 'offhand_item': 'shield',
            'nearby_entities': [{'id': 88, 'name': 'creeper', 'type': 'hostile', 'position': {'x': 2.2, 'y': 64.0, 'z': 0.5}}],
        }
        ctx = _mk_ctx('cr2', obs)
        ok = await ex._creeper_blast_shield_reflex(ctx)
        self.assertTrue(ok)
        # Point-blank (<2.5m) with shield MUST raise shield immediately, NOT waste ticks swapping to dirt!
        self.assertEqual(placed, [])
        self.assertEqual(len(used), 1)
        self.assertEqual(used[0]['item'], 'shield')
        self.assertEqual(used[0]['entity_id'], 88)

    async def test_refresh_obs_auto_triggers_creeper_blast_shield_mid_skill(self):
        placed = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0.5, 'y': 64.0, 'z': 0.5}, 'health': 20,
                    'inventory': {'dirt': 4},
                    'nearby_entities': [{'id': 99, 'name': 'creeper', 'type': 'hostile', 'position': {'x': 0.5, 'y': 64.0, 'z': 3.5}}],
                }}}
            if name == 'inspect_block':
                y = args['position']['y']
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'name': 'air' if y >= 64 else 'stone',
                }}}
            if name == 'place_block':
                placed.append(args)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'ok': True}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _mk_ctx('cr3', {'position': {'x': 0.5, 'y': 64.0, 'z': 0.5}, 'inventory': {'dirt': 4}})
        await ex._refresh_obs(ctx)
        self.assertEqual(len(placed), 1)
        self.assertEqual(placed[0]['item'], 'dirt')

