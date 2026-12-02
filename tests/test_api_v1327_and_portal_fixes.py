import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from harness import game_skills, game_tools, hybrid_skills as hs
from harness.interrupts import InterruptManager
from harness.mine_diamonds import mine_diamonds_step
from harness.mine_iron import mine_iron
from harness.native_interrupt import run_native_interrupt
from harness.nether_portal import NetherPortalBuilder
from harness.runner import HarnessError, Mode
from harness.section_cache import SectionCache, decode_section


def _ok(call, name, result):
    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': result}}


def _err(call, name, code, msg='', details=None):
    err = {'code': code, 'message': msg or code}
    if details is not None:
        err['details'] = details
    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': err}


def _make_rle_section(cx, cy, cz, block_map, default='air'):
    """Build a valid mc-agent-api v1.3.27 yzx RLE section response."""
    ox, oy, oz = cx * 16, cy * 16, cz * 16
    grid = [default] * 4096
    for (x, y, z), name in block_map.items():
        if (x >> 4, y >> 4, z >> 4) == (cx, cy, cz):
            idx = ((y & 15) << 8) | ((z & 15) << 4) | (x & 15)
            grid[idx] = name
    palette = []
    p_idx = {}
    data = []
    cur = None
    run = 0
    for name in grid:
        if name not in p_idx:
            p_idx[name] = len(palette)
            palette.append(name)
        idx = p_idx[name]
        if idx == cur:
            run += 1
        else:
            if cur is not None:
                data.append([cur, run])
            cur = idx
            run = 1
    if cur is not None:
        data.append([cur, run])
    return {
        'section': [cx, cy, cz],
        'origin': [ox, oy, oz],
        'size': [16, 16, 16],
        'order': 'yzx',
        'encoding': 'rle',
        'palette': palette,
        'data': data,
    }


class _FakeGame:
    def __init__(self, handler, post_handler=None, req_handler=None):
        self._handler = handler
        self._post_handler = post_handler
        self._req_handler = req_handler

    async def execute(self, call, args):
        name = call['function']['name']
        return await self._handler(call, name, args)

    async def _post(self, path, **kwargs):
        if self._post_handler is not None:
            return await self._post_handler(path, **kwargs)
        raise HarnessError('unknown_endpoint', f'unhandled {path}')

    async def _request(self, method, path):
        if self._req_handler is not None:
            return await self._req_handler(method, path)
        return {}

    async def wait_action(self, sec):
        return None


class TestApiV1327AndPortalFixes(unittest.IsolatedAsyncioTestCase):
    async def test_1_section_cache_rle_decode_occluded_and_dry_rock_landing(self):
        # Aquifer around (2, 39, 2), dry rock chamber at (8, 39, 2) with occluded sub-floor.
        bmap = {}
        for x in range(16):
            for z in range(16):
                bmap[(x, 37, z)] = 'occluded'
                bmap[(x, 38, z)] = 'stone'
                bmap[(x, 39, z)] = 'air'
                bmap[(x, 40, z)] = 'air'
        # Flood x in 0..4 with water at y=39 and y=38
        for x in range(0, 5):
            for z in range(0, 6):
                bmap[(x, 38, z)] = 'water'
                bmap[(x, 39, z)] = 'water'
        # Exposed dry stone wall block at (9, 39, 2) and water-adjacent stone at (5, 39, 2)
        bmap[(9, 39, 2)] = 'stone'
        bmap[(5, 39, 2)] = 'stone'

        calls = []

        async def post_h(path, **kw):
            calls.append((path, kw))
            if path == '/get_section':
                cx, cy, cz = kw['cx'], kw['cy'], kw['cz']
                if (cx, cy, cz) == (0, 2, 0):
                    return _make_rle_section(0, 2, 0, bmap, default='occluded')
                return _make_rle_section(cx, cy, cz, {}, default='occluded')
            raise HarnessError('unknown_endpoint', path)

        cache = SectionCache(_FakeGame(None, post_handler=post_h), ttl=5.0)
        self.assertEqual(await cache.block_at(8, 37, 2), 'occluded')
        self.assertEqual(await cache.block_at(8, 38, 2), 'stone')
        self.assertEqual(await cache.block_at(2, 39, 2), 'water')
        # Cached hit does not re-fetch (0, 2, 0)
        before_calls = len(calls)
        self.assertEqual(await cache.block_at(8, 39, 2), 'air')
        self.assertEqual(len(calls), before_calls)

        # Dry rock landing must stay clear of flooded pocket (x in 0..4, z in 0..5, plus 1-block water margin)
        landings = await cache.find_dry_rock_landing(2, 39, 2, radius=10, min_y_offset=-1, max_y_offset=1)
        self.assertTrue(landings)
        for lx, ly, lz in landings:
            self.assertFalse(lx <= 5 and lz <= 6, f'Landing {(lx, ly, lz)} is too close to water!')
            self.assertEqual(ly, 39)

        # Safe cover targets must skip (5, 39, 2) touching water and skip occluded blocks, but include (9, 39, 2)
        targets = await cache.find_safe_cover_targets(8, 39, 2, {'stone', 'dirt'}, stone_only=True, radius=4)
        coords_found = {(bx, by, bz) for bx, by, bz, _, _ in (targets or [])}
        self.assertIn((9, 39, 2), coords_found)
        self.assertNotIn((5, 39, 2), coords_found)
        self.assertNotIn((8, 38, 2), coords_found)  # directly beneath feet must never be mined
        self.assertNotIn((8, 37, 2), coords_found)  # occluded buried rock

        # Boundary invalidation clears both touching sections
        cache.invalidate(0, 32, 0)
        self.assertNotIn((0, 2, 0), cache._cache)

    async def test_2_section_cache_graceful_fallback_when_unsupported(self):
        cache = SectionCache(_FakeGame(None), ttl=5.0)
        self.assertIsNone(await cache.block_at(0, 64, 0))
        self.assertTrue(cache._unsupported)
        self.assertIsNone(await cache.find_safe_cover_targets(0, 64, 0, {'stone'}))
        self.assertIsNone(await cache.find_dry_rock_landing(0, 64, 0))

    async def test_3_game_tools_tool_override_keeps_model_schema_frozen(self):
        # Frozen v12.2 model schema MUST remain unchanged (no 'tool' property exposed to LLM)
        dig_model_spec = next(t for t in game_tools.TOOLS if t['name'] == 'dig_block')
        self.assertNotIn('tool', dig_model_spec['parameters']['properties'])

        posted = []

        async def post_h(path, **kw):
            posted.append((path, kw))
            if path == '/dig':
                target_b = kw.get('collection_target', 'stone')
                return {'dug': target_b, 'gained': {'cobblestone': 1, 'dirt': 1}, 'tool': kw.get('tool', 'auto')}
            if path == '/find_blocks':
                return {'blocks': [{'pos': [1, 64, 0]}]}
            return {}

        game = _FakeGame(None, post_handler=post_h)
        await game_tools.execute(game, 'dig_block', {'position': {'x': 1, 'y': 64, 'z': 0}, 'tool': 'minecraft:stone_pickaxe'})
        await game_tools.execute(game, 'dig_block', {'position': {'x': 2, 'y': 64, 'z': 0}})
        await game_tools.execute(game, 'collect_blocks', {'block': 'dirt', 'count': 1, 'radius': 8, 'tool': 'hand'})

        self.assertEqual(posted[0][1].get('tool'), 'stone_pickaxe')
        self.assertNotIn('tool', posted[1][1])
        self.assertEqual(posted[3][1].get('tool'), 'hand')

    async def test_4_mine_diamonds_step_uses_stone_pick_for_rock_hand_for_gravel_iron_for_diamond(self):
        pos = [0, -54, 0]
        world = {
            (0, -55, -1): 'deepslate',
            (0, -54, -1): 'deepslate',
            (0, -53, -1): 'gravel',
            (0, -52, -1): 'deepslate',
            (0, -55, -2): 'deepslate',
            (0, -54, -2): 'deepslate_diamond_ore',
            (0, -53, -2): 'deepslate',
            (0, -52, -2): 'deepslate',
        }
        inv_items = [
            {'name': 'iron_pickaxe', 'count': 1},
            {'name': 'stone_pickaxe', 'count': 1},
            {'name': 'cobblestone', 'count': 16},
        ]
        dig_calls = []

        async def req_h(method, path):
            if path == '/status':
                return {'pos': [pos[0] + 0.5, float(pos[1]), pos[2] + 0.5], 'on_ground': True}
            if path == '/inventory':
                return {'items': list(inv_items)}
            return {}

        async def post_h(path, **kw):
            if path == '/find_blocks':
                return {'blocks': []}
            if path == '/get_block':
                p = tuple(kw['pos'])
                return {'name': world.get(p, 'deepslate')}
            if path == '/equip':
                return {'equipped': kw['item']}
            if path == '/dig':
                p = tuple(kw['pos'])
                bname = world.get(p, 'deepslate')
                dig_calls.append((bname, kw.get('tool')))
                world[p] = 'air'
                gained = {'diamond': 1} if bname == 'deepslate_diamond_ore' else {}
                if gained:
                    inv_items.append({'name': 'diamond', 'count': 1})
                return {'dug': bname, 'gained': gained}
            if path == '/move_to':
                if 'pos' in kw:
                    pos[:] = list(kw['pos'])
                return {'pos': list(pos), 'distance_to_target': 0}
            return {}

        game = _FakeGame(None, post_handler=post_h, req_handler=req_h)
        res = await mine_diamonds_step(game, {'target_y': -54, 'target_diamonds': 1, 'max_steps': 3, 'direction': 'north'})
        self.assertEqual(res['stopped'], 'target_reached')
        by_block = {}
        for bname, tool in dig_calls:
            by_block.setdefault(bname, []).append(tool)
        self.assertTrue(by_block.get('deepslate') and all(t == 'stone_pickaxe' for t in by_block['deepslate']))
        self.assertEqual(by_block.get('gravel'), ['hand'])
        self.assertEqual(by_block.get('deepslate_diamond_ore'), ['iron_pickaxe'])

    async def test_5_cut_block_missing_item_falls_back_to_next_pickaxe_then_need_pickaxe(self):
        inv_items = [{'name': 'iron_pickaxe', 'count': 1}]
        seen_tools = []

        async def req_h(method, path):
            if path == '/inventory':
                return {'items': list(inv_items)}
            return {}

        async def post_h(path, **kw):
            if path == '/get_block':
                return {'name': 'stone'}
            if path == '/dig':
                seen_tools.append(kw.get('tool'))
                if kw.get('tool') == 'stone_pickaxe':
                    raise HarnessError('missing_item', 'stone_pickaxe broke')
                return {'dug': 'stone', 'gained': {}}
            return {}

        game = _FakeGame(None, post_handler=post_h, req_handler=req_h)
        ref = ['stone_pickaxe']
        n = await game_skills.cut_block(game, [1, 16, 0], 'stone', clear_falling=False, landing_y=16, dig_tool='stone_pickaxe', active_tool_ref=ref)
        self.assertEqual(n, 1)
        self.assertEqual(seen_tools, ['stone_pickaxe', 'iron_pickaxe'])
        self.assertEqual(ref[0], 'iron_pickaxe')

        # When zero pickaxes remain -> HarnessError('need_pickaxe')
        inv_items.clear()
        with self.assertRaises(HarnessError) as ctx_err:
            await game_skills.cut_block(game, [1, 16, 0], 'stone', clear_falling=False, landing_y=16, dig_tool='stone_pickaxe')
        self.assertEqual(ctx_err.exception.code, 'need_pickaxe')

    async def test_6_mine_iron_prefers_stone_pick_over_iron_pick(self):
        pos = [0, 16, 0]
        world = {
            (0, 15, -1): 'stone',
            (0, 16, -1): 'stone',
            (0, 17, -1): 'iron_ore',
            (0, 18, -1): 'stone',
        }
        inv_items = [
            {'name': 'iron_pickaxe', 'count': 1},
            {'name': 'stone_pickaxe', 'count': 1},
            {'name': 'cobblestone', 'count': 16},
        ]
        dig_tools = []

        async def req_h(method, path):
            if path == '/status':
                return {'pos': [pos[0] + 0.5, float(pos[1]), pos[2] + 0.5], 'on_ground': True}
            if path == '/inventory':
                return {'items': list(inv_items)}
            return {}

        async def post_h(path, **kw):
            if path == '/find_blocks':
                return {'blocks': []}
            if path == '/get_block':
                return {'name': world.get(tuple(kw['pos']), 'stone')}
            if path == '/equip':
                return {'equipped': kw['item']}
            if path == '/dig':
                p = tuple(kw['pos'])
                bname = world.get(p, 'stone')
                dig_tools.append((bname, kw.get('tool')))
                world[p] = 'air'
                return {'dug': bname, 'gained': {'raw_iron': 1} if bname == 'iron_ore' else {}}
            if path == '/move_to':
                if 'pos' in kw:
                    pos[:] = list(kw['pos'])
                return {'pos': list(pos), 'distance_to_target': 0}
            return {}

        game = _FakeGame(None, post_handler=post_h, req_handler=req_h)
        res = await mine_iron(game, {'target_y': 16, 'count': 1, 'max_steps': 4, 'direction': 'north'})
        self.assertEqual(res['raw_iron_mined'], 1)
        self.assertTrue(dig_tools)
        self.assertTrue(all(tool == 'stone_pickaxe' for _, tool in dig_tools), f'Expected stone_pickaxe everywhere, got {dig_tools}')

    async def test_7_nether_portal_aquifer_bank_none_relocates_via_section_cache(self):
        # Reproduce w01 Y=39 water-ringed aquifer: bank is None, dig_staircase fails with liquid_at_cut water.
        pos = {'x': 2.5, 'y': 39.0, 'z': 2.5}
        inv = {'diamond_pickaxe': 1, 'stone_pickaxe': 1, 'water_bucket': 1, 'flint_and_steel': 1, 'cobblestone': 32}
        in_water = {'flag': True}
        nav_calls = []
        stair_calls = []

        bmap = {}
        for x in range(16):
            for z in range(16):
                bmap[(x, 37, z)] = 'occluded'
                bmap[(x, 38, z)] = 'stone'
                bmap[(x, 39, z)] = 'air'
                bmap[(x, 40, z)] = 'air'
        for x in range(0, 5):
            for z in range(0, 6):
                bmap[(x, 38, z)] = 'water'
                bmap[(x, 39, z)] = 'water'

        async def post_h(path, **kw):
            if path == '/get_section':
                cx, cy, cz = kw['cx'], kw['cy'], kw['cz']
                if (cx, cy, cz) == (0, 2, 0):
                    return _make_rle_section(0, 2, 0, bmap, default='occluded')
                return _make_rle_section(cx, cy, cz, {}, default='occluded')
            raise HarnessError('unknown_endpoint', path)

        async def handler(call, name, args):
            if name == 'observe':
                return _ok(call, name, {
                    'position': dict(pos), 'inventory': dict(inv), 'held_item': 'stone_pickaxe',
                    'health': 20, 'food': 20, 'in_water': in_water['flag'], 'submerged': False, 'nearby_entities': [],
                })
            if name == 'find_blocks':
                if args.get('block') == 'lava':
                    return _ok(call, name, [{'position': {'x': -20, 'y': 12, 'z': -20}}])
                return _ok(call, name, [])
            if name == 'dig_staircase':
                stair_calls.append((pos['x'], pos['y'], args.get('tool')))
                if in_water['flag']:
                    return _err(call, name, 'liquid_at_cut', 'Liquid water', {'block': 'water'})
                # On dry rock, descent succeeds and we simulate obsidian ready to end loop cleanly!
                pos['y'] -= 8.0
                inv['obsidian'] = 10
                return _ok(call, name, {'steps_completed': 8})
            if name == 'navigate_1321':
                p = args['position']
                nav_calls.append((p['x'], p['y'], p['z']))
                pos['x'], pos['y'], pos['z'] = float(p['x']) + 0.5, float(p['y']), float(p['z']) + 0.5
                in_water['flag'] = False
                return _ok(call, name, {'position': dict(pos)})
            return _ok(call, name, {})

        game = _FakeGame(handler, post_handler=post_h)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext(
            {'id': 'p1'},
            {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'health': 20, 'food': 20, 'in_water': True, 'nearby_entities': []},
            dict(inv),
        )
        builder = NetherPortalBuilder(ex, ctx)
        # Force bank is None on cycle 0 so we hit the exact w01 branch!
        builder._select_lava_casting_bank = AsyncMock(return_value=None)
        ok, meta = await builder._collect_obsidian(10, max_segments=2)
        self.assertTrue(ok, f'Expected aquifer escape + descent recovery, got {meta}')
        self.assertTrue(nav_calls, 'Expected SectionCache dry-rock navigate_1321 call')
        self.assertFalse(nav_calls[0][0] <= 5 and nav_calls[0][2] <= 6, f'Expected dry landing outside flooded pocket, got {nav_calls[0]}')
        self.assertEqual(stair_calls[-1][2], 'stone_pickaxe')

        # Also verify explicit tool helpers
        self.assertEqual(builder._dig_tool_for('obsidian'), 'diamond_pickaxe')
        self.assertEqual(builder._dig_tool_for('gravel'), 'hand')
        self.assertEqual(builder._dig_tool_for('dark_oak_leaves'), 'hand')
        self.assertEqual(builder._dig_tool_for('stone'), 'stone_pickaxe')

    async def test_8_smelt_iron_climbs_from_y_minus_1_to_y14_and_max_steps_128(self):
        # Reproduce w04 trapped at Y=-1 iron desert!
        pos = {'x': 0.5, 'y': -1.0, 'z': 0.5}
        inv = {'stone_pickaxe': 2, 'cobblestone': 32, 'oak_planks': 16, 'stick': 8, 'crafting_table': 1, 'furnace': 1, 'coal': 8}
        mine_iron_calls = []

        async def handler(call, name, args):
            if name == 'observe':
                return _ok(call, name, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []})
            if name == 'find_blocks':
                if args.get('block') in ('crafting_table', 'furnace'):
                    return _ok(call, name, [{'position': {'x': 1, 'y': int(pos['y']), 'z': 0}}])
                return _ok(call, name, [])
            if name == 'mine_iron':
                mine_iron_calls.append((pos['y'], args.get('max_steps')))
                inv['raw_iron'] = inv.get('raw_iron', 0) + 9
                return _ok(call, name, {'raw_iron_mined': 9, 'steps_completed': 12})
            if name == 'smelt':
                c = int(args.get('count', 1))
                inv['raw_iron'] = max(0, inv.get('raw_iron', 0) - c)
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + c
                return _ok(call, name, {'smelted': c})
            if name == 'craft':
                it = args['item']
                if it == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3:
                    inv['iron_ingot'] -= 3
                    inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                elif it == 'bucket' and inv.get('iron_ingot', 0) >= 3:
                    inv['iron_ingot'] -= 3
                    inv['bucket'] = inv.get('bucket', 0) + 1
                return _ok(call, name, {'inventory': dict(inv)})
            return _ok(call, name, {})

        async def fake_ascend(self_builder, direction, steps=8, **kw):
            pos['y'] += float(steps)
            self_builder.ctx.obs['position'] = dict(pos)
            return steps

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({'id': 'w04'}, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []}, dict(inv))
        with patch.object(NetherPortalBuilder, '_ascend_staircase_steps', fake_ascend):
            ok, _ = await ex._run_smelt_iron_gear(ctx, {'target_ingots': 9})
        self.assertTrue(ok)
        self.assertTrue(mine_iron_calls)
        self.assertGreaterEqual(mine_iron_calls[0][0], 14.0, f'Must climb from Y=-1 to >=14 before mine_iron, got {mine_iron_calls}')
        self.assertEqual(mine_iron_calls[0][1], 128)

    async def test_9_surface_cover_goal_10_vs_underground_24(self):
        seen_min_blocks = []

        async def run_at_y(y_val):
            pos = {'x': 0.5, 'y': float(y_val), 'z': 0.5}
            inv = {'stone_pickaxe': 2, 'cobblestone': 4, 'oak_planks': 16, 'stick': 8, 'crafting_table': 2, 'furnace': 1, 'coal': 8}

            async def handler(call, name, args):
                if name == 'observe':
                    return _ok(call, name, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []})
                if name == 'find_blocks':
                    return _ok(call, name, [])
                if name == 'mine_iron':
                    inv['raw_iron'] = 9
                    return _ok(call, name, {'raw_iron_mined': 9, 'steps_completed': 4})
                if name == 'smelt':
                    c = int(args.get('count', 1))
                    inv['raw_iron'] = max(0, inv.get('raw_iron', 0) - c)
                    inv['iron_ingot'] = inv.get('iron_ingot', 0) + c
                    return _ok(call, name, {'smelted': c})
                if name == 'craft':
                    if args['item'] == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3:
                        inv['iron_ingot'] -= 3
                        inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                    return _ok(call, name, {'inventory': dict(inv)})
                return _ok(call, name, {})

            game = _FakeGame(handler)
            ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
            orig = ex._ensure_cover_blocks

            async def spy_cover(ctx_arg, *, min_blocks=hs.COVER_BLOCK_RESERVE, min_stone=0):
                seen_min_blocks.append((y_val, min_blocks))
                inv['cobblestone'] = max(inv.get('cobblestone', 0), min_blocks)
                ctx_arg.obs['inventory'] = dict(inv)
                return True

            ex._ensure_cover_blocks = spy_cover
            ctx = hs._SkillContext({'id': f'cov_{y_val}'}, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []}, dict(inv))
            await ex._run_smelt_iron_gear(ctx, {'target_ingots': 6})

        await run_at_y(64)
        await run_at_y(20)
        surface_goals = [mb for yv, mb in seen_min_blocks if yv == 64]
        under_goals = [mb for yv, mb in seen_min_blocks if yv == 20]
        self.assertTrue(surface_goals and all(g == 10 for g in surface_goals), f'Expected surface cover goal 10, got {seen_min_blocks}')
        self.assertTrue(under_goals and all(g == hs.COVER_BLOCK_RESERVE for g in under_goals), f'Expected underground cover goal 24, got {seen_min_blocks}')

    async def test_10_native_interrupt_death_grace_is_breakable_12s(self):
        now = [100.0]

        class _MockGame:
            async def _post(self, path, **kw):
                if path == '/ticks/start':
                    return {'can_handoff': True}
                if path == '/ticks/status':
                    return {'error': None, 'dead': True, 'ticks': 12}
                if path == '/ticks/stop':
                    return {'ticks': 12}
                return {}

            async def observe(self):
                return {}

        # Configure real InterruptManager with hurt trigger and monotonic clock
        from harness.interrupts import Trigger
        mgr = InterruptManager(clock=lambda: now[0])
        mgr.triggers = [Trigger('hurt', lambda e: e.get('type') == 'hurt', priority=10)]
        mgr.frame = {'id': 1, 'source': Mode.TASK.value, 'kill_entity_ids': [], 'events': [], 'task': {}}
        mgr.poll = AsyncMock(return_value=None)

        mode, _ = await run_native_interrupt(_MockGame(), mgr, 'world-02', lambda *a, **k: None)
        self.assertEqual(mode, Mode.THINKING)
        self.assertTrue(mgr.replan_grace_breakable, 'Death grace MUST be breakable!')
        self.assertLessEqual(mgr.replan_grace_until - now[0], 15.0, 'Death grace should be <=15s, not 45s!')

        # Simulate zombie hitting respawned bot 4.0s later while Thinking is still generating (hp=8 <= 10)
        mgr.frame = None
        now[0] += 4.0
        mgr.feed({'seq': 2, 'type': 'hurt', 'health': 8.0})
        self.assertLessEqual(mgr.replan_grace_until, now[0], 'Critical hurt hp<=10 after 3.5s MUST break replan grace!')


if __name__ == '__main__':
    unittest.main()

