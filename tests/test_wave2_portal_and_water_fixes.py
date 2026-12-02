import unittest
from unittest.mock import AsyncMock

from harness import hybrid_skills as hs
from harness.nether_portal import NetherPortalBuilder
from harness.runner import HarnessError


def _ok(call, name, result):
    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': result}}


def _make_rle_section(cx, cy, cz, block_map, default='occluded'):
    grid = [default] * 4096
    for (x, y, z), name in block_map.items():
        if (x >> 4, y >> 4, z >> 4) == (cx, cy, cz):
            idx = ((y & 15) << 8) | ((z & 15) << 4) | (x & 15)
            grid[idx] = name
    palette, p_idx, data = [], {}, []
    cur, run = None, 0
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
            cur, run = idx, 1
    if cur is not None:
        data.append([cur, run])
    return {
        'section': [cx, cy, cz],
        'origin': [cx * 16, cy * 16, cz * 16],
        'size': [16, 16, 16],
        'order': 'yzx',
        'encoding': 'rle',
        'palette': palette,
        'data': data,
    }


class _FakeGame:
    def __init__(self, handler, post_handler=None):
        self._handler = handler
        self._post_handler = post_handler

    async def execute(self, call, args):
        return await self._handler(call, call['function']['name'], args)

    async def _post(self, path, **kw):
        if self._post_handler is not None:
            return await self._post_handler(path, **kw)
        raise HarnessError('unknown_endpoint', path)

    async def wait_action(self, sec):
        return None


class TestWave2PortalAndWaterFixes(unittest.IsolatedAsyncioTestCase):
    async def test_1_dig_1x1_safe_pit_works_in_narrow_staircase_side_niche(self):
        """Reproduces eval-081afa1 w04 stuck at Y=50 in 1x2 staircase holding lava_bucket!
        All open-air 2..3 block offsets are solid stone wall; Pass 2 must carve 1-block side niche + enclosed 1x1 pit."""
        pos = {'x': 0.5, 'y': 50.0, 'z': 0.5}
        inv = {'lava_bucket': 1, 'iron_pickaxe': 2, 'diamond_pickaxe': 1}
        dug = []

        async def handler(call, name, args):
            if name == 'observe':
                return _ok(call, name, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'iron_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []})
            if name == 'inspect_block':
                p = args['position']
                # Only (0, 50, 0) and (0, 51, 0) are air (narrow 1x2 staircase); all surrounding cells are stone!
                if (p['x'], p['z']) == (0, 0) and p['y'] in (50, 51):
                    return _ok(call, name, {'name': 'air'})
                return _ok(call, name, {'name': 'stone'})
            if name == 'dig_block':
                p = args['position']
                dug.append(((p['x'], p['y'], p['z']), args.get('tool')))
                return _ok(call, name, {'dug': 'stone'})
            if name == 'interact_with_item' and args.get('item') == 'lava_bucket':
                inv['lava_bucket'] = 0
                inv['bucket'] = 1
                return _ok(call, name, {'changed': True})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({'id': 'pit1'}, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'iron_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []}, dict(inv))
        ok = await ex._safely_dump_lava(ctx, avoid_water_pos={'x': 0, 'y': 62, 'z': 20})
        self.assertTrue(ok, 'Expected Pass 2 side-niche lava dump to succeed in narrow staircase!')
        self.assertEqual(inv['bucket'], 1)
        self.assertEqual(len(dug), 2, f'Expected 1 niche dig + 1 floor pit dig, got {dug}')
        self.assertEqual(dug[0][0][1], 50)
        self.assertEqual(dug[1][0][1], 49)
        self.assertEqual(dug[0][1], 'iron_pickaxe')
        self.assertEqual(dug[1][1], 'iron_pickaxe')

    async def test_2_ensure_water_bucket_stays_underground_at_night_and_tunnels_for_aquifer(self):
        """Strict nighttime safety rule: NEVER break onto surface at night; dig protected underground tunnels at Y<=44 and ascend once dawn arrives."""
        pos = {'x': 0.5, 'y': 44.0, 'z': 0.5}
        inv = {'bucket': 1, 'diamond_pickaxe': 1, 'iron_pickaxe': 2, 'cobblestone': 32}
        tunnel_calls = []
        is_day = {'flag': False}

        async def handler(call, name, args):
            if name == 'observe':
                return _ok(call, name, {
                    'position': dict(pos), 'inventory': dict(inv), 'held_item': 'iron_pickaxe',
                    'health': 20, 'food': 20, 'time': {'is_day': is_day['flag']}, 'nearby_entities': [],
                })
            if name == 'find_blocks':
                return _ok(call, name, [])
            if name == 'dig_tunnel':
                tunnel_calls.append(dict(args))
                # Simulate aquifer found on 2nd night tunnel burst!
                if len(tunnel_calls) >= 2:
                    inv['bucket'] = 0
                    inv['water_bucket'] = 1
                return _ok(call, name, {'steps_completed': 4})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext(
            {'id': 'wb1'},
            {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'iron_pickaxe', 'health': 20, 'food': 20, 'time': {'is_day': False}, 'nearby_entities': []},
            dict(inv),
        )
        builder = NetherPortalBuilder(ex, ctx)

        async def fake_ascend(direction, steps=8, **kw):
            raise AssertionError('MUST NOT ascend above Y=44 onto surface during night!')

        async def fake_local_water(*a, **kw):
            return int(ctx.inventory().get('water_bucket', 0)) > 0

        builder._ascend_staircase_steps = fake_ascend
        builder._try_acquire_local_water = fake_local_water
        builder._relocate_for_descent = AsyncMock(return_value=True)
        ok = await builder._ensure_water_bucket()
        self.assertTrue(ok)
        self.assertGreaterEqual(len(tunnel_calls), 2)
        self.assertTrue(all(c.get('protected') is True for c in tunnel_calls))

    async def test_3_mine_diamond_boots_reserves_sticks_for_diamond_pickaxe(self):
        """Reproduces eval-081afa1 w01 burning its last 2 sticks on a 2nd stone_pickaxe, leaving 0 sticks for diamond_pickaxe!"""
        pos = {'x': 0.5, 'y': -54.0, 'z': 0.5}
        inv = {
            'iron_pickaxe': 2,
            'stone_pickaxe': 1,
            'stick': 2,
            'diamond': 2,
            'cobblestone': 32,
            'crafting_table': 1,
        }
        crafted_items = []

        async def handler(call, name, args):
            if name == 'observe':
                return _ok(call, name, {
                    'position': dict(pos), 'inventory': dict(inv), 'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
                    'held_item': 'iron_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': [],
                })
            if name == 'find_blocks':
                if args.get('block') == 'crafting_table':
                    return _ok(call, name, [{'position': {'x': 1, 'y': -54, 'z': 0}}])
                return _ok(call, name, [])
            if name == 'craft':
                it = args['item']
                crafted_items.append(it)
                if it == 'stone_pickaxe' and inv.get('stick', 0) >= 2:
                    inv['stick'] -= 2
                    inv['stone_pickaxe'] = inv.get('stone_pickaxe', 0) + 1
                elif it == 'diamond_pickaxe' and inv.get('stick', 0) >= 2 and inv.get('diamond', 0) >= 3:
                    inv['stick'] -= 2
                    inv['diamond'] -= 3
                    inv['diamond_pickaxe'] = 1
                return _ok(call, name, {'inventory': dict(inv)})
            if name == 'mine_diamonds_step':
                inv['diamond'] = inv.get('diamond', 0) + 1
                return _ok(call, name, {'stopped': 'target_reached', 'steps_completed': 1, 'diamonds_in_inv': inv['diamond'], 'direction': 'north'})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext(
            {'id': 'w01'},
            {'position': dict(pos), 'inventory': dict(inv), 'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}}, 'held_item': 'iron_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []},
            dict(inv),
        )
        ok, res = await ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 3, 'craft_diamond_pickaxe': True})
        self.assertTrue(ok, f'Expected diamond_pickaxe craft to succeed, got {res}')
        self.assertNotIn('stone_pickaxe', crafted_items, 'MUST NOT burn reserved sticks on stone_pickaxe!')
        self.assertIn('diamond_pickaxe', crafted_items)

    async def test_4_portal_is_safe_to_dig_uses_section_cache_and_invalidation(self):
        """Verify NetherPortalBuilder._is_safe_to_dig avoids 5 neighbor /get_block calls via SectionCache and sees updates after dig."""
        bmap = {
            (2, 16, 2): 'stone',
            (1, 16, 2): 'air',  # exposed to tunnel!
        }
        get_block_calls = []

        async def post_h(path, **kw):
            if path == '/get_section':
                return _make_rle_section(kw['cx'], kw['cy'], kw['cz'], bmap, default='occluded')
            raise HarnessError('unknown_endpoint', path)

        async def handler(call, name, args):
            if name == 'inspect_block':
                get_block_calls.append(args['position'])
                return _ok(call, name, {'name': 'stone'})
            if name == 'dig_block':
                bmap[(2, 16, 2)] = 'air'
                return _ok(call, name, {'dug': 'stone', 'position': args['position']})
            return _ok(call, name, {})

        game = _FakeGame(handler, post_handler=post_h)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({'id': 'sc1'}, {'position': {'x': 1.5, 'y': 16, 'z': 2.5}, 'inventory': {}, 'health': 20, 'food': 20}, {})
        builder = NetherPortalBuilder(ex, ctx)

        safe = await builder._is_safe_to_dig((2, 16, 2))
        self.assertTrue(safe)
        self.assertEqual(get_block_calls, [], 'Exposed block + 5 occluded neighbors must resolve in 0 /get_block calls!')

        # Dig block -> _substep invalidates cache -> next _inspect sees updated air!
        await ex._substep(ctx, 'dig_block', {'position': {'x': 2, 'y': 16, 'z': 2}, 'collect': False})
        self.assertEqual(await builder._inspect((2, 16, 2)), 'air')


if __name__ == '__main__':
    unittest.main()

