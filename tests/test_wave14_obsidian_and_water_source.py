import asyncio
import unittest
from types import SimpleNamespace

from harness import game_tools
from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class FakeGame:
    def __init__(self):
        self.calls = []
        self.wait_calls = 0

    async def _post(self, path, **kwargs):
        self.calls.append((path, kwargs))
        if path == '/find_blocks':
            return {'blocks': [{'name': 'water', 'pos': [-120, -54, -240], 'dist': 6.0, 'properties': {'level': 0}}]}
        return {}

    async def wait_action(self, sec):
        self.wait_calls += 1


class TestWave14ObsidianAndWaterSource(unittest.TestCase):
    def test_find_blocks_properties_passthrough_schema_frozen(self):
        # Frozen LLM schema must NOT expose properties!
        params = game_tools.BY_NAME['find_blocks']['parameters']['properties']
        self.assertNotIn('properties', params)

        game = FakeGame()
        res = asyncio.run(game_tools.execute(game, 'find_blocks', {
            'block': 'water', 'radius': 16, 'limit': 40, 'properties': {'level': 0},
        }))
        self.assertEqual(len(res), 1)
        self.assertEqual(game.calls[0][0], '/find_blocks')
        self.assertEqual(game.calls[0][1].get('properties'), {'level': 0})

    def test_try_scoop_water_uses_level0_and_breaches_cardinal_wall(self):
        ex = object.__new__(HybridSkillExecutor)
        ex._unreachable_liquid_coords = set()
        ex._nearest_hostile_dist = lambda ctx: 99.0
        async def _noop(*a, **k): return True
        ex._safe_auto_eat = _noop
        ex._refresh_obs = _noop

        ctx = FakeCtx({
            'position': {'x': -94.5, 'y': 50.0, 'z': -437.5},
            'health': 20.0,
            'held_item': 'diamond_pickaxe',
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
        })
        seen_find_args = []
        dug = []
        interact_calls = [0]

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                seen_find_args.append(args)
                return True, [{'name': 'water', 'position': {'x': -97, 'y': 51, 'z': -438}, 'properties': {'level': 0}}], None
            if tool == 'interact_with_item':
                interact_calls[0] += 1
                if interact_calls[0] == 1:
                    return True, {'block': 'water', 'before': 'water', 'after': 'water', 'changed': False}, None
                c.obs['inventory']['bucket'] = 0
                c.obs['inventory']['water_bucket'] = 1
                return True, {'block': 'water', 'before': 'water', 'after': 'air', 'changed': True}, None
            if tool == 'inspect_block':
                pos = args['position']
                if (pos['x'], pos['y'], pos['z']) == (-96, 51, -438):
                    return True, {'name': 'stone'}, None
                return True, {'name': 'stone'}, None
            if tool == 'dig_block':
                dug.append((args['position']['x'], args['position']['y'], args['position']['z']))
                return True, {'dug': 'stone'}, None
            return False, None, None

        ex._substep = fake_substep
        ok = asyncio.run(ex._try_scoop_water_bucket(ctx, radius=16))
        self.assertTrue(ok)
        self.assertEqual(seen_find_args[0].get('properties'), {'level': 0})
        self.assertIn((-96, 51, -438), dug)
        self.assertEqual(ctx.inventory().get('water_bucket'), 1)

    def test_try_scoop_water_breaches_on_close_unsafe_route(self):
        ex = object.__new__(HybridSkillExecutor)
        ex._unreachable_liquid_coords = set()
        ex._nearest_hostile_dist = lambda ctx: 99.0
        async def _noop(*a, **k): return True
        ex._safe_auto_eat = _noop
        ex._refresh_obs = _noop

        ctx = FakeCtx({
            'position': {'x': -94.5, 'y': 50.0, 'z': -437.5},
            'health': 20.0,
            'held_item': 'diamond_pickaxe',
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
        })
        dug = []
        interact_calls = [0]

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [{'name': 'water', 'position': {'x': -97, 'y': 51, 'z': -438}, 'properties': {'level': 0}}], None
            if tool == 'interact_with_item':
                interact_calls[0] += 1
                if interact_calls[0] == 1:
                    return False, {'code': 'unsafe_route', 'message': 'Unsafe route: lava and deep water.'}, {}
                c.obs['inventory']['bucket'] = 0
                c.obs['inventory']['water_bucket'] = 1
                return True, {'changed': True}, None
            if tool == 'inspect_block':
                pos = args['position']
                if pos['y'] == 52:
                    return True, {'name': 'stone'}, None
                return True, {'name': 'stone'}, None
            if tool == 'dig_block':
                dug.append((args['position']['x'], args['position']['y'], args['position']['z']))
                return True, {'dug': 'stone'}, None
            return False, None, None

        ex._substep = fake_substep
        ok = asyncio.run(ex._try_scoop_water_bucket(ctx, radius=16))
        self.assertTrue(ok)
        self.assertIn((-96, 51, -438), dug)

    def test_night_tunnel_liquid_at_cut_breaches_wall_and_scoops(self):
        ctx = FakeCtx({
            'position': {'x': -94.5, 'y': 44.0, 'z': -437.5},
            'health': 20.0,
            'time': {'is_day': False, 'time_of_day': 15000},
            'is_day': False,
            'held_item': 'diamond_pickaxe',
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
        })
        breached = []
        interact_calls = [0]
        relocated = []

        class FakeEx:
            _unreachable_liquid_coords = set()
            game = FakeGame()
            async def _refresh_obs(self, c): return True
            async def _try_breach_1block_wall_to_water(self, c, wpos):
                breached.append(wpos)
                return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [{'name': 'water', 'position': {'x': -97, 'y': 45, 'z': -438}, 'properties': {'level': 0}}], None
                if tool == 'dig_tunnel':
                    return False, {'code': 'liquid_at_cut', 'details': {'block': 'water', 'position': {'x': -97, 'y': 45, 'z': -438}}}, None
                if tool == 'interact_with_item':
                    interact_calls[0] += 1
                    if interact_calls[0] == 1:
                        return True, {'changed': False}, None
                    c.obs['inventory']['bucket'] = 0
                    c.obs['inventory']['water_bucket'] = 1
                    return True, {'changed': True}, None
                return False, None, None

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def _no_local(*a, **k): return False
        async def _reloc(*a, **k):
            relocated.append(True)
            return True
        builder._try_acquire_local_water = _no_local
        builder._relocate_for_descent = _reloc

        ok = asyncio.run(builder._ensure_water_bucket())
        self.assertTrue(ok)
        self.assertEqual(len(breached), 1)
        self.assertEqual(ctx.inventory().get('water_bucket'), 1)
        self.assertTrue(relocated)

    def test_night_aquifer_never_ascends_above_y46(self):
        ctx = FakeCtx({
            'position': {'x': -94.5, 'y': 44.0, 'z': -437.5},
            'health': 20.0,
            'time': {'is_day': False, 'time_of_day': 15000},
            'is_day': False,
            'held_item': 'diamond_pickaxe',
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1},
        })
        ascend_called = []

        class FakeEx:
            _unreachable_liquid_coords = set()
            game = FakeGame()
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    # Water at Y=56 (surface-adjacent!) must NOT trigger nighttime ascent!
                    return True, [{'name': 'water', 'position': {'x': -95, 'y': 56, 'z': -438}, 'properties': {'level': 0}}], None
                if tool == 'dig_tunnel':
                    return True, {}, None
                return False, None, None

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def _no_local(*a, **k): return False
        async def _ascend(direction, steps=4):
            ascend_called.append((direction, steps))
            return steps
        builder._try_acquire_local_water = _no_local
        builder._ascend_staircase_steps = _ascend

        ok = asyncio.run(builder._ensure_water_bucket())
        self.assertFalse(ok)
        self.assertEqual(ascend_called, [])

    def test_mine_safe_obsidian_uses_collect_false_under_water_and_reaches_10(self):
        ctx = FakeCtx({
            'position': {'x': -128.7, 'y': -54.0, 'z': -242.7},
            'health': 20.0,
            'inventory': {'obsidian': 1, 'diamond_pickaxe': 1},
        })
        obs_blocks = [
            (-129, -55, -243),  # directly under feet (must skip!)
            (-130, -55, -243),
            (-129, -55, -244),
            (-130, -55, -244),
            (-128, -55, -244),
            (-128, -55, -245),
            (-127, -55, -243),
            (-127, -55, -244),
            (-127, -55, -242),
            (-128, -55, -242),
            (-129, -55, -242),
        ]
        dig_args = []

        class FakeEx:
            game = FakeGame()
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [{'name': 'obsidian', 'position': {'x': x, 'y': y, 'z': z}} for x, y, z in obs_blocks], None
                if tool == 'dig_block':
                    dig_args.append(args)
                    # Simulate real world: collect=True fails with unsafe_route when water is above!
                    if args.get('collect', True):
                        return False, {'code': 'unsafe_route', 'message': 'Unsafe route: lava and deep water.'}, {}
                    p = args['position']
                    tup = (p['x'], p['y'], p['z'])
                    if tup in obs_blocks:
                        obs_blocks.remove(tup)
                    # Simulate 1 missed drop and 9 collected drops -> must keep mining until real inv == 10!
                    if len(dig_args) != 2:
                        c.obs['inventory']['obsidian'] += 1
                    return True, {'dug': 'obsidian'}, None
                return False, None, None

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_inspect(pos):
            x, y, z = pos
            if y == -54:
                return 'water'
            return 'deepslate'
        builder._inspect = fake_inspect

        mined = asyncio.run(builder._mine_safe_obsidian_nearby(10, active_water_pos=None))
        self.assertEqual(ctx.inventory()['obsidian'], 10)
        self.assertEqual(mined, 9)
        self.assertEqual(len(dig_args), 10)  # 1 missed drop -> kept digging until actual inv reached 10!
        self.assertTrue(all(a.get('collect') is False for a in dig_args))

    def test_mine_safe_obsidian_retries_collect_false_on_unsafe_route(self):
        ctx = FakeCtx({
            'position': {'x': -128.5, 'y': -54.0, 'z': -242.5},
            'health': 20.0,
            'inventory': {'obsidian': 9, 'diamond_pickaxe': 1},
        })
        dig_calls = []

        class FakeEx:
            game = FakeGame()
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [{'name': 'obsidian', 'position': {'x': -130, 'y': -55, 'z': -243}}], None
                if tool == 'dig_block':
                    dig_calls.append(args.get('collect'))
                    if args.get('collect'):
                        return False, {'code': 'unsafe_route', 'message': 'Unsafe route: lava and deep water.'}, {}
                    c.obs['inventory']['obsidian'] += 1
                    return True, {'dug': 'obsidian'}, None
                return False, None, None

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_inspect(pos):
            return 'air' if pos[1] >= -54 else 'deepslate'
        builder._inspect = fake_inspect

        mined = asyncio.run(builder._mine_safe_obsidian_nearby(10, active_water_pos=None))
        self.assertEqual(ctx.inventory()['obsidian'], 10)
        self.assertEqual(mined, 1)
        self.assertEqual(dig_calls, [True, False])


if __name__ == '__main__':
    unittest.main()
