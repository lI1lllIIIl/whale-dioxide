import asyncio
import unittest

from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave27SealedTunnelAndSafeDescent(unittest.TestCase):
    def test_27a_sealed_stone_tunnel_never_calls_escape_and_heal_down_staircase(self):
        # Reproduces Wave-26 world-01 at (-205.5, 23, -243.5): zombies 6.6m away behind SOLID stone walls!
        # MUST NOT call _run_escape_and_heal (which sprinted 20 blocks backwards down the staircase into a skeleton)!
        ctx = FakeCtx({
            'position': {'x': -205.5, 'y': 23.0, 'z': -243.5},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'health': 20.0,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1, 'iron_pickaxe': 1, 'cobblestone': 32},
            'nearby_entities': [
                {'name': 'zombie', 'type': 'hostile', 'position': {'x': -205.5, 'y': 23.0, 'z': -250.1}},
            ],
        })
        escape_calls = []
        dig_calls = []

        class FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _run_escape_and_heal(self, c, args):
                escape_calls.append(dict(args))
                return True, {'retreated': True}
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'inspect_block':
                    return True, {'name': 'stone'}, {}
                if tool == 'dig_tunnel':
                    dig_calls.append(args)
                    return True, {}, {}
                return False, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        res = asyncio.run(b._handle_zero_climb_breakout(0))
        self.assertEqual(res, 'abort')
        self.assertEqual(escape_calls, [], 'Sealed 1x2 stone tunnel MUST NOT run _run_escape_and_heal!')
        self.assertEqual(dig_calls, [])

    def test_27b_descend_staircase_seals_cave_breach_and_rotates_away_from_skeleton(self):
        # Reproduces Wave-26 world-02 at (45.6, -18, -238.5) breaching a skeleton@12.3m cave to the north!
        # MUST seal the open 2-block doorway north AND rotate staircase AWAY (south) into solid rock with steps<=4!
        ctx = FakeCtx({
            'position': {'x': 45.6, 'y': -18.0, 'z': -238.5},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'iron_pickaxe': 1, 'water_bucket': 1, 'cobblestone': 32},
            'nearby_entities': [
                {'name': 'skeleton', 'type': 'hostile', 'position': {'x': 45.6, 'y': -18.0, 'z': -250.8}},
            ],
        })
        world = {
            (45, -19, -240): 'deepslate',
            (45, -18, -240): 'air',   # breached cave doorway north toward skeleton!
            (45, -17, -240): 'air',
            (45, -18, -238): 'deepslate',  # solid rock south away from skeleton!
            (45, -19, -238): 'deepslate',
            (46, -18, -239): 'deepslate',
            (46, -19, -239): 'deepslate',
            (44, -18, -239): 'deepslate',
            (44, -19, -239): 'deepslate',
        }
        placed = []
        stairs = []

        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'inspect_block':
                    p = args['position']
                    return True, {'name': world.get((p['x'], p['y'], p['z']), 'deepslate')}, {}
                if tool == 'place_block':
                    ref = args['reference_position']
                    deltas = {'up': (0, 1, 0), 'down': (0, -1, 0), 'east': (1, 0, 0), 'west': (-1, 0, 0), 'south': (0, 0, 1), 'north': (0, 0, -1)}
                    dx, dy, dz = deltas[args['face']]
                    tgt = (ref['x'] + dx, ref['y'] + dy, ref['z'] + dz)
                    world[tgt] = args['item']
                    placed.append(tgt)
                    return True, {}, {}
                if tool == 'dig_staircase':
                    stairs.append(dict(args))
                    return True, {'steps_completed': args['steps']}, {}
                return False, {}, {}

        b = NetherPortalBuilder(FakeEx(), ctx)
        ok, _, _ = asyncio.run(b._safe_descend_staircase('north', steps=8))
        self.assertTrue(ok)
        self.assertIn((45, -18, -240), placed)
        self.assertIn((45, -17, -240), placed)
        self.assertEqual(len(stairs), 1)
        self.assertEqual(stairs[0]['direction'], 'south')
        self.assertLessEqual(stairs[0]['steps'], 4)


if __name__ == '__main__':
    unittest.main()
