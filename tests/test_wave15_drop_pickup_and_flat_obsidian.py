import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class FakeGame:
    async def wait_action(self, sec):
        return None


class TestWave15DropPickupAndFlatObsidian(unittest.TestCase):
    def test_pickup_parses_mc_agent_api_other_item_and_xcount_suffix(self):
        ex = object.__new__(HybridSkillExecutor)
        ex._nearest_hostile_dist = lambda ctx: 99.0
        async def _noop(*a, **k): return True
        ex._refresh_obs = _noop

        ctx = FakeCtx({
            'position': {'x': -128.7, 'y': -54.0, 'z': -242.7},
            'inventory': {'obsidian': 5},
            'nearby_entities': [
                # Exact mc-agent-api payload from world-01 [119]!
                {'id': 319, 'type': 'other', 'name': 'item', 'dist': 3.3, 'item': 'obsidianx7', 'position': {'x': -127.3, 'y': -57.0, 'z': -242.7}},
                {'id': 343, 'type': 'other', 'name': 'item', 'dist': 2.2, 'item': 'obsidianx1', 'position': {'x': -128.1, 'y': -56.0, 'z': -241.9}},
                {'id': 999, 'type': 'other', 'name': 'item', 'dist': 1.5, 'item': 'cobbled_deepslatex32', 'position': {'x': -128.0, 'y': -54.0, 'z': -242.0}},
            ],
        })
        nav_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'navigate_1321':
                nav_calls.append(args)
                if args.get('entity_id') == 343:
                    c.obs['inventory']['obsidian'] += 1
                    return True, {}, {}
                if args.get('entity_id') == 319:
                    # Simulate deep water unsafe_route -> should trigger safe rim fallback!
                    return False, {'code': 'unsafe_route', 'message': 'Unsafe route: deep water.'}, {}
                if 'position' in args:
                    c.obs['inventory']['obsidian'] += 7
                    return True, {}, {}
            if tool == 'inspect_block':
                return True, {'name': 'obsidian'}, {}
            return False, {}, {}

        ex._substep = fake_substep
        picked = asyncio.run(ex._pickup_valuable_drops(ctx, max_dist=5.5, targets=frozenset(('obsidian',))))
        self.assertEqual(picked, 2)
        self.assertEqual(ctx.inventory()['obsidian'], 13)
        # Must NOT try to pick up cobbled_deepslatex32 (entity 999)
        self.assertTrue(all(a.get('entity_id') != 999 for a in nav_calls))
        # Must attempt safe rim position fallback on entity 319
        rim_calls = [a for a in nav_calls if 'position' in a]
        self.assertEqual(len(rim_calls), 1)
        self.assertEqual(rim_calls[0]['position']['y'], -55)

    def test_mine_safe_obsidian_prefers_flat_layer_and_sweeps_drops(self):
        ctx = FakeCtx({
            'position': {'x': -128.7, 'y': -54.0, 'z': -242.7},
            'health': 20.0,
            'inventory': {'obsidian': 5, 'diamond_pickaxe': 1},
        })
        obs_blocks = [
            (-129, -56, -243),  # deeper pit (closer dist, lower y)
            (-130, -55, -243),  # flat top layer y=-55
            (-129, -55, -244),  # flat top layer y=-55
            (-128, -55, -244),  # flat top layer y=-55
            (-127, -55, -243),  # flat top layer y=-55
            (-127, -55, -242),  # flat top layer y=-55
        ]
        dug_order = []
        sweeps = []

        class FakeEx:
            game = FakeGame()
            async def _refresh_obs(self, c): return True
            async def _pickup_valuable_drops(self, c, *, max_dist=5.0, targets=None):
                sweeps.append((max_dist, targets))
                # Vacuum up the 3 deferred obsidian drops!
                c.obs['inventory']['obsidian'] += 3
                return 1
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'find_blocks':
                    return True, [{'name': 'obsidian', 'position': {'x': x, 'y': y, 'z': z}} for x, y, z in obs_blocks], {}
                if tool == 'dig_block':
                    p = args['position']
                    tup = (p['x'], p['y'], p['z'])
                    dug_order.append(tup)
                    if tup in obs_blocks:
                        obs_blocks.remove(tup)
                    # Simulate drops landing 2 blocks away (not auto-picked up)
                    return True, {'dug': 'obsidian'}, {}
                return False, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_inspect(pos):
            return 'water' if pos[1] == -54 else 'deepslate'
        builder._inspect = fake_inspect

        mined = asyncio.run(builder._mine_safe_obsidian_nearby(10, active_water_pos=None))
        # First 5 digs MUST all be flat layer y=-55 BEFORE touching y=-56!
        self.assertTrue(all(pos[1] == -55 for pos in dug_order[:5]), f"Expected flat y=-55 first, got {dug_order}")
        # Sweep triggered and reached target_obsidian=10!
        self.assertGreaterEqual(ctx.inventory()['obsidian'], 10)
        self.assertGreaterEqual(len(sweeps), 1)
        self.assertGreaterEqual(mined, 5)


if __name__ == '__main__':
    unittest.main()
