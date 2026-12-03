import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.get('inventory', {})


class TestWave20PickaxeGateAndUndergroundSafety(unittest.TestCase):
    def test_tunnel_dig_tool_strictly_preserves_iron_before_diamond_pickaxe(self):
        # WITHOUT diamond_pickaxe: MUST use stone_pickaxe to preserve iron_pickaxe for diamond ore!
        ctx_no_dp = FakeCtx({
            'held_item': 'iron_pickaxe',
            'inventory': {'stone_pickaxe': 1, 'iron_pickaxe': 1},
        })
        self.assertEqual(NetherPortalBuilder(object(), ctx_no_dp)._tunnel_dig_tool(), 'stone_pickaxe')

        # WITH diamond_pickaxe: use iron_pickaxe for fast tunneling while preserving diamond_pickaxe durability!
        ctx_with_dp = FakeCtx({
            'held_item': 'stone_pickaxe',
            'inventory': {'stone_pickaxe': 1, 'iron_pickaxe': 1, 'diamond_pickaxe': 1},
        })
        self.assertEqual(NetherPortalBuilder(object(), ctx_with_dp)._tunnel_dig_tool(), 'iron_pickaxe')

    def test_breach_wall_uses_stone_before_diamond_pickaxe_and_iron_after(self):
        ex = object.__new__(HybridSkillExecutor)
        async def _noop(*a, **k): return True
        ex._refresh_obs = _noop

        # No diamond_pickaxe -> must use stone_pickaxe, NOT burn iron_pickaxe!
        ctx = FakeCtx({
            'position': {'x': -94.5, 'y': 50.0, 'z': -437.5},
            'held_item': 'iron_pickaxe',
            'inventory': {'bucket': 1, 'stone_pickaxe': 1, 'iron_pickaxe': 1},
        })
        digs = []
        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'stone'}, {}
            if tool == 'dig_block':
                digs.append(args)
                return True, {'dug': 'stone'}, {}
            return True, {}, {}
        ex._substep = fake_substep
        ok = asyncio.run(ex._try_breach_1block_wall_to_water(ctx, {'x': -97, 'y': 51, 'z': -438}))
        self.assertTrue(ok)
        self.assertEqual(digs[0].get('tool'), 'stone_pickaxe')

    def test_approach_liquid_blocks_y37_to_y40_skeleton_cave_detour(self):
        ex = object.__new__(HybridSkillExecutor)
        stepwise_called = []
        async def fake_stepwise(*a, **k):
            stepwise_called.append(True)
            return True
        ex._stepwise_move = fake_stepwise

        ctx = FakeCtx({'position': {'x': -215.5, 'y': 37.0, 'z': -337.5}, 'inventory': {'bucket': 1}})
        # Exact world-01 Wave-19 fatal scenario: water at Y=40 (dy=+3.0, dist=3.4) while bot at Y=37!
        ok = asyncio.run(ex._approach_liquid_safely(ctx, {'x': -215, 'y': 40, 'z': -339}))
        self.assertFalse(ok)
        self.assertEqual(stepwise_called, [])

    def test_ascend_aborts_instead_of_digging_stone_with_iron_sword_when_zero_pickaxes(self):
        ctx = FakeCtx({
            'position': {'x': 161.5, 'y': 12.0, 'z': -329.5},
            'held_item': 'iron_sword',
            'inventory': {'iron_sword': 1, 'stick': 1, 'cobblestone': 32},
            'nearby_entities': [],
        })
        dig_calls = []
        class FakeEx:
            async def _refresh_obs(self, c): return True
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'dig_block':
                    dig_calls.append(args)
                return True, {}, {}

        builder = NetherPortalBuilder(FakeEx(), ctx)
        async def fake_inspect(pos): return 'stone'
        async def fake_safe(pos): return True
        builder._inspect = fake_inspect
        builder._is_safe_to_dig = fake_safe

        climbed = asyncio.run(builder._ascend_staircase_steps('north', steps=8))
        self.assertEqual(climbed, 0)
        self.assertEqual(dig_calls, [])


if __name__ == '__main__':
    unittest.main()
