"""Wave-10 regression tests: creeper/mob-cavern avoidance in _ascend_staircase_steps and horizontal ceiling breakout."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


class Wave10SafeAscentTests(unittest.TestCase):
    def test_ascend_aborts_immediately_when_creeper_within_10_blocks(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 115.5, 'y': -46.0, 'z': -26.5},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'cobblestone': 64},
            'nearby_entities': [{'name': 'creeper', 'type': 'hostile', 'position': {'x': 115.5, 'y': -46.0, 'z': -32.4}}],
        })
        b = NetherPortalBuilder(ex, ctx)
        digs = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'dig_block':
                digs.append(args)
            return True, {}, None

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep):
                climbed = await b._ascend_staircase_steps('north', steps=8)
                self.assertEqual(climbed, 0)

        asyncio.run(run())
        self.assertEqual(digs, [], "Must NEVER dig forward when creeper is 5.9 blocks away!")

    def test_ascend_refuses_to_breach_cave_air_when_hostile_within_16_blocks(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': -211.5, 'y': -24.0, 'z': -270.5},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'cobblestone': 64},
            'nearby_entities': [{'name': 'skeleton', 'type': 'hostile', 'position': {'x': -211.5, 'y': -22.0, 'z': -282.5}}],
        })
        b = NetherPortalBuilder(ex, ctx)
        digs = []

        async def fake_inspect(pos):
            # North ahead opens into cave_air!
            if pos == (-212, -23, -273) or pos == (-212, -22, -273):
                return 'cave_air'
            return 'deepslate'

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'dig_block':
                digs.append(args)
            return True, {}, None

        async def run():
            with patch.object(b, '_inspect', side_effect=fake_inspect),                  patch.object(ex, '_substep', side_effect=fake_substep):
                climbed = await b._ascend_staircase_steps('north', steps=8)
                self.assertEqual(climbed, 0)

        asyncio.run(run())
        self.assertEqual(digs, [], "Must NOT breach into cave_air when skeleton is 12 blocks away!")

    def test_daytime_stick_rescue_uses_protected_tunnel_when_ceiling_blocks_ascent(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 180.5, 'y': -42.0, 'z': -395.5},
            'health': 16.0,
            'food': 18,
            'is_day': True,
            'time_of_day': 5300,
            'inventory': {'iron_pickaxe': 1, 'diamond': 3, 'crafting_table': 1, 'cobblestone': 64},
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
            'nearby_entities': [],
        })
        tunnel_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [], None
            if tool == 'dig_tunnel':
                tunnel_calls.append(dict(args))
                # Moving horizontally clears overhead block!
                c.obs['position']['x'] += 4.0
                return True, {'steps_completed': 4}, None
            return True, {}, None

        async def fake_ascend(self_b, direction, steps=8, **kwargs):
            if ctx.obs['position']['x'] < 182.0:
                return 0  # Overhead blocked at X=180.5!
            ctx.obs['position']['y'] = 62.0
            return 8

        async def fake_harvest(c):
            c.obs['inventory']['oak_log'] = 1
            return True

        async def fake_craft_boots(c):
            if c.obs['inventory'].get('oak_log', 0) > 0:
                c.obs['inventory']['diamond_pickaxe'] = 1
            return True

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()),                  patch.object(ex, '_harvest_nearby_log', side_effect=fake_harvest),                  patch.object(ex, '_craft_and_equip_diamond_boots', side_effect=fake_craft_boots),                  patch('harness.nether_portal.NetherPortalBuilder._ascend_staircase_steps', new=fake_ascend):
                ok, info = await ex._run_mine_diamond_boots(ctx, {'target_y': -54})
                self.assertTrue(ok)
                self.assertTrue(info.get('diamond_pickaxe'))

        asyncio.run(run())
        self.assertGreaterEqual(len(tunnel_calls), 1)
        self.assertTrue(tunnel_calls[0].get('protected'))


if __name__ == '__main__':
    unittest.main()
