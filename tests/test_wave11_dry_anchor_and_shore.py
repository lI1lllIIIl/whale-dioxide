"""Wave-11 regression tests: dry-bank obsidian anchor (no lava walk / underwater dig) and surface river shore escape."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class _DummyGame:
    async def wait_action(self, sec):
        pass


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


class Wave11DryAnchorAndShoreTests(unittest.TestCase):
    def test_skips_obsidian_farther_than_3_6_blocks_during_active_water(self):
        ex = HybridSkillExecutor(game=_DummyGame(), base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 64.4, 'y': 22.0, 'z': -114.5},
            'health': 20.0,
            'in_water': False,
            'submerged': False,
            'inventory': {'diamond_pickaxe': 1, 'bucket': 1, 'obsidian': 0},
        })
        b = NetherPortalBuilder(ex, ctx)
        digs = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'obsidian':
                # 5.5 blocks away out over the lava lake (w02 exact coordinates!) -> MUST be skipped!
                return True, [{'position': {'x': 69, 'y': 21, 'z': -116}}], None
            if tool == 'dig_block':
                digs.append(args)
                return True, {}, None
            return True, {}, None

        async def fake_inspect(pos):
            if pos == (69, 22, -116):
                return 'water'
            return 'stone'

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()),                  patch.object(b, '_inspect', side_effect=fake_inspect):
                await b._mine_safe_obsidian_nearby(10, active_water_pos=(65, 22, -114), stand_pos=(64, 22, -114))

        asyncio.run(run())
        self.assertEqual(digs, [], "Must NEVER walk 5.5 blocks out onto lava lake to mine distant obsidian!")

    def test_escape_surface_water_to_shore_navigates_onto_dry_land(self):
        ex = HybridSkillExecutor(game=_DummyGame(), base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': -137.7, 'y': 60.2, 'z': -277.5},
            'health': 20.0,
            'in_water': True,
            'submerged': False,
            'inventory': {'water_bucket': 1, 'diamond_pickaxe': 1},
        })
        b = NetherPortalBuilder(ex, ctx)
        nav_targets = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'grass_block':
                return True, [{'position': {'x': -132, 'y': 63, 'z': -275}}], None
            if tool == 'find_blocks':
                return True, [], None
            if tool == 'navigate':
                nav_targets.append(args['position'])
                c.obs['position'] = {'x': -132.0, 'y': 64.0, 'z': -275.0}
                c.obs['in_water'] = False
                return True, {}, None
            return True, {}, None

        async def fake_inspect(pos):
            if pos in ((-132, 64, -275), (-132, 65, -275)):
                return 'air'
            if pos[1] <= 61:
                return 'water'
            return 'grass_block'

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()),                  patch.object(b, '_inspect', side_effect=fake_inspect):
                ok = await b._escape_surface_water_to_shore()
                self.assertTrue(ok)

        asyncio.run(run())
        self.assertEqual(nav_targets, [{'x': -132, 'y': 64, 'z': -275}])


if __name__ == '__main__':
    unittest.main()
