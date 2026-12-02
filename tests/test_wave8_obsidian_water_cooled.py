"""Wave-8 regression test: water-covered edge obsidian beside lava is safely mined with collect=False."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from harness.nether_portal import NetherPortalBuilder


class _DummyGame:
    async def wait_action(self, sec):
        pass


class _DummyEx:
    def __init__(self):
        self.game = _DummyGame()
        self.dig_calls = []

    async def _substep(self, ctx, tool, args, record_step=True):
        if tool == 'find_blocks' and args.get('block') == 'obsidian':
            if self.dig_calls:
                return True, [], None
            return True, [{'position': {'x': -202, 'y': -59, 'z': -312}}], None
        if tool == 'dig_block':
            self.dig_calls.append(dict(args))
            return True, {'dug': 'obsidian'}, None
        if tool == 'navigate_1321':
            return True, {}, None
        return True, {}, None

    async def _refresh_obs(self, ctx):
        pass


class _DummyCtx:
    def __init__(self):
        self.obs = {
            'position': {'x': -202.5, 'y': -58.0, 'z': -310.5},
            'inventory': {'diamond_pickaxe': 1, 'water_bucket': 0, 'bucket': 1, 'obsidian': 0},
        }

    def inventory(self):
        return dict(self.obs['inventory'])


class Wave8ObsidianTests(unittest.TestCase):
    def test_water_covered_edge_obsidian_beside_lava_is_mined_with_defer_collect(self):
        ex = _DummyEx()
        ctx = _DummyCtx()
        b = NetherPortalBuilder(ex, ctx)

        world = {
            (-202, -59, -312): 'obsidian',
            (-202, -58, -312): 'water',    # water sitting directly on top!
            (-202, -60, -312): 'bedrock',
            (-201, -59, -312): 'lava',     # adjacent lava sea!
            (-203, -59, -312): 'deepslate',
            (-202, -59, -311): 'deepslate',
            (-202, -59, -313): 'lava',
            (-202, -58, -311): 'air',
        }

        async def fake_inspect(pos):
            return world.get(pos, 'deepslate')

        async def run():
            with patch.object(b, '_inspect', side_effect=fake_inspect):
                await b._mine_safe_obsidian_nearby(
                    10, active_water_pos=(-202, -58, -312), stand_pos=(-202, -58, -311)
                )

        asyncio.run(run())
        self.assertEqual(len(ex.dig_calls), 1)
        self.assertEqual(ex.dig_calls[0]['position'], {'x': -202, 'y': -59, 'z': -312})
        self.assertFalse(ex.dig_calls[0]['collect'])

    def test_dry_obsidian_beside_lava_is_still_skipped(self):
        ex = _DummyEx()
        ctx = _DummyCtx()
        b = NetherPortalBuilder(ex, ctx)

        world = {
            (-202, -59, -312): 'obsidian',
            (-202, -58, -312): 'air',      # NO water on top -> unsafe to dig beside lava!
            (-202, -60, -312): 'bedrock',
            (-201, -59, -312): 'lava',
            (-202, -58, -311): 'air',
        }

        async def fake_inspect(pos):
            return world.get(pos, 'deepslate')

        async def run():
            with patch.object(b, '_inspect', side_effect=fake_inspect):
                await b._mine_safe_obsidian_nearby(10, active_water_pos=None, stand_pos=(-202, -58, -311))

        asyncio.run(run())
        self.assertEqual(ex.dig_calls, [])


if __name__ == '__main__':
    unittest.main()
