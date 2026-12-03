"""Wave-13 regression test: _relocate_for_descent never calls navigate_1321 dry-rock scan when blocked_cut/liquid is lava."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class _FakeSectionCache:
    async def find_dry_rock_landing(self, x, y, z, radius=12):
        return [(x + 4, y, z)]


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


class Wave13LavaRelocateTests(unittest.TestCase):
    def test_relocate_for_descent_skips_navigate_when_error_mentions_lava(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ex._section_cache = _FakeSectionCache()
        ctx = _FakeCtx({
            'position': {'x': -38.4, 'y': -3.0, 'z': -254.4},
            'health': 20.0,
            'inventory': {'diamond_pickaxe': 1, 'cobblestone': 64},
            'nearby_entities': [],
        })
        b = NetherPortalBuilder(ex, ctx)
        tools_called = []

        async def fake_substep(c, tool, args, record_step=True):
            tools_called.append(tool)
            if tool == 'dig_tunnel':
                c.obs['position']['x'] -= 4.0
                return True, {'steps_completed': 4}, None
            return True, {}, None

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()):
                ok = await b._relocate_for_descent(last_err_msg='blocked_cut at [-38, -2, -255]: lava', attempt=0)
                self.assertTrue(ok)

        asyncio.run(run())
        self.assertNotIn('navigate_1321', tools_called, "Must NEVER run blind navigate_1321 past a lava fall!")
        self.assertIn('dig_tunnel', tools_called)


if __name__ == '__main__':
    unittest.main()
