"""Unit tests for Wave-38 fixes (2nd+ sealed tunnel away-from-mob breakout & 1x1 open station placement)."""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


class TestWave38Fixes(unittest.TestCase):
    def test_38a_second_sealed_stall_tunnels_away_through_solid_rock(self):
        ctx = _FakeCtx({
            'position': {'x': -43.5, 'y': -5.0, 'z': -202.5},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'health': 20.0,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1, 'iron_pickaxe': 2, 'cobbled_deepslate': 64},
            'nearby_entities': [
                {'name': 'zombie', 'type': 'hostile', 'position': {'x': -43.5, 'y': -5.0, 'z': -209.0}},
            ],
        })
        dig_calls = []

        class _FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _run_escape_and_heal(self, c, args):
                raise AssertionError('Should never escape down staircase when sealed!')
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'inspect_block':
                    return True, {'name': 'stone'}, {}
                if tool == 'dig_tunnel':
                    dig_calls.append(dict(args))
                    # Simulate moving 6 blocks south (away from zombie at z=-209)
                    c.obs['position']['z'] = -196.5
                    return True, {'moved': 6}, {}
                return False, {}, {}

        ex = _FakeEx()
        b = NetherPortalBuilder(ex, ctx)
        # 1st call: preserves Wave-27A behavior (no dig_tunnel yet, returns abort)
        res1 = asyncio.run(b._handle_zero_climb_breakout(0))
        self.assertEqual(res1, 'abort')
        self.assertEqual(dig_calls, [])
        # 2nd call at same sealed cell: digs 6-block protected tunnel SOUTH (away from zombie at north z=-209!)
        res2 = asyncio.run(b._handle_zero_climb_breakout(0))
        self.assertEqual(res2, 'continue')
        self.assertEqual(len(dig_calls), 1)
        self.assertEqual(dig_calls[0]['direction'], 'south')
        self.assertEqual(dig_calls[0]['steps'], 4)  # Wave-45: schema range=[1, 4]

    def test_38b_carve_alcove_places_table_in_1x1_air_recess_without_pickaxe(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 10.5, 'y': 41.0, 'z': 10.5},
            'health': 20.0, 'food': 20,
            'inventory': {'crafting_table': 1, 'cobblestone': 64, 'stick': 8},
            'equipment': {},
        })
        placed = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                p = args['position']
                # (11, 41, 10) is open air, (11, 42, 10) is stone ceiling, (11, 40, 10) is solid stone floor!
                if p == {'x': 11, 'y': 41, 'z': 10}:
                    return True, {'name': 'cave_air'}, None
                return True, {'name': 'stone'}, None
            if tool == 'place_block':
                placed.append(args)
                return True, {'placed': args['item']}, None
            return True, {}, None

        ex._substep = AsyncMock(side_effect=fake_substep)
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ok = asyncio.run(ex._carve_alcove_and_place(ctx, 'crafting_table'))
        self.assertTrue(ok)
        self.assertTrue(any(p.get('item') == 'crafting_table' for p in placed))


if __name__ == '__main__':
    unittest.main()
