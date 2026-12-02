"""Wave-5 regression tests for mining unreachable-ore blacklisting, lava-sea/aquifer breakout, and crafting_table rescue."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from harness.game_skills import CUTS
from harness.hybrid_skills import HybridSkillExecutor
from harness.mine_diamonds import mine_diamonds_step
from harness.mine_iron import mine_iron
from harness.runner import HarnessError


class _FakeMiningGame:
    def __init__(self, pos=(0, 16, 0), ore_name='iron_ore', ore_pos=(2, 16, 0)):
        self.pos = pos
        self.ore_name = ore_name
        self.ore_pos = ore_pos
        self.dig_calls = []

    async def _request(self, method, path):
        if path == '/inventory':
            return {'items': [
                {'name': 'iron_pickaxe', 'count': 1},
                {'name': 'cobblestone', 'count': 32},
            ]}
        if path == '/observe':
            return {
                'position': {'x': self.pos[0] + 0.5, 'y': self.pos[1], 'z': self.pos[2] + 0.5},
                'held_item': 'iron_pickaxe',
            }
        return {}

    async def _post(self, path, **kwargs):
        if path == '/find_blocks':
            if self.ore_name in (kwargs.get('types') or ()):
                return {'blocks': [{'pos': list(self.ore_pos)}]}
            return {'blocks': []}
        if path == '/dig':
            self.dig_calls.append(tuple(kwargs['pos']))
            raise HarnessError('path_not_found', 'No path to the goal!')
        if path == '/equip':
            return {'ok': True}
        if path == '/get_block':
            return {'name': 'stone'}
        return {}


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []

    def inventory(self):
        inv = self.obs.get('inventory') or {}
        if isinstance(inv, dict):
            return dict(inv)
        out = {}
        for it in inv:
            if isinstance(it, dict):
                out[it['name']] = out.get(it['name'], 0) + int(it.get('count', 1))
        return out


class Wave5MiningAndTableTests(unittest.TestCase):
    def test_cuts_schema_remains_frozen_without_protected_param(self):
        for cut_name in ('dig_tunnel', 'dig_staircase'):
            props = CUTS[cut_name]['parameters']['properties']
            self.assertNotIn('protected', props)

    def test_mine_iron_blacklists_unreachable_ore(self):
        game = _FakeMiningGame(pos=(0, 16, 0), ore_name='iron_ore', ore_pos=(2, 16, 0))

        async def fake_cut_section(g, direction, descending, steps, **kwargs):
            g.pos = (1, 16, 0)
            return direction, {'steps_completed': 1, 'stopped': 'done'}

        async def run():
            with patch('harness.mine_iron.cut_section', side_effect=fake_cut_section),                  patch('harness.mine_iron.feet', side_effect=lambda g: g.pos),                  patch('harness.mine_iron.equip_pick', return_value='iron_pickaxe'),                  patch('harness.mining.check_cut_liquids', new=AsyncMock()):
                with self.assertRaises(HarnessError) as ctx:
                    await mine_iron(game, {'target_y': 16, 'count': 4, 'max_steps': 2})
                self.assertEqual(ctx.exception.code, 'step_budget')

        asyncio.run(run())
        self.assertEqual(len(game.dig_calls), 1)
        self.assertEqual(game.dig_calls[0], (2, 16, 0))

    def test_mine_diamonds_blacklists_unreachable_ore(self):
        game = _FakeMiningGame(pos=(0, -54, 0), ore_name='deepslate_diamond_ore', ore_pos=(2, -54, 0))

        async def fake_cut_section(g, direction, descending, steps, **kwargs):
            g.pos = (g.pos[0] + 1, -54, 0)
            return direction, {'steps_completed': 1, 'stopped': 'done'}

        async def run():
            with patch('harness.mine_diamonds.cut_section', side_effect=fake_cut_section),                  patch('harness.mine_diamonds.feet', side_effect=lambda g: g.pos),                  patch('harness.mine_diamonds.equip_pick', return_value='iron_pickaxe'),                  patch('harness.mine_diamonds.equip_tunnel_pick', return_value='iron_pickaxe'),                  patch('harness.mining.check_cut_liquids', new=AsyncMock()):
                await mine_diamonds_step(game, {'target_y': -54, 'target_diamonds': 4, 'max_steps': 2})

        asyncio.run(run())
        self.assertEqual(len(game.dig_calls), 1)
        self.assertEqual(game.dig_calls[0], (2, -54, 0))

    def test_lava_sea_climb_on_liquid_at_cut_and_protected_dig_tunnel(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        obs = {
            'position': {'x': 80.5, 'y': -58.0, 'z': -40.5},
            'health': 20.0,
            'food': 20,
            'time': {'isDay': False, 'timeOfDay': 15000},
            'held_item': 'iron_pickaxe',
            'inventory': {'iron_pickaxe': 2, 'cobblestone': 64, 'crafting_table': 1},
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
            'nearby_entities': [],
            'nearby_blocks': {'names': ['deepslate', 'lava']},
        }
        ctx = _FakeCtx(obs)
        ascend_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_diamonds_step':
                if c.obs['position']['y'] <= -55.0:
                    return False, {'code': 'liquid_at_cut', 'message': 'lava'}, None
                c.obs['inventory']['diamond'] = 3
                return True, {'diamonds_mined': 3, 'steps_completed': 4, 'visited_cells': []}, None
            return True, {}, None

        async def fake_ascend(self_b, direction, steps=8, **kwargs):
            ascend_calls.append((direction, steps))
            ctx.obs['position']['y'] = -54.0
            return 4

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()),                  patch.object(ex, '_safe_auto_eat', new=AsyncMock()),                  patch.object(ex, '_drop_junk_if_full', new=AsyncMock()),                  patch.object(ex, '_maintain_and_place_torch', new=AsyncMock()),                  patch.object(ex, '_craft_and_equip_diamond_boots', new=AsyncMock(return_value=True)),                  patch('harness.nether_portal.NetherPortalBuilder._ascend_staircase_steps', new=fake_ascend):
                await ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 2})

        asyncio.run(run())
        self.assertGreaterEqual(len(ascend_calls), 1)
        self.assertEqual(ctx.obs['position']['y'], -54.0)

    def test_aquifer_pocket_uses_protected_tunnel_and_underground_climb(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        obs = {
            'position': {'x': 85.5, 'y': 30.0, 'z': -86.5},
            'health': 20.0,
            'food': 20,
            'time': {'isDay': False, 'timeOfDay': 16000},
            'held_item': 'iron_pickaxe',
            'inventory': {'iron_pickaxe': 2, 'cobblestone': 64, 'crafting_table': 1},
            'equipment': {},
            'nearby_entities': [],
            'nearby_blocks': {'names': ['stone', 'water']},
        }
        ctx = _FakeCtx(obs)
        tunnel_args = []
        ascend_calls = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_diamonds_step':
                if c.obs['position']['y'] <= 31.0:
                    return False, {'code': 'stagnant_descent', 'message': 'water'}, None
                return True, {'diamonds_mined': 0, 'steps_completed': 4, 'visited_cells': []}, None
            if tool == 'dig_tunnel':
                tunnel_args.append(dict(args))
                if c.obs['position']['y'] <= 31.0:
                    return False, {'code': 'liquid_at_cut'}, None
                return True, {'steps_completed': 4}, None
            return True, {}, None

        async def fake_ascend(self_b, direction, steps=8, **kwargs):
            ascend_calls.append((direction, steps))
            ctx.obs['position']['y'] = 35.0
            return 5

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()),                  patch.object(ex, '_safe_auto_eat', new=AsyncMock()),                  patch.object(ex, '_drop_junk_if_full', new=AsyncMock()),                  patch.object(ex, '_maintain_and_place_torch', new=AsyncMock()),                  patch('harness.nether_portal.NetherPortalBuilder._ascend_staircase_steps', new=fake_ascend):
                await ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 2})

        asyncio.run(run())
        self.assertTrue(any(a.get('protected') is True for a in tunnel_args), f"Expected protected=True in {tunnel_args}")
        self.assertGreaterEqual(len(ascend_calls), 1)
        self.assertLessEqual(ctx.obs['position']['y'], 42.0)

    def test_need_crafting_table_never_surfaces_at_night(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        obs = {
            'position': {'x': 204.5, 'y': -55.0, 'z': -355.6},
            'health': 18.0,
            'food': 18,
            'time': {'isDay': False, 'timeOfDay': 16000},
            'held_item': 'iron_pickaxe',
            'inventory': {'iron_pickaxe': 1, 'diamond': 4, 'stick': 2},
            'equipment': {},
            'nearby_entities': [],
            'nearby_blocks': {'names': ['deepslate']},
        }
        ctx = _FakeCtx(obs)
        ascend_called = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [], None
            return False, {'code': 'need_crafting_table'}, None

        async def fake_ascend(self_b, direction, steps=8, **kwargs):
            ascend_called.append(direction)
            return 4

        async def run():
            with patch.object(ex, '_substep', side_effect=fake_substep),                  patch.object(ex, '_refresh_obs', new=AsyncMock()),                  patch.object(ex, '_craft_and_equip_diamond_boots', new=AsyncMock(return_value=False)),                  patch('harness.nether_portal.NetherPortalBuilder._ascend_staircase_steps', new=fake_ascend):
                ok, info = await ex._run_mine_diamond_boots(ctx, {'target_y': -54})
                self.assertFalse(ok)
                self.assertEqual(info.get('reason'), 'need_crafting_table')

        asyncio.run(run())
        self.assertEqual(ascend_called, [], "Must NEVER climb toward surface at night!")


if __name__ == '__main__':
    unittest.main()
