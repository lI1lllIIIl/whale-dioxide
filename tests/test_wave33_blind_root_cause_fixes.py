import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []
        self.seq = 0
        self.call_id = 'test-w33'
        self.frame = None
        self.initial_inv = dict(obs.get('inventory') or {})

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


async def _noop(*args, **kwargs):
    return False


class TestWave33BlindRootCauseFixes(unittest.TestCase):
    def test_33_h1_route_blocked_underground_triggers_breakout_tunnel(self):
        """Wave-33 H1 (world-04): route_blocked at Y=-54 must trigger underground dig_tunnel breakout, never loop in place."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._maintain_and_place_torch = _noop
        ex._reclaim_nearby_crafting_table = _noop
        ex._escape_water_to_dry_ground = _noop
        ex._ensure_cover_blocks = _noop
        ex._craft_and_equip_diamond_boots = _noop

        ctx = FakeCtx({
            'position': {'x': -380.5, 'y': -54.0, 'z': -35.5},
            'health': 20.0,
            'food': 20.0,
            'inventory': {
                'iron_pickaxe': 2,
                'stone_pickaxe': 1,
                'crafting_table': 1,
                'cobblestone': 32,
                'stick': 4,
            },
            'nearby_entities': [],
        })
        dig_tunnels = []
        step_calls = 0

        async def fake_substep(c, tool, args, record_step=True):
            nonlocal step_calls
            if tool == 'mine_diamonds_step':
                step_calls += 1
                if step_calls == 1:
                    return False, {'code': 'route_blocked', 'message': 'All four headings blocked'}, {}
                c.obs['inventory']['diamond'] = 4
                return True, {'diamonds_mined': 4, 'direction': 'east', 'steps_completed': 4}, {}
            if tool == 'dig_tunnel':
                dig_tunnels.append(args)
                c.obs['position']['x'] += 4.0
                return True, {'steps_completed': 4}, {}
            return True, {}, {}

        ex._substep = fake_substep
        asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 3}))
        self.assertGreaterEqual(len(dig_tunnels), 1, 'Expected underground route_blocked to invoke dig_tunnel breakout!')

    def test_33_h2_stagnant_descent_zero_cover_triggers_cover_refill(self):
        """Wave-33 H2 (world-03): stagnant_descent with 0 cover blocks must trigger _ensure_cover_blocks before & during dig_tunnel."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._maintain_and_place_torch = _noop
        ex._reclaim_nearby_crafting_table = _noop
        ex._escape_water_to_dry_ground = _noop
        ex._craft_and_equip_diamond_boots = _noop

        ctx = FakeCtx({
            'position': {'x': 300.5, 'y': -29.0, 'z': -807.5},
            'health': 20.0,
            'food': 20.0,
            'inventory': {
                'iron_pickaxe': 2,
                'stone_pickaxe': 2,
                'crafting_table': 1,
                'stick': 5,
            },
            'nearby_entities': [],
        })
        cover_calls = []

        async def fake_cover(c, *, min_blocks=12, min_stone=0):
            cover_calls.append(min_blocks)
            if len(cover_calls) >= 2:
                c.obs['inventory']['cobblestone'] = 12
                return True
            return False

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_diamonds_step':
                if c.obs['inventory'].get('cobblestone', 0) < 12:
                    return False, {'code': 'stagnant_descent'}, {}
                return True, {'diamonds_mined': 0, 'direction': 'east', 'steps_completed': 4}, {}
            if tool == 'dig_tunnel':
                if c.obs['inventory'].get('cobblestone', 0) < 4:
                    return False, {'code': 'no_building_blocks'}, {}
                return True, {'steps_completed': 4}, {}
            return True, {}, {}

        ex._ensure_cover_blocks = fake_cover
        ex._substep = fake_substep
        asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 2}))
        self.assertGreaterEqual(len(cover_calls), 2, 'Expected pre-descent + stagnant_descent cover block refill!')

    def test_33_h3_furnace_craft_immediately_reclaims_crafting_table(self):
        """Wave-33 H3 (world-01): crafting a furnace in _run_smelt_iron_gear must reclaim crafting_table immediately before any climb."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._ensure_cover_blocks = _noop
        ex._escape_water_to_dry_ground = _noop
        ex._maintain_and_place_torch = _noop
        ex._equip_best_weapon = _noop
        ex._collect_dry_ore = _noop
        ex._sync_bucket_state = lambda *a, **kw: asyncio.sleep(0, result={'hot_stuff': False})
        ex._try_grab_one_gravel = _noop

        ctx = FakeCtx({
            'position': {'x': -111.5, 'y': -17.0, 'z': -113.5},
            'health': 20.0,
            'food': 20.0,
            'is_day': False,
            'inventory': {
                'raw_iron': 3,
                'iron_pickaxe': 1,
                'cobblestone': 32,
                'crafting_table': 1,
                'stick': 4,
            },
            'nearby_entities': [],
        })
        events = []

        async def fake_safe_craft(c, item, count=1):
            events.append(('craft', item))
            if item == 'furnace':
                c.obs['inventory']['crafting_table'] = 0  # placed nearby to craft furnace
                c.obs['inventory']['furnace'] = 1
                return True, {}
            return False, {}

        async def fake_reclaim(c, max_dist=20.0, max_dy=5.0):
            events.append(('reclaim_table', max_dist))
            c.obs['inventory']['crafting_table'] = 1
            return True

        async def fake_place_station(c, item):
            events.append(('place_station', item))
            return True, {'position': {'x': -111, 'y': -16, 'z': -113}}

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks':
                return True, [], {}
            return False, {'code': 'no_candidates'}, {}

        ex._safe_craft = fake_safe_craft
        ex._reclaim_nearby_crafting_table = fake_reclaim
        ex._place_station_nearby = fake_place_station
        ex._substep = fake_substep
        asyncio.run(ex._run_smelt_iron_gear(ctx, {'target_ingots': 3}))
        craft_idx = events.index(('craft', 'furnace'))
        reclaim_idx = events.index(('reclaim_table', 10.0))
        place_idx = events.index(('place_station', 'furnace'))
        self.assertLess(craft_idx, reclaim_idx)
        self.assertLess(reclaim_idx, place_idx, 'crafting_table must be reclaimed right after crafting furnace!')

    def test_33_h4_underground_water_rescue_and_execute_skill_exit_guard(self):
        """Wave-33 H4 (world-02): underground submerged bot at Y=38 must plug/escape water AND _execute_skill must rescue before exit."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        ex._safe_auto_eat = _noop

        ctx = FakeCtx({
            'position': {'x': 114.5, 'y': 38.0, 'z': -14.5},
            'health': 18.0,
            'food': 20.0,
            'is_day': False,
            'in_water': True,
            'submerged': True,
            'oxygen': 10.0,
            'inventory': {'cobblestone': 16},
            'nearby_entities': [],
        })
        plugged = []

        async def fake_plug(c, hole_pos):
            plugged.append(hole_pos)
            c.obs['in_water'] = False
            c.obs['submerged'] = False
            c.obs['oxygen'] = 20.0
            return True

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                pos = args.get('position') or {}
                if (pos.get('x'), pos.get('y'), pos.get('z')) == (114, 40, -15):
                    return True, {'name': 'water'}, {}
                return True, {'name': 'stone'}, {}
            return True, [], {}

        ex._plug_water_breach_hole = fake_plug
        ex._substep = fake_substep
        rescued = asyncio.run(ex._escape_water_to_dry_ground(ctx))
        self.assertTrue(rescued)
        self.assertEqual(plugged, [(114, 40, -15)])

        # Also verify _execute_skill invokes _escape_water_to_dry_ground on exit when submerged
        ex2 = HybridSkillExecutor(game=None, base_execute=None)
        obs2 = {
            'position': {'x': 114.5, 'y': 38.0, 'z': -14.5},
            'health': 18.0, 'food': 20.0, 'in_water': True, 'submerged': True, 'oxygen': 11.0,
            'inventory': {'cobblestone': 16}, 'nearby_entities': [],
        }
        ex2._refresh_obs = lambda c: (setattr(c, 'obs', obs2) or asyncio.sleep(0, result=obs2))
        ex2._safe_auto_eat = _noop
        exit_rescues = []
        async def fake_esc(c):
            exit_rescues.append(True)
            obs2['in_water'] = False
            obs2['submerged'] = False
            return True
        ex2._escape_water_to_dry_ground = fake_esc
        ex2._run_smelt_iron_gear = lambda c, a: asyncio.sleep(0, result=(False, {'reason': 'need_raw_iron_or_ingots'}))
        res = asyncio.run(ex2._execute_skill({'id': 'c1'}, 'skill_smelt_iron_gear', {}))
        self.assertEqual(res['status'], 'failed')
        self.assertEqual(len(exit_rescues), 1, '_execute_skill must rescue submerged bot before returning to Thinking!')


if __name__ == '__main__':
    unittest.main()
