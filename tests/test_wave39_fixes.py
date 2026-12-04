"""Comprehensive unit tests for Wave-39 fixes:
- P0-1: Same-call sealed-corridor breakout + >12m follow-through & open-staircase away fallback + pre-descent water fill
- P0-2: Pocket crafting_table closed loop (no-floor wall-face placement, reject distant walled table, drop y-1 reclaim, exit invariant)
- P0-3: Opening 44-plank wood budget (no premature 12-plank stop) & strict no fake-success without pickaxe
- P0-4: stone_age 0s fast-fail & stick guard, _pick_fuel stick_keep fix, mine_iron wall-clock cap, safe_camp underground flag
- P1-1: SurfaceExplorer dry-island water_blocked/water_nearby -> island_swim + visible-tree daytime swim & oxygen guard
- P1-2: InterruptManager post-respawn breakable grace wakes on 1st real hit (hp<=17 after 2.5s)
- Step 6A: ContextMemory & compact_turn slim skill_* final_inventory/steps/errors out of Task prompt
"""
import asyncio
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from harness.context import ContextMemory, compact_turn
from harness.hybrid_skills import HybridSkillExecutor, _SkillContext
from harness.interrupts import InterruptManager
from harness.mine_iron import mine_iron
from harness.nether_portal import NetherPortalBuilder
from harness.runner import HarnessError, Mode
from harness.surface_explorer import SurfaceExplorer


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.initial_inv = dict(obs.get('inventory') or {})
        self.steps = []
        self.errors = []

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


class TestWave39Fixes(unittest.TestCase):
    # --- P0-1: Portal sealed-corridor same-call breakout & >12m follow-through ---
    def test_p0_1_same_call_breakout_clears_close_mob_past_12m(self):
        # Mob is 4.5m north behind a sealed wall: 1st 6-block dig reaches 10.5m (<=12m!),
        # so Wave-39A pushes one more 6-block dig to 16.5m (>12m) inside _breakout_or_abort in a SINGLE skill call!
        ctx = _FakeCtx({
            'position': {'x': 73.5, 'y': -32.0, 'z': -116.5},
            'time': {'is_day': True, 'time_of_day': 3000},
            'is_day': True,
            'health': 20.0,
            'inventory': {'bucket': 1, 'diamond_pickaxe': 1, 'cobbled_deepslate': 64},
            'nearby_entities': [
                {'name': 'cave_spider', 'type': 'hostile', 'position': {'x': 73.5, 'y': -32.0, 'z': -121.0}},
            ],
        })
        dig_calls = []

        class _FakeEx:
            _unreachable_liquid_coords = set()
            async def _refresh_obs(self, c): return True
            async def _run_escape_and_heal(self, c, args):
                raise AssertionError('Must not escape down staircase when sealed!')
            async def _substep(self, c, tool, args, record_step=True):
                if tool == 'inspect_block':
                    return True, {'name': 'deepslate'}, {}
                if tool == 'dig_tunnel':
                    dig_calls.append(dict(args))
                    if args['direction'] == 'south':
                        c.obs['position']['z'] += float(args['steps'])
                    return True, {'moved': args['steps']}, {}
                return False, {}, {}

        b = NetherPortalBuilder(_FakeEx(), ctx)
        ok_cont = asyncio.run(b._breakout_or_abort(0))
        self.assertTrue(ok_cont, '_breakout_or_abort must succeed in the same skill call!')
        self.assertEqual(len(dig_calls), 2, 'Close mob (4.5m) needs 2x 6-block digs to clear >12m!')
        self.assertTrue(all(d['direction'] == 'south' for d in dig_calls))
        self.assertGreater(abs(ctx.obs['position']['z'] - (-121.0)), 12.0)

    # --- P0-2: Pocket crafting_table closed loop ---
    def test_p0_2_wall_face_attachment_places_table_with_no_floor_and_no_pickaxe(self):
        # Exact world-03 Y=41 staircase trap: 0 pickaxes, open cell (11,41,10) has AIR floor below (11,40,10),
        # no cover blocks to build shelf, but SOLID wall at (12,41,10) -> MUST attach table to wall face 'west'!
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 10.5, 'y': 41.0, 'z': 10.5},
            'health': 20.0, 'food': 20,
            'inventory': {'crafting_table': 1, 'stick': 8, 'oak_planks': 14},
            'equipment': {},
        })
        placed = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                p = args['position']
                if (p['x'], p['y'], p['z']) == (11, 41, 10):
                    return True, {'name': 'cave_air'}, None
                if (p['x'], p['y'], p['z']) == (11, 40, 10):
                    return True, {'name': 'cave_air'}, None  # NO floor!
                if (p['x'], p['y'], p['z']) == (12, 41, 10):
                    return True, {'name': 'stone'}, None     # Solid east wall!
                return True, {'name': 'cave_air'}, None
            if tool == 'place_block':
                placed.append(dict(args))
                return True, {'placed': args['item']}, None
            return True, {}, None

        ex._substep = AsyncMock(side_effect=fake_substep)
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ok, _ = asyncio.run(ex._carve_alcove_and_place(ctx, 'crafting_table'))
        self.assertTrue(ok)
        self.assertEqual(len(placed), 1)
        self.assertEqual(placed[0]['reference_position'], {'x': 12, 'y': 41, 'z': 10})
        self.assertEqual(placed[0]['face'], 'west')

    def test_p0_2_pocket_table_ignores_walled_table_4m_away_and_places_locally(self):
        # Carrying pocket crafting_table=1 while an unreachable table sits 4.2m away -> MUST place locally!
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 0.5, 'y': 16.0, 'z': 0.5},
            'health': 20.0, 'food': 20,
            'inventory': {'crafting_table': 1},
            'equipment': {},
        })
        placed = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'crafting_table':
                return True, [{'position': {'x': 4, 'y': 16, 'z': 2}}], None  # dist=3.8m > 2.8m
            return True, {}, None

        async def fake_place_station(c, item):
            placed.append(item)
            return True, {'position': {'x': 1, 'y': 16, 'z': 0}}

        ex._substep = AsyncMock(side_effect=fake_substep)
        ex._place_station_nearby = AsyncMock(side_effect=fake_place_station)
        ok = asyncio.run(ex._ensure_crafting_table(ctx))
        self.assertTrue(ok)
        self.assertEqual(placed, ['crafting_table'])

    def test_p0_2_execute_skill_exit_reclaims_or_handcrafts_pocket_table(self):
        # Skill ends with crafting_table=0 and planks=6 (placed table lost) -> exit invariant ensures crafting_table>=1!
        inv = {'oak_planks': 6, 'wooden_pickaxe': 1}
        crafted = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 40, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'wooden_pickaxe', 'nearby_entities': [], 'nearby_blocks': {'names': []},
                }}}
            if name == 'craft' and args.get('item') == 'crafting_table':
                inv['oak_planks'] -= 4
                inv['crafting_table'] = inv.get('crafting_table', 0) + 1
                crafted.append('crafting_table')
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = asyncio.run(ex({'id': 'sc1', 'function': {'name': 'skill_safe_camp'}}, {}))
        self.assertEqual(res['status'], 'succeeded')
        self.assertEqual(inv.get('crafting_table'), 1)
        self.assertIn('crafting_table', crafted)
        # Also verifies P0-4 already_safe_underground flag!
        self.assertTrue(res['data']['result'].get('already_safe_underground'))

    # --- P0-3: Opening 44-plank wood budget & strict no fake-success ---
    def test_p0_3_gather_wood_forbids_fake_success_when_no_pickaxe_crafted(self):
        # Exact world-03 bug: enters with 0 pickaxes, planks=18, stick=8, crafting_table=1, placement always fails -> MUST fail!
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 121.5, 'y': 41.0, 'z': -50.6},
            'health': 20.0, 'food': 20,
            'inventory': {'oak_planks': 14, 'birch_planks': 4, 'stick': 8, 'crafting_table': 1, 'stone_sword': 1},
            'held_item': 'stone_sword',
            'nearby_blocks': {'names': []},
            'nearby_entities': [],
        })

        async def fake_substep(c, tool, args, record_step=True):
            if tool in ('place_nearby', 'place_block'):
                return False, {'code': 'no_support'}, None
            if tool == 'craft':
                return False, {'code': 'need_crafting_table'}, None
            return True, [], None

        ex._substep = AsyncMock(side_effect=fake_substep)
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._escape_water_to_dry_ground = AsyncMock()
        ex._reclaim_nearby_crafting_table = AsyncMock(return_value=False)
        ok, det = asyncio.run(ex._run_gather_wood_and_tools(ctx, {'target_logs': 6}))
        self.assertFalse(ok, 'gather_wood_and_tools MUST NOT return ok=True with 0 pickaxes!')
        self.assertIn(det.get('reason'), ('cannot_place_crafting_table', 'cannot_craft_wooden_pickaxe', 'underground_no_trees'))

    def test_p0_3_gather_wood_does_not_stop_early_at_12_planks(self):
        # Starting with 12 planks (only 3 logs!) on daytime surface must keep chopping until >=44 plank-equiv!
        inv = {'oak_planks': 12}
        collect_calls = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20, 'is_day': True,
                    'inventory': dict(inv), 'held_item': 'wooden_pickaxe' if inv.get('wooden_pickaxe') else None,
                    'nearby_entities': [], 'nearby_blocks': {'names': ['oak_log']},
                }}}
            if name == 'collect_blocks' and args.get('block') == 'oak_log':
                cnt = int(args.get('count', 1))
                collect_calls.append(cnt)
                inv['oak_log'] = inv.get('oak_log', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'collected': cnt}}}
            if name == 'craft':
                item = args['item']
                cnt = int(args.get('count', 1))
                if item == 'oak_planks':
                    inv['oak_log'] = max(0, inv.get('oak_log', 0) - max(1, (cnt + 3) // 4))
                    inv['oak_planks'] = inv.get('oak_planks', 0) + cnt
                elif item == 'stick':
                    inv['oak_planks'] = max(0, inv.get('oak_planks', 0) - max(2, cnt // 2))
                    inv['stick'] = inv.get('stick', 0) + cnt
                elif item == 'crafting_table':
                    inv['oak_planks'] = max(0, inv.get('oak_planks', 0) - 4)
                    inv['crafting_table'] = inv.get('crafting_table', 0) + 1
                elif item == 'wooden_pickaxe':
                    inv['oak_planks'] = max(0, inv.get('oak_planks', 0) - 3)
                    inv['stick'] = max(0, inv.get('stick', 0) - 2)
                    inv['wooden_pickaxe'] = inv.get('wooden_pickaxe', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = asyncio.run(ex({'id': 'w44', 'function': {'name': 'skill_gather_wood_and_tools'}}, {'target_logs': 6}))
        self.assertEqual(res['status'], 'succeeded')
        self.assertTrue(collect_calls, 'Must NOT stop early at 12 planks 鈥?must gather up to >=44 plank-equiv!')
        self.assertGreaterEqual(collect_calls[0], 8)
        self.assertGreaterEqual(inv.get('wooden_pickaxe', 0), 1)
        self.assertGreaterEqual(inv.get('stick', 0), 8)

    # --- P0-4: stone_age fast-fail & mine_iron wall-clock cap ---
    def test_p0_4_stone_age_fast_fails_without_calling_gather_wood(self):
        ex = HybridSkillExecutor(game=None, base_execute=AsyncMock())
        ctx = _FakeCtx({
            'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20, 'is_day': True,
            'inventory': {'stick': 4, 'spruce_planks': 2},  # Not enough for wooden_pickaxe + stone_pickaxe sticks!
            'nearby_entities': [], 'nearby_blocks': {'names': []},
        })
        ex._escape_water_to_dry_ground = AsyncMock()
        ex._run_gather_wood_and_tools = AsyncMock(side_effect=AssertionError('Must NOT run 150s gather_wood inside stone_age!'))
        ok, det = asyncio.run(ex._run_stone_age(ctx, {'target_cobblestone': 16}))
        self.assertFalse(ok)
        self.assertEqual(det.get('reason'), 'missing_wooden_pickaxe')

    def test_p0_4_mine_iron_respects_wall_clock_cap(self):
        from unittest.mock import patch
        class _SlowGame:
            async def _request(self, method, path, body=None):
                if path == '/status':
                    return {'pos': [0, 16, 0], 'health': 20}
                if path == '/inventory':
                    return {'items': [{'name': 'stone_pickaxe', 'count': 1}, {'name': 'cobblestone', 'count': 32}]}
                if path == '/blocks/find':
                    return {'blocks': []}
                return {'ok': True, 'steps': 1}
            async def _post(self, path, **kw):
                return await self._request('POST', path, kw)

        async def _slow_cut(*a, **kw):
            await asyncio.sleep(0.05)
            return 'east', {'steps_completed': 1}

        with patch('harness.mine_iron.cut_section', side_effect=_slow_cut):
            with self.assertRaises(HarnessError) as cm:
                asyncio.run(mine_iron(_SlowGame(), {'count': 6, 'max_steps': 200, 'max_wall_seconds': 0.02}))
        self.assertEqual(cm.exception.code, 'step_budget')

    def test_p1_2_embedded_mjs_syntax_and_unarmed_surface_escape_order(self):
        import shutil, subprocess
        emb = REPO / 'scripts/experiments/tick_interrupt/embedded.mjs'
        node_bin = shutil.which('node') or '/workspace/aimc/.runtime/node-v24.21.0-linux-x64/bin/node'
        chk = subprocess.run([node_bin, '--check', str(emb)], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, f'embedded.mjs syntax error: {chk.stderr}')
        txt = emb.read_text(encoding='utf-8')
        self.assertIn('unarmedSurface', txt)
        self.assertLess(txt.index('if(unarmedSurface)'), txt.index("return 'wall_stuck_melee'"))
        self.assertIn("bot.setControlState('jump',true)", txt)

    # --- P1-1: SurfaceExplorer dry-island swim trigger ---
    def test_p1_1_dry_island_water_blocked_triggers_island_swim(self):
        se = SurfaceExplorer(cell_size=24, initial_heading=0)
        # Bot is standing on DRY island land (in_water=False!), blocked twice by unsafe_route: deep water!
        wp1 = se.propose_waypoint(0.0, 0.0, step=18)
        self.assertFalse(se.record_move(0.0, 0.0, 0.5, 0.2, wp1, in_water=False, water_blocked=True))
        wp2 = se.propose_waypoint(0.5, 0.2, step=18)
        self.assertFalse(se.record_move(0.5, 0.2, 0.8, 0.4, wp2, in_water=False, water_blocked=True))
        trap = se.classify_trap(64.0, in_water=False, water_nearby=True)
        self.assertEqual(trap, 'island_swim')
        self.assertTrue(se.force_swim_out)

    # --- P1-2: Interrupt post-respawn grace wakes on 1st real combat hit ---
    def test_p1_2_interrupt_grace_breaks_on_first_spear_hit_hp15_after_2_5s(self):
        now = [100.0]
        mgr = InterruptManager(clock=lambda: now[0])
        mgr.register('entity_damage', lambda ev: ev.get('type') == 'hurt', priority=100)
        mgr.grant_replan_grace(12.0, breakable=True)

        # Hit at t+1.0s (<2.5s stale frame) stays suppressed
        now[0] = 101.0
        mgr.feed({'seq': 1, 'type': 'hurt', 'health': 15.0, 'damage': 5, 'source': 'spear'})
        self.assertFalse(mgr.check(Mode.THINKING))

        # World-01 exact reproduction: 1st spear hit at t+7.0s dropping HP 20->15 MUST break grace immediately!
        now[0] = 107.0
        mgr.feed({'seq': 2, 'type': 'hurt', 'health': 15.0, 'damage': 5, 'source': 'spear'})
        self.assertEqual(mgr.replan_grace_until, 0.0)
        self.assertTrue(mgr.check(Mode.THINKING))
        self.assertTrue(mgr.wake.is_set())

    # --- Step 6A: Task history slimming ---
    def test_step6a_context_memory_and_compact_turn_strip_skill_final_inventory(self):
        mem = ContextMemory()
        huge_inv = {f'item_{i}': i + 1 for i in range(35)}
        skill_res = {
            'tool': 'skill_smelt_iron_gear',
            'status': 'succeeded',
            'data': {'result': {
                'skill': 'skill_smelt_iron_gear', 'ok': True, 'step_count': 40,
                'steps': [{'tool': 'dig_block', 'ok': True}] * 6,
                'gained': {'iron_pickaxe': 2},
                'final_inventory': huge_inv,
                'errors': [{'tool': 'place_nearby', 'code': 'no_support'}],
                'health': 20,
            }},
        }
        mem.record(skill_res, {'target_ingots': 12})
        view = next(mem.views())
        op_res = view['confirmed_operations'][0]['result']
        self.assertNotIn('final_inventory', op_res)
        self.assertNotIn('steps', op_res)
        self.assertNotIn('errors', op_res)
        self.assertEqual(op_res['gained'], {'iron_pickaxe': 2})

        # Also check compact_turn strips final_inventory & steps from historical skill_* tool messages!
        compacted = compact_turn([{'role': 'tool', 'content': json.dumps(skill_res)}], fresh_observation=True)
        parsed = json.loads(compacted[0]['content'])
        self.assertNotIn('final_inventory', parsed['data']['result'])
        self.assertNotIn('steps', parsed['data']['result'])
        self.assertEqual(parsed['data']['result']['gained'], {'iron_pickaxe': 2})


if __name__ == '__main__':
    unittest.main()

