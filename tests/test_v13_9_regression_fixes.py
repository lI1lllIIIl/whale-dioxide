"""Regression tests for all 10 systemic root causes excavated from eval-v13.8 (v13.9)."""
import asyncio
import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.hybrid_skills import HybridSkillExecutor, _SkillContext
from harness.interrupts import InterruptManager
from harness.mine_diamonds import mine_diamonds_step
from harness.nether_portal import NetherPortalBuilder, _is_non_solid_bank
from harness.runner import HarnessError, Mode, run_harness
from tests.test_harness import ModelDouble, call, options, reply, switch

ROOT = Path(__file__).resolve().parents[1]


class _DummyGame:
    def __init__(self, fn):
        self._fn = fn

    async def execute(self, call_obj, args=None):
        return await self._fn(call_obj, args)

    async def wait_action(self, _seconds=0.0):
        return None


class V139RegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_bug1_runner_strips_empty_bounce_poison_alerts_thinking_and_blocks_repeat_empty_bounce(self):
        """Reproduces w02/w04/w05/w06/w07 15-26m Turn-1 switch_mode(thinking, payload=null) paralysis."""
        seen_task_msgs = []
        seen_think_obs = []
        task_calls = 0

        async def task(messages, _tools):
            nonlocal task_calls
            task_calls += 1
            seen_task_msgs.append(messages)
            if task_calls in (1, 2):
                # Visit 1 empty bounce, Visit 2 first attempt empty bounce (must be blocked once!)
                return switch(f'b-{task_calls}', 'thinking', None)
            if task_calls == 3:
                # Retry turn inside Visit 2 sees empty_task_bounce_blocked -> executes real skill!
                return reply(call('run-smelt', 'skill_smelt_iron_gear', {'target_ingots': 6}))
            return reply()

        think_calls = 0

        async def thinking(messages, _tools):
            nonlocal think_calls
            think_calls += 1
            obs = json.loads(messages[-1]['content'])
            seen_think_obs.append(obs)
            return switch(f'assign-{think_calls}', 'task', json.dumps({'subgoal': 'Smelt iron', 'next_action': 'Call skill_smelt_iron_gear'}))

        async def execute(tool_call, _args):
            return {'call_id': tool_call['id'], 'tool': tool_call['function']['name'], 'status': 'succeeded', 'data': {'result': {'ok': True}}}

        state_obs = {
            'position': {'x': -194.5, 'y': -54.0, 'z': -209.5},
            'health': 20, 'is_day': False,
            'inventory': {'stone_pickaxe': 1, 'diamond': 0},
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
        }
        opts = options(task=ModelDouble(task), thinking=ModelDouble(thinking))
        opts.modes[Mode.TASK].tools = [{'name': 'skill_smelt_iron_gear', 'parameters': {'type': 'object', 'properties': {'target_ingots': {'type': 'integer'}}}}]
        opts.modes[Mode.TASK].execute = execute
        opts.modes[Mode.TASK].observe = lambda: asyncio.sleep(0, result=dict(state_obs))
        opts.modes[Mode.THINKING].observe = lambda: asyncio.sleep(0, result=dict(state_obs))
        opts.modes[Mode.TASK].history_turns = 4

        res = await run_harness(opts, 'initial')
        self.assertEqual(res['reason'], 'model_finished')

        # 1) Thinking received task_bounce_alert with accurate underground live_facts!
        self.assertIn('task_bounce_alert', seen_think_obs[0])
        facts = seen_think_obs[0]['task_bounce_alert']['live_facts']
        self.assertTrue(facts['is_underground'])
        self.assertEqual(facts['diamond_boots'], 1)
        self.assertEqual(facts['diamond_pickaxe'], 0)
        self.assertEqual(facts['diamond'], 0)

        # 2) Visit 2 Turn 1 Task context has ZERO 1-shot assistant switch_mode poison!
        visit2_msgs = seen_task_msgs[1]
        sw_assistants = [
            m for m in visit2_msgs
            if m.get('role') == 'assistant'
            and any((tc.get('function') or {}).get('name') == 'switch_mode' for tc in (m.get('tool_calls') or []))
        ]
        self.assertEqual(sw_assistants, [])

        # 3) Visit 2 Turn 2 saw empty_task_bounce_blocked and recovered into real skill call!
        visit2_retry = json.dumps(seen_task_msgs[2])
        self.assertIn('empty_task_bounce_blocked', visit2_retry)

    async def test_bug2_mine_diamonds_step_forbids_revisit_at_y_minus_54_and_flags_zero_displacement(self):
        """Reproduces world-01 22-minute -46 <-> -42 x144 treadmill."""
        seen_allow_revisit = []
        pos = [-46, -54, -60]

        class FakeGame:
            async def _request(self, _method, path):
                if path == '/status':
                    return {'pos': list(pos)}
                return {'items': [{'name': 'iron_pickaxe', 'count': 1}]}

            async def _post(self, path, **_kw):
                if path == '/find_blocks':
                    return {'blocks': []}
                return {}

        step_calls = 0

        async def fake_cut(_game, direction, descending, steps, **kw):
            nonlocal step_calls
            step_calls += 1
            seen_allow_revisit.append((descending, kw.get('allow_revisit')))
            # Simulate ping-pong back to start_pos in 2 cuts
            if step_calls == 1:
                pos[0] = -42
                return 'east', {'steps_completed': 4, 'stopped': 'done'}
            pos[0] = -46
            return 'west', {'steps_completed': 4, 'stopped': 'done'}

        with patch('harness.mine_diamonds.cut_section', side_effect=fake_cut), \
             patch('harness.mine_diamonds.equip_pick', return_value='iron_pickaxe'), \
             patch('harness.mine_diamonds.equip_tunnel_pick', return_value='iron_pickaxe'):
            with self.assertRaises(HarnessError) as cm:
                await mine_diamonds_step(FakeGame(), {'target_y': -54, 'max_steps': 8, 'direction': 'east', '_avoid_cells': []})
        self.assertEqual(cm.exception.code, 'stagnant_descent')
        self.assertTrue(seen_allow_revisit)
        for desc, allow_rev in seen_allow_revisit:
            self.assertFalse(desc)
            self.assertFalse(allow_rev)

    async def test_bug3_mine_diamond_boots_honest_failure_on_treadmill_and_pickaxe_exhausted_for_dpick(self):
        """Reproduces world-01 false ok=True with 0 diamonds & world-06 false ok=True with diamond_pickaxe=False."""
        # Case A: world-01 starts at Y=-54, runs segments with 0 diamonds and <12 net horizontal displacement -> ok=False!
        inv_a = {'iron_pickaxe': 1, 'crafting_table': 1, 'cobblestone': 32, 'stick': 4}
        pos_a = {'x': -46.0, 'y': -54.0, 'z': -60.0}

        async def exec_a(call_obj, _args=None):
            name = call_obj['function']['name']
            if name == 'observe':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(pos_a), 'health': 20, 'food': 20, 'inventory': dict(inv_a), 'nearby_entities': [], 'nearby_blocks': {'names': []},
                }}}
            if name == 'mine_diamonds_step':
                # Oscillate 2 blocks only
                pos_a['x'] = -44.0 if pos_a['x'] == -46.0 else -46.0
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'direction': 'east', 'steps_completed': 2, 'diamonds_in_inv': 0, 'visited_cells': [],
                }}}
            return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        ex_a = HybridSkillExecutor(_DummyGame(exec_a), exec_a)
        ctx_a = _SkillContext({'id': 'w1'}, {'position': dict(pos_a), 'health': 20, 'food': 20, 'inventory': dict(inv_a)}, dict(inv_a))
        ok_a, meta_a = await ex_a._run_mine_diamond_boots(ctx_a, {'target_y': -54, 'max_segments': 6})
        self.assertFalse(ok_a)
        self.assertEqual(meta_a.get('diamonds'), 0)

        # Case B: world-06 craft_diamond_pickaxe=True, crafts boots then iron_pickaxe breaks before diamond_pickaxe -> ok=False!
        inv_b = {'iron_pickaxe': 1, 'crafting_table': 1, 'cobblestone': 32, 'stick': 4, 'diamond': 0}
        eq_b = {}
        step_b = 0

        async def exec_b(call_obj, _args=None):
            nonlocal step_b
            name = call_obj['function']['name']
            if name == 'observe':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0.0, 'y': -54.0, 'z': 0.0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv_b), 'equipment': dict(eq_b), 'nearby_entities': [], 'nearby_blocks': {'names': []},
                }}}
            if name == 'mine_diamonds_step':
                step_b += 1
                if step_b == 1:
                    inv_b['diamond'] = 4
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'direction': 'north', 'diamonds_in_inv': 4}}}
                inv_b['iron_pickaxe'] = 0
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_pickaxe', 'message': 'broke'}}
            if name == 'craft' and (_args or {}).get('item') == 'diamond_boots':
                inv_b['diamond'] -= 4
                inv_b['diamond_boots'] = 1
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': 'diamond_boots', 'inventory': dict(inv_b)}}}
            if name == 'equip' and (_args or {}).get('item') == 'diamond_boots':
                inv_b.pop('diamond_boots', None)
                eq_b['feet'] = {'name': 'diamond_boots', 'count': 1}
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [] if name == 'find_blocks' else {}}}

        ex_b = HybridSkillExecutor(_DummyGame(exec_b), exec_b)
        ctx_b = _SkillContext({'id': 'w6'}, {'position': {'x': 0.0, 'y': -54.0, 'z': 0.0}, 'health': 20, 'food': 20, 'inventory': dict(inv_b), 'equipment': {}}, dict(inv_b))
        ok_b, meta_b = await ex_b._run_mine_diamond_boots(ctx_b, {'target_y': -54, 'max_segments': 4, 'craft_diamond_pickaxe': True})
        self.assertFalse(ok_b)
        self.assertTrue(meta_b.get('diamond_boots'))
        self.assertFalse(meta_b.get('diamond_pickaxe'))
        self.assertEqual(meta_b.get('reason'), 'pickaxe_exhausted')

    async def test_bug4_smelt_iron_at_y3_with_7_raw_iron_climbs_for_coal_or_reports_need_fuel(self):
        """Reproduces world-08 (y=3, raw_iron=7, coal=0, oak_planks=1): must climb above Y=3 for coal, or report need_fuel_to_smelt_iron."""
        inv = {'raw_iron': 7, 'iron_ingot': 1, 'oak_planks': 1, 'stick': 3, 'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 40}
        pos = {'x': 149.0, 'y': 3.0, 'z': -222.0}
        climbed_calls = []

        async def fake_exec(call_obj, args=None):
            name = call_obj['function']['name']
            args = args or {}
            if name == 'observe':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(pos), 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [], 'nearby_blocks': {'names': []},
                }}}
            if name == 'find_blocks':
                if args.get('block') == 'furnace':
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 148, 'y': int(pos['y']), 'z': -222}}]}}
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name in ('collect_blocks', 'mine_iron'):
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'insufficient_drops', 'message': 'none'}}
            return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        async def fake_ascend(self_np, heading, steps=8, **_kw):
            climbed_calls.append((heading, pos['y']))
            pos['y'] += 8.0
            return 8

        ex = HybridSkillExecutor(_DummyGame(fake_exec), fake_exec)
        ctx = _SkillContext({'id': 'w8'}, {'position': dict(pos), 'health': 20, 'food': 20, 'inventory': dict(inv)}, dict(inv))
        with patch.object(NetherPortalBuilder, '_ascend_staircase_steps', fake_ascend):
            ok, meta = await ex._run_smelt_iron_gear(ctx, {'target_ingots': 6})

        self.assertFalse(ok)
        self.assertTrue(climbed_calls, 'Must climb above Y=3 when raw_iron=7 and 0 fuel!')
        self.assertGreaterEqual(pos['y'], 52.0)
        self.assertEqual(meta.get('reason'), 'need_fuel_to_smelt_iron')

    async def test_bug5_try_scoop_water_bucket_breaches_wall_and_blacklists_unreachable(self):
        """Reproduces w04/w07/w08 clicking walled-off water 36 times with changed=False."""
        # Case A: 1-block stone wall -> digs mid block and succeeds on retry
        inv_a = {'bucket': 1, 'iron_pickaxe': 1}
        dug = []
        walled = {'broken': False}

        async def exec_a(call_obj, args=None):
            name = call_obj['function']['name']
            args = args or {}
            if name == 'observe':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': -320.5, 'y': 4.0, 'z': -36.5}, 'health': 20, 'food': 20,
                    'inventory': dict(inv_a), 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args.get('block') == 'water':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                    {'position': {'x': -321, 'y': 6, 'z': -39}, 'properties': {'level': 0}},
                ]}}
            if name == 'inspect_block':
                p = args.get('position') or {}
                if p.get('y', 0) >= 7:
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                dug.append(args.get('position'))
                walled['broken'] = True
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            if name == 'interact_with_item':
                if not walled['broken']:
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': 'water', 'changed': False}}}
                inv_a['bucket'] = 0
                inv_a['water_bucket'] = 1
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': 'water', 'changed': True}}}
            return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        ex_a = HybridSkillExecutor(_DummyGame(exec_a), exec_a)
        ctx_a = _SkillContext({'id': 'w4a'}, {'position': {'x': -320.5, 'y': 4.0, 'z': -36.5}, 'health': 20, 'food': 20, 'inventory': dict(inv_a)}, dict(inv_a))
        self.assertTrue(await ex_a._try_scoop_water_bucket(ctx_a, radius=16))
        self.assertEqual(len(dug), 1)

        # Case B: Still walled off -> blacklisted so 2nd call makes ZERO interact_with_item calls!
        inv_b = {'bucket': 1}
        interact_cnt = 0

        async def exec_b(call_obj, args=None):
            nonlocal interact_cnt
            name = call_obj['function']['name']
            args = args or {}
            if name == 'observe':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': -320.5, 'y': 4.0, 'z': -36.5}, 'health': 20, 'food': 20,
                    'inventory': dict(inv_b), 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args.get('block') == 'water':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                    {'position': {'x': -321, 'y': 5, 'z': -38}, 'properties': {'level': 0}},
                ]}}
            if name == 'interact_with_item':
                interact_cnt += 1
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': 'water', 'changed': False}}}
            return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        ex_b = HybridSkillExecutor(_DummyGame(exec_b), exec_b)
        ctx_b = _SkillContext({'id': 'w4b'}, {'position': {'x': -320.5, 'y': 4.0, 'z': -36.5}, 'health': 20, 'food': 20, 'inventory': dict(inv_b)}, dict(inv_b))
        self.assertFalse(await ex_b._try_scoop_water_bucket(ctx_b, radius=16))
        self.assertEqual(interact_cnt, 1)
        self.assertFalse(await ex_b._try_scoop_water_bucket(ctx_b, radius=16))
        self.assertEqual(interact_cnt, 1, 'Blacklisted walled-off water must NEVER be clicked again!')

    async def test_bug6_collect_obsidian_skips_enclosed_midlevel_lava_and_descends(self):
        """Reproduces world-02: enclosed lava at Y=-27 must be rejected and trigger staircase descent to Y=-54."""
        inv = {'diamond_pickaxe': 1, 'water_bucket': 1, 'cobblestone': 32}
        pos = {'x': 50.0, 'y': -27.0, 'z': -20.0}
        staircase_calls = []

        async def fake_exec(call_obj, args=None):
            name = call_obj['function']['name']
            args = args or {}
            if name == 'observe':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(pos), 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                if args.get('block') == 'lava':
                    if pos['y'] > -48:
                        return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                            {'position': {'x': 52, 'y': -27, 'z': -28}, 'properties': {'level': 0}},
                        ]}}
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'position': {'x': 52, 'y': -54, 'z': -28}, 'properties': {'level': 0}},
                    ]}}
                if args.get('block') == 'obsidian':
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                p = args.get('position') or {}
                key = (p['x'], p['y'], p['z'])
                if key == (52, -26, -28):
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'deepslate'}}}  # enclosed!
                if key == (52, -53, -28):
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
                if key in ((53, -54, -28), (54, -54, -28)):
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'deepslate'}}}
                if key in ((53, -53, -28), (53, -52, -28), (54, -53, -28), (54, -52, -28)):
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_staircase':
                staircase_calls.append(args)
                pos['y'] = -54.0
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'steps_completed': 8}}}
            if name in ('navigate', 'navigate_1321') and isinstance(args.get('position'), dict):
                for k in ('x', 'y', 'z'):
                    if k in args['position']:
                        pos[k] = float(args['position'][k])
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': dict(pos)}}}
            if name == 'interact_with_item':
                if args.get('item') == 'water_bucket':
                    inv['obsidian'] = 10  # simulate obsidian cast & mined
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'changed': True}}}
            return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        ex = HybridSkillExecutor(_DummyGame(fake_exec), fake_exec)
        ctx = _SkillContext({'id': 'w2'}, {'position': dict(pos), 'health': 20, 'food': 20, 'inventory': dict(inv)}, dict(inv))
        ok, meta = await NetherPortalBuilder(ex, ctx)._collect_obsidian(target_obsidian=10, get_hot_stuff=False)
        self.assertTrue(ok, f'Expected descent to open Y=-54 lava pool, got {meta}')
        self.assertTrue(staircase_calls, 'Must descend via dig_staircase after rejecting enclosed Y=-27 lava!')

    async def test_bug7_select_lava_casting_bank_rejects_pointed_dripstone_and_waterloggables(self):
        """Reproduces world-05 pointed_dripstone swallowing water_bucket."""
        self.assertTrue(_is_non_solid_bank('pointed_dripstone'))
        self.assertTrue(_is_non_solid_bank('minecraft:pointed_dripstone'))
        self.assertTrue(_is_non_solid_bank('cobblestone_slab'))
        self.assertTrue(_is_non_solid_bank('deepslate_tile_stairs'))
        self.assertFalse(_is_non_solid_bank('deepslate'))

        world_blocks = {
            (93, -16, -340): 'air',  # above lava
            # East bank (+1,0) is pointed_dripstone -> MUST BE REJECTED!
            (94, -17, -340): 'pointed_dripstone',
            (95, -17, -340): 'deepslate',
            (94, -16, -340): 'air', (94, -15, -340): 'air',
            (95, -16, -340): 'air', (95, -15, -340): 'air',
            # West bank (-1,0) is clean solid deepslate -> MUST BE CHOSEN!
            (92, -17, -340): 'deepslate',
            (91, -17, -340): 'deepslate',
            (92, -16, -340): 'air', (92, -15, -340): 'air',
            (91, -16, -340): 'air', (91, -15, -340): 'air',
        }

        async def fake_exec(call_obj, args=None):
            if call_obj['function']['name'] == 'inspect_block':
                p = args['position']
                return {'call_id': call_obj['id'], 'tool': 'inspect_block', 'status': 'succeeded',
                        'data': {'result': {'name': world_blocks.get((p['x'], p['y'], p['z']), 'lava')}}}
            return {'call_id': call_obj['id'], 'tool': call_obj['function']['name'], 'status': 'succeeded', 'data': {'result': {}}}

        ex = HybridSkillExecutor(_DummyGame(fake_exec), fake_exec)
        ctx = _SkillContext({'id': 'w5'}, {'position': {'x': 94.0, 'y': -16.0, 'z': -340.0}, 'inventory': {'water_bucket': 1}}, {'water_bucket': 1})
        bank = await NetherPortalBuilder(ex, ctx)._select_lava_casting_bank([{'position': {'x': 93, 'y': -17, 'z': -340}, 'properties': {'level': 0}}])
        self.assertIsNotNone(bank)
        self.assertEqual(bank['bank'], (92, -17, -340))

    async def test_bug8_liquid_at_cut_lava_triggers_immediate_hot_stuff_scoop(self):
        """Verifies mining into liquid_at_cut lava scoops Hot Stuff (+15) BEFORE turning away."""
        inv = {'iron_pickaxe': 1, 'bucket': 1, 'crafting_table': 1, 'cobblestone': 32, 'stick': 4}
        pos = {'x': 10.0, 'y': -54.0, 'z': 10.0}
        scooped_positions = []
        cut_cnt = 0

        async def fake_exec(call_obj, args=None):
            nonlocal cut_cnt
            name = call_obj['function']['name']
            args = args or {}
            if name == 'observe':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(pos), 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [], 'nearby_blocks': {'names': []},
                }}}
            if name == 'mine_diamonds_step':
                cut_cnt += 1
                if cut_cnt == 1:
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'liquid_at_cut', 'message': 'lava ahead'}}
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_pickaxe', 'message': 'done'}}
            if name == 'find_blocks' and args.get('block') == 'lava':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                    {'position': {'x': 10, 'y': -54, 'z': 8}, 'properties': {'level': 0}},
                ]}}
            if name == 'interact_with_item' and args.get('item') == 'bucket':
                scooped_positions.append(args.get('position'))
                inv['bucket'] = 0
                inv['lava_bucket'] = 1
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'changed': True}}}
            return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [] if name == 'find_blocks' else {}}}

        ex = HybridSkillExecutor(_DummyGame(fake_exec), fake_exec)
        ctx = _SkillContext({'id': 'hs'}, {'position': dict(pos), 'health': 20, 'food': 20, 'inventory': dict(inv)}, dict(inv))
        _ok, meta = await ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 2})
        self.assertTrue(meta.get('lava_scooped'))
        self.assertEqual(inv.get('lava_bucket'), 1)
        self.assertEqual(scooped_positions, [{'x': 10, 'y': -54, 'z': 8}])

    def test_bug9_embedded_and_shield_mjs_support_bogged_and_seal_cap(self):
        """Reproduces world-03 Death #1: bogged archery recognition + wall_stuck_seal capped to 2 tries + cooldown."""
        emb = (ROOT / 'scripts/experiments/tick_interrupt/embedded.mjs').read_text(encoding='utf-8')
        self.assertIn("mob.name==='bogged'", emb)
        self.assertIn("m.name==='bogged'", emb)
        self.assertIn('wallSealAttempts < 2', emb)
        self.assertIn('wallSealCooldownUntil', emb)

        # Verify null-safe shield.mjs mobHealth/bowObservation under node for bogged entity
        node_check = (
            "import('./scripts/experiments/tick_interrupt/shield.mjs').then(m => {"
            "const bot = { registry: { entitiesByName: {} }, entity: { position: { offset: () => ({}) } } };"
            "const hp = m.mobHealth(bot, { name: 'bogged', metadata: {}, health: 16 });"
            "if (hp !== 16) throw new Error('expected 16 got ' + hp);"
            "console.log('BOGGED_SHIELD_OK');"
            "})"
        )
        proc = subprocess.run(['node', '-e', node_check], cwd=str(ROOT), capture_output=True, text=True, check=True)
        self.assertIn('BOGGED_SHIELD_OK', proc.stdout)

    def test_bug10_interrupt_replan_grace_breaks_on_live_post_respawn_hurt(self):
        """Reproduces world-03 Death #2: live post-respawn hurt dropping HP<=14 after 2.5s must break replan_grace."""
        now = [100.0]
        mgr = InterruptManager(clock=lambda: now[0])
        mgr.register('entity_damage', lambda ev: ev.get('type') == 'hurt', priority=100)
        mgr.grant_replan_grace(8.0)

        # 1) Stale hurt at t+1.0s (<2.5s post-death) must remain suppressed by grace!
        now[0] = 101.0
        mgr.feed({'seq': 1, 'type': 'hurt', 'health': 4.0, 'damage': 3})
        self.assertFalse(mgr.check(Mode.THINKING))
        self.assertGreater(mgr.replan_grace_until, now[0])

        # 2) Live post-respawn zombie beatdown at t+4.0s dropping HP to 9.0 must break breakable grace & wake interrupt!
        now[0] = 104.0
        mgr.feed({'seq': 2, 'type': 'hurt', 'health': 9.0, 'damage': 3})
        self.assertEqual(mgr.replan_grace_until, 0.0)
        self.assertTrue(mgr.check(Mode.THINKING))
        self.assertTrue(mgr.wake.is_set())

        # 3) Unbreakable consecutive-death grace (45s) stays active even on hurt<=10 so Thinking can escape spawn!
        mgr.grant_replan_grace(45.0, breakable=False)
        now[0] = 110.0
        mgr.feed({'seq': 3, 'type': 'hurt', 'health': 7.0, 'damage': 3})
        self.assertFalse(mgr.check(Mode.THINKING))

    async def test_v13_10_bugA_refuses_to_pour_water_when_failed_to_reach_stand_ledge(self):
        """Reproduces eval-v13.9 world-01: failed navigate leaves bot at Y=-51 while pour is Y=-54 -> MUST NOT pour water!"""
        inv = {'diamond_pickaxe': 1, 'water_bucket': 1, 'cobblestone': 32}
        pos = {'x': -122.5, 'y': -51.0, 'z': -136.6}
        pours = []
        async def fake_exec(call_obj, args=None):
            name = call_obj['function']['name']
            args = args or {}
            if name == 'observe':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(pos), 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args.get('block') == 'lava':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                    {'position': {'x': -123, 'y': -55, 'z': -136}, 'properties': {'level': 0}},
                ]}}
            if name == 'inspect_block':
                p = args['position']
                k = (p['x'], p['y'], p['z'])
                if k in ((-124, -55, -136), (-125, -55, -136)):
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'deepslate'}}}
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
            if name in ('navigate', 'navigate_1321'):
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'unsafe_route', 'message': 'lava'}}
            if name == 'interact_with_item' and args.get('item') == 'water_bucket':
                pours.append(args)
            return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [] if name == 'find_blocks' else {}}}
        ex = HybridSkillExecutor(_DummyGame(fake_exec), fake_exec)
        ctx = _SkillContext({'id': 'w1_ledge'}, {'position': dict(pos), 'health': 20, 'food': 20, 'inventory': dict(inv)}, dict(inv))
        ok, _meta = await NetherPortalBuilder(ex, ctx)._collect_obsidian(target_obsidian=10, get_hot_stuff=False)
        self.assertFalse(ok)
        self.assertEqual(pours, [], 'Must NEVER pour water_bucket when bot did not arrive at stand!')
        self.assertEqual(inv.get('water_bucket'), 1)

    async def test_v13_10_bugB_smelt_iron_mines_for_bucket_when_holding_1_ingot_and_diamond_pickaxe(self):
        """Reproduces eval-v13.9 world-04: 0 bucket, 1 iron_ingot, 2 iron_pickaxe, 1 diamond_pickaxe must still mine iron for bucket!"""
        inv = {'iron_ingot': 1, 'iron_pickaxe': 2, 'diamond_pickaxe': 1, 'crafting_table': 1, 'furnace': 1, 'coal': 4, 'cobblestone': 32}
        mined_iron_calls = []
        async def fake_exec(call_obj, args=None):
            name = call_obj['function']['name']
            args = args or {}
            if name == 'observe':
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0.0, 'y': 11.0, 'z': 0.0}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': [], 'nearby_blocks': {'names': []},
                }}}
            if name == 'mine_iron':
                mined_iron_calls.append(args)
                inv['raw_iron'] = 3
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'raw_iron': 3}}}
            if name == 'find_blocks':
                if args.get('block') == 'furnace':
                    return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 1, 'y': 11, 'z': 0}}]}}
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'smelt':
                c = int(args.get('count', 1))
                inv['raw_iron'] = max(0, inv.get('raw_iron', 0) - c)
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + c
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': c}}}
            if name == 'craft' and args.get('item') == 'bucket':
                inv['iron_ingot'] -= 3
                inv['bucket'] = 1
                return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': 'bucket', 'inventory': dict(inv)}}}
            return {'call_id': call_obj['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
        ex = HybridSkillExecutor(_DummyGame(fake_exec), fake_exec)
        ctx = _SkillContext({'id': 'w4_bkt'}, {'position': {'x': 0.0, 'y': 11.0, 'z': 0.0}, 'health': 20, 'food': 20, 'inventory': dict(inv)}, dict(inv))
        ok, _meta = await ex._run_smelt_iron_gear(ctx, {'target_ingots': 3})
        self.assertTrue(ok)
        self.assertTrue(mined_iron_calls, 'Must call mine_iron when 0 bucket and only 1 iron_ingot!')
        self.assertEqual(inv.get('bucket'), 1)


if __name__ == '__main__':
    unittest.main()
