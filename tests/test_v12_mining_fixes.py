"""Unit tests for v12.1 diamond_boots & diamond_pickaxe reliability fixes."""
import unittest
from unittest.mock import AsyncMock

from harness.hybrid_skills import HybridSkillExecutor


class V12MiningReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_liquid_at_cut_rotates_and_continues_to_craft_diamond_boots(self):
        # Simulates world-01: hits liquid_at_cut with 2 diamonds -> MUST rotate & keep mining to 4 diamonds!
        inv = {'iron_pickaxe': 2, 'shield': 1, 'crafting_table': 1, 'cooked_beef': 4, 'torch': 8, 'cobblestone': 32}
        state = {'calls': 0, 'dirs': [], 'equipped': {}}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0.5, 'y': -54.0, 'z': 0.5},
                    'health': 20, 'food': 20,
                    'inventory': dict(inv),
                    'equipment': dict(state['equipped']),
                    'nearby_entities': [],
                    'nearby_blocks': {'names': ['deepslate', 'crafting_table']},
                }}}
            if name == 'mine_diamonds_step':
                state['calls'] += 1
                state['dirs'].append(args.get('direction'))
                if state['calls'] == 1:
                    inv['diamond'] = inv.get('diamond', 0) + 2
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed',
                            'error': {'code': 'liquid_at_cut', 'message': 'liquid_at_cut: lava'}}
                if state['calls'] == 2:
                    inv['diamond'] = inv.get('diamond', 0) + 2
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded',
                            'data': {'result': {'direction': args.get('direction'), 'diamonds_in_inv': inv['diamond']}}}
            if name == 'dig_tunnel':
                self.assertLessEqual(int(args.get('steps', 0)), 4)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            if name == 'craft' and args.get('item') == 'diamond_boots':
                inv['diamond'] -= 4
                inv['diamond_boots'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded',
                        'data': {'result': {'item': 'diamond_boots', 'produced': 1, 'inventory': dict(inv)}}}
            if name == 'equip':
                item = args['item']
                if item == 'diamond_boots':
                    inv.pop('diamond_boots', None)
                    state['equipped']['feet'] = {'name': 'diamond_boots', 'count': 1}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'equipped': item}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'm1', 'function': {'name': 'skill_mine_diamond_boots'}}, {'target_y': -54, 'max_segments': 8})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertTrue(res['data']['result']['diamond_boots'])
        self.assertGreaterEqual(state['calls'], 2)
        self.assertNotEqual(state['dirs'][0], state['dirs'][1])

    async def test_reinvoking_after_diamond_boots_auto_continues_to_diamond_pickaxe(self):
        # Simulates world-03/08: already wearing diamond_boots -> calling skill_mine_diamond_boots mines 3 more -> diamond_pickaxe!
        inv = {'iron_pickaxe': 2, 'shield': 1, 'crafting_table': 1, 'stick': 4, 'cobblestone': 32}
        state = {'equipped': {'feet': {'name': 'diamond_boots', 'count': 1}}, 'calls': 0}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0.5, 'y': -54.0, 'z': 0.5},
                    'health': 20, 'food': 20,
                    'inventory': dict(inv),
                    'equipment': dict(state['equipped']),
                    'nearby_entities': [],
                    'nearby_blocks': {'names': ['deepslate', 'crafting_table']},
                }}}
            if name == 'mine_diamonds_step':
                state['calls'] += 1
                inv['diamond'] = inv.get('diamond', 0) + 3
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded',
                        'data': {'result': {'direction': 'north', 'diamonds_in_inv': inv['diamond']}}}
            if name == 'craft' and args.get('item') == 'diamond_pickaxe':
                inv['diamond'] -= 3
                inv['stick'] -= 2
                inv['diamond_pickaxe'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded',
                        'data': {'result': {'item': 'diamond_pickaxe', 'produced': 1, 'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'm2', 'function': {'name': 'skill_mine_diamond_boots'}}, {'target_y': -54, 'max_segments': 6})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertTrue(res['data']['result']['diamond_boots'])
        self.assertTrue(res['data']['result']['diamond_pickaxe'])
        self.assertEqual(inv.get('diamond_pickaxe'), 1)

    async def test_smelt_iron_gear_crafts_third_backup_iron_pickaxe_before_extra_armor(self):
        # With 17 iron_ingots: crafts 2x iron_pickaxe (6) + bucket (3) + shield (1) + chestplate? (wait: helmet/boots/chestplate)
        # Specifically: with 18 iron_ingots -> 2x pick (6) + bucket (3) + shield (1) + 1st armor chestplate (8) = 18;
        # With 21 iron_ingots -> gets 3rd iron_pickaxe BEFORE 2nd armor piece!
        inv = {'iron_ingot': 21, 'stick': 8, 'oak_planks': 16, 'crafting_table': 1, 'stone_pickaxe': 1}
        crafted = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0.5, 'y': 64.0, 'z': 0.5},
                    'health': 20, 'food': 20,
                    'inventory': dict(inv),
                    'equipment': {},
                    'nearby_entities': [],
                    'nearby_blocks': {'names': ['crafting_table', 'stone']},
                }}}
            if name == 'craft':
                item = args['item']
                costs = {
                    'iron_pickaxe': {'iron_ingot': 3, 'stick': 2},
                    'bucket': {'iron_ingot': 3},
                    'shield': {'iron_ingot': 1, 'oak_planks': 6},
                    'iron_chestplate': {'iron_ingot': 8},
                    'iron_leggings': {'iron_ingot': 7},
                    'iron_helmet': {'iron_ingot': 5},
                    'iron_boots': {'iron_ingot': 4},
                    'iron_sword': {'iron_ingot': 2, 'stick': 1},
                }
                c = costs.get(item, {})
                for k, v in c.items():
                    if inv.get(k, 0) < v:
                        return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'missing'}}
                for k, v in c.items():
                    inv[k] -= v
                inv[item] = inv.get(item, 0) + 1
                crafted.append(item)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded',
                        'data': {'result': {'item': item, 'produced': 1, 'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'm3', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 8})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertEqual(crafted.count('iron_pickaxe'), 3, crafted)
        self.assertIn('iron_chestplate', crafted)
        # 3rd iron_pickaxe crafted BEFORE iron_leggings / iron_helmet / iron_sword!
        self.assertNotIn('iron_leggings', crafted)

    async def test_v122_quarry_aborts_before_breaching_side_water_or_falling_sand(self):
        # Reproduces world-01: dry riverbank top layer, but side water at step 2 / sand ceiling -> MUST NOT dig into hazard!
        from harness.hybrid_skills import _SkillContext
        inv = {'wooden_pickaxe': 1}
        dug_positions = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'wooden_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                p = args['position']
                # Top surface (y=63) looks dry along +x for 4 steps, but water sits beside (x=2, y=62, z=1)
                # and falling sand sits above (x=1, y=66, z=0) -> quarry must abort safely!
                if p['x'] == 2 and p['y'] <= 62 and p['z'] == 1:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'water'}}}
                if p['x'] == 1 and p['y'] == 66 and p['z'] == 0:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'sand'}}}
                if p['y'] >= 64:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                dug_positions.append(dict(args['position']))
                inv['cobblestone'] = inv.get('cobblestone', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _SkillContext({'id': 'q_safe'}, {
            'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
            'inventory': dict(inv), 'held_item': 'wooden_pickaxe', 'nearby_entities': [],
        }, dict(inv))
        await ex._quarry_for_stone(ctx, target_cobble=16)
        # Must NEVER dig (2, 62, 0) which is directly adjacent to water at (2, 62, 1)!
        self.assertNotIn({'x': 2, 'y': 62, 'z': 0}, dug_positions)

    async def test_v122_escape_water_rescues_even_when_health_below_12(self):
        # Reproduces world-01/05 drowning: when submerged with health=6, _escape_water_to_dry_ground MUST still relocate!
        from harness.hybrid_skills import _SkillContext
        state = {'in_water': True, 'submerged': True, 'oxygen': 2, 'health': 6.0, 'moved': False}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 2, 'y': 63, 'z': 0} if state['moved'] else {'x': 0, 'y': 60, 'z': 0},
                    'health': state['health'], 'food': 20, 'oxygen': 20 if state['moved'] else state['oxygen'],
                    'in_water': state['in_water'], 'submerged': state['submerged'],
                    'inventory': {}, 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args.get('block') == 'grass_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 2, 'y': 62, 'z': 0}}]}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
            if name == 'navigate_1321':
                state['moved'] = True
                state['in_water'] = False
                state['submerged'] = False
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 2, 'y': 63, 'z': 0}}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _SkillContext({'id': 'esc_w'}, {
            'position': {'x': 0, 'y': 60, 'z': 0}, 'health': 6.0, 'food': 20,
            'oxygen': 2, 'in_water': True, 'submerged': True, 'inventory': {}, 'nearby_entities': [],
        }, {})
        escaped = await ex._escape_water_to_dry_ground(ctx)
        self.assertTrue(escaped)
        self.assertTrue(state['moved'])

    async def test_v122_smelt_iron_gear_pushes_for_two_plus_pickaxes_and_never_fake_succeeds_at_1_ingot(self):
        # Part A (world-02): target_ingots=12, 1st mine_iron gives 4 raw_iron -> MUST continue to mine 2nd vein for >=2 iron pickaxes!
        inv = {'stone_pickaxe': 2, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 32, 'coal': 10, 'stick': 8, 'oak_planks': 16}
        state = {'mine_calls': 0, 'crafted': []}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [], 'nearby_blocks': {'names': ['crafting_table', 'furnace']},
                }}}
            if name == 'mine_iron':
                state['mine_calls'] += 1
                inv['raw_iron'] = inv.get('raw_iron', 0) + 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'raw_iron_mined': 4}}}
            if name == 'place_nearby':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 1, 'y': 16, 'z': 0}}}}
            if name == 'smelt':
                cnt = min(args['count'], inv.get('raw_iron', 0))
                inv['raw_iron'] -= cnt
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': cnt}}}
            if name == 'craft':
                it = args['item']
                if it == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3:
                    inv['iron_ingot'] -= 3
                    inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                    state['crafted'].append(it)
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': it, 'inventory': dict(inv)}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'skip'}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'sm1', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 12})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertGreaterEqual(state['mine_calls'], 2)
        self.assertGreaterEqual(inv.get('iron_pickaxe', 0), 2)

        # Part B (world-06 Call 1): mining yields only 1 raw_iron -> smelts 1 ingot, 0 iron_pickaxe -> MUST return failed!
        inv2 = {'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 32, 'coal': 4, 'stick': 4, 'oak_planks': 16}

        async def fake_exec2(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv2), 'held_item': 'stone_pickaxe', 'nearby_entities': [], 'nearby_blocks': {'names': ['crafting_table']},
                }}}
            if name == 'mine_iron':
                if inv2.get('raw_iron', 0) == 0:
                    inv2['raw_iron'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'other_err', 'message': 'stopped'}}
            if name == 'place_nearby':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 1, 'y': 16, 'z': 0}}}}
            if name == 'smelt':
                cnt = min(args['count'], inv2.get('raw_iron', 0))
                inv2['raw_iron'] -= cnt
                inv2['iron_ingot'] = inv2.get('iron_ingot', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': cnt}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g2 = AsyncMock(); g2.execute = fake_exec2
        ex2 = HybridSkillExecutor(g2, fake_exec2)
        res2 = await ex2({'id': 'sm2', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 12})
        self.assertEqual(res2['status'], 'failed', res2)

    async def test_v122_mine_diamond_boots_fails_honestly_on_pickaxe_exhausted_even_with_2_diamonds(self):
        # Reproduces world-02/04/07: mined 2 diamonds then broke last iron_pickaxe -> MUST return failed(pickaxe_exhausted), NOT succeeded!
        inv = {'iron_pickaxe': 1, 'crafting_table': 1, 'torch': 8, 'cobblestone': 32}
        calls = {'n': 0}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'iron_pickaxe' if inv.get('iron_pickaxe') else None,
                    'armor': {}, 'nearby_entities': [], 'nearby_blocks': {'names': ['deepslate']},
                }}}
            if name == 'mine_diamonds_step':
                calls['n'] += 1
                inv['diamond'] = 2
                inv['iron_pickaxe'] = 0
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_pickaxe', 'message': 'broke'}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'm_ex', 'function': {'name': 'skill_mine_diamond_boots'}}, {'target_y': -54, 'max_segments': 4})
        self.assertEqual(res['status'], 'failed', res)
        self.assertEqual(res['error']['code'], 'pickaxe_exhausted')

    async def test_v123_smelt_drains_residual_planks_before_and_after_so_second_batch_succeeds(self):
        # Reproduces world-03/08 furnace_unavailable: residual planks left in fuel slot are drained cleanly before & after smelt!
        from harness.game_tools import smelt as game_smelt

        sections = {'input': [], 'fuel': [{'name': 'oak_planks', 'count': 2}], 'output': []}
        act_ops = []

        class FakeGame:
            async def _post(self, path, **kw):
                if path == '/window/view':
                    return {'window': 'furnace', 'sections': {k: list(v) for k, v in sections.items()}}
                if path == '/window/act':
                    ops = kw['ops']
                    act_ops.append(ops)
                    for op in ops:
                        if op['op'] == 'take':
                            sections[op['from']] = []
                        elif op['op'] == 'put':
                            sections[op['to']] = [{'name': op['item'], 'count': op['count']}]
                    if sections['input'] and sections['fuel']:
                        # Simulate smelting complete with 1 leftover plank remaining in fuel!
                        sections['output'] = [{'name': 'iron_ingot', 'count': sections['input'][0]['count']}]
                        sections['input'] = []
                        sections['fuel'] = [{'name': 'oak_planks', 'count': 1}]
                    return {'ok': True}
                return {}

            async def wait_action(self, sec):
                return None

        res = await game_smelt(FakeGame(), {
            'item': 'raw_iron', 'fuel': 'oak_planks', 'count': 3, 'fuel_count': 2,
            'furnace_position': {'x': 1, 'y': 16, 'z': 1},
        })
        self.assertEqual(res['produced'], 3)
        # Furnace MUST be 100% empty after smelt finishes (leftover fuel taken out too!)
        self.assertEqual(sections['fuel'], [])
        self.assertEqual(sections['output'], [])
        self.assertEqual(sections['input'], [])

    async def test_v123_smelt_iron_gear_multi_coal_batch_and_exact_plank_fuel_ratio(self):
        # Verifies 12 raw_iron with 2 coal smelts in ONE batch (count=12, fuel_count=2), AND plank fuel uses ceil(b*2/3)!
        inv = {'raw_iron': 12, 'coal': 2, 'furnace': 1, 'crafting_table': 1, 'stick': 8, 'oak_planks': 12, 'stone_pickaxe': 1}
        smelt_calls = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [], 'nearby_blocks': {'names': ['crafting_table', 'furnace']},
                }}}
            if name == 'place_nearby':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 1, 'y': 16, 'z': 0}}}}
            if name == 'smelt':
                smelt_calls.append(dict(args))
                cnt = min(args['count'], inv.get('raw_iron', 0))
                inv['raw_iron'] -= cnt
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                inv[args['fuel']] = max(0, inv.get(args['fuel'], 0) - args['fuel_count'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': cnt}}}
            if name == 'craft' and args['item'] == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3:
                inv['iron_ingot'] -= 3
                inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': 'iron_pickaxe', 'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'sm_coal', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 12})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertEqual(len(smelt_calls), 2)
        self.assertEqual([c['count'] for c in smelt_calls], [8, 4])
        self.assertTrue(all(1 <= c['count'] <= 8 for c in smelt_calls))
        self.assertEqual([c['fuel_count'] for c in smelt_calls], [1, 1])

        # Plank fuel ratio test: 6 raw_iron with 12 planks -> uses 4 planks (not 6!), leaving zero leftover planks in furnace!
        inv2 = {'raw_iron': 6, 'oak_planks': 12, 'furnace': 1, 'crafting_table': 1, 'stick': 6, 'stone_pickaxe': 1}
        smelt_calls2 = []

        async def fake_exec2(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv2), 'held_item': 'stone_pickaxe', 'nearby_entities': [], 'nearby_blocks': {'names': ['crafting_table', 'furnace']},
                }}}
            if name == 'place_nearby':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 1, 'y': 16, 'z': 0}}}}
            if name == 'smelt':
                smelt_calls2.append(dict(args))
                cnt = min(args['count'], inv2.get('raw_iron', 0))
                inv2['raw_iron'] -= cnt
                inv2['iron_ingot'] = inv2.get('iron_ingot', 0) + cnt
                inv2['oak_planks'] = max(0, inv2['oak_planks'] - args['fuel_count'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': cnt}}}
            if name == 'craft' and args['item'] == 'iron_pickaxe' and inv2.get('iron_ingot', 0) >= 3:
                inv2['iron_ingot'] -= 3
                inv2['iron_pickaxe'] = inv2.get('iron_pickaxe', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': 'iron_pickaxe', 'inventory': dict(inv2)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g2 = AsyncMock(); g2.execute = fake_exec2
        ex2 = HybridSkillExecutor(g2, fake_exec2)
        await ex2({'id': 'sm_plank', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 6})
        self.assertEqual(smelt_calls2[0]['fuel'], 'oak_planks')
        self.assertEqual(smelt_calls2[0]['count'], 6)
        self.assertEqual(smelt_calls2[0]['fuel_count'], 4)

    async def test_v123_smelt_iron_gear_crafts_replacement_stone_pick_at_5_iron_and_caps_underground_nav(self):
        # Reproduces world-05/06 (broke pick at 5 raw_iron) & world-07 (underground route_blocked should not run 8 navs!)
        inv = {'stone_pickaxe': 1, 'cobblestone': 32, 'stick': 6, 'oak_planks': 12, 'coal': 4, 'furnace': 1, 'crafting_table': 1}
        state = {'mine_calls': 0, 'nav_calls': 0, 'stone_picks_crafted': 0}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 10, 'y': 16, 'z': 10}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe' if inv.get('stone_pickaxe') else None,
                    'nearby_entities': [], 'nearby_blocks': {'names': ['crafting_table', 'furnace']},
                }}}
            if name == 'mine_iron':
                state['mine_calls'] += 1
                if state['mine_calls'] == 1:
                    inv['raw_iron'] = 5
                    inv['stone_pickaxe'] = 0
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_pickaxe', 'message': 'broke'}}
                if state['mine_calls'] == 2:
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'route_blocked', 'message': 'blocked'}}
                inv['raw_iron'] = inv.get('raw_iron', 0) + 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'raw_iron_mined': 4}}}
            if name == 'navigate_1321':
                state['nav_calls'] += 1
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'timeout', 'message': 'wall'}}
            if name == 'craft':
                it = args['item']
                if it == 'stone_pickaxe':
                    state['stone_picks_crafted'] += 1
                    inv['stone_pickaxe'] = inv.get('stone_pickaxe', 0) + 1
                    inv['cobblestone'] -= 3
                    inv['stick'] -= 2
                elif it == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3:
                    inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                    inv['iron_ingot'] -= 3
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': it, 'inventory': dict(inv)}}}
            if name == 'place_nearby':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 11, 'y': 16, 'z': 10}}}}
            if name == 'smelt':
                cnt = min(args['count'], inv.get('raw_iron', 0))
                inv['raw_iron'] -= cnt
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': cnt}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'sm_5', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 12})
        self.assertEqual(res['status'], 'succeeded', res)
        # Crafted replacement stone_pickaxe when breaking at 5 raw_iron (instead of stopping at 1 iron_pickaxe!)
        self.assertGreaterEqual(state['stone_picks_crafted'], 1)
        # Underground (Y=16) relocation capped at <= 2 nav attempts instead of 8x5s=40s wall timeout!
        self.assertLessEqual(state['nav_calls'], 2)

    async def test_v123_mine_diamond_boots_relocates_off_cave_ledge_when_all_tunnels_fail(self):
        # Reproduces world-06 (-8.6, 14, -109.5): all dig_tunnel fail unsupported_floor -> walks to solid stone wall & resumes!
        inv = {'iron_pickaxe': 2, 'crafting_table': 1, 'torch': 8, 'cobblestone': 32}
        state = {'pos': {'x': -8.6, 'y': 14.0, 'z': -109.5}, 'navs': [], 'steps': 0, 'equipped': {}}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(state['pos']), 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'equipment': dict(state['equipped']),
                    'nearby_entities': [], 'nearby_blocks': {'names': ['stone', 'crafting_table']},
                }}}
            if name == 'mine_diamonds_step':
                state['steps'] += 1
                if state['pos']['x'] < -5.0:
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'stagnant_descent', 'message': 'cave ledge'}}
                inv['diamond'] = 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'direction': 'north'}}}
            if name == 'dig_tunnel':
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'unsupported_floor', 'message': 'air'}}
            if name == 'find_blocks' and args.get('block') == 'stone':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': -2, 'y': 14, 'z': -109}}]}}
            if name == 'navigate_1321':
                state['navs'].append(args['position'])
                state['pos'] = {'x': float(args['position']['x']), 'y': float(args['position'].get('y', 14)), 'z': float(args['position']['z'])}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': dict(state['pos'])}}}
            if name == 'craft' and args.get('item') == 'diamond_boots':
                inv['diamond'] -= 4
                inv['diamond_boots'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'equip' and args.get('item') == 'diamond_boots':
                inv.pop('diamond_boots', None)
                state['equipped']['feet'] = {'name': 'diamond_boots', 'count': 1}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'ledge1', 'function': {'name': 'skill_mine_diamond_boots'}}, {'target_y': -54, 'max_segments': 6})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertTrue(res['data']['result']['diamond_boots'])
        self.assertGreaterEqual(len(state['navs']), 1)

    async def test_v123_skill_summary_compacts_steps_and_deduplicates_errors(self):
        # Prevents 6,256-char tool result bloat (15,835 / 16,384 token overflow!)
        async def fake_exec(call, args):
            return {'call_id': call['id'], 'tool': call['function']['name'], 'status': 'succeeded', 'data': {'result': {
                'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
                'inventory': {'oak_log': 10}, 'nearby_entities': [],
            }}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)

        async def noisy_handler(ctx, args):
            for i in range(40):
                ctx.steps.append({'tool': 'dig_block', 'ok': True})
            for i in range(20):
                ctx.errors.append({'tool': 'dig_block', 'code': 'unsafe_route', 'message': 'Unsafe route: ' + 'x' * 200})
            return True, {'crafted_tools': ['wooden_pickaxe']}

        ex._run_gather_wood_and_tools = noisy_handler
        res = await ex({'id': 'cmp1', 'function': {'name': 'skill_gather_wood_and_tools'}}, {})
        summary = res['data']['result']
        self.assertEqual(summary['step_count'], 40)
        self.assertLessEqual(len(summary['steps']), 6)
        self.assertEqual(len(summary['errors']), 1)
        self.assertLessEqual(len(summary['errors'][0]['message']), 120)

    async def test_v131_model_options_validate_temperature_and_top_p(self):
        from harness.model import validate_model_options
        base = {
            'endpoint_env': 'E', 'model_env': 'M', 'api_key_env': 'K',
            'timeout_ms': 10000, 'max_completion_tokens': 512,
            'temperature': 0.2, 'top_p': 0.9,
        }
        validate_model_options(base)
        with self.assertRaises(ValueError):
            validate_model_options({**base, 'temperature': 2.5})
        with self.assertRaises(ValueError):
            validate_model_options({**base, 'top_p': 0.0})

    async def test_v131_safe_camp_reclaims_crafting_table(self):
        # Reproduces world-03/04: safe_camp must reclaim placed crafting_table so later smelt_iron_gear doesn't fail!
        inv = {'crafting_table': 1, 'stone_sword': 1}
        reclaimed = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'nearby_entities': [], 'nearby_blocks': {'names': ['deepslate']},
                }}}
            if name == 'place_nearby' and args.get('item') == 'crafting_table':
                inv['crafting_table'] = 0
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 1, 'y': -54, 'z': 0}}}}
            if name == 'find_blocks' and args.get('block') == 'crafting_table':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 1, 'y': -54, 'z': 0}}]}}
            if name == 'dig_block':
                reclaimed.append(args.get('position'))
                inv['crafting_table'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'crafting_table'}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'sc1', 'function': {'name': 'skill_safe_camp'}}, {})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertEqual(inv.get('crafting_table'), 1)
        self.assertGreaterEqual(len(reclaimed), 1)

    async def test_v131_mine_diamond_boots_reports_need_sticks_with_3_diamonds(self):
        # Reproduces world-05: wearing diamond_boots + 3 diamonds in pocket + 0 sticks -> must return need_sticks_for_diamond_pickaxe immediately!
        inv = {'iron_pickaxe': 1, 'crafting_table': 1, 'diamond': 3, 'cobblestone': 100}
        mine_calls = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
                    'nearby_entities': [], 'nearby_blocks': {'names': ['deepslate', 'crafting_table']},
                }}}
            if name == 'mine_diamonds_step':
                mine_calls.append(args)
            return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'missing'}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'st1', 'function': {'name': 'skill_mine_diamond_boots'}}, {'target_y': -54, 'craft_diamond_pickaxe': True})
        self.assertEqual(res['status'], 'failed', res)
        self.assertEqual(res['error']['code'], 'need_sticks_for_diamond_pickaxe')
        self.assertEqual(len(mine_calls), 0)

    async def test_v131_nether_portal_ensure_water_bucket_crafts_bucket_via_smelt_and_scoops(self):
        # Reproduces world-01: diamond_pickaxe + iron_pickaxe + 0 bucket -> _ensure_water_bucket calls smelt_iron_gear(3) then scoops water!
        from harness.hybrid_skills import _SkillContext
        from harness.nether_portal import NetherPortalBuilder
        inv = {'diamond_pickaxe': 1, 'iron_pickaxe': 2, 'cobblestone': 40}
        smelt_called = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'nearby_entities': [], 'nearby_blocks': {'names': ['stone', 'water']},
                }}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)

        async def fake_smelt(ctx, args):
            smelt_called.append(args)
            inv['bucket'] = 1
            return True, {'crafted': ['bucket']}

        async def fake_scoop(ctx, radius=32):
            if inv.get('bucket', 0) > 0:
                inv['bucket'] = 0
                inv['water_bucket'] = 1
                return True
            return False

        ex._run_smelt_iron_gear = fake_smelt
        ex._try_scoop_water_bucket = fake_scoop
        ctx = _SkillContext({'id': 'np_wb'}, {'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20, 'inventory': dict(inv)}, dict(inv))
        ok = await NetherPortalBuilder(ex, ctx)._ensure_water_bucket()
        self.assertTrue(ok)
        self.assertEqual(len(smelt_called), 1)
        self.assertEqual(inv.get('water_bucket'), 1)


if __name__ == '__main__':
    unittest.main()

    async def test_v133_smelt_iron_never_exceeds_schema_max_count_8(self):
        """Reproduces eval-v13.2 world-02/06/08: carrying 12 raw_iron must smelt in batches <= 8 (official mc-agent-api schema)."""
        inv = {'raw_iron': 12, 'coal': 4, 'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'stick': 8, 'oak_planks': 16}
        smelt_counts = []
        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': 'observe', 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [], 'time': {'is_day': True},
                }}}
            if name == 'find_blocks':
                if args.get('block') == 'furnace':
                    return {'call_id': call['id'], 'tool': 'find_blocks', 'status': 'succeeded', 'data': {'result': [{'position': {'x': 1, 'y': 16, 'z': 0}}]}}
                return {'call_id': call['id'], 'tool': 'find_blocks', 'status': 'succeeded', 'data': {'result': []}}
            if name == 'smelt':
                cnt = int(args.get('count', 0))
                fcnt = int(args.get('fuel_count', 1))
                smelt_counts.append((cnt, fcnt))
                if cnt > 8 or cnt < 1:
                    return {'call_id': call['id'], 'tool': 'smelt', 'status': 'failed', 'error': {'code': 'invalid_arguments', 'message': f'range=[1, 8]; got={cnt}'}}
                inv['raw_iron'] = max(0, inv['raw_iron'] - cnt)
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                inv['coal'] = max(0, inv['coal'] - fcnt)
                return {'call_id': call['id'], 'tool': 'smelt', 'status': 'succeeded', 'data': {'result': {'produced': cnt}}}
            if name == 'craft':
                item = args['item']
                if item == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3 and inv.get('stick', 0) >= 2:
                    inv['iron_ingot'] -= 3; inv['stick'] -= 2; inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                elif item == 'bucket' and inv.get('iron_ingot', 0) >= 3:
                    inv['iron_ingot'] -= 3; inv['bucket'] = inv.get('bucket', 0) + 1
                elif item == 'shield' and inv.get('iron_ingot', 0) >= 1:
                    inv['iron_ingot'] -= 1; inv['shield'] = inv.get('shield', 0) + 1
                elif item == 'stick' and inv.get('oak_planks', 0) >= 2:
                    inv['oak_planks'] -= 2; inv['stick'] = inv.get('stick', 0) + 4
                return {'call_id': call['id'], 'tool': 'craft', 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'sm12', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 12})
        self.assertEqual(res['status'], 'succeeded')
        self.assertTrue(len(smelt_counts) >= 2)
        self.assertTrue(all(1 <= c <= 8 for c, _ in smelt_counts), f'Invalid smelt counts: {smelt_counts}')
        self.assertGreaterEqual(inv.get('iron_pickaxe', 0), 2)

    async def test_v133_mine_diamond_boots_deep_auto_refills_iron_pickaxe(self):
        """Reproduces eval-v13.2 world-03/04/05: deep at Y=-54 with 0 iron_pickaxe + stone_pickaxe + table triggers auto-smelt."""
        inv = {'stone_pickaxe': 1, 'crafting_table': 1, 'cobblestone': 64, 'stick': 4, 'diamond': 2}
        smelt_invoked = []
        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': 'observe', 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [], 'time': {'is_day': True},
                }}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        async def fake_smelt_iron(ctx, sargs):
            smelt_invoked.append(sargs)
            inv['iron_pickaxe'] = 2
            return True, {'crafted': ['iron_pickaxe', 'iron_pickaxe']}
        ex._run_smelt_iron_gear = fake_smelt_iron
        # Stub mine_diamonds_step to immediately add 2 diamonds -> 4 diamonds -> diamond_boots!
        async def fake_exec2(call, args):
            name = call['function']['name']
            if name == 'mine_diamonds_step':
                inv['diamond'] = inv.get('diamond', 0) + 2
                return {'call_id': call['id'], 'tool': 'mine_diamonds_step', 'status': 'succeeded', 'data': {'result': {'diamonds_found': 2}}}
            if name == 'craft' and args.get('item') == 'diamond_boots':
                inv['diamond'] -= 4; inv['diamond_boots'] = 1
                return {'call_id': call['id'], 'tool': 'craft', 'status': 'succeeded', 'data': {'result': {}}}
            return await fake_exec(call, args)
        g.execute = fake_exec2
        ex.execute = fake_exec2
        res = await ex({'id': 'dp_refill', 'function': {'name': 'skill_mine_diamond_boots'}}, {'target_y': -54, 'max_segments': 4})
        self.assertEqual(len(smelt_invoked), 1)
        self.assertEqual(res['status'], 'succeeded')
        self.assertEqual(inv.get('diamond_boots', 0), 1)

    async def test_v134_smelt_iron_reclaims_table_before_bucket_scoop_and_uses_sticks_when_no_iron_pick(self):
        """Reproduces eval-v13.3 world-01/04/06: sticks=6 with 0 iron_pickaxe smelts 2 raw_iron, and table is reclaimed before distant bucket scoop."""
        inv = {'raw_iron': 4, 'iron_ingot': 1, 'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 0, 'stick': 6}
        events = []
        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': 'observe', 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [], 'time': {'is_day': True},
                }}}
            if name == 'find_blocks':
                blk = args.get('block')
                if blk == 'furnace':
                    return {'call_id': call['id'], 'tool': 'find_blocks', 'status': 'succeeded', 'data': {'result': [{'position': {'x': 1, 'y': 16, 'z': 0}}]}}
                if blk == 'crafting_table':
                    return {'call_id': call['id'], 'tool': 'find_blocks', 'status': 'succeeded', 'data': {'result': [{'position': {'x': 2, 'y': 16, 'z': 0}}]}}
                return {'call_id': call['id'], 'tool': 'find_blocks', 'status': 'succeeded', 'data': {'result': []}}
            if name == 'smelt':
                cnt = int(args.get('count', 0))
                fcnt = int(args.get('fuel_count', 1))
                events.append(('smelt', args.get('fuel'), cnt, fcnt))
                inv['raw_iron'] = max(0, inv['raw_iron'] - cnt)
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                if args.get('fuel') == 'stick':
                    inv['stick'] = max(0, inv['stick'] - fcnt)
                return {'call_id': call['id'], 'tool': 'smelt', 'status': 'succeeded', 'data': {'result': {'produced': cnt}}}
            if name == 'craft' and args.get('item') == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3 and inv.get('stick', 0) >= 2:
                inv['iron_ingot'] -= 3; inv['stick'] -= 2; inv['iron_pickaxe'] = 1
                events.append(('craft', 'iron_pickaxe'))
                return {'call_id': call['id'], 'tool': 'craft', 'status': 'succeeded', 'data': {'result': {}}}
            if name == 'dig_block' and args.get('position') == {'x': 2, 'y': 16, 'z': 0}:
                inv['crafting_table'] = 1
                events.append(('reclaim_table',))
                return {'call_id': call['id'], 'tool': 'dig_block', 'status': 'succeeded', 'data': {'result': {'dug': 'crafting_table'}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'v134_st', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 3})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertEqual(inv.get('iron_pickaxe', 0), 1)
        self.assertEqual(inv.get('crafting_table', 0), 1)
        self.assertIn(('reclaim_table',), events)

    async def test_v135_deep_smelt_iron_never_sends_target_y_above_cur_y(self):
        """Reproduces eval-v13.4 world-01/02/03: mine_iron must NEVER receive target_y > cur_y (below_target error)."""
        inv = {'stone_pickaxe': 2, 'crafting_table': 1, 'furnace': 1, 'cobblestone': 64, 'stick': 6, 'coal': 4}
        mine_iron_calls = []
        cur_y = -48
        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': 'observe', 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': cur_y, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [], 'time': {'is_day': True},
                }}}
            if name == 'mine_iron':
                mine_iron_calls.append(dict(args))
                if args['target_y'] > cur_y:
                    return {'call_id': call['id'], 'tool': 'mine_iron', 'status': 'failed', 'error': {'code': 'below_target', 'message': 'below_target'}}
                inv['raw_iron'] = inv.get('raw_iron', 0) + 6
                return {'call_id': call['id'], 'tool': 'mine_iron', 'status': 'succeeded', 'data': {'result': {'mined': 6}}}
            if name == 'find_blocks':
                if args.get('block') == 'furnace':
                    return {'call_id': call['id'], 'tool': 'find_blocks', 'status': 'succeeded', 'data': {'result': [{'position': {'x': 1, 'y': cur_y, 'z': 0}}]}}
                return {'call_id': call['id'], 'tool': 'find_blocks', 'status': 'succeeded', 'data': {'result': []}}
            if name == 'smelt':
                cnt = int(args.get('count', 0))
                inv['raw_iron'] = max(0, inv.get('raw_iron', 0) - cnt)
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                return {'call_id': call['id'], 'tool': 'smelt', 'status': 'succeeded', 'data': {'result': {'produced': cnt}}}
            if name == 'craft' and args.get('item') == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3:
                inv['iron_ingot'] -= 3; inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                return {'call_id': call['id'], 'tool': 'craft', 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'v135_bt', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 6})
        self.assertTrue(len(mine_iron_calls) >= 1)
        self.assertTrue(all(c['target_y'] <= cur_y for c in mine_iron_calls), f'Sent target_y > cur_y: {mine_iron_calls}')
        self.assertEqual(res['status'], 'succeeded', res)

