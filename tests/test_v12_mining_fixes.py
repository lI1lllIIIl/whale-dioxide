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


if __name__ == '__main__':
    unittest.main()
