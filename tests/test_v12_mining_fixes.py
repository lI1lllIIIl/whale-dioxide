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


if __name__ == '__main__':
    unittest.main()
