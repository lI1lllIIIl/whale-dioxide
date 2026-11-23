"""Tests for 1.3.21 internal tool extensions and the 5 live-observation survival upgrades."""
import unittest
from unittest.mock import AsyncMock

from harness.game_tools import TOOLS, execute
from harness.hybrid_skills import HybridSkillExecutor, _SkillContext
from harness.model_coordinates import world_model_interface_sha256


class SurvivalUpgrades1321Tests(unittest.IsolatedAsyncioTestCase):
    def test_interface_sha256_preserved_and_drop_item_hidden_from_llm_tools(self):
        names = {t['name'] for t in TOOLS}
        self.assertNotIn('drop_item', names)
        self.assertEqual(
            world_model_interface_sha256(),
            '00f5bc2b754dd949a631742f67503f7fb92175944ae06998ed9beb216d6510fa',
        )

    async def test_internal_1321_navigate_attack_and_drop_item(self):
        game = AsyncMock()
        game._post.return_value = {'pos': [1, 16, 2]}
        await execute(game, 'navigate_1321', {'entity_id': 77, 'range': 0.5, 'timeout': 2000})
        game._post.assert_awaited_with('/move_to', entity_id=77, range=0.5, timeout=2000)

        game._post.reset_mock()
        game._post.return_value = {'hit': True}
        await execute(game, 'attack_1321', {'entity_id': 9, 'max_hits': 2, 'chase': False, 'feedback': True})
        game._post.assert_awaited_with('/attack', entity_id=9, max_hits=2, chase=False, feedback=True)

        game._post.reset_mock()
        game._post.return_value = {'dropped': 'dirt', 'count': 32}
        await execute(game, 'drop_item', {'item': 'minecraft:dirt', 'all': True})
        game._post.assert_awaited_with('/drop', item='dirt', all=True)

    async def test_portable_table_reclaim_aborts_when_hostile_nearby_and_reclaims_when_safe(self):
        calls = []
        state = {
            'pos': {'x': 10, 'y': 16, 'z': 10},
            'health': 20,
            'inv': {'stone_axe': 1},
            'held_item': 'stone_pickaxe',
            'nearby_entities': [{'type': 'hostile', 'name': 'zombie', 'id': 1, 'position': {'x': 14, 'y': 16, 'z': 10}}],
        }

        async def fake_exec(call, args):
            name = call['function']['name']
            calls.append((name, args))
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': state['pos'], 'health': state['health'], 'food': 20,
                    'inventory': dict(state['inv']), 'held_item': state['held_item'],
                    'nearby_entities': list(state['nearby_entities']),
                }}}
            if name == 'find_blocks' and args['block'] == 'crafting_table':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                    {'name': 'crafting_table', 'position': {'x': 11, 'y': 16, 'z': 10}},
                ]}}
            if name == 'equip':
                state['held_item'] = args['item']
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'held': args['item']}}}
            if name == 'dig_block':
                state['inv']['crafting_table'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'crafting_table'}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec; ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'c1'}, {'position': state['pos'], 'health': 20, 'inventory': dict(state['inv']), 'nearby_entities': list(state['nearby_entities'])}, dict(state['inv']))
        # Hostile within 4 blocks -> must NOT dig or reclaim
        self.assertFalse(await ex._reclaim_nearby_crafting_table(ctx))
        self.assertEqual([c[0] for c in calls], [])

        # Clear hostiles -> equips stone_axe and reclaims crafting_table
        ctx.obs['nearby_entities'] = []
        state['nearby_entities'] = []
        self.assertTrue(await ex._reclaim_nearby_crafting_table(ctx))
        self.assertIn(('equip', {'item': 'stone_axe', 'slot': 'hand'}), calls)
        self.assertEqual(state['inv']['crafting_table'], 1)

    async def test_valuable_drop_pickup_and_junk_drop_and_torch_placement(self):
        calls = []
        inv = {f'item_{i}': 1 for i in range(32)}
        inv.update({'rotten_flesh': 3, 'dirt': 64, 'coal': 3, 'stick': 4, 'torch': 0})

        async def fake_exec(call, args):
            name = call['function']['name']
            calls.append((name, args))
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 5, 'y': 16, 'z': 5}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'nearby_entities': [],
                }}}
            if name == 'drop_item':
                inv.pop(args['item'], None)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dropped': args['item']}}}
            if name == 'craft' and args['item'] == 'torch':
                inv['coal'] -= 1
                inv['stick'] -= 1
                inv['torch'] += 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'item': 'torch', 'produced': 4}}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                y = args['position']['y']
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air' if y == 16 else 'stone'}}}
            if name == 'place_block' and args['item'] == 'torch':
                inv['torch'] -= 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'placed': 'torch'}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'pos': [5, 16, 5]}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec; ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'c2'}, {
            'position': {'x': 5, 'y': 16, 'z': 5}, 'health': 20, 'food': 20, 'inventory': dict(inv),
            'nearby_entities': [{'type': 'item', 'item': 'raw_iron', 'id': 42, 'position': {'x': 7, 'y': 16, 'z': 5}}],
        }, dict(inv))

        # 1) Pickup valuable raw_iron drop via 1.3.21 entity_id
        picked = await ex._pickup_valuable_drops(ctx)
        self.assertEqual(picked, 1)
        self.assertTrue(any(n == 'navigate_1321' and a.get('entity_id') == 42 and a.get('range') == 0.5 for n, a in calls))

        # 2) Drop junk when empty_slots < 4 (36 slots total -> 35 occupied -> 1 empty)
        dropped = await ex._drop_junk_if_full(ctx, min_empty_slots=4, max_drops=3)
        self.assertGreaterEqual(dropped, 2)
        self.assertNotIn('rotten_flesh', inv)
        self.assertNotIn('dirt', inv)
        self.assertIn('coal', inv)  # Never drops fuel!

        # 3) Craft 4 torches in 2x2 (keeping >=1 coal & >=2 sticks) and place underground
        placed = await ex._maintain_and_place_torch(ctx, min_spacing=9)
        self.assertTrue(placed)
        self.assertEqual(inv['coal'], 2)
        self.assertEqual(inv['stick'], 3)
        self.assertEqual(inv['torch'], 3)


if __name__ == '__main__':
    unittest.main()
