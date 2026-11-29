"""Comprehensive CPU unit tests for Hybrid v9 survival + diamond_boots upgrades."""
import unittest
from unittest.mock import AsyncMock, patch

from curriculum import load_course
from curriculum.registry import BLIND_SEEDS, get_spec, validate_no_blind_seed_leak
from harness.game_tools import TOOLS, execute
from harness.hybrid_skills import (
    HYBRID_BY_NAME,
    HybridSkillExecutor,
    _SkillContext,
    _total_food_portions,
)
from harness.mine_diamonds import mine_diamonds_step


class DiamondBootsV9Tests(unittest.IsolatedAsyncioTestCase):
    def test_internal_tools_hidden_from_base_tools_and_diamond_boots_registered(self):
        base_names = {t['name'] for t in TOOLS}
        self.assertNotIn('interact_with_item', base_names)
        self.assertNotIn('mine_diamonds_step', base_names)
        self.assertIn('skill_mine_diamond_boots', HYBRID_BY_NAME)
        spec = get_spec('diamond_boots')
        self.assertEqual(spec.metric, 'diamond_boots')

    async def test_interact_with_item_posts_bucket_payload(self):
        game = AsyncMock()
        game._post.return_value = {'bucket': 'lava_bucket'}
        await execute(game, 'interact_with_item', {'position': {'x': 1, 'y': -54, 'z': 2}, 'item': 'minecraft:bucket'})
        game._post.assert_awaited_with('/interact', pos=[1, -54, 2], item='bucket')

    async def test_hay_block_to_wheat_to_bread_conversion(self):
        inv = {'hay_block': 2, 'oak_planks': 4}
        calls = []

        async def fake_exec(call, args):
            name = call['function']['name']
            calls.append((name, args))
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'nearby_entities': [],
                }}}
            if name == 'craft' and args['item'] == 'wheat':
                cnt = args['count']
                hay_used = (cnt + 8) // 9
                inv['hay_block'] = max(0, inv.get('hay_block', 0) - hay_used)
                inv['wheat'] = inv.get('wheat', 0) + hay_used * 9
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'craft' and args['item'] == 'bread':
                cnt = args['count']
                inv['wheat'] -= cnt * 3
                inv['bread'] = inv.get('bread', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'h1'}, {'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'nearby_entities': []}, dict(inv))
        self.assertEqual(_total_food_portions(inv), 6)
        made = await ex._craft_bread_from_hay_and_wheat(ctx)
        self.assertEqual(made, 6)
        self.assertEqual(inv['bread'], 6)
        self.assertEqual(inv['hay_block'], 0)
        self.assertEqual(inv['wheat'], 0)

    async def test_safe_auto_eat_skips_combat_and_hostiles_and_unsafe_foods(self):
        inv = {'cooked_beef': 2, 'beef': 2, 'chicken': 2, 'rotten_flesh': 3}
        eaten = []
        state = {'food': 12, 'health': 18, 'hostiles': [{'type': 'hostile', 'name': 'zombie', 'id': 1, 'position': {'x': 4, 'y': 64, 'z': 0}}]}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': state['health'], 'food': state['food'],
                    'inventory': dict(inv), 'nearby_entities': list(state['hostiles']),
                }}}
            if name == 'use_item':
                item = args['item']
                eaten.append(item)
                inv[item] -= 1
                state['food'] = min(20, state['food'] + 6)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'used': item}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'e1'}, {
            'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 18, 'food': 12,
            'inventory': dict(inv), 'nearby_entities': list(state['hostiles']),
        }, dict(inv))

        # 1) Hostile within 4 blocks (<= 6.0) -> MUST NOT eat!
        self.assertFalse(await ex._safe_auto_eat(ctx))
        self.assertEqual(eaten, [])

        # 2) Clear hostiles, but in_combat=True -> MUST NOT eat!
        state['hostiles'] = []
        ctx.obs['nearby_entities'] = []
        self.assertFalse(await ex._safe_auto_eat(ctx, in_combat=True))
        self.assertEqual(eaten, [])

        # 3) Safe out of combat & food=12 <= 14 -> eats READY_FOODS (cooked_beef)!
        self.assertTrue(await ex._safe_auto_eat(ctx))
        self.assertEqual(eaten, ['cooked_beef'])

        # 4) Only raw chicken & rotten_flesh when starving (food=4) -> NEVER eats them!
        inv.clear()
        inv.update({'chicken': 2, 'rotten_flesh': 3})
        state['food'] = 4
        ctx.obs['food'] = 4
        ctx.obs['inventory'] = dict(inv)
        self.assertFalse(await ex._safe_auto_eat(ctx))

        # 5) Safe raw beef when starving (food=4 <= 6) -> allowed emergency eat!
        inv['beef'] = 1
        ctx.obs['inventory'] = dict(inv)
        self.assertTrue(await ex._safe_auto_eat(ctx))
        self.assertEqual(eaten[-1], 'beef')

    async def test_surface_food_patrol_guards_exit_rules_and_no_mid_collection_abort(self):
        # Test A: Underground (y=16) with 0 food -> MUST NEVER trigger!
        g_mock = AsyncMock()
        ex = HybridSkillExecutor(g_mock, g_mock.execute)
        ctx_ug = _SkillContext({'id': 'p_ug'}, {'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20, 'inventory': {}, 'nearby_entities': []}, {})
        res_ug = await ex._run_surface_food_patrol(ctx_ug)
        self.assertFalse(res_ug['triggered'])
        self.assertEqual(res_ug['reason'], 'underground')

        # Test B: Surface with food > 0 -> MUST NEVER trigger!
        ctx_has = _SkillContext({'id': 'p_has'}, {'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20, 'inventory': {'bread': 1}, 'nearby_entities': []}, {'bread': 1})
        res_has = await ex._run_surface_food_patrol(ctx_has)
        self.assertFalse(res_has['triggered'])
        self.assertEqual(res_has['reason'], 'already_has_food')

        # Test C: Surface with 0 food, hay_blocks nearby -> reaches >= 8 bread (3 hay -> 9 bread) and exits with target_reached!
        inv_c = {}
        hay_blocks = [
            {'name': 'hay_block', 'position': {'x': 2, 'y': 64, 'z': 0}},
            {'name': 'hay_block', 'position': {'x': 3, 'y': 64, 'z': 0}},
            {'name': 'hay_block', 'position': {'x': 4, 'y': 64, 'z': 0}},
            {'name': 'hay_block', 'position': {'x': 5, 'y': 64, 'z': 0}},
        ]

        async def fake_exec_c(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv_c), 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args['block'] == 'hay_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': list(hay_blocks)}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'dig_block':
                pos = args['position']
                hay_blocks[:] = [b for b in hay_blocks if b['position'] != pos]
                inv_c['hay_block'] = inv_c.get('hay_block', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'hay_block'}}}
            if name == 'craft' and args['item'] == 'wheat':
                used = inv_c.pop('hay_block', 0)
                inv_c['wheat'] = inv_c.get('wheat', 0) + used * 9
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv_c)}}}
            if name == 'craft' and args['item'] == 'bread':
                cnt = args['count']
                inv_c['wheat'] -= cnt * 3
                inv_c['bread'] = inv_c.get('bread', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv_c)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_c = AsyncMock(); g_c.execute = fake_exec_c
        ex_c = HybridSkillExecutor(g_c, fake_exec_c, food_patrol_budget_sec=75.0, food_patrol_target=8)
        ctx_c = _SkillContext({'id': 'p_c'}, {'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20, 'inventory': {}, 'nearby_entities': []}, {})
        res_c = await ex_c._run_surface_food_patrol(ctx_c)
        self.assertTrue(res_c['triggered'])
        self.assertEqual(res_c['reason'], 'target_reached')
        self.assertGreaterEqual(inv_c['bread'], 8)
        self.assertEqual(len(hay_blocks), 1)  # Stopped right after 3rd hay_block (9 bread >= 8), left 4th untouched!

        # Cooldown prevents immediate re-trigger even if food were 0 again.
        ctx_cd = _SkillContext({'id': 'p_cd'}, {'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20, 'inventory': {}, 'nearby_entities': []}, {})
        res_cd = await ex_c._run_surface_food_patrol(ctx_cd)
        self.assertFalse(res_cd['triggered'])
        self.assertEqual(res_cd['reason'], 'cooldown')

        # Test D: Countdown expires WHILE collecting an animal -> MUST finish collecting it,
        # then see no more targets + expired timer -> exit cleanly with expired_no_targets!
        inv_d = {}
        animals = [{'type': 'animal', 'name': 'cow', 'id': 101, 'position': {'x': 3, 'y': 64, 'z': 0}}]
        fake_clock = [1000.0]

        async def fake_exec_d(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv_d), 'nearby_entities': list(animals),
                }}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'attack_entity':
                # Simulate countdown expiring mid-hunt (advance clock past 75s budget!)
                fake_clock[0] += 80.0
                animals.clear()
                inv_d['beef'] = 3
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'killed': True}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_d = AsyncMock(); g_d.execute = fake_exec_d
        ex_d = HybridSkillExecutor(g_d, fake_exec_d, food_patrol_budget_sec=75.0, food_patrol_target=8)
        ctx_d = _SkillContext({'id': 'p_d'}, {'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20, 'inventory': {}, 'nearby_entities': list(animals)}, {})
        with patch('harness.hybrid_skills.time.monotonic', side_effect=lambda: fake_clock[0]):
            res_d = await ex_d._run_surface_food_patrol(ctx_d)
        self.assertTrue(res_d['triggered'])
        self.assertEqual(res_d['reason'], 'expired_no_targets')
        self.assertEqual(inv_d.get('beef'), 3)  # Finished collecting the cow even though timer expired mid-hunt!

    async def test_smelt_iron_gear_cooks_meat_and_follows_progressive_iron_order(self):
        inv = {
            'stone_pickaxe': 1, 'raw_iron': 15, 'coal': 4, 'furnace': 1,
            'oak_planks': 12, 'stick': 4, 'beef': 5, 'crafting_table': 1,
        }
        state = {'offhand': None, 'armor': {}, 'held': 'stone_pickaxe'}
        crafted_order = []
        smelted_items = []
        lava_calls = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': state['held'],
                    'offhand_item': state['offhand'], 'armor': dict(state['armor']),
                    'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                if args['block'] == 'lava':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'name': 'lava', 'position': {'x': 4, 'y': 16, 'z': 0}, 'properties': {'level': 0}},
                    ]}}
                if args['block'] == 'furnace':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'name': 'furnace', 'position': {'x': 1, 'y': 16, 'z': 0}},
                    ]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'smelt':
                item, cnt = args['item'], args['count']
                smelted_items.append((item, cnt))
                inv[item] -= cnt
                inv[args['fuel']] -= args.get('fuel_count', 1)
                out_name = 'iron_ingot' if item == 'raw_iron' else f'cooked_{item}'
                inv[out_name] = inv.get(out_name, 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'item': out_name, 'produced': cnt}}}
            if name == 'craft':
                item = args['item']
                costs = {'iron_pickaxe': 3, 'bucket': 3, 'shield': 1, 'iron_chestplate': 8, 'iron_leggings': 7, 'iron_helmet': 5, 'iron_boots': 4, 'iron_sword': 2}
                if item in costs:
                    inv['iron_ingot'] -= costs[item]
                    inv[item] = inv.get(item, 0) + 1
                    crafted_order.append(item)
                elif item == 'stick':
                    inv['oak_planks'] -= 2
                    inv['stick'] = inv.get('stick', 0) + 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'interact_with_item':
                lava_calls.append(args)
                inv['bucket'] -= 1
                inv['lava_bucket'] = inv.get('lava_bucket', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'bucket': 'lava_bucket'}}}
            if name == 'equip':
                item, slot = args['item'], args['slot']
                if slot == 'off-hand':
                    state['offhand'] = item
                elif slot in ('head', 'torso', 'legs', 'feet'):
                    state['armor'][slot] = item
                else:
                    state['held'] = item
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'equipped': item}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        res = await ex({'id': 's1', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 15})
        self.assertEqual(res['status'], 'succeeded')
        # 15 iron = iron_pickaxe (3) + bucket (3) + shield (1) + iron_chestplate (8) = 15 in EXACT order!
        self.assertEqual(crafted_order, ['iron_pickaxe', 'iron_pickaxe', 'bucket', 'shield', 'iron_helmet'])
        self.assertEqual(len(lava_calls), 1)
        self.assertEqual(inv.get('lava_bucket'), 1)  # Keeps lava_bucket (user A2)!
        self.assertEqual(state['offhand'], 'shield')
        self.assertEqual(state['armor'].get('head'), 'iron_helmet')
        # Cooked raw beef underground using spare coal in the same furnace!
        self.assertTrue(any(item == 'beef' for item, _ in smelted_items))
        self.assertEqual(inv.get('cooked_beef'), 5)

    async def test_skill_mine_diamond_boots_requires_iron_pick_and_crafts_equips_at_4_diamonds(self):
        # 1) Rejects stone_pickaxe only
        inv_stone = {'stone_pickaxe': 1}

        async def fake_exec_stone(call, args):
            if call['function']['name'] == 'observe':
                return {'call_id': call['id'], 'tool': 'observe', 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv_stone), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            return {'call_id': call['id'], 'tool': call['function']['name'], 'status': 'succeeded', 'data': {'result': {}}}

        g_s = AsyncMock(); g_s.execute = fake_exec_stone
        ex_s = HybridSkillExecutor(g_s, fake_exec_stone)
        res_s = await ex_s({'id': 'd0', 'function': {'name': 'skill_mine_diamond_boots'}}, {})
        self.assertEqual(res_s['status'], 'failed')
        self.assertEqual(res_s['error']['code'], 'need_iron_pickaxe')

        # 2) With iron_pickaxe: mines segments -> hits 4 diamonds -> immediately crafts & equips diamond_boots!
        inv = {'iron_pickaxe': 1, 'shield': 1, 'crafting_table': 1, 'cooked_beef': 4, 'torch': 8}
        state = {'pos': {'x': 0, 'y': -40, 'z': 0}, 'offhand': None, 'armor': {}, 'seg': 0}

        async def fake_exec_dia(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(state['pos']), 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'iron_pickaxe',
                    'offhand_item': state['offhand'], 'armor': dict(state['armor']),
                    'nearby_entities': [],
                }}}
            if name == 'mine_diamonds_step':
                state['seg'] += 1
                state['pos']['y'] = -54
                inv['diamond'] = inv.get('diamond', 0) + 2
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'diamonds_in_inv': inv['diamond'], 'direction': 'north', 'steps_completed': 12,
                }}}
            if name == 'craft' and args['item'] == 'diamond_boots':
                inv['diamond'] -= 4
                inv['diamond_boots'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'equip':
                if args['slot'] == 'feet':
                    state['armor']['feet'] = args['item']
                elif args['slot'] == 'off-hand':
                    state['offhand'] = args['item']
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'equipped': args['item']}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_d = AsyncMock(); g_d.execute = fake_exec_dia
        ex_d = HybridSkillExecutor(g_d, fake_exec_dia)
        res_d = await ex_d({'id': 'd1', 'function': {'name': 'skill_mine_diamond_boots'}}, {'target_y': -54, 'max_segments': 10})
        self.assertEqual(res_d['status'], 'succeeded')
        self.assertTrue(res_d['data']['result']['diamond_boots'])
        self.assertEqual(state['seg'], 2)  # Stopped IMMEDIATELY after 2nd segment (4 diamonds)!
        self.assertEqual(state['armor'].get('feet'), 'diamond_boots')
        self.assertEqual(state['offhand'], 'shield')

    def test_diamond_boots_course_plan_no_blind_leak_and_all_skills_enabled(self):
        from pathlib import Path
        course = load_course('diamond_boots', Path('/tmp/fake-run'))
        self.assertEqual(course.excluded_task_tools, ())
        for stage in ('22-thinking', '23-task', '24-thinking', '25-task'):
            worlds = course.plan(stage)
            self.assertEqual(len(worlds), 4)
            validate_no_blind_seed_leak(worlds)
            for w in worlds:
                self.assertNotIn(int(w['seed']), BLIND_SEEDS)


    async def test_underground_1x2_alcove_carving_on_no_support(self):
        inv = {'crafting_table': 1, 'stone_pickaxe': 1}
        dug = []
        placed = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'place_nearby':
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'no_support', 'message': 'narrow 1-wide tunnel'}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                dug.append(args['position'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            if name == 'place_block':
                placed.append(args)
                inv['crafting_table'] = 0
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'placed': args['item']}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'alc1'}, {
            'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
            'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
        }, dict(inv))
        ok, res = await ex._place_station_nearby(ctx, 'crafting_table')
        self.assertTrue(ok)
        self.assertTrue(res.get('alcove'))
        self.assertEqual(dug, [{'x': 1, 'y': 17, 'z': 0}, {'x': 1, 'y': 16, 'z': 0}])
        self.assertEqual(placed, [{'item': 'crafting_table', 'reference_position': {'x': 1, 'y': 15, 'z': 0}, 'face': 'up'}])

    async def test_smelt_iron_gear_refills_pickaxe_at_1_raw_iron_and_relocates_on_surface_block(self):
        inv = {'raw_iron': 1, 'cobblestone': 10, 'stick': 4, 'oak_planks': 4, 'crafting_table': 1}
        state = {'pos': {'x': 0, 'y': 64, 'z': 0}, 'mine_calls': 0, 'navs': []}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(state['pos']), 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe' if inv.get('stone_pickaxe') else None,
                    'nearby_entities': [],
                }}}
            if name == 'craft' and args['item'] == 'stone_pickaxe':
                inv['cobblestone'] -= 3
                inv['stick'] -= 2
                inv['stone_pickaxe'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'mine_iron':
                state['mine_calls'] += 1
                if state['mine_calls'] == 1:
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'route_blocked', 'message': 'water'}}
                inv['raw_iron'] += 6
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'raw_iron_mined': 6}}}
            if name == 'navigate_1321':
                state['navs'].append(args['position'])
                state['pos']['x'] = args['position']['x']
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': dict(state['pos'])}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        await ex({'id': 'reloc1', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 6})
        # Crafted stone_pickaxe even though raw_iron==1, relocated 10 blocks after surface route_blocked, and mined 6 more raw_iron!
        self.assertEqual(inv.get('stone_pickaxe'), 1)
        self.assertEqual(state['mine_calls'], 2)
        self.assertEqual(len(state['navs']), 1)
        self.assertEqual(inv.get('raw_iron'), 7)

    def test_vein_steering_headings_for_iron_and_diamonds(self):
        from harness.mine_iron import _steer_heading as steer_iron
        from harness.mine_diamonds import _steer_heading as steer_dia
        self.assertEqual(steer_iron((0, 16, 0), (10, 14, 2), 'north'), 'east')
        self.assertEqual(steer_iron((0, 16, 0), (-1, 16, -9), 'east'), 'north')
        self.assertEqual(steer_dia((0, -54, 0), (2, -54, 8), 'north'), 'south')
        self.assertEqual(steer_dia((0, -54, 0), (-7, -56, 1), 'north'), 'west')


    async def test_v92_crafts_second_backup_iron_pickaxe_before_full_armor(self):
        # 18 iron_ingot + 1 iron_pickaxe -> bucket(3), shield(1), 1st armor iron_chestplate(8),
        # then backup 2nd iron_pickaxe(3) BEFORE iron_leggings/helmet/boots! (3 remaining -> iron_sword(2) -> 1 left)
        inv = {'iron_ingot': 18, 'iron_pickaxe': 1, 'oak_planks': 12, 'stick': 6, 'crafting_table': 1}
        crafted_order = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'iron_pickaxe', 'offhand_item': None,
                    'armor': {}, 'nearby_entities': [],
                }}}
            if name == 'craft':
                item = args['item']
                costs = {
                    'bucket': ('iron_ingot', 3), 'shield': ('iron_ingot', 1),
                    'iron_chestplate': ('iron_ingot', 8), 'iron_leggings': ('iron_ingot', 7),
                    'iron_helmet': ('iron_ingot', 5), 'iron_boots': ('iron_ingot', 4),
                    'iron_pickaxe': ('iron_ingot', 3), 'iron_sword': ('iron_ingot', 2),
                }
                if item in costs:
                    mat, amt = costs[item]
                    inv[mat] = inv.get(mat, 0) - amt
                if item == 'shield':
                    inv['oak_planks'] = max(0, inv.get('oak_planks', 0) - 6)
                if item == 'iron_pickaxe':
                    inv['stick'] = max(0, inv.get('stick', 0) - 2)
                inv[item] = inv.get(item, 0) + int(args.get('count', 1))
                crafted_order.append(item)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        res = await ex({'id': 'bp1', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 8})
        self.assertEqual(res['status'], 'succeeded')
        self.assertGreaterEqual(inv.get('iron_pickaxe', 0), 2)
        self.assertEqual(crafted_order[:4], ['iron_pickaxe', 'bucket', 'shield', 'iron_chestplate'])

    async def test_v92_crafts_second_iron_pickaxe_when_10_ingots_total(self):
        # 10 iron_ingot, 0 iron_pickaxe -> 1st iron_pickaxe(3), bucket(3), shield(1), 3 left -> 2nd iron_pickaxe(3)!
        inv = {'iron_ingot': 10, 'oak_planks': 12, 'stick': 6, 'crafting_table': 1}
        crafted_order = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'iron_pickaxe' if inv.get('iron_pickaxe') else None,
                    'offhand_item': None, 'armor': {}, 'nearby_entities': [],
                }}}
            if name == 'craft':
                item = args['item']
                costs = {'iron_pickaxe': 3, 'bucket': 3, 'shield': 1, 'iron_boots': 4, 'iron_sword': 2}
                if item in costs:
                    inv['iron_ingot'] -= costs[item]
                if item == 'iron_pickaxe':
                    inv['stick'] = max(0, inv.get('stick', 0) - 2)
                inv[item] = inv.get(item, 0) + int(args.get('count', 1))
                crafted_order.append(item)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        res = await ex({'id': 'bp2', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 10})
        self.assertEqual(res['status'], 'succeeded')
        self.assertEqual(inv.get('iron_pickaxe'), 2)
        self.assertEqual(crafted_order, ['iron_pickaxe', 'iron_pickaxe', 'bucket', 'shield'])

    async def test_v92_mine_diamond_boots_smelts_replacement_iron_pickaxe_at_y_minus_54(self):
        # Exact world-03 Y=-54 recovery: 0 iron_pickaxe, 6 raw_iron, cobbled_deepslate >= 8, coal, stick, crafting_table!
        inv = {'raw_iron': 6, 'cobbled_deepslate': 20, 'coal': 4, 'stick': 4, 'crafting_table': 1, 'diamond': 2}
        smelted = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 10, 'y': -54, 'z': 10}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'iron_pickaxe' if inv.get('iron_pickaxe') else None,
                    'offhand_item': None, 'armor': {}, 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args.get('block') == 'furnace':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'craft':
                item = args['item']
                if item == 'furnace':
                    inv['cobbled_deepslate'] -= 8
                    inv['furnace'] = inv.get('furnace', 0) + 1
                elif item == 'iron_pickaxe':
                    inv['iron_ingot'] -= 3
                    inv['stick'] -= 2
                    inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                elif item == 'diamond_boots':
                    inv['diamond'] -= 4
                    inv['diamond_boots'] = 1
                elif item == 'stone_pickaxe':
                    inv['cobbled_deepslate'] -= 3
                    inv['stone_pickaxe'] = inv.get('stone_pickaxe', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'place_nearby':
                inv[args['item']] = max(0, inv.get(args['item'], 0) - 1)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 11, 'y': -54, 'z': 10}}}}
            if name == 'smelt':
                cnt = int(args['count'])
                inv['raw_iron'] -= cnt
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                smelted.append(cnt)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'produced': cnt}}}
            if name == 'mine_diamonds_step':
                inv['diamond'] += 2
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'diamonds': inv['diamond']}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        res = await ex({'id': 'rep1', 'function': {'name': 'skill_mine_diamond_boots'}}, {'max_segments': 2})
        self.assertEqual(res['status'], 'succeeded')
        self.assertGreaterEqual(sum(smelted), 3)
        self.assertGreaterEqual(inv.get('iron_pickaxe', 0), 1)
        self.assertEqual(inv.get('diamond_boots'), 1)

    async def test_v92_reclaim_crafting_table_falls_back_to_collect_false_on_unsafe_route(self):
        inv = {'wooden_axe': 1}
        dig_calls = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 28, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'wooden_axe', 'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 1, 'y': 28, 'z': 0}}]}}
            if name == 'dig_block':
                dig_calls.append(dict(args))
                if args.get('collect'):
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'unsafe_route', 'message': 'deep water'}}
                inv['crafting_table'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'rec1'}, {
            'position': {'x': 0, 'y': 28, 'z': 0}, 'health': 20, 'food': 20,
            'inventory': dict(inv), 'held_item': 'wooden_axe', 'nearby_entities': [],
        }, dict(inv))
        ok = await ex._reclaim_nearby_crafting_table(ctx)
        self.assertTrue(ok)
        self.assertEqual([c['collect'] for c in dig_calls], [True, False])

    async def test_v92_cut_section_avoids_visited_cells_when_fresh_heading_exists(self):
        from unittest.mock import patch
        from harness.mining import cut_section

        game = AsyncMock()
        visited = {(0, 16, -1)}
        chosen = []

        async def fake_excavate(g, kind, args, **kwargs):
            chosen.append(args['direction'])
            return {'steps_completed': 1, 'ores_mined': 0}

        with patch('harness.mining.feet', AsyncMock(return_value=(0, 16, 0))), \
             patch('harness.mining.excavate', side_effect=fake_excavate):
            direction, receipt = await cut_section(game, 'north', False, 1, avoid_cells=visited)
        self.assertEqual(direction, 'east')
        self.assertEqual(chosen, ['east'])
        self.assertIn((1, 16, 0), visited)


    async def test_v93_smelt_mines_local_stone_when_carrying_raw_iron_without_cobble(self):
        # Exact world-07 L345 fix: raw_iron=5, coal=1, crafting_table=1, cobblestone=0 -> mines 8 local stone, crafts furnace, smelts & crafts iron_pickaxe!
        inv = {'raw_iron': 5, 'coal': 1, 'oak_planks': 8, 'stick': 4, 'crafting_table': 1, 'stone_pickaxe': 1}
        state = {'furnace_placed': False}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 70, 'y': 135, 'z': 6}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'offhand_item': None, 'armor': {}, 'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                if args['block'] == 'stone':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                        {'position': {'x': 70 + i, 'y': 135, 'z': 7}} for i in range(1, 5)
                    ] + [
                        {'position': {'x': 70 - i, 'y': 135, 'z': 7}} for i in range(1, 6)
                    ]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                inv['cobblestone'] = inv.get('cobblestone', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            if name == 'craft':
                item = args['item']
                if item == 'furnace':
                    inv['cobblestone'] -= 8
                    inv['furnace'] = 1
                elif item == 'iron_pickaxe':
                    inv['iron_ingot'] -= 3
                    inv['stick'] -= 2
                    inv['iron_pickaxe'] = 1
                elif item == 'shield':
                    inv['iron_ingot'] -= 1
                    inv['oak_planks'] -= 6
                    inv['shield'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'place_nearby':
                inv[args['item']] = max(0, inv.get(args['item'], 0) - 1)
                state['furnace_placed'] = True
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 71, 'y': 135, 'z': 6}}}}
            if name == 'smelt':
                cnt = int(args['count'])
                inv['raw_iron'] -= cnt
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'produced': cnt}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        res = await ex({'id': 'w07fix', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 5})
        self.assertEqual(res['status'], 'succeeded')
        self.assertTrue(state['furnace_placed'])
        self.assertEqual(inv.get('iron_pickaxe'), 1)

    async def test_v93_smelt_ignores_overhead_unreachable_furnace_and_places_local(self):
        # Exact world-02 L1112 fix: bot at Y=16, existing furnace at Y=26 (dy=10) -> must NOT try unreachable overhead furnace; must craft & place local furnace!
        inv = {'raw_iron': 5, 'cobblestone': 30, 'oak_planks': 10, 'stick': 4, 'crafting_table': 1, 'stone_pickaxe': 1}
        smelt_positions = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 20, 'y': 16, 'z': 18}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'offhand_item': None, 'armor': {}, 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args['block'] == 'furnace':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                    {'position': {'x': 19, 'y': 26, 'z': 19}}  # 10 blocks overhead!
                ]}}
            if name == 'craft':
                item = args['item']
                if item == 'furnace':
                    inv['cobblestone'] -= 8
                    inv['furnace'] = 1
                elif item == 'iron_pickaxe':
                    inv['iron_ingot'] -= 3
                    inv['stick'] -= 2
                    inv['iron_pickaxe'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'place_nearby':
                inv[args['item']] = max(0, inv.get(args['item'], 0) - 1)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 21, 'y': 16, 'z': 18}}}}
            if name == 'smelt':
                smelt_positions.append(args['furnace_position'])
                cnt = int(args['count'])
                inv['raw_iron'] -= cnt
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'produced': cnt}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        res = await ex({'id': 'w02fix', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 5})
        self.assertEqual(res['status'], 'succeeded')
        self.assertEqual(inv.get('iron_pickaxe'), 1)
        self.assertTrue(all(p['y'] == 16 for p in smelt_positions))

    async def test_v93_mine_ore_at_pickup_unconfirmed_is_non_fatal(self):
        from unittest.mock import patch
        from harness.mining import mine_ore_at

        game = AsyncMock()
        async def fake_post(path, **kwargs):
            if path == '/dig':
                return {'dug': 'iron_ore', 'gained': {}}
            return {}
        async def fake_req(method, path):
            if path == '/get_entities':
                return []
            if path == '/inventory':
                return {'items': []}
            return {}
        game._post = AsyncMock(side_effect=fake_post)
        game._request = AsyncMock(side_effect=fake_req)
        pickups = []
        with patch('harness.mining.check_cut_liquids', AsyncMock()),              patch('harness.mining.equip_pick', AsyncMock()),              patch('harness.mining.feet', AsyncMock(return_value=(0, 16, 0))):
            res = await mine_ore_at(game, (1, 16, 0), 'iron_ore', 'raw_iron', (0, 16, 0), pickups)
        self.assertFalse(res)
        self.assertEqual(len(pickups), 1)
        self.assertTrue(pickups[0].get('unconfirmed'))

    async def test_v93_quarry_for_stone_falls_back_to_collect_false_on_watery_island(self):
        # Exact world-01 fix: uneven island (only 2-step dry slope) + dig_block(collect=True) fails unsafe_route -> falls back to collect=False and mines stone!
        inv = {'wooden_pickaxe': 1}
        dig_modes = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'wooden_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                p = args['position']
                # Only +x has 2 dry steps (x=3 is water so 4-step flat check fails; 2-step dry check succeeds!)
                if p['x'] >= 3 or p['x'] < 0 or p['z'] != 0:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'water'}}}
                if p['y'] >= 64:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                dig_modes.append(args.get('collect'))
                if args.get('collect'):
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'unsafe_route', 'message': 'deep water'}}
                inv['cobblestone'] = inv.get('cobblestone', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'q1'}, {
            'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
            'inventory': dict(inv), 'held_item': 'wooden_pickaxe', 'nearby_entities': [],
        }, dict(inv))
        exposed = await ex._quarry_for_stone(ctx, target_cobble=3)
        self.assertTrue(exposed)
        self.assertGreaterEqual(inv.get('cobblestone', 0), 3)
        self.assertIn(False, dig_modes)

    async def test_v93_same_level_hostile_triggers_6_block_retreat_while_vertical_separated_allows_mining(self):
        g_mock = AsyncMock()
        ex = HybridSkillExecutor(g_mock, g_mock.execute)
        # Same-level zombie 5 blocks away -> same_level_dist=5.0 <= 6.0 (triggers safety retreat!)
        ctx_same = _SkillContext({'id': 'h1'}, {
            'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20, 'inventory': {},
            'nearby_entities': [{'name': 'zombie', 'type': 'hostile', 'position': {'x': 5, 'y': -54, 'z': 0}}],
        }, {})
        self.assertAlmostEqual(ex._nearest_same_level_hostile_dist(ctx_same), 5.0, places=1)
        # Vertically separated zombie 5 blocks above (behind solid stone!) -> same_level_dist=999.0!
        ctx_vert = _SkillContext({'id': 'h2'}, {
            'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20, 'inventory': {},
            'nearby_entities': [{'name': 'zombie', 'type': 'hostile', 'position': {'x': 0, 'y': -49, 'z': 0}}],
        }, {})
        self.assertGreater(ex._nearest_same_level_hostile_dist(ctx_vert), 100.0)


    async def test_v94_mine_diamond_boots_reclaims_crafting_table_after_stone_pickaxe_refill(self):
        # Exact world-01 L479 fix: crafting stone_pickaxe inside skill_mine_diamond_boots MUST reclaim pocket crafting_table before descending!
        inv = {'iron_pickaxe': 1, 'cobblestone': 10, 'stick': 4, 'crafting_table': 1, 'wooden_axe': 1}
        state = {'table_placed': False, 'table_reclaimed': False}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'iron_pickaxe', 'offhand_item': None, 'armor': {}, 'nearby_entities': [],
                }}}
            if name == 'place_nearby' and args.get('item') == 'crafting_table':
                inv['crafting_table'] = 0
                state['table_placed'] = True
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 1, 'y': 16, 'z': 0}}}}
            if name == 'find_blocks' and args.get('block') == 'crafting_table':
                res = [{'position': {'x': 1, 'y': 16, 'z': 0}}] if state['table_placed'] and not state['table_reclaimed'] else []
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': res}}
            if name == 'dig_block' and state['table_placed'] and not state['table_reclaimed']:
                inv['crafting_table'] = 1
                state['table_reclaimed'] = True
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'crafting_table', 'gained': {'crafting_table': 1}}}}
            if name == 'craft' and args['item'] == 'stone_pickaxe':
                inv['cobblestone'] -= 3
                inv['stick'] -= 2
                inv['stone_pickaxe'] = inv.get('stone_pickaxe', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'mine_diamonds_step':
                # By the time we start descending, pocket crafting_table MUST already be back in inventory!
                self.assertEqual(inv.get('crafting_table'), 1)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'diamonds': 0}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        await ex({'id': 'rec_dia', 'function': {'name': 'skill_mine_diamond_boots'}}, {'max_segments': 1})
        self.assertTrue(state['table_placed'])
        self.assertTrue(state['table_reclaimed'])
        self.assertEqual(inv.get('crafting_table'), 1)

    async def test_v94_smelt_fuel_preserves_emergency_wood_for_crafting_table(self):
        # Exact world-06 fix: when carrying 0 coal and only 6 planks (and 0 crafting_table), _pick_fuel MUST NOT burn the last 6 planks!
        inv = {'raw_iron': 3, 'oak_planks': 6, 'stick': 2, 'cobblestone': 10, 'furnace': 1}
        smelted = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'offhand_item': None, 'armor': {}, 'nearby_entities': [],
                }}}
            if name == 'smelt':
                smelted.append(args)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'produced': args['count']}}}
            if name == 'craft' and args['item'] == 'crafting_table':
                inv['oak_planks'] -= 4
                inv['crafting_table'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        await ex({'id': 'wood_res', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 3})
        self.assertEqual(smelted, [])
        # Emergency wood was preserved and used to craft a pocket crafting_table!
        self.assertEqual(inv.get('crafting_table'), 1)

    async def test_v94_reclaim_crafting_table_steps_onto_block_when_drop_bounces(self):
        # Exact world-01 L436 fix: dig_block succeeds with empty gained -> walks onto block pos to collect drop!
        inv = {'wooden_axe': 1}
        navs = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'wooden_axe', 'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 3, 'y': 16, 'z': 0}}]}}
            if name == 'dig_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'crafting_table', 'gained': {}}}}
            if name == 'navigate_1321':
                navs.append(args['position'])
                if len(navs) >= 2:
                    inv['crafting_table'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'bounce1'}, {
            'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
            'inventory': dict(inv), 'held_item': 'wooden_axe', 'nearby_entities': [],
        }, dict(inv))
        ok = await ex._reclaim_nearby_crafting_table(ctx)
        self.assertTrue(ok)
        self.assertGreaterEqual(len(navs), 2)


    async def test_v95_never_spends_first_two_iron_ingots_on_sword_or_shield_before_iron_pickaxe(self):
        # Exact world-01 / world-08 fix: holding 2 iron_ingot + 0 iron_pickaxe + 8 planks + 4 sticks -> MUST SAVE both ingots (no iron_sword, no shield!)
        inv = {'iron_ingot': 2, 'oak_planks': 8, 'stick': 4, 'crafting_table': 1, 'stone_pickaxe': 1}
        crafted = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'offhand_item': None, 'armor': {}, 'nearby_entities': [],
                }}}
            if name == 'craft':
                crafted.append(args['item'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        res = await ex({'id': 'lock1', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 6})
        self.assertNotIn('iron_sword', crafted)
        self.assertNotIn('shield', crafted)
        self.assertEqual(inv.get('iron_ingot'), 2)
        # Also must NOT falsely report succeeded when 0 smelted and 0 crafted with <3 ingots!
        self.assertEqual(res['status'], 'failed')

    async def test_v95_pre_crafts_second_stone_pickaxe_before_descending_for_iron(self):
        # v8 high-win-rate habit: when descending with 1 stone_pickaxe + cobblestone >= 3 + sticks >= 2, pre-craft 2nd stone_pickaxe!
        inv = {'stone_pickaxe': 1, 'cobblestone': 12, 'stick': 4, 'oak_planks': 12, 'crafting_table': 1}
        crafted = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'offhand_item': None, 'armor': {}, 'nearby_entities': [],
                }}}
            if name == 'craft':
                item = args['item']
                crafted.append(item)
                if item == 'stone_pickaxe':
                    inv['cobblestone'] -= 3
                    inv['stick'] -= 2
                    inv['stone_pickaxe'] += 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'inventory': dict(inv)}}}
            if name == 'mine_iron':
                # By the time mine_iron starts, bot should already hold 2 stone_pickaxes!
                self.assertEqual(inv.get('stone_pickaxe'), 2)
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'route_blocked', 'message': 'stop'}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        await ex({'id': 'sp2', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 6})
        self.assertIn('stone_pickaxe', crafted)
        self.assertEqual(inv.get('stone_pickaxe'), 2)

    async def test_v95_surface_food_patrol_default_budget_is_45s(self):
        from harness.hybrid_skills import SURFACE_FOOD_PATROL_DEFAULT_SEC
        self.assertEqual(SURFACE_FOOD_PATROL_DEFAULT_SEC, 45.0)

    async def test_v95_step_into_solid_rock_fallback_creates_clean_landing_on_cliff(self):
        # Exact world-07 Y=118 fix: solid stone in +x direction -> tunnels 3 steps into mountainside!
        inv = {'stone_pickaxe': 1}
        pos = {'x': 0, 'y': 118, 'z': 0}
        dug = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': dict(pos), 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                p = args['position']
                if p['x'] > 0 and p['z'] == 0:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
            if name == 'dig_block':
                dug.append(args['position'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            if name == 'navigate_1321':
                pos.update(args['position'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': dict(pos)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'cliff1'}, {
            'position': dict(pos), 'health': 20, 'food': 20,
            'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
        }, dict(inv))
        moved = await ex._step_into_solid_rock_fallback(ctx, max_steps=3)
        self.assertTrue(moved)
        self.assertEqual(pos['x'], 3)
        self.assertEqual(len(dug), 6)


    async def test_v10_surface_food_patrol_skips_at_night(self):
        g_mock = AsyncMock()
        ex = HybridSkillExecutor(g_mock, g_mock.execute)
        ctx = _SkillContext({'id': 'night1'}, {
            'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20,
            'is_day': False, 'time_of_day': 15000, 'inventory': {}, 'nearby_entities': [],
        }, {})
        res = await ex._run_surface_food_patrol(ctx)
        self.assertFalse(res['triggered'])
        self.assertEqual(res['reason'], 'night_time')


    async def test_v10_1_safe_craft_recovers_from_unsafe_route_with_local_table(self):
        # Reproduces world-03: old table across deep water causes craft('iron_pickaxe') -> unsafe_route;
        # _safe_craft must craft/place a local crafting_table and retry successfully.
        placed = []
        attempts = {'craft_pick': 0}
        inv = {'iron_ingot': 3, 'stick': 2, 'oak_planks': 4}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 10, 'y': 16, 'z': 10}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': None, 'nearby_entities': [],
                }}}
            if name == 'craft' and args['item'] == 'iron_pickaxe':
                attempts['craft_pick'] += 1
                if not placed:
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'unsafe_route', 'message': 'Unsafe route: deep water.'}}
                inv['iron_ingot'] -= 3
                inv['stick'] -= 2
                inv['iron_pickaxe'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': 'iron_pickaxe'}}}
            if name == 'craft' and args['item'] == 'crafting_table':
                inv['oak_planks'] -= 4
                inv['crafting_table'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': 'crafting_table'}}}
            if name == 'place_nearby' and args['item'] == 'crafting_table':
                inv['crafting_table'] = 0
                placed.append(args['item'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 11, 'y': 16, 'z': 10}}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w03'}, {'position': {'x': 10, 'y': 16, 'z': 10}, 'inventory': dict(inv), 'held_item': None}, dict(inv))
        ok, _ = await ex._safe_craft(ctx, 'iron_pickaxe', 1)
        self.assertTrue(ok)
        self.assertEqual(placed, ['crafting_table'])
        self.assertEqual(attempts['craft_pick'], 2)

    async def test_v10_1_place_station_recovers_from_place_failed(self):
        # Reproduces world-07 cliff slope where place_nearby returns place_failed once, then succeeds after stepping 2 blocks.
        calls = {'place': 0, 'nav': 0}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 92 + calls['nav'] * 2, 'y': 134, 'z': -17}, 'health': 20, 'food': 20,
                    'inventory': {'crafting_table': 1}, 'held_item': None, 'nearby_entities': [],
                }}}
            if name == 'place_nearby':
                calls['place'] += 1
                if calls['place'] == 1:
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'place_failed', 'message': 'Server refused to place crafting_table'}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 94, 'y': 134, 'z': -17}}}}
            if name == 'navigate_1321':
                calls['nav'] += 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w07'}, {'position': {'x': 92, 'y': 134, 'z': -17}, 'inventory': {'crafting_table': 1}}, {'crafting_table': 1})
        ok, _ = await ex._place_station_nearby(ctx, 'crafting_table')
        self.assertTrue(ok)
        self.assertGreaterEqual(calls['nav'], 1)

    async def test_v10_1_mine_iron_bypasses_horizontally_on_descending_route_blocked(self):
        # Reproduces world-02 & world-07: when descending cut_section hits route_blocked, mine_iron must bypass horizontally instead of aborting.
        from unittest.mock import patch
        from harness.mine_iron import mine_iron
        from harness.runner import HarnessError

        pos = [0, 40, 0]
        cut_calls = []

        class DummyGame:
            async def _request(self, method, path):
                if path == '/status':
                    return {'pos': list(pos)}
                return {'items': [{'name': 'stone_pickaxe', 'count': 1}]}
            async def _post(self, path, **kw):
                if path == '/find_blocks':
                    return {'blocks': []}
                return {}

        async def fake_cut(game, direction, descending, steps, **kw):
            cut_calls.append((direction, descending, kw.get('allow_revisit', True)))
            if descending and len(cut_calls) == 1:
                raise HarnessError('route_blocked', 'All four headings blocked')
            if not descending:
                pos[0] += 4
                return 'east', {'steps_completed': 4, 'stopped': 'done'}
            # Second descent succeeds and reaches step budget cleanly
            pos[1] -= 4
            return 'east', {'steps_completed': 4, 'stopped': 'done'}

        with patch('harness.mine_iron.cut_section', side_effect=fake_cut), \
             patch('harness.mine_iron.equip_pick', return_value='stone_pickaxe'):
            with self.assertRaises(HarnessError) as cm:
                await mine_iron(DummyGame(), {'target_y': 16, 'count': 3, 'max_steps': 8, '_avoid_cells': []})
            self.assertEqual(cm.exception.code, 'step_budget')
        self.assertEqual(cut_calls[0][:2], ('north', True))
        self.assertEqual(cut_calls[1], ('north', False, False))
        self.assertEqual(cut_calls[2][:2], ('east', True))

    async def test_v10_1_mine_diamonds_raises_stagnant_descent_instead_of_pingpong(self):
        # Reproduces world-06 & world-08: descending blocked repeatedly + zero fresh horizontal escape must raise stagnant_descent, never spin!
        from unittest.mock import patch
        from harness.mine_diamonds import mine_diamonds_step
        from harness.runner import HarnessError

        pos = [34, 1, -21]

        class DummyGame:
            async def _request(self, method, path):
                if path == '/status':
                    return {'pos': list(pos)}
                return {'items': [{'name': 'iron_pickaxe', 'count': 1}]}
            async def _post(self, path, **kw):
                if path == '/find_blocks':
                    return {'blocks': []}
                return {}

        async def blocked_cut(game, direction, descending, steps, **kw):
            raise HarnessError('route_blocked', 'blocked')

        with patch('harness.mine_diamonds.cut_section', side_effect=blocked_cut), \
             patch('harness.mine_diamonds.equip_pick', return_value='iron_pickaxe'), \
             patch('harness.mine_diamonds.equip_tunnel_pick', return_value='iron_pickaxe'):
            with self.assertRaises(HarnessError) as cm:
                await mine_diamonds_step(DummyGame(), {'target_y': -54, 'max_steps': 12, 'direction': 'south', '_avoid_cells': [[34, 1, -21]]})
            self.assertEqual(cm.exception.code, 'stagnant_descent')

    async def test_v10_1_cut_section_allow_revisit_false_blocks_180_backtrack(self):
        # Verifies cut_section(allow_revisit=False) never walks back into avoid_cells.
        from unittest.mock import patch
        from harness.mining import cut_section
        from harness.runner import HarnessError

        class DummyGame:
            async def _request(self, method, path):
                return {'pos': [10, 3, 10]}

        tried = []
        async def fake_excavate(game, tool, args, **kw):
            tried.append(args['direction'])
            return {'steps_completed': 4, 'stopped': 'done'}

        # Mark north, south, west as visited; only east is fresh.
        avoid = {(10, 3, 9), (10, 3, 11), (9, 3, 10)}
        with patch('harness.mining.excavate', side_effect=fake_excavate):
            h, r = await cut_section(DummyGame(), 'north', False, 4, avoid_cells=avoid, allow_revisit=False)
        self.assertEqual(h, 'east')
        self.assertEqual(tried, ['east'])
        self.assertIn((14, 3, 10), avoid)


    async def test_v10_2_reclaim_table_sweeps_drop_when_dig_already_broke_block(self):
        # Reproduces world-04 & world-03: dig_block(collect=True) breaks crafting_table then fails pickup with unsafe_route;
        # _reclaim_nearby_crafting_table must NOT re-dig air and MUST sweep/pickup the dropped table!
        inv = {}
        dig_calls = []
        swept = []

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 10, 'y': 64, 'z': 10}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': None, 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args.get('block') == 'crafting_table':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 11, 'y': 64, 'z': 10}}]}}
            if name == 'dig_block':
                dig_calls.append(args)
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {
                    'code': 'unsafe_route', 'message': 'Unsafe route: deep water.',
                    'details': {'dug': 'crafting_table', 'gained': {}, 'incomplete_stage': 'pickup'},
                }}
            if name == 'navigate_1321':
                swept.append(args.get('position'))
                inv['crafting_table'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'rec1'}, {'position': {'x': 10, 'y': 64, 'z': 10}, 'health': 20, 'inventory': dict(inv), 'nearby_entities': []}, dict(inv))
        ok = await ex._reclaim_nearby_crafting_table(ctx)
        self.assertTrue(ok)
        self.assertEqual(len(dig_calls), 1)
        self.assertEqual(len(swept), 1)

    async def test_v10_2_quarry_does_not_abort_when_block_already_dug_on_pickup_unsafe_route(self):
        # Reproduces world-04 & world-05: dig_block breaks stone then fails pickup with unsafe_route -> quarry continues cleanly!
        inv = {'wooden_pickaxe': 1, 'cobblestone': 0}
        dig_count = {'n': 0}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 66, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'wooden_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                dig_count['n'] += 1
                inv['cobblestone'] += 1
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {
                    'code': 'unsafe_route', 'message': 'Unsafe route: deep water.',
                    'details': {'dug': 'stone', 'gained': {'cobblestone': 1}, 'incomplete_stage': 'pickup'},
                }}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'q1'}, {'position': {'x': 0, 'y': 66, 'z': 0}, 'inventory': dict(inv), 'held_item': 'wooden_pickaxe'}, dict(inv))
        exposed = await ex._quarry_for_stone(ctx, target_cobble=6)
        self.assertTrue(exposed)
        self.assertGreaterEqual(inv['cobblestone'], 6)

    async def test_v10_2_torch_craft_preserves_sticks_for_iron_pickaxe(self):
        # Reproduces world-04: when holding <2 iron_pickaxe, 0 planks, and only 4 sticks, torch crafting must NOT burn sticks!
        crafted = []

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'craft':
                crafted.append(args.get('item'))
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        inv = {'coal': 5, 'stick': 4, 'iron_ingot': 20, 'stone_pickaxe': 1}
        ctx = _SkillContext({'id': 't1'}, {'position': {'x': 0, 'y': 16, 'z': 0}, 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': []}, dict(inv))
        await ex._maintain_and_place_torch(ctx)
        self.assertNotIn('torch', crafted)

    async def test_v10_2_quarry_uses_collect_false_at_sea_level(self):
        # Verifies sea-level (Y<=64) quarry avoids pathfinder deep-water pickup errors by digging with collect=False directly.
        collect_flags = []
        inv = {'wooden_pickaxe': 1, 'cobblestone': 0}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 63, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'wooden_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                collect_flags.append(args.get('collect'))
                inv['cobblestone'] += 2
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'qsea'}, {'position': {'x': 0, 'y': 63, 'z': 0}, 'inventory': dict(inv), 'held_item': 'wooden_pickaxe'}, dict(inv))
        exposed = await ex._quarry_for_stone(ctx, target_cobble=4)
        self.assertTrue(exposed)
        self.assertTrue(all(f is False for f in collect_flags))


    async def test_v10_3_safe_craft_recovers_from_stalled_and_timeout_with_local_table(self):
        # Reproduces world-08: unreachable old crafting table causes craft('wooden_pickaxe') -> stalled / timeout;
        # _safe_craft must immediately craft/place a local crafting_table and retry successfully.
        for err_code in ('stalled', 'timeout'):
            placed = []
            attempts = {'pick': 0}
            inv = {'oak_planks': 10, 'stick': 4}

            async def fake_exec(call, _args=None):
                name = call['function']['name']
                args = _args or {}
                if name == 'observe':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                        'position': {'x': -4, 'y': 67, 'z': 7}, 'health': 20, 'food': 20,
                        'inventory': dict(inv), 'held_item': None, 'nearby_entities': [],
                    }}}
                if name == 'craft' and args['item'] == 'wooden_pickaxe':
                    attempts['pick'] += 1
                    if not placed:
                        return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': err_code, 'message': 'pathfinder made no progress for 8s'}}
                    inv['oak_planks'] -= 3
                    inv['stick'] -= 2
                    inv['wooden_pickaxe'] = 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': 'wooden_pickaxe', 'inventory': dict(inv)}}}
                if name == 'craft' and args['item'] == 'crafting_table':
                    inv['oak_planks'] -= 4
                    inv['crafting_table'] = 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': 'crafting_table', 'inventory': dict(inv)}}}
                if name == 'place_nearby' and args['item'] == 'crafting_table':
                    inv['crafting_table'] = 0
                    placed.append('crafting_table')
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': -3, 'y': 67, 'z': 7}}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

            g_mock = AsyncMock(); g_mock.execute = fake_exec
            ex = HybridSkillExecutor(g_mock, fake_exec)
            ctx = _SkillContext({'id': f'w08_{err_code}'}, {'position': {'x': -4, 'y': 67, 'z': 7}, 'inventory': dict(inv), 'held_item': None}, dict(inv))
            ok, _ = await ex._safe_craft(ctx, 'wooden_pickaxe', 1)
            self.assertTrue(ok, msg=f'expected recovery for {err_code}')
            self.assertEqual(placed, ['crafting_table'])
            self.assertEqual(attempts['pick'], 2)

    async def test_v10_3_drop_junk_preserves_minimum_cover_blocks(self):
        # Verifies _drop_junk_if_full never dumps cover blocks (dirt/diorite/cobbled_deepslate) below 16 total cover blocks.
        dropped = []
        inv = {'rotten_flesh': 3, 'cobbled_deepslate': 10, 'diorite': 6, 'cobblestone': 0}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'drop_item':
                item = args['item']
                dropped.append(item)
                inv.pop(item, None)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 16, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'empty_slots': 1, 'nearby_entities': [],
                }}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'junk1'}, {'position': {'x': 0, 'y': 16, 'z': 0}, 'inventory': dict(inv), 'empty_slots': 1, 'nearby_entities': []}, dict(inv))
        await ex._drop_junk_if_full(ctx, min_empty_slots=4, max_drops=3)
        self.assertEqual(dropped, ['rotten_flesh'])
        self.assertEqual(inv.get('cobbled_deepslate', 0) + inv.get('diorite', 0), 16)

    async def test_v10_3_smelt_iron_ensures_cover_blocks_before_mine_iron(self):
        # Reproduces world-08: descending into mine_iron with 0 cobblestone/dirt must first gather >=12 cover blocks.
        seen_cov_at_mine = []
        inv = {'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'oak_planks': 16, 'stick': 4, 'coal': 8}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 20, 'y': 21, 'z': -4}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                inv['cobblestone'] = inv.get('cobblestone', 0) + 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'mine_iron':
                seen_cov_at_mine.append(inv.get('cobblestone', 0))
                inv['raw_iron'] = 6
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'raw_iron_mined': 6}}}
            if name == 'smelt':
                inv['raw_iron'] = 0
                inv['iron_ingot'] = 6
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': 6}}}
            if name == 'craft':
                it = args['item']
                inv[it] = inv.get(it, 0) + args.get('count', 1)
                if it == 'iron_pickaxe':
                    inv['iron_ingot'] = max(0, inv.get('iron_ingot', 0) - 3)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': it, 'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w08_pre'}, {'position': {'x': 20, 'y': 21, 'z': -4}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': []}, dict(inv))
        await ex._run_smelt_iron_gear(ctx, {'target_ingots': 6})
        self.assertTrue(seen_cov_at_mine, 'mine_iron should have been called')
        self.assertGreaterEqual(seen_cov_at_mine[0], 12)

    async def test_v10_3_smelt_iron_recovers_from_route_blocked_no_building_blocks(self):
        # Reproduces world-08 06:05:24: mine_iron uses up its cover blocks mid-descent and fails with
        # route_blocked (all attempts reason='no_building_blocks'); skill must replenish cover blocks and retry!
        mine_calls = 0
        inv = {'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 12, 'oak_planks': 16, 'stick': 4, 'coal': 8}

        async def fake_exec(call, _args=None):
            nonlocal mine_calls
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 20, 'y': 16, 'z': -4}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'deepslate'}}}
            if name == 'dig_block':
                inv['cobbled_deepslate'] = inv.get('cobbled_deepslate', 0) + 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'deepslate'}}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'mine_iron':
                mine_calls += 1
                if mine_calls == 1:
                    inv['cobblestone'] = 0
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {
                        'code': 'route_blocked',
                        'message': 'All four headings are blocked at this landing.',
                        'details': {'attempts': [{'direction': d, 'reason': 'no_building_blocks'} for d in ('north', 'east', 'south', 'west')]},
                    }}
                self.assertGreaterEqual(inv.get('cobbled_deepslate', 0), 12)
                inv['raw_iron'] = 6
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'raw_iron_mined': 6}}}
            if name == 'smelt':
                inv['raw_iron'] = 0
                inv['iron_ingot'] = 6
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': 6}}}
            if name == 'craft':
                it = args['item']
                inv[it] = inv.get(it, 0) + args.get('count', 1)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': it, 'inventory': dict(inv)}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w08_mid'}, {'position': {'x': 20, 'y': 16, 'z': -4}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': []}, dict(inv))
        await ex._run_smelt_iron_gear(ctx, {'target_ingots': 6})
        self.assertEqual(mine_calls, 2)

    async def test_v10_3_cover_materials_aligned_between_mining_and_skills(self):
        from harness.hybrid_skills import COVER_BLOCK_ITEMS
        from harness.mining import COVER_MATERIALS
        self.assertIn('tuff', COVER_MATERIALS)
        self.assertEqual(set(COVER_BLOCK_ITEMS), set(COVER_MATERIALS))



    async def test_v10_4_smelt_iron_reclaims_table_after_mid_descent_stone_pick_refill(self):
        # Reproduces world-03: stone_pickaxe breaks mid-mine_iron; replacement stone_pickaxe MUST reclaim crafting_table before continuing!
        reclaimed = []
        placed_table = False
        mine_calls = 0
        inv = {'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 20, 'oak_planks': 8, 'stick': 4, 'coal': 8}

        async def fake_exec(call, _args=None):
            nonlocal mine_calls, placed_table
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 191, 'y': 16, 'z': -804}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe' if inv.get('stone_pickaxe') else None, 'nearby_entities': [],
                }}}
            if name == 'mine_iron':
                mine_calls += 1
                if mine_calls == 1:
                    inv['stone_pickaxe'] = 0
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_pickaxe', 'message': 'need stone pickaxe'}}
                # Verify crafting_table was reclaimed BEFORE 2nd mine_iron call!
                self.assertGreater(inv.get('crafting_table', 0), 0, 'crafting_table must be reclaimed before continuing mine_iron!')
                inv['raw_iron'] = 6
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'raw_iron_mined': 6}}}
            if name == 'place_nearby' and args['item'] in ('crafting_table', 'furnace'):
                inv[args['item']] = 0
                if args['item'] == 'crafting_table':
                    placed_table = True
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 191, 'y': 16, 'z': -804}}}}
            if name == 'find_blocks' and args.get('block') == 'crafting_table':
                res_list = [{'position': {'x': 191, 'y': 16, 'z': -804}}] if placed_table else []
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': res_list}}
            if name == 'dig_block':
                inv['crafting_table'] = 1
                placed_table = False
                reclaimed.append('crafting_table')
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'crafting_table'}}}
            if name == 'craft':
                it = args['item']
                inv[it] = inv.get(it, 0) + args.get('count', 1)
                if it == 'iron_pickaxe':
                    inv['iron_ingot'] = max(0, inv.get('iron_ingot', 0) - 3)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': it, 'inventory': dict(inv)}}}
            if name == 'smelt':
                inv['raw_iron'] = 0
                inv['iron_ingot'] = 6
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': 6}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w03_reclaim'}, {'position': {'x': 191, 'y': 16, 'z': -804}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': []}, dict(inv))
        ok, _ = await ex._run_smelt_iron_gear(ctx, {'target_ingots': 6})
        self.assertTrue(ok)
        self.assertEqual(mine_calls, 2)
        self.assertTrue(reclaimed)

    async def test_v10_4_smelt_iron_returns_false_when_iron_ingots_cannot_craft_pickaxe(self):
        # Reproduces world-03 09:54:07: smelted 4 iron_ingot but had no table/planks to craft iron_pickaxe -> MUST return False (not lie succeeded!).
        inv = {'raw_iron': 4, 'furnace': 1, 'coal': 4, 'stick': 2, 'cobblestone': 20}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 191, 'y': 16, 'z': -821}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': None, 'nearby_entities': [],
                }}}
            if name == 'place_nearby' and args['item'] == 'furnace':
                inv['furnace'] = 0
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 191, 'y': 16, 'z': -822}}}}
            if name == 'smelt':
                inv['raw_iron'] = 0
                inv['iron_ingot'] = 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': 4}}}
            if name == 'craft':
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'path_not_found', 'message': 'no path to table'}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w03_honest'}, {'position': {'x': 191, 'y': 16, 'z': -821}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'held_item': None, 'nearby_entities': []}, dict(inv))
        ok, det = await ex._run_smelt_iron_gear(ctx, {'target_ingots': 4})
        self.assertFalse(ok)
        self.assertEqual(det.get('reason'), 'failed_to_craft_iron_pickaxe')

    async def test_v10_4_gather_wood_aborts_fast_underground_without_wandering_caves(self):
        # Reproduces world-02 09:46:57: calling skill_gather_wood_and_tools at Y=22 underground must NOT spam 45 collect_blocks or walk 24 blocks in caves!
        calls = []

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            calls.append(name)
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 39, 'y': 22, 'z': 17}, 'health': 20, 'food': 20,
                    'inventory': {'stone_pickaxe': 1}, 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w02_ug'}, {'position': {'x': 39, 'y': 22, 'z': 17}, 'health': 20, 'food': 20, 'inventory': {'stone_pickaxe': 1}, 'held_item': 'stone_pickaxe', 'nearby_entities': []}, {'stone_pickaxe': 1})
        ok, det = await ex._run_gather_wood_and_tools(ctx, {'target_logs': 6})
        self.assertFalse(ok)
        self.assertEqual(det.get('reason'), 'underground_no_trees')
        self.assertNotIn('collect_blocks', calls)
        self.assertNotIn('navigate', calls)

    async def test_v10_4_quarry_steps_into_horizontal_cells_to_collect_cobble(self):
        # Reproduces world-01: at Y<=64 where collect=False, horizontal stone mining must step forward so dropped cobblestone is picked up!
        nav_targets = []
        inv = {'wooden_pickaxe': 1, 'cobblestone': 0}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 63, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'wooden_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone', 'gained': {}}}}
            if name == 'navigate_1321':
                pos = args.get('position') or {}
                nav_targets.append((pos.get('x'), pos.get('y'), pos.get('z')))
                if len(nav_targets) >= 4:
                    inv['cobblestone'] += 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w01_q'}, {'position': {'x': 0, 'y': 63, 'z': 0}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'held_item': 'wooden_pickaxe', 'nearby_entities': []}, dict(inv))
        exposed = await ex._quarry_for_stone(ctx, target_cobble=6)
        self.assertTrue(exposed)
        self.assertGreaterEqual(len(nav_targets), 4, 'expected stepping forward into horizontal stone cells')
        self.assertGreaterEqual(inv['cobblestone'], 6)

    async def test_v10_4_ensure_cover_blocks_uses_collect_false_for_adjacent_wall(self):
        # Reproduces world-02: adjacent wall blocks (dist=1) must dig with collect=False immediately (avoiding 6s unsafe_route pickup loops!).
        collect_flags = []
        inv = {'stone_pickaxe': 1, 'cobblestone': 0}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 10, 'y': 20, 'z': 10}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                collect_flags.append(args.get('collect'))
                inv['cobblestone'] += 4
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'cov_adj'}, {'position': {'x': 10, 'y': 20, 'z': 10}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': []}, dict(inv))
        ok = await ex._ensure_cover_blocks(ctx, min_blocks=12)
        self.assertTrue(ok)
        self.assertTrue(collect_flags)
        self.assertTrue(all(f is False for f in collect_flags))



    async def test_v10_5_has_equipped_or_inv_reads_equipment_and_offhand_dicts(self):
        # Reproduces world-08 11:07:39: observe returns equipment={'feet': {'name': 'diamond_boots', ...}} and offhand_item={'name': 'shield', ...}.
        from harness.hybrid_skills import _has_equipped_or_inv, _slot_item_name
        obs = {
            'equipment': {'head': None, 'chest': None, 'legs': None, 'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}},
            'offhand_item': {'name': 'shield', 'count': 1, 'slot': 45},
            'held_item': 'iron_pickaxe',
        }
        self.assertTrue(_has_equipped_or_inv(obs, {}, 'diamond_boots'))
        self.assertTrue(_has_equipped_or_inv(obs, {}, 'shield'))
        self.assertTrue(_has_equipped_or_inv(obs, {}, 'iron_pickaxe'))
        self.assertEqual(_slot_item_name(obs['offhand_item']), 'shield')
        self.assertFalse(_has_equipped_or_inv(obs, {}, 'iron_chestplate'))

    async def test_v10_5_craft_and_equip_diamond_boots_succeeds_when_moved_to_equipment_feet(self):
        # End-to-end reproduction of world-08 11:07:39..42: diamond_boots leaves inventory and appears in obs['equipment']['feet'].
        inv = {'diamond': 4, 'crafting_table': 1}
        eq = {'head': None, 'chest': None, 'legs': None, 'feet': None}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 12, 'y': -54, 'z': -6}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'equipment': dict(eq), 'held_item': None, 'nearby_entities': [],
                }}}
            if name == 'place_nearby' and args['item'] == 'crafting_table':
                inv['crafting_table'] = 0
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 11, 'y': -54, 'z': -7}}}}
            if name == 'craft' and args['item'] == 'diamond_boots':
                inv['diamond'] -= 4
                inv['diamond_boots'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': 'diamond_boots', 'inventory': dict(inv)}}}
            if name == 'equip' and args.get('item') == 'diamond_boots' and args.get('slot') == 'feet':
                inv.pop('diamond_boots', None)
                eq['feet'] = {'name': 'diamond_boots', 'count': 1, 'slot': 8}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'held': None}}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w08_boots'}, {'position': {'x': 12, 'y': -54, 'z': -6}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'equipment': dict(eq), 'nearby_entities': []}, dict(inv))
        ok = await ex._craft_and_equip_diamond_boots(ctx)
        self.assertTrue(ok)

    async def test_v10_5_smelt_iron_breaks_to_smelt_when_pick_breaks_with_enough_raw_iron(self):
        # Reproduces world-03 10:25:31: stone_pickaxe breaks while already holding 7 raw_iron -> must smelt & craft iron_pickaxe directly instead of crafting another stone_pickaxe!
        crafted_items = []
        inv = {'stone_pickaxe': 2, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 100, 'coal': 7, 'stick': 4}

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            args = _args or {}
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 132, 'y': 16, 'z': -810}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'stone_pickaxe' if inv.get('stone_pickaxe') else None, 'nearby_entities': [],
                }}}
            if name == 'mine_iron':
                inv['stone_pickaxe'] = 0
                inv['raw_iron'] = 7
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_pickaxe', 'message': 'stone pick broke'}}
            if name == 'place_nearby':
                inv[args['item']] = max(0, inv.get(args['item'], 0) - 1)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 133, 'y': 16, 'z': -810}}}}
            if name == 'smelt':
                inv['raw_iron'] = 0
                inv['iron_ingot'] = 7
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': 7}}}
            if name == 'craft':
                it = args['item']
                crafted_items.append(it)
                inv[it] = inv.get(it, 0) + args.get('count', 1)
                if it == 'iron_pickaxe':
                    inv['iron_ingot'] = max(0, inv.get('iron_ingot', 0) - 3)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': it, 'inventory': dict(inv)}}}
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'w03_smelt_now'}, {'position': {'x': 132, 'y': 16, 'z': -810}, 'health': 20, 'food': 20, 'inventory': dict(inv), 'held_item': 'stone_pickaxe', 'nearby_entities': []}, dict(inv))
        ok, _ = await ex._run_smelt_iron_gear(ctx, {'target_ingots': 12})
        self.assertTrue(ok)
        self.assertIn('iron_pickaxe', crafted_items)
        self.assertNotIn('stone_pickaxe', crafted_items)

    async def test_v10_5_reclaim_table_skips_pit_table_more_than_1_block_below(self):
        # Reproduces world-03 10:25:35: table at Y=13 while bot stands at Y=16 (|dy|=3 > 1.2) must NOT be broken into an unreachable pit!
        dug = []

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 129, 'y': 14, 'z': -812}}]}}
            if name == 'dig_block':
                dug.append(_args)
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        ctx = _SkillContext({'id': 'pit_tbl'}, {'position': {'x': 131, 'y': 16, 'z': -811}, 'health': 20, 'inventory': {}, 'nearby_entities': []}, {})
        ok = await ex._reclaim_nearby_crafting_table(ctx)
        self.assertFalse(ok)
        self.assertEqual(dug, [])

    async def test_v10_5_night_naked_respawn_guard_retreats_instead_of_chasing_wood(self):
        # Reproduces world-02/04/07 nighttime naked respawn chain deaths: unarmed at surface night with stray 5m away -> must retreat & abort instead of calling collect_blocks!
        calls = []

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            calls.append(name)
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': -277, 'y': 75, 'z': -16}, 'health': 18, 'food': 20,
                    'is_day': False, 'time_of_day': 16000, 'armor_points': 0,
                    'inventory': {}, 'held_item': None,
                    'nearby_entities': [{'id': 9, 'type': 'hostile', 'name': 'stray', 'position': {'x': -273, 'y': 75, 'z': -16}}],
                }}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        obs = {
            'position': {'x': -277, 'y': 75, 'z': -16}, 'health': 18, 'food': 20,
            'is_day': False, 'time_of_day': 16000, 'armor_points': 0,
            'inventory': {}, 'held_item': None,
            'nearby_entities': [{'id': 9, 'type': 'hostile', 'name': 'stray', 'position': {'x': -273, 'y': 75, 'z': -16}}],
        }
        ctx = _SkillContext({'id': 'night_w04'}, obs, {})
        ok, det = await ex._run_gather_wood_and_tools(ctx, {'target_logs': 6})
        self.assertFalse(ok)
        self.assertEqual(det.get('reason'), 'night_hostile_danger')
        self.assertNotIn('collect_blocks', calls)


    async def test_v11_safe_camp_retreats_from_stray_without_shield(self):
        # Unshielded player at night facing a stray 7m away must retreat via escape_and_heal instead of meleeing!
        calls = []

        async def fake_exec(call, _args=None):
            name = call['function']['name']
            calls.append(name)
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 10, 'y': 70, 'z': 10}, 'health': 18, 'food': 18,
                    'is_day': False, 'time_of_day': 15000, 'armor_points': 0,
                    'inventory': {'wooden_sword': 1}, 'held_item': 'wooden_sword', 'offhand_item': None,
                    'nearby_entities': [{'id': 77, 'type': 'hostile', 'name': 'stray', 'position': {'x': 17, 'y': 70, 'z': 10}}],
                }}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g_mock = AsyncMock(); g_mock.execute = fake_exec
        ex = HybridSkillExecutor(g_mock, fake_exec)
        obs = {
            'position': {'x': 10, 'y': 70, 'z': 10}, 'health': 18, 'food': 18,
            'is_day': False, 'time_of_day': 15000, 'armor_points': 0,
            'inventory': {'wooden_sword': 1}, 'held_item': 'wooden_sword', 'offhand_item': None,
            'nearby_entities': [{'id': 77, 'type': 'hostile', 'name': 'stray', 'position': {'x': 17, 'y': 70, 'z': 10}}],
        }
        ctx = _SkillContext({'id': 'safe_camp_stray'}, obs, {})
        await ex._run_safe_camp(ctx, {})
        self.assertNotIn('attack_entity', calls)

    def test_v11_course_objective_detects_equipment_boots_and_two_iron_picks(self):
        from curriculum.diamond_boots.course import objective
        inv = {
            'items': [
                {'name': 'iron_pickaxe', 'count': 1, 'slot': 0},
                {'name': 'iron_pickaxe', 'count': 1, 'slot': 1},
                {'name': 'lava_bucket', 'count': 1, 'slot': 2},
                {'name': 'cooked_beef', 'count': 6, 'slot': 3},
            ],
            'armor': {'head': None, 'chest': None, 'legs': None, 'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}},
            'offhand': {'name': 'shield', 'count': 1, 'slot': 45},
        }
        out = objective(inv)
        self.assertTrue(out['has_iron_pick'])
        self.assertTrue(out['has_two_iron_picks'])
        self.assertTrue(out['has_shield'])
        self.assertTrue(out['has_diamond_boots'])
        self.assertTrue(out['equipped_diamond_boots'])
        self.assertEqual(out['diamond_progress'], 4)
        self.assertTrue(out['complete'])

if __name__ == '__main__':
    unittest.main()
