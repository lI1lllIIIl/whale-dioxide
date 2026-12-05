"""Regression tests enforcing strict no-abandoned-crafting-table & no-duplicate-spare-table invariants."""
import unittest
from unittest.mock import AsyncMock

from harness.hybrid_skills import HybridSkillExecutor, _SkillContext


class StrictTableReclaimTests(unittest.IsolatedAsyncioTestCase):
    async def test_reclaims_table_at_low_hp_with_7_5m_spider_nearby(self):
        """Reproduces live 13:26 failure: HP=4.9 + spider at 7.5m behind wall MUST STILL reclaim table!"""
        dug = []
        state = {
            'pos': {'x': 10.5, 'y': 23.0, 'z': 10.5},
            'inv': {'stone_axe': 1, 'iron_pickaxe': 2},
            'hostiles': [{'type': 'hostile', 'name': 'spider', 'position': {'x': 18.0, 'y': 23.0, 'z': 10.5}}],
        }

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': {
                    'position': state['pos'], 'health': 4.9, 'food': 16,
                    'inventory': dict(state['inv']), 'nearby_entities': list(state['hostiles']),
                }}}
            if name == 'find_blocks' and args.get('block') == 'crafting_table':
                return {'status': 'succeeded', 'data': {'result': [{'position': {'x': 11, 'y': 23, 'z': 10}}]}}
            if name == 'dig_block':
                dug.append(args['position'])
                state['inv']['crafting_table'] = state['inv'].get('crafting_table', 0) + 1
                return {'status': 'succeeded', 'data': {'result': {'dug': 'crafting_table'}}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _SkillContext({'id': 'c1'}, {
            'position': state['pos'], 'health': 4.9, 'food': 16,
            'inventory': dict(state['inv']), 'nearby_entities': list(state['hostiles']),
        }, dict(state['inv']))
        ok = await ex._reclaim_nearby_crafting_table(ctx, max_dist=16.0, max_dy=5.0)
        self.assertTrue(ok)
        self.assertEqual(len(dug), 1)
        self.assertEqual(state['inv'].get('crafting_table'), 1)

    async def test_reclaims_placed_table_even_when_pocket_already_has_spare(self):
        """Reproduces live 13:22 failure: holding a spare table MUST NOT abandon a table we just placed!"""
        dug = []
        state = {
            'pos': {'x': 10.5, 'y': 18.0, 'z': 10.5},
            'inv': {'crafting_table': 1, 'stone_axe': 1},
        }

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': {
                    'position': state['pos'], 'health': 20.0, 'food': 20,
                    'inventory': dict(state['inv']), 'nearby_entities': [],
                }}}
            if name == 'dig_block':
                dug.append(args['position'])
                state['inv']['crafting_table'] = state['inv'].get('crafting_table', 0) + 1
                return {'status': 'succeeded', 'data': {'result': {'dug': 'crafting_table'}}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ex._record_placed_crafting_table({'x': 11, 'y': 18, 'z': 10})
        ctx = _SkillContext({'id': 'c2'}, {
            'position': state['pos'], 'health': 20.0, 'food': 20,
            'inventory': dict(state['inv']), 'nearby_entities': [],
        }, dict(state['inv']))
        ok = await ex._reclaim_nearby_crafting_table(ctx, max_dist=16.0, max_dy=5.0)
        self.assertTrue(ok)
        self.assertEqual(dug, [{'x': 11, 'y': 18, 'z': 10}])
        self.assertEqual(state['inv'].get('crafting_table'), 2)
        self.assertEqual(ex._placed_crafting_tables, [])

    async def test_still_refuses_reclaim_when_hostile_is_actively_attacking_within_5m(self):
        dug = []

        async def fake_exec(call, args):
            if call['function']['name'] == 'dig_block':
                dug.append(args['position'])
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ex._record_placed_crafting_table({'x': 11, 'y': 18, 'z': 10})
        ctx = _SkillContext({'id': 'c3'}, {
            'position': {'x': 10.5, 'y': 18.0, 'z': 10.5}, 'health': 18.0, 'food': 20,
            'inventory': {},
            'nearby_entities': [{'type': 'hostile', 'name': 'zombie', 'position': {'x': 14.0, 'y': 18.0, 'z': 10.5}}],
        }, {})
        ok = await ex._reclaim_nearby_crafting_table(ctx, max_dist=16.0, max_dy=5.0)
        self.assertFalse(ok)
        self.assertEqual(dug, [])
        # Placed table remains tracked so the NEXT skill entry reclaims it once threat clears!
        self.assertEqual(ex._placed_crafting_tables, [(11, 18, 10)])

    async def test_opportunistic_coal_mines_within_5m_and_ignores_distant_coal(self):
        dug = []
        swept = []
        state = {
            'pos': {'x': 10.5, 'y': 24.0, 'z': 10.5},
            'inv': {'stone_pickaxe': 1, 'coal': 0},
        }

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': {
                    'position': state['pos'], 'health': 20.0, 'food': 20,
                    'inventory': dict(state['inv']), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args.get('block') == 'coal_ore':
                return {'status': 'succeeded', 'data': {'result': [
                    {'position': {'x': 13, 'y': 24, 'z': 10}},   # 2.5m -> MUST mine
                    {'position': {'x': 19, 'y': 24, 'z': 10}},   # 8.5m -> MUST ignore!
                ]}}
            if name == 'find_blocks':
                return {'status': 'succeeded', 'data': {'result': []}}
            if name == 'dig_block':
                dug.append(args['position'])
                state['inv']['coal'] += 1
                return {'status': 'succeeded', 'data': {'result': {'dug': 'coal_ore'}}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        async def fake_sweep(c, max_dist=5.5, targets=None):
            swept.append((max_dist, targets))
            return 1
        ex._pickup_valuable_drops = fake_sweep
        ctx = _SkillContext({'id': 'c4'}, {
            'position': state['pos'], 'health': 20.0, 'food': 20,
            'inventory': dict(state['inv']), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
        }, dict(state['inv']))
        mined = await ex._mine_reach_coal_opportunistic(ctx, max_dist=5.0, max_blocks=4)
        self.assertEqual(mined, 1)
        self.assertEqual(dug, [{'x': 13, 'y': 24, 'z': 10}])
        self.assertEqual(len(swept), 1)
        self.assertIn('coal', swept[0][1])

    async def test_opportunistic_coal_skips_coal_touching_lava(self):
        dug = []
        state = {'pos': {'x': 10.5, 'y': 24.0, 'z': 10.5}, 'inv': {'stone_pickaxe': 1, 'coal': 0}}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': {
                    'position': state['pos'], 'health': 20.0, 'food': 20,
                    'inventory': dict(state['inv']), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'find_blocks' and args.get('block') == 'coal_ore':
                return {'status': 'succeeded', 'data': {'result': [{'position': {'x': 12, 'y': 24, 'z': 10}}]}}
            if name == 'find_blocks':
                return {'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                p = args['position']
                bname = 'lava' if (p['x'], p['y'], p['z']) == (12, 25, 10) else 'stone'
                return {'status': 'succeeded', 'data': {'result': {'name': bname}}}
            if name == 'dig_block':
                dug.append(args['position'])
                return {'status': 'succeeded', 'data': {'result': {'dug': 'coal_ore'}}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _SkillContext({'id': 'c5'}, {
            'position': state['pos'], 'health': 20.0, 'food': 20,
            'inventory': dict(state['inv']), 'held_item': 'stone_pickaxe', 'nearby_entities': [],
        }, dict(state['inv']))
        mined = await ex._mine_reach_coal_opportunistic(ctx, max_dist=5.0, max_blocks=4)
        self.assertEqual(mined, 0)
        self.assertEqual(dug, [])

    async def test_unstick_rotates_away_from_liquid_at_cut_heading(self):
        """Reproduces live 13:44 Y=22 bug: north hits water liquid_at_cut -> MUST rotate to dry east/south/west!"""
        tried = []
        state = {'pos': {'x': -6066.5, 'y': 22.0, 'z': 12272.5}}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': {
                    'position': dict(state['pos']), 'health': 4.9, 'food': 14,
                    'inventory': {'iron_pickaxe': 1}, 'held_item': 'iron_pickaxe', 'nearby_entities': [],
                }}}
            if name == 'dig_tunnel':
                d = args.get('direction')
                tried.append(d)
                if d == 'north':
                    return {'status': 'failed', 'error': {'code': 'liquid_at_cut', 'message': 'water'}}
                state['pos']['x'] += 4.0
                return {'status': 'succeeded', 'data': {'result': {'steps': 4}}}
            return {'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        async def fake_choose(ctx, headings, inspect_fn=None):
            return 'north', True
        ex._choose_safe_heading_away_from_hazards = fake_choose
        ctx = _SkillContext({'id': 'u1'}, {
            'position': dict(state['pos']), 'health': 4.9, 'food': 14,
            'inventory': {'iron_pickaxe': 1}, 'held_item': 'iron_pickaxe', 'nearby_entities': [],
        }, {'iron_pickaxe': 1})
        res = await ex._force_unstick_relocate(ctx, hard=False)
        self.assertEqual(tried[0], 'north')
        self.assertGreaterEqual(len(tried), 2)
        self.assertNotEqual(res['heading'], 'north')
        self.assertEqual(res['legs'], 1)

    async def test_zero_pickaxe_escape_tier1_navigates_out_existing_tunnel(self):
        nav_targets = []
        state = {'pos': {'x': -6065.5, 'y': 27.0, 'z': 12282.5}}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': {
                    'position': dict(state['pos']), 'health': 4.9, 'food': 14, 'is_day': True,
                    'inventory': {'cobblestone': 345, 'raw_iron': 3}, 'nearby_entities': [],
                }}}
            if name == 'navigate_1321':
                nav_targets.append(args['position'])
                state['pos']['y'] = 64.0
                return {'status': 'succeeded', 'data': {'result': {'pos': [-6065.5, 64.0, 12282.5]}}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _SkillContext({'id': 'zp1'}, {
            'position': dict(state['pos']), 'health': 4.9, 'food': 14, 'is_day': True,
            'inventory': {'cobblestone': 345, 'raw_iron': 3}, 'nearby_entities': [],
        }, {'cobblestone': 345, 'raw_iron': 3})
        self.assertTrue(ex._is_trapped_zero_pickaxe_underground(ctx))
        res = await ex._emergency_zero_pickaxe_underground_escape(ctx, allow_respawn=False)
        self.assertEqual(res['tier'], 1)
        self.assertTrue(res['escaped'])
        self.assertEqual(nav_targets[0]['y'], 64)

    async def test_zero_pickaxe_escape_tier2_hand_punches_stone_upward_never_deepslate(self):
        from harness.nether_portal import NetherPortalBuilder
        dug = []
        state = {'pos': {'x': 10.5, 'y': 27.0, 'z': 10.5}}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': {
                    'position': dict(state['pos']), 'health': 10.0, 'food': 14,
                    'inventory': {'cobblestone': 50}, 'nearby_entities': [],
                }}}
            if name == 'inspect_block':
                return {'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                dug.append(args['position'])
                return {'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            if name == 'navigate_1321':
                p = args['position']
                state['pos'] = {'x': p['x'] + 0.5, 'y': float(p['y']), 'z': p['z'] + 0.5}
                return {'status': 'succeeded', 'data': {'result': {'pos': [p['x'] + 0.5, p['y'], p['z'] + 0.5]}}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _SkillContext({'id': 'zp2'}, {
            'position': dict(state['pos']), 'health': 10.0, 'food': 14,
            'inventory': {'cobblestone': 50}, 'nearby_entities': [],
        }, {'cobblestone': 50})
        nb = NetherPortalBuilder(ex, ctx)
        # Default allow_hand_escape=False MUST refuse hand-punching
        self.assertEqual(await nb._ascend_staircase_steps('north', steps=2, allow_hand_escape=False), 0)
        self.assertEqual(dug, [])
        # Emergency allow_hand_escape=True MUST climb upward through stone!
        climbed = await nb._ascend_staircase_steps('north', steps=1, allow_hand_escape=True)
        self.assertEqual(climbed, 1)
        self.assertGreaterEqual(len(dug), 1)

    async def test_zero_pickaxe_escape_tier3_isolated_water_drown_and_never_targets_hostiles(self):
        navs = []
        state = {'pos': {'x': 0.5, 'y': -30.0, 'z': 0.5}, 'in_water': False, 'submerged': False, 'oxygen': 20, 'hp': 4.0, 'last_death': None, 'polls': 0}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                if state['submerged']:
                    state['polls'] += 1
                    state['oxygen'] = max(0, 20 - state['polls'] * 10)
                    if state['polls'] >= 2:
                        state['hp'] = 2.0
                    if state['polls'] >= 3:
                        # Respawned cleanly on surface!
                        state['pos'] = {'x': 100.5, 'y': 68.0, 'z': 100.5}
                        state['in_water'] = False
                        state['submerged'] = False
                        state['hp'] = 20.0
                        state['last_death'] = 'drowned_1'
                return {'status': 'succeeded', 'data': {'result': {
                    'position': dict(state['pos']), 'health': state['hp'], 'food': 14, 'is_day': True,
                    'in_water': state['in_water'], 'submerged': state['submerged'], 'oxygen': state['oxygen'],
                    'alive': True, 'last_death': state['last_death'],
                    'inventory': {'cobbled_deepslate': 64},
                    'nearby_entities': [{'id': 77, 'type': 'hostile', 'name': 'zombie', 'position': {'x': 5.0, 'y': -30.0, 'z': 0.5}}],
                }}}
            if name == 'find_blocks':
                blk = args.get('block')
                if blk == 'lava':
                    # Lava is sealed behind wall -> must fall through to water!
                    return {'status': 'succeeded', 'data': {'result': [{'position': {'x': 12, 'y': -30, 'z': 0}}]}}
                if blk == 'water':
                    return {'status': 'succeeded', 'data': {'result': [
                        {'position': {'x': 3, 'y': -30, 'z': 0}},
                        {'position': {'x': 3, 'y': -29, 'z': 0}},
                    ]}}
                return {'status': 'succeeded', 'data': {'result': []}}
            if name == 'navigate_1321':
                navs.append(dict(args))
                p = args.get('position') or {}
                if p.get('x') == 3 and p.get('y') == -30:
                    state['pos'] = {'x': 3.5, 'y': -30.0, 'z': 0.5}
                    state['in_water'] = True
                    state['submerged'] = True
                    return {'status': 'succeeded', 'data': {'result': {}}}
                return {'status': 'failed', 'error': {'code': 'path_not_found', 'message': 'sealed'}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ex._TIER3_WAIT_POLL_SEC = 0.0
        ctx = _SkillContext({'id': 'zp3'}, {
            'position': dict(state['pos']), 'health': 4.0, 'food': 14, 'is_day': True,
            'alive': True, 'last_death': None,
            'inventory': {'cobbled_deepslate': 64},
            'nearby_entities': [{'id': 77, 'type': 'hostile', 'name': 'zombie', 'position': {'x': 5.0, 'y': -30.0, 'z': 0.5}}],
        }, {'cobbled_deepslate': 64})
        res = await ex._emergency_zero_pickaxe_underground_escape(ctx, allow_respawn=True)
        self.assertEqual(res['tier'], 3)
        self.assertEqual(res['respawn_method'], 'water')
        self.assertTrue(res['respawned'])
        self.assertGreaterEqual(res['y'], 64.0)
        # MUST NEVER navigate into hostile mob (zero InterruptManager conflict!)
        self.assertFalse(any(n.get('entity_id') == 77 for n in navs))

    async def test_zero_pickaxe_escape_tier3_falls_through_to_gravel_suffocation(self):
        placed = []
        state = {'pos': {'x': 0.5, 'y': -30.0, 'z': 0.5}, 'hp': 6.0, 'last_death': None, 'polls': 0}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                if len(placed) >= 2:
                    state['polls'] += 1
                    if state['polls'] >= 2:
                        state['pos'] = {'x': 50.5, 'y': 70.0, 'z': 50.5}
                        state['hp'] = 20.0
                        state['last_death'] = 'suffocated_1'
                return {'status': 'succeeded', 'data': {'result': {
                    'position': dict(state['pos']), 'health': state['hp'], 'food': 14, 'is_day': True,
                    'alive': True, 'last_death': state['last_death'],
                    'inventory': {'gravel': 4},
                    'nearby_entities': [],
                }}}
            if name == 'find_blocks':
                return {'status': 'succeeded', 'data': {'result': []}}
            if name == 'place_block':
                placed.append(dict(args))
                return {'status': 'succeeded', 'data': {'result': {}}}
            if name == 'navigate_1321':
                return {'status': 'failed', 'error': {'code': 'path_not_found', 'message': 'sealed'}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ex._TIER3_WAIT_POLL_SEC = 0.0
        ctx = _SkillContext({'id': 'zp4'}, {
            'position': dict(state['pos']), 'health': 6.0, 'food': 14, 'is_day': True,
            'alive': True, 'last_death': None,
            'inventory': {'gravel': 4},
            'nearby_entities': [],
        }, {'gravel': 4})
        res = await ex._emergency_zero_pickaxe_underground_escape(ctx, allow_respawn=True)
        self.assertEqual(res['tier'], 3)
        self.assertEqual(res['respawn_method'], 'gravel_suffocate')
        self.assertTrue(res['respawned'])
        self.assertEqual(len(placed), 2)



    async def test_nether_portal_ignores_non_adjacent_enderman_at_low_hp(self):
        from harness.nether_portal import NetherPortalBuilder
        g = AsyncMock()
        ex = HybridSkillExecutor(g, AsyncMock())
        ctx = _SkillContext({'id': 'em1'}, {
            'position': {'x': -5808.5, 'y': 25.0, 'z': 12005.5},
            'health': 4.98, 'food': 12, 'is_day': True,
            'inventory': {'diamond_pickaxe': 1, 'bucket': 1},
            'nearby_entities': [
                {'id': 215559, 'type': 'hostile', 'name': 'enderman', 'position': {'x': -5802.0, 'y': 25.0, 'z': 12005.5}},
            ],
        }, {'diamond_pickaxe': 1, 'bucket': 1})
        nb = NetherPortalBuilder(ex, ctx)
        dist, is_cr, pos_h = nb._nearest_same_level_hostile(max_dist=16.0)
        self.assertEqual(dist, float('inf'))
        self.assertFalse(is_cr)
        self.assertIsNone(pos_h)



    async def test_collect_obsidian_scoops_hot_stuff_at_low_hp_before_need_water_bucket(self):
        from harness.nether_portal import NetherPortalBuilder
        calls = []
        state = {'inv': {'diamond_pickaxe': 1, 'bucket': 1}, 'pos': {'x': 10.5, 'y': 25.0, 'z': 10.5}}

        async def fake_exec(call, args):
            name = call['function']['name']
            calls.append((name, dict(args)))
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': {
                    'position': dict(state['pos']), 'health': 4.98, 'food': 12, 'is_day': True,
                    'inventory': dict(state['inv']), 'nearby_entities': [], 'advancements': [],
                }}}
            if name == 'find_blocks':
                blk = args.get('block')
                if blk == 'lava':
                    return {'status': 'succeeded', 'data': {'result': [{'position': {'x': 12, 'y': 24, 'z': 10}, 'properties': {'level': 0}}]}}
                return {'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                return {'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'interact_with_item':
                if args.get('item') == 'bucket':
                    state['inv'].pop('bucket', None)
                    state['inv']['lava_bucket'] = 1
                    return {'status': 'succeeded', 'data': {'result': {'changed': True}}}
                if args.get('item') == 'lava_bucket':
                    state['inv'].pop('lava_bucket', None)
                    state['inv']['bucket'] = 1
                    return {'status': 'succeeded', 'data': {'result': {'changed': True}}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        ctx = _SkillContext({'id': 'hs1'}, {
            'position': dict(state['pos']), 'health': 4.98, 'food': 12, 'is_day': True,
            'inventory': dict(state['inv']), 'nearby_entities': [], 'advancements': [],
        }, dict(state['inv']))
        nb = NetherPortalBuilder(ex, ctx)
        nb._ensure_water_bucket = AsyncMock(return_value=False)
        ok, meta = await nb._collect_obsidian(10, max_segments=1, get_hot_stuff=True)
        self.assertFalse(ok)
        self.assertEqual(meta.get('reason'), 'need_water_bucket')
        self.assertTrue(meta.get('hot_stuff_scooped'))
        self.assertTrue(ex._hot_stuff_achieved)
        self.assertEqual(state['inv'].get('bucket'), 1)
        self.assertEqual(state['inv'].get('lava_bucket', 0), 0)


if __name__ == '__main__':
    unittest.main()
