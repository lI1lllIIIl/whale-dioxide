"""Regression cases for exact landing and the iron script's pickup accounting."""

import unittest
from unittest.mock import AsyncMock, patch

from harness.game_tools import execute
from harness.runner import HarnessError


class MiningScriptsTest(unittest.IsolatedAsyncioTestCase):
    async def test_cross_zero_and_shorten_last_cut(self):
        cuts = AsyncMock(side_effect=[('west', {'steps_completed': 8}), ('west', {'steps_completed': 3})])
        positions = [(0, 8, 0), (-8, 0, 0), (-11, -3, 0)]
        with (
            patch('harness.descend_to_y.feet', AsyncMock(side_effect=positions)),
            patch('harness.descend_to_y.equip_pick', AsyncMock()),
            patch('harness.descend_to_y.cut_section', cuts),
            patch('harness.descend_to_y.confirm_landing', AsyncMock(return_value=positions[-1])),
        ):
            result = await execute(None, 'descend_to_y', {'target_y': -3, 'direction': 'west'})
        self.assertEqual([call.args[3] for call in cuts.await_args_list], [8, 3])
        self.assertEqual(result['position']['y'], -3)

    async def test_existing_raw_iron_and_exhausted_steps_do_not_count(self):
        game = AsyncMock()
        game._request.side_effect = [
            {'pos': [2, 16, 2]},
            {'items': [{'name': 'raw_iron', 'count': 32}, {'name': 'stone_pickaxe', 'count': 1}]},
            {'pos': [3, 16, 2]},
        ]
        game._post.return_value = {'blocks': []}
        cut = AsyncMock(return_value=('east', {'steps_completed': 1}))
        with patch('harness.mine_iron.cut_section', cut), self.assertRaises(HarnessError) as ended:
            await execute(game, 'mine_iron', {'direction': 'east', 'count': 1, 'max_steps': 1})
        searches = [
            call.kwargs['types'] for call in game._post.await_args_list if call.args[0] == '/find_blocks'
        ]
        self.assertEqual(searches, [['iron_ore'], ['deepslate_iron_ore']] * 2)
        self.assertEqual(
            (ended.exception.details['mining']['raw_iron_mined'], ended.exception.code), (0, 'step_budget')
        )
        cut.assert_awaited_once_with(game, 'east', False, 1)

    async def test_partial_section_counts_last_confirmed_landing(self):
        err = HarnessError('unsupported_landing', 'could not confirm the next landing')
        err.details = dict(steps_completed=2, last_completed_position=dict(x=0, y=28, z=-6), direction='north')
        cuts = AsyncMock(side_effect=[('north', dict(steps_completed=4)), err])
        with (
            patch('harness.mine_iron.feet', AsyncMock(side_effect=[(0,34,0), (0,30,-4)])),
            patch('harness.mine_iron.equip_pick', AsyncMock()),
            patch('harness.mine_iron.scan_face', AsyncMock(return_value=[])),
            patch('harness.mine_iron.cut_section', cuts),
            self.assertRaises(HarnessError) as ended,
        ):
            await execute(AsyncMock(), 'mine_iron', {'count': 1})
        report = ended.exception.details['mining']
        self.assertEqual(report['steps_completed'], 6)
        self.assertEqual(report['position'], dict(x=0, y=28, z=-6))

    async def test_blocked_headings_report_the_observed_floor(self):
        from harness.mining import cut_section
        positions = [(0,51,-1),(1,51,0),(0,51,1),(-1,51,0)]
        failures = []
        for i, pos in enumerate(positions):
            err = HarnessError('unsupported_floor', 'unsupported floor')
            err.details = dict(position=dict(zip('xyz', pos)), block='water' if i<3 else 'bubble_column')
            failures.append(err)
        with (
            patch('harness.mining.feet', AsyncMock(return_value=(0,53,0))),
            patch('harness.mining.return_to_landing', AsyncMock()),
            patch('harness.mining.excavate', AsyncMock(side_effect=failures)),
            self.assertRaises(HarnessError) as ended,
        ):
            await cut_section(AsyncMock(), 'north', True, 1)
        attempts = ended.exception.details['attempts']
        self.assertEqual([x['position'] for x in attempts], [dict(zip('xyz', p)) for p in positions])
        self.assertEqual([x['block'] for x in attempts], ['water'] * 3 + ['bubble_column'])

    async def test_blocking_error_preserves_confirmed_ore_before_it(self):
        game = AsyncMock()

        async def dig(game, at, ore, stand, pickups):
            pickups.append({'ore': ore, 'position': at, 'raw_iron': 1})

        with (
            patch('harness.mine_iron.feet', AsyncMock(return_value=(0, 16, 0))),
            patch('harness.mine_iron.equip_pick', AsyncMock()),
            patch('harness.mine_iron.scan_face', AsyncMock(side_effect=[[(1, (1, 16, 0), 'iron_ore')], []])),
            patch('harness.mine_iron.mine_at', dig),
            patch(
                'harness.mine_iron.cut_section',
                AsyncMock(side_effect=HarnessError('route_blocked', 'blocked')),
            ),
            self.assertRaises(HarnessError) as error,
        ):
            await execute(game, 'mine_iron', {'count': 2})
        self.assertEqual(error.exception.details['mining']['raw_iron_mined'], 1)

    async def test_open_headroom_then_seal_before_entering_original_cave(self):
        from harness.game_skills import excavate

        # The first recorded cave had air at the landing and stone blocking the view above it.
        game = AsyncMock()
        game._request.side_effect = [{'pos': [0.5, 79, -31.5]},
                                     {'pos': [0.5, 78, -32.5], 'on_ground': True}]
        column = {77: 'air', 78: 'air', 79: 'stone', 80: 'stone'}
        operations = []

        async def post(path, **body):
            if path == '/get_block':
                return {'name': column[body['pos'][1]]}
            if path == '/dig':
                height = body['pos'][1]
                operations.append(('dig', height))
                column[height] = 'air'
            if path == '/move_to':
                operations.append(('step', body['pos'][1]))
                return {'distance_to_target': 0}

        async def cover(game, x, y, z, direction, descending, original):
            self.assertEqual(original[79], 'stone')
            operations.append(('seal', y - 1))
            column[y - 1] = 'dirt'

        game._post.side_effect = post
        with patch('harness.game_skills.check_cut_liquids', AsyncMock()):
            await excavate(game, 'dig_staircase', {'direction': 'north', 'steps': 1}, protect=cover)
        self.assertEqual(operations, [('dig', 80), ('dig', 79), ('seal', 77), ('step', 78)])

    async def test_failed_placement_returns_to_last_stair_before_turning(self):
        from harness.mining import cut_section

        game = AsyncMock()
        game._request.side_effect = [
            {'pos': [0.5, 88, 0.5]}, {'pos': [1.5, 87, 0.5]},
            {'pos': [0.5, 88, 0.5], 'on_ground': True},
        ]
        blocked = HarnessError('blocked_by_self', 'Body overlaps placement')
        blocked.details = {'steps_completed': 0, 'last_completed_position': {'x': 0, 'y': 88, 'z': 0}}
        cut = AsyncMock(side_effect=[blocked, {'steps_completed': 1}])
        with patch('harness.mining.excavate', cut):
            direction, receipt = await cut_section(game, 'north', True, 1)
        self.assertEqual([call.args[2]['direction'] for call in cut.await_args_list], ['north', 'east'])
        game._post.assert_awaited_once_with('/move_to', pos=[0, 88, 0], range=0)
        self.assertEqual((direction, receipt['steps_completed']), ('east', 1))

    async def test_clear_confirmed_falling_stack_from_the_top(self):
        from harness.game_skills import cut_block

        game = AsyncMock()
        digs = []
        roof = {70: 'sand', 71: 'sand', 72: 'air'}

        async def post(path, **body):
            h = body['pos'][1]
            if path == '/get_block':
                return {'name': roof[h]}
            if not digs:
                digs.append(h)
                err = HarnessError('unsafe_dig', 'Block supports falling material')
                err.details = {'warnings': [{'position': {'x': 0, 'y': 70, 'z': 0},
                                             'message': 'The sand here can fall if its support is mined.'}]}
                raise err
            digs.append(h)

        game._post.side_effect = post
        with patch('harness.game_skills.check_cut_liquids', AsyncMock()):
            count = await cut_block(game, [0, 69, 0], 'sandstone', clear_falling=True, landing_y=69)
        self.assertEqual(digs, [69, 71, 70, 69])
        self.assertEqual(count, 3)

    async def test_ore_handoff_confirms_support_before_pickup(self):
        from harness.game_skills import excavate

        game = AsyncMock()
        game._request.return_value = {'pos': [0.5, 20, 0.5]}
        column = {18: 'air', 19: 'iron_ore', 20: 'air', 21: 'air'}
        game._post.side_effect = lambda path, **args: {'name': column[args['pos'][1]]}

        async def protect(game, x, y, z, heading, descending, original):
            self.assertEqual((y, original[18]), (19, 'air'))
            column[18] = 'cobblestone'

        result = await excavate(game, 'dig_staircase', {'direction': 'east', 'steps': 1}, protect=protect)
        self.assertEqual((result['stopped'], result['steps_completed'], column[18]), ('iron_exposed', 0, 'cobblestone'))

    async def test_excavate_accepts_mc_agent_api_dist_response(self):
        from harness.game_skills import excavate

        async def post(path, **body):
            if path == '/get_block':
                x, y, z = body['pos']
                return {'name': 'stone' if y <= 65 else 'air'}
            if path == '/dig':
                return {'ok': True}
            if path == '/move_to':
                nx, ny, nz = body['pos']
                return {'pos': [nx + 0.5, float(ny), nz + 0.5], 'dist': 0.08}
            raise AssertionError((path, body))

        game = type('G', (), {
            '_request': AsyncMock(return_value={'pos': [0.5, 64.0, 0.5]}),
            '_post': AsyncMock(side_effect=post),
        })()
        res = await excavate(game, 'dig_staircase', {'direction': 'east', 'steps': 2})
        self.assertEqual(res['steps_completed'], 2)
        self.assertEqual(res['position'], {'x': 2, 'y': 62, 'z': 0})
