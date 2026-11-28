import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from curriculum import load_course
from curriculum.nether_portal.course import apply, objective
from harness.game import GameClient
from harness.hybrid_skills import HYBRID_BY_NAME, JUNK_DROP_PRIORITY, HybridSkillExecutor


class NetherPortalV13Tests(unittest.IsolatedAsyncioTestCase):
    def test_flint_and_gravel_not_junk(self):
        self.assertNotIn('flint', JUNK_DROP_PRIORITY)
        self.assertNotIn('gravel', JUNK_DROP_PRIORITY)
        self.assertIn('watch_blocks', HYBRID_BY_NAME)
        self.assertIn('craft_diamond_pickaxe', HYBRID_BY_NAME['skill_mine_diamond_boots']['parameters']['properties'])

    async def test_watch_blocks_tool_and_observe(self):
        game = GameClient(None, None, None, 'http://127.0.0.1:1')
        async def fake_req(method, path, body=None):
            if path == '/status':
                return {'pos': [0.5, -54.0, 0.5], 'alive': True, 'ready': True, 'dimension': 'overworld', 'health': 20, 'food': 20}
            if path == '/inventory':
                return {'items': [], 'armor': {}, 'empty_slots': 36, 'held': None, 'offhand': None}
            raise AssertionError((method, path))

        async def fake_post(path, **body):
            if path == '/get_entities':
                return {'entities': []}
            if path == '/find_blocks':
                types = body.get('types')
                if types == ['lava']:
                    return {'blocks': [{'name': 'lava', 'pos': [10, -54, -5]}]}
                if types == ['gravel']:
                    return {'blocks': []}
                return {'blocks': ['stone']}
            if path == '/get_block':
                return {'name': 'stone'}
            raise AssertionError((path, body))

        game._request = AsyncMock(side_effect=fake_req)
        game._post = AsyncMock(side_effect=fake_post)

        # Before watch_blocks, watched_blocks is omitted
        obs0 = await game._observe()
        self.assertNotIn('watched_blocks', obs0)

        # Call watch_blocks via HybridSkillExecutor
        async def base_exec(call, args):
            if call['function']['name'] == 'observe':
                return {'call_id': call['id'], 'tool': 'observe', 'status': 'succeeded', 'data': {'result': await game._observe()}}
            raise AssertionError(call)

        ex = HybridSkillExecutor(game, base_exec)
        res = await ex({'id': 'c1', 'function': {'name': 'watch_blocks'}}, {'blocks': ['minecraft:lava', 'gravel'], 'mode': 'replace'})
        self.assertEqual(res['status'], 'succeeded')
        inner = res['data']['result']
        self.assertEqual(inner['watch_list'], ['lava', 'gravel'])
        self.assertEqual(inner['watched_blocks']['lava'], {'x': 10, 'y': -54, 'z': -5})
        self.assertIsNone(inner['watched_blocks']['gravel'])

        # Remove gravel, verify watch list updates
        res2 = await ex({'id': 'c2', 'function': {'name': 'watch_blocks'}}, {'blocks': ['gravel'], 'mode': 'remove'})
        self.assertEqual(res2['data']['result']['watch_list'], ['lava'])

    def test_nether_portal_course_load_plan_and_objective(self):
        course = load_course('nether_portal', Path('/tmp/test-np-run'))
        self.assertEqual(course.metric, 'enter_nether')
        self.assertIn(('task', ('watch_blocks',)), course.extra_tools)
        worlds = course.plan('66-thinking')
        self.assertEqual(len(worlds), 4)
        self.assertEqual([w['ckpt_kind'] for w in worlds], [
            'diamond_pick_to_portal',
            'diamond_boots_to_portal',
            'post_iron_to_portal',
            'fresh_survival_to_portal',
        ])

        o1 = objective(
            {'items': [
                {'name': 'diamond_boots', 'count': 1, 'slot': 36},
                {'name': 'diamond_pickaxe', 'count': 1, 'slot': 37},
                {'name': 'water_bucket', 'count': 1, 'slot': 38},
                {'name': 'flint_and_steel', 'count': 1, 'slot': 39},
                {'name': 'obsidian', 'count': 10, 'slot': 40},
            ], 'armor': {}},
            location={'dimension': 'the_nether'},
            progress={'actual_progress': {'completed_advancements': ['minecraft:story/lava_bucket', 'minecraft:story/enter_the_nether']}},
        )
        self.assertTrue(o1['has_diamond_boots'])
        self.assertTrue(o1['has_diamond_pick'])
        self.assertTrue(o1['has_lava_bucket'])
        self.assertTrue(o1['has_flint_and_steel'])
        self.assertEqual(o1['obsidian_count'], 10)
        self.assertTrue(o1['enter_nether'])
        self.assertTrue(o1['complete'])


if __name__ == '__main__':
    unittest.main()
