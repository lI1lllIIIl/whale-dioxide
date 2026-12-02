import unittest
from unittest.mock import AsyncMock, patch

from harness import game_skills, hybrid_skills as hs
from harness.nether_portal import NetherPortalBuilder
from harness.runner import HarnessError


def _ok(call, name, result):
    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': result}}


class _FakeGame:
    def __init__(self, handler, post_handler=None, req_handler=None):
        self._handler = handler
        self._post_handler = post_handler
        self._req_handler = req_handler

    async def execute(self, call, args):
        return await self._handler(call, call['function']['name'], args)

    async def _post(self, path, **kw):
        if self._post_handler is not None:
            return await self._post_handler(path, **kw)
        raise HarnessError('unknown_endpoint', path)

    async def _request(self, method, path):
        if self._req_handler is not None:
            return await self._req_handler(method, path)
        return {}

    async def wait_action(self, sec):
        return None


class TestWave3PortalEntryFixes(unittest.IsolatedAsyncioTestCase):
    async def test_1_water_reclaim_does_not_break_on_changed_false_and_recovers_shifted_water(self):
        """Reproduces preportal world-04: interact_with_item on pour returned status=succeeded changed=False!
        Old code had `if r_ok or water_bucket > 0: break`, skipping attempt 1/2 and losing water_bucket + 10 obsidian drops!"""
        pos = {'x': 0.5, 'y': 41.0, 'z': 0.5}
        inv = {'water_bucket': 1, 'bucket': 1, 'diamond_pickaxe': 1, 'cobblestone': 32}
        pour = (0, 41, 2)
        shifted_water = (0, 40, 2)
        reclaim_positions = []

        async def handler(call, name, args):
            if name == 'observe':
                return _ok(call, name, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'diamond_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []})
            if name == 'inspect_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if tup == (0, 40, 2):
                    return _ok(call, name, {'name': 'water' if inv.get('water_bucket', 0) == 0 else 'stone'})
                if tup == pour:
                    return _ok(call, name, {'name': 'air'})
                return _ok(call, name, {'name': 'stone'})
            if name == 'find_blocks':
                if args.get('block') == 'lava':
                    return _ok(call, name, [{'position': {'x': 0, 'y': 40, 'z': 3}}])
                if args.get('block') == 'water':
                    return _ok(call, name, [{'position': {'x': 0, 'y': 40, 'z': 2}, 'properties': {'level': '0'}}])
                return _ok(call, name, [])
            if name == 'interact_with_item':
                it = args.get('item')
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                if it == 'water_bucket' and tup == pour:
                    inv['water_bucket'] = 0
                    inv['bucket'] = 2
                    return _ok(call, name, {'changed': True, 'gained': {'bucket': 1}})
                if it == 'bucket':
                    reclaim_positions.append(tup)
                    if tup == pour:
                        # Exact world-04 bug: status=succeeded with changed=False!
                        return _ok(call, name, {'changed': False})
                    if tup == shifted_water:
                        inv['water_bucket'] = 1
                        inv['bucket'] = 1
                        return _ok(call, name, {'changed': True, 'gained': {'water_bucket': 1}})
                return _ok(call, name, {'changed': False})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ex._pickup_valuable_drops = AsyncMock(side_effect=lambda *a, **kw: inv.__setitem__('obsidian', 10))
        ctx = hs._SkillContext({'id': 'w04r'}, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'diamond_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []}, dict(inv))
        builder = NetherPortalBuilder(ex, ctx)
        builder._select_lava_casting_bank = AsyncMock(return_value={
            'stand': (0, 41, 0), 'bank': (0, 40, 2), 'pour': pour, 'lava': (0, 40, 3), 'carve': (),
        })
        builder._mine_safe_obsidian_nearby = AsyncMock(return_value=0)

        ok, meta = await builder._collect_obsidian(10, max_segments=1, get_hot_stuff=False)
        self.assertTrue(ok, f'Expected obsidian collect + water reclaim to succeed, got {meta}')
        self.assertTrue(meta['water_recovered'])
        self.assertEqual(inv['water_bucket'], 1)
        self.assertIn(pour, reclaim_positions)
        self.assertIn(shifted_water, reclaim_positions)

    async def test_2_dig_staircase_protected_true_wires_cover_opening_and_keeps_schema_frozen(self):
        self.assertNotIn('protected', game_skills.CUTS['dig_staircase']['parameters']['properties'])
        called = {}

        async def fake_excavate(game, name, args, *, protect=None, ores=game_skills.ORES, dig_tool=None):
            called['protect'] = protect
            called['dig_tool'] = dig_tool
            called['args'] = args
            return {'steps_completed': 1}

        with patch.object(game_skills, 'excavate', fake_excavate):
            await game_skills.execute_game_skill(
                _FakeGame(None), 'dig_staircase',
                {'direction': 'north', 'steps': 4, 'tool': 'stone_pickaxe', 'protected': True},
            )
        self.assertIsNotNone(called['protect'])
        self.assertEqual(called['dig_tool'], 'stone_pickaxe')
        self.assertEqual(called['args'], {'direction': 'north', 'steps': 4})

    async def test_3_mine_obsidian_never_walks_off_dry_bank_over_lava(self):
        """Reproduces preportal world-02 lava death: obsidian at dist=4.4 from dry bank must be skipped when active_water_pos is set."""
        pos = {'x': 0.5, 'y': 64.0, 'z': 0.5}
        inv = {'diamond_pickaxe': 1}
        dug_positions = []

        async def handler(call, name, args):
            if name == 'observe':
                return _ok(call, name, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'diamond_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []})
            if name == 'find_blocks':
                return _ok(call, name, [
                    {'position': {'x': 0, 'y': 63, 'z': 5}},  # dist 4.5 -> MUST skip!
                    {'position': {'x': 0, 'y': 63, 'z': 2}},  # dist 1.8 -> safe!
                ])
            if name == 'inspect_block':
                p = args['position']
                if p['y'] == 64:
                    return _ok(call, name, {'name': 'water' if p['z'] >= 2 else 'air'})
                if p['y'] == 62:
                    return _ok(call, name, {'name': 'lava'})
                return _ok(call, name, {'name': 'obsidian'})
            if name == 'dig_block':
                dug_positions.append(args['position'])
                inv['obsidian'] = inv.get('obsidian', 0) + 1
                return _ok(call, name, {'dug': 'obsidian', 'gained': {'obsidian': 1}})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({'id': 'w02s'}, {'position': dict(pos), 'inventory': dict(inv), 'held_item': 'diamond_pickaxe', 'health': 20, 'food': 20, 'nearby_entities': []}, dict(inv))
        builder = NetherPortalBuilder(ex, ctx)
        await builder._mine_safe_obsidian_nearby(2, active_water_pos=(0, 64, 2), stand_pos=(0, 64, 0))
        self.assertEqual(dug_positions, [{'x': 0, 'y': 63, 'z': 2}])


if __name__ == '__main__':
    unittest.main()

