import unittest
from unittest.mock import AsyncMock

from harness import hybrid_skills as hs
from harness.nether_portal import NetherPortalBuilder
from harness.runner import HarnessError


def _ok(call, name, result):
    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': result}}


def _err(call, name, code, msg='', details=None):
    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': code, 'message': msg or code, 'details': details or {}}}


class _FakeGame:
    def __init__(self, handler):
        self._handler = handler

    async def execute(self, call, args):
        return await self._handler(call, call['function']['name'], args)

    async def _post(self, path, **kw):
        raise HarnessError('unknown_endpoint', path)


class TestWave4LowHpWaterScoop(unittest.IsolatedAsyncioTestCase):
    async def test_1_scoop_water_succeeds_at_hp_8_27_with_no_hostiles(self):
        """Reproduces eval-cbf7f9d w04 stuck 25m at Y=22 hp=8.27 staring at water aquifer!"""
        pos = {'x': -210.5, 'y': 22.0, 'z': -57.5}
        inv = {'bucket': 2, 'diamond_pickaxe': 1}

        async def handler(call, name, args):
            if name == 'observe':
                return _ok(call, name, {'position': dict(pos), 'inventory': dict(inv), 'health': 8.27, 'food': 14, 'nearby_entities': []})
            if name == 'find_blocks' and args.get('block') == 'water':
                return _ok(call, name, [{'position': {'x': -209, 'y': 22, 'z': -57}, 'properties': {'level': '0'}}])
            if name == 'interact_with_item' and args.get('item') == 'bucket':
                inv['bucket'] -= 1
                inv['water_bucket'] = 1
                return _ok(call, name, {'changed': True, 'gained': {'water_bucket': 1}})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({'id': 'w4'}, {'position': dict(pos), 'inventory': dict(inv), 'health': 8.27, 'food': 14, 'nearby_entities': []}, dict(inv))
        ok = await ex._try_scoop_water_bucket(ctx, radius=24)
        self.assertTrue(ok, 'Safe underground bot at hp=8.27 with 0 hostiles MUST scoop water!')
        self.assertEqual(inv.get('water_bucket'), 1)

    async def test_2_night_aquifer_tunnel_direct_scoops_liquid_at_cut_water(self):
        pos = {'x': 0.5, 'y': 22.0, 'z': 0.5}
        inv = {'bucket': 2, 'diamond_pickaxe': 1, 'cobblestone': 32}
        scooped_at = []

        async def handler(call, name, args):
            if name == 'observe':
                return _ok(call, name, {'position': dict(pos), 'inventory': dict(inv), 'health': 8.27, 'food': 14, 'time': {'is_day': False}, 'nearby_entities': []})
            if name == 'find_blocks':
                return _ok(call, name, [])
            if name == 'dig_tunnel':
                return _err(call, name, 'liquid_at_cut', 'Liquid water', {'block': 'water', 'position': {'x': 0, 'y': 22, 'z': -1}})
            if name == 'interact_with_item' and args.get('item') == 'bucket':
                scooped_at.append(args['position'])
                inv['bucket'] -= 1
                inv['water_bucket'] = 1
                return _ok(call, name, {'changed': True, 'gained': {'water_bucket': 1}})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({'id': 'w4b'}, {'position': dict(pos), 'inventory': dict(inv), 'health': 8.27, 'food': 14, 'time': {'is_day': False}, 'nearby_entities': []}, dict(inv))
        builder = NetherPortalBuilder(ex, ctx)
        builder._ascend_staircase_steps = AsyncMock(return_value=0)
        builder._relocate_for_descent = AsyncMock(return_value=True)
        # Put bot at Y=44 so ascent loop breaks and enters night aquifer tunnel loop
        pos['y'] = 44.0
        ctx.obs['position']['y'] = 44.0
        ok = await builder._ensure_water_bucket()
        self.assertTrue(ok)
        self.assertEqual(scooped_at, [{'x': 0, 'y': 22, 'z': -1}])


if __name__ == '__main__':
    unittest.main()
