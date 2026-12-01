import unittest
from pathlib import Path

from harness.hybrid_skills import HybridSkillExecutor, VALUABLE_DROP_ITEMS
from harness.nether_portal import NetherPortalBuilder
from tests.test_nether_portal_builder import FakeWorldGame


class BucketCastFakeWorldGame(FakeWorldGame):
    """Extends FakeWorldGame with exact mc-agent-api useBucket physics for per-block mini-mold casting
    and optional portal cooldown testing."""

    def __init__(self, *, pos=(0.5, 64.0, 0.5), inv=None, blocks=None, portal_transfer_after_waits=1):
        super().__init__(pos=pos, inv=inv, blocks=blocks)
        self.portal_transfer_after_waits = portal_transfer_after_waits
        self.wait_ticks_in_portal = 0
        self.water_pours = 0
        self.water_reclaims = 0
        self.lava_pours = 0

    async def wait_action(self, seconds: float):
        fx, fy, fz = int(self.pos[0] // 1), int(self.pos[1] // 1), int(self.pos[2] // 1)
        if self.blocks.get((fx, fy, fz)) == 'nether_portal':
            self.wait_ticks_in_portal += 1
            if self.wait_ticks_in_portal >= self.portal_transfer_after_waits:
                self.dimension = 'the_nether'

    async def execute(self, call, args: dict):
        name = call['function']['name'] if isinstance(call, dict) else call
        if name == 'interact_with_item':
            pos = args['position']
            p = (int(pos['x']), int(pos['y']), int(pos['z']))
            item = args['item']
            cur = self.blocks.get(p, 'air')
            if item == 'lava_bucket':
                if self.inv.get('lava_bucket', 0) <= 0:
                    raise RuntimeError('no lava_bucket')
                below = self.blocks.get((p[0], p[1] - 1, p[2]), 'air')
                if cur in ('air', 'cave_air') and below not in ('air', 'cave_air', 'water', 'lava'):
                    self.blocks[p] = 'lava'
                    self.inv['lava_bucket'] -= 1
                    self.inv['bucket'] = self.inv.get('bucket', 0) + 1
                    self.lava_pours += 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': below, 'after': 'lava', 'changed': True}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': cur, 'changed': False}}}
            if item == 'water_bucket':
                if self.inv.get('water_bucket', 0) <= 0:
                    raise RuntimeError('no water_bucket')
                below = self.blocks.get((p[0], p[1] - 1, p[2]), 'air')
                if cur in ('air', 'cave_air') and below not in ('air', 'cave_air', 'water', 'lava'):
                    self.blocks[p] = 'water'
                    self.inv['water_bucket'] -= 1
                    self.inv['bucket'] = self.inv.get('bucket', 0) + 1
                    self.water_pours += 1
                    # Simulate 1-block horizontal flow onto adjacent pit containing still lava (turning it to obsidian!)
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        adj_above = (p[0] + dx, p[1], p[2] + dz)
                        adj_pit = (p[0] + dx, p[1] - 1, p[2] + dz)
                        if self.blocks.get(adj_above, 'air') in ('air', 'cave_air') and self.blocks.get(adj_pit) == 'lava':
                            self.blocks[adj_pit] = 'obsidian'
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': below, 'after': 'water', 'changed': True}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': cur, 'changed': False}}}
            if item == 'bucket':
                if cur == 'water' and self.inv.get('bucket', 0) > 0:
                    self.blocks[p] = 'air'
                    self.inv['bucket'] -= 1
                    self.inv['water_bucket'] = self.inv.get('water_bucket', 0) + 1
                    self.water_reclaims += 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': 'water', 'after': 'air', 'changed': True}}}
                if cur == 'lava' and self.inv.get('bucket', 0) > 0:
                    self.blocks[p] = 'air'
                    self.inv['bucket'] -= 1
                    self.inv['lava_bucket'] = self.inv.get('lava_bucket', 0) + 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': 'lava', 'after': 'air', 'changed': True}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'block': cur, 'changed': False}}}
        if name == 'find_blocks' and args.get('block') == 'lava':
            res = []
            for (x, y, z), bname in self.blocks.items():
                if bname == 'lava':
                    res.append({'name': 'lava', 'position': {'x': x, 'y': y, 'z': z}, 'properties': {'level': 0}})
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': res[:int(args.get('limit', 40))]}}
        return await super().execute(call, args)


def _make_surface_lava_world():
    blocks = {}
    for x in range(-18, 22):
        for z in range(-18, 22):
            blocks[(x, 62, z)] = 'stone'
            blocks[(x, 63, z)] = 'grass_block'
            for y in range(64, 72):
                blocks[(x, y, z)] = 'air'
    # 4x4 surface still lava pool at y=63 (16 sources)
    for x in range(2, 6):
        for z in range(0, 4):
            blocks[(x, 63, z)] = 'lava'
    return blocks


class V143AltoClefDualPortalTests(unittest.IsolatedAsyncioTestCase):
    async def test_method1_bucket_cast_zero_diamond_pickaxe_end_to_end(self):
        blocks = _make_surface_lava_world()
        game = BucketCastFakeWorldGame(
            pos=(0.5, 64.0, 1.5),
            inv={
                'iron_pickaxe': 1,
                'water_bucket': 1,
                'bucket': 1,
                'flint_and_steel': 1,
                'cobblestone': 64,
            },
            blocks=blocks,
        )
        ex = HybridSkillExecutor(game, game.execute)
        res = await ex({'id': 'b1', 'function': {'name': 'skill_build_nether_portal'}}, {'mode': 'bucket'})
        self.assertEqual(res['status'], 'succeeded', res)
        inner = res['data']['result']
        self.assertEqual(inner['mode'], 'bucket')
        self.assertEqual(inner['cast_count'], 10)
        self.assertTrue(inner['built_frame'])
        self.assertTrue(inner['lit_portal'])
        self.assertTrue(inner['entered_nether'])
        self.assertEqual(inner['dimension'], 'the_nether')
        # Water must be reclaimed after every single cast!
        self.assertEqual(game.inv.get('water_bucket', 0), 1)
        self.assertEqual(game.lava_pours, 10)
        self.assertEqual(game.water_pours, 10)
        self.assertEqual(game.water_reclaims, 10)

    async def test_auto_mode_uses_bucket_cast_when_no_diamond_pickaxe_but_two_buckets(self):
        blocks = _make_surface_lava_world()
        game = BucketCastFakeWorldGame(
            pos=(0.5, 64.0, 1.5),
            inv={
                'iron_pickaxe': 1,
                'water_bucket': 1,
                'bucket': 1,
                'flint_and_steel': 1,
                'cobblestone': 64,
            },
            blocks=blocks,
        )
        ex = HybridSkillExecutor(game, game.execute)
        res = await ex({'id': 'b2', 'function': {'name': 'skill_build_nether_portal'}}, {})
        self.assertEqual(res['status'], 'succeeded', res)
        inner = res['data']['result']
        self.assertEqual(inner['mode'], 'bucket')
        self.assertTrue(inner['entered_nether'])

    async def test_enter_portal_recovers_from_cooldown_with_step_out_and_reenter(self):
        blocks = {}
        for x in range(-6, 8):
            for z in range(-6, 8):
                blocks[(x, 62, z)] = 'stone'
                blocks[(x, 63, z)] = 'grass_block'
                for y in range(64, 71):
                    blocks[(x, y, z)] = 'air'
        game = BucketCastFakeWorldGame(
            pos=(0.5, 64.0, 0.5),
            inv={'obsidian': 10, 'flint_and_steel': 1, 'cobblestone': 16},
            blocks=blocks,
            portal_transfer_after_waits=10,  # forces tick==8 step-out/step-in recovery!
        )
        ex = HybridSkillExecutor(game, game.execute)
        res = await ex({'id': 'b3', 'function': {'name': 'skill_build_nether_portal'}}, {'mode': 'obsidian'})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertTrue(res['data']['result']['entered_nether'])
        self.assertEqual(game.dimension, 'the_nether')

    def test_portal_materials_protected_and_runner_guard_updated(self):
        for item in ('flint', 'flint_and_steel', 'obsidian', 'water_bucket', 'lava_bucket', 'bucket'):
            self.assertIn(item, VALUABLE_DROP_ITEMS)
        runner_src = Path('harness/runner.py').read_text(encoding='utf-8')
        self.assertIn('has_bucket_kit', runner_src)
        self.assertIn('and not has_bucket_kit', runner_src)
        self.assertNotIn('state.latest_observation', runner_src)
        self.assertIn("state.get('inventory')", runner_src)


if __name__ == '__main__':
    unittest.main()
