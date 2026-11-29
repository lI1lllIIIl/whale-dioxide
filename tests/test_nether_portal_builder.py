"""Unit tests for deterministic Nether Portal builder (`skill_build_nether_portal`)."""
import unittest
from pathlib import Path

from curriculum import load_course
from harness.hybrid_skills import HYBRID_BY_NAME, HybridSkillExecutor
from harness.nether_portal import compute_portal_layout

FACES = {
    'up': (0, 1, 0),
    'down': (0, -1, 0),
    'east': (1, 0, 0),
    'west': (-1, 0, 0),
    'south': (0, 0, 1),
    'north': (0, 0, -1),
}


class FakeWorldGame:
    """In-memory Minecraft block grid simulating obsidian casting, flint, portal building & Nether transfer."""

    def __init__(self, *, pos=(0.5, 64.0, 0.5), inv=None, blocks=None, dimension='overworld', gravel_flint_on=3):
        self.pos = list(pos)
        self.inv = dict(inv or {})
        self.blocks = dict(blocks or {})  # (x,y,z) -> block name
        self.dimension = dimension
        self.gravel_flint_on = gravel_flint_on
        self.gravel_digs = 0
        self.calls = []
        self.water_poured_at = None
        self.portal_lit_cells = set()
        self.dropped_items = []  # list of (coord, item_name)

    def _pickup_near_bot(self):
        kept = []
        for coord, item_name in self.dropped_items:
            dist = ((coord[0] + 0.5 - self.pos[0]) ** 2 + (coord[1] - self.pos[1]) ** 2 + (coord[2] + 0.5 - self.pos[2]) ** 2) ** 0.5
            if dist <= 2.2:
                self.inv[item_name] = self.inv.get(item_name, 0) + 1
            else:
                kept.append((coord, item_name))
        self.dropped_items = kept

    def _block(self, x, y, z):
        if (x, y, z) in self.blocks:
            return self.blocks[(x, y, z)]
        return 'stone' if y <= 63 else 'air'

    def _obs(self):
        return {
            'position': {'x': self.pos[0], 'y': self.pos[1], 'z': self.pos[2]},
            'dimension': self.dimension,
            'health': 20.0,
            'food': 20,
            'inventory': dict(self.inv),
            'equipment': {},
            'nearby_entities': [],
            'nearby_blocks': {'names': sorted(set(self.blocks.values()))},
        }

    async def wait_action(self, seconds):
        return None

    async def execute(self, call, args):
        tool = call['function']['name']
        self.calls.append((tool, dict(args or {})))

        def ok(res=None):
            return {'call_id': call['id'], 'tool': tool, 'status': 'succeeded', 'data': {'result': res if res is not None else {}}}

        def fail(code, msg=''):
            return {'call_id': call['id'], 'tool': tool, 'status': 'failed', 'error': {'code': code, 'message': msg}}

        if tool == 'observe':
            return ok(self._obs())

        if tool == 'inspect_block':
            p = args['position']
            name = self._block(int(p['x']), int(p['y']), int(p['z']))
            return ok({'name': name, 'position': p})

        if tool == 'find_blocks':
            bname = args['block']
            rad = int(args.get('radius', 32))
            res = []
            for (x, y, z), n in self.blocks.items():
                if n == bname and abs(x - self.pos[0]) <= rad and abs(y - self.pos[1]) <= rad and abs(z - self.pos[2]) <= rad:
                    res.append({'name': n, 'position': {'x': x, 'y': y, 'z': z}, 'properties': {'level': '0'} if n in ('lava', 'water') else {}})
            return ok(res[: int(args.get('limit', 16))])

        if tool in ('navigate', 'navigate_1321'):
            p = args['position']
            nx = float(p['x']) + 0.5
            ny = float(p.get('y', self.pos[1]))
            nz = float(p['z']) + 0.5
            self.pos = [nx, ny, nz]
            self._pickup_near_bot()
            if (int(p['x']), int(ny), int(p['z'])) in self.portal_lit_cells:
                self.dimension = 'the_nether'
            return ok({'position': {'x': self.pos[0], 'y': self.pos[1], 'z': self.pos[2]}})

        if tool == 'dig_block':
            p = args['position']
            coord = (int(p['x']), int(p['y']), int(p['z']))
            cur = self._block(*coord)
            if cur == 'air':
                return fail('nothing_to_dig')
            self.blocks[coord] = 'air'
            # Simulate water flowing down into broken cell and cooling lava below
            if self._block(coord[0], coord[1] + 1, coord[2]) == 'water':
                self.blocks[coord] = 'water'
                if self._block(coord[0], coord[1] - 1, coord[2]) == 'lava':
                    self.blocks[(coord[0], coord[1] - 1, coord[2])] = 'obsidian'
            if args.get('collect', True):
                if cur == 'gravel':
                    self.gravel_digs += 1
                    if self.gravel_digs >= self.gravel_flint_on:
                        self.inv['flint'] = self.inv.get('flint', 0) + 1
                    else:
                        self.inv['gravel'] = self.inv.get('gravel', 0) + 1
                elif cur == 'obsidian':
                    if self.inv.get('diamond_pickaxe', 0) > 0:
                        self.inv['obsidian'] = self.inv.get('obsidian', 0) + 1
                elif cur in ('stone', 'cobblestone'):
                    self.inv['cobblestone'] = self.inv.get('cobblestone', 0) + 1
                else:
                    self.inv[cur] = self.inv.get(cur, 0) + 1
            elif cur == 'obsidian' and self.inv.get('diamond_pickaxe', 0) > 0:
                self.dropped_items.append((coord, 'obsidian'))
                self._pickup_near_bot()
            return ok({'dug': cur})

        if tool == 'place_block':
            item = args['item']
            if self.inv.get(item, 0) <= 0:
                return fail('missing_item', item)
            rp = args['reference_position']
            dx, dy, dz = FACES[args['face']]
            ref_coord = (int(rp['x']), int(rp['y']), int(rp['z']))
            if self._block(*ref_coord) in ('air', 'water', 'lava'):
                return fail('no_support', f'ref={ref_coord}')
            tgt = (ref_coord[0] + dx, ref_coord[1] + dy, ref_coord[2] + dz)
            if self._block(*tgt) != 'air':
                return fail('occupied', f'tgt={tgt}')
            self.blocks[tgt] = item
            self.inv[item] -= 1
            if self.inv[item] <= 0:
                del self.inv[item]
            return ok({'placed': item, 'position': {'x': tgt[0], 'y': tgt[1], 'z': tgt[2]}})

        if tool == 'craft':
            item = args['item']
            if item == 'lava_bucket':
                if self.inv.get('lava_bucket', 0) <= 0:
                    return fail('missing_item')
                self.inv['lava_bucket'] -= 1
                self.inv['bucket'] = self.inv.get('bucket', 0) + 1
                self.blocks[coord] = 'lava'
                # Simulate fire spreading from lava + adjacent flammable wood into any adjacent valid 4x5 portal frame!
                has_adj_wood = any(
                    'planks' in self._block(coord[0] + dx, coord[1] + dy, coord[2] + dz)
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))
                )
                if has_adj_wood:
                    for ox in range(coord[0] - 4, coord[0] + 4):
                        for oz in range(coord[2] - 4, coord[2] + 4):
                            for u in ((1, 0, 0), (0, 0, 1)):
                                lay = compute_portal_layout((ox, coord[1] - 1, oz), u, (u[2], 0, u[0]))
                                if all(self._block(*c) == 'obsidian' for c in lay['obsidian_cells']) and all(
                                    self._block(*c) == 'air' for c in lay['interior']
                                ):
                                    for ic in lay['interior']:
                                        self.blocks[ic] = 'nether_portal'
                                        self.portal_lit_cells.add(ic)
                return ok({'placed': 'lava'})
            if item == 'flint_and_steel':
                if self.inv.get('iron_ingot', 0) >= 1 and self.inv.get('flint', 0) >= 1:
                    self.inv['iron_ingot'] -= 1
                    self.inv['flint'] -= 1
                    self.inv['flint_and_steel'] = self.inv.get('flint_and_steel', 0) + 1
                    return ok({'item': item, 'produced': 1, 'inventory': dict(self.inv)})
                return fail('missing_ingredients')
            if item == 'diamond_pickaxe':
                if self.inv.get('diamond', 0) >= 3 and self.inv.get('stick', 0) >= 2:
                    self.inv['diamond'] -= 3
                    self.inv['stick'] -= 2
                    self.inv['diamond_pickaxe'] = self.inv.get('diamond_pickaxe', 0) + 1
                    return ok({'item': item, 'produced': 1, 'inventory': dict(self.inv)})
                return fail('missing_ingredients')
            return fail('unknown_recipe', item)

        if tool == 'interact_with_item':
            item = args['item']
            p = args['position']
            coord = (int(p['x']), int(p['y']), int(p['z']))
            if item == 'water_bucket':
                if self.inv.get('water_bucket', 0) <= 0:
                    return fail('missing_item')
                self.inv['water_bucket'] -= 1
                self.inv['bucket'] = self.inv.get('bucket', 0) + 1
                self.blocks[coord] = 'water'
                self.water_poured_at = coord
                # Simulate water flowing across adjacent lava at coord[1] - 1 -> obsidian with water on top!
                ly = coord[1] - 1
                for (x, y, z), n in list(self.blocks.items()):
                    if y == ly and n == 'lava' and abs(x - coord[0]) + abs(z - coord[2]) <= 4:
                        self.blocks[(x, y, z)] = 'obsidian'
                        if self._block(x, y + 1, z) == 'air':
                            self.blocks[(x, y + 1, z)] = 'water'
                return ok({'placed': 'water'})
            if item == 'bucket':
                cur = self._block(*coord)
                if cur == 'water' and self.inv.get('bucket', 0) > 0:
                    self.inv['bucket'] -= 1
                    self.inv['water_bucket'] = self.inv.get('water_bucket', 0) + 1
                    # Clear water source + flowing water
                    for k, v in list(self.blocks.items()):
                        if v == 'water':
                            self.blocks[k] = 'air'
                    return ok({'scooped': 'water'})
                if cur == 'lava' and self.inv.get('bucket', 0) > 0:
                    self.inv['bucket'] -= 1
                    self.inv['lava_bucket'] = self.inv.get('lava_bucket', 0) + 1
                    self.blocks[coord] = 'air'
                    return ok({'scooped': 'lava'})
                return fail('cannot_interact', cur)
            if item == 'lava_bucket':
                if self.inv.get('lava_bucket', 0) <= 0:
                    return fail('missing_item')
                self.inv['lava_bucket'] -= 1
                self.inv['bucket'] = self.inv.get('bucket', 0) + 1
                self.blocks[coord] = 'lava'
                # Simulate fire spreading from lava + adjacent flammable wood into any adjacent valid 4x5 portal frame!
                has_adj_wood = any(
                    'planks' in self._block(coord[0] + dx, coord[1] + dy, coord[2] + dz)
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))
                )
                if has_adj_wood:
                    for ox in range(coord[0] - 4, coord[0] + 4):
                        for oz in range(coord[2] - 4, coord[2] + 4):
                            for u in ((1, 0, 0), (0, 0, 1)):
                                lay = compute_portal_layout((ox, coord[1] - 1, oz), u, (u[2], 0, u[0]))
                                if all(self._block(*c) == 'obsidian' for c in lay['obsidian_cells']) and all(
                                    self._block(*c) == 'air' for c in lay['interior']
                                ):
                                    for ic in lay['interior']:
                                        self.blocks[ic] = 'nether_portal'
                                        self.portal_lit_cells.add(ic)
                return ok({'placed': 'lava'})
            if item == 'flint_and_steel':
                if self.inv.get('flint_and_steel', 0) <= 0:
                    return fail('missing_item')
                if self._block(*coord) == 'obsidian':
                    # Verify valid 4x5 portal frame above coord along X or Z!
                    for u in ((1, 0, 0), (0, 0, 1)):
                        for shift in (-1, -2):
                            origin = (coord[0] + u[0] * shift, coord[1], coord[2] + u[2] * shift)
                            lay = compute_portal_layout(origin, u, (u[2], 0, u[0]))
                            if all(self._block(*c) == 'obsidian' for c in lay['obsidian_cells']) and all(
                                self._block(*c) == 'air' for c in lay['interior']
                            ):
                                for ic in lay['interior']:
                                    self.blocks[ic] = 'nether_portal'
                                    self.portal_lit_cells.add(ic)
                                return ok({'lit': True})
                return fail('no_portal_frame')

        return fail('unsupported_tool', tool)


class NetherPortalBuilderTests(unittest.IsolatedAsyncioTestCase):
    def test_tool_registered_and_course_exposes_it(self):
        self.assertIn('skill_build_nether_portal', HYBRID_BY_NAME)
        course = load_course('nether_portal', Path('/tmp/test-np-builder'))
        flat_task_tools = [t for role, ts in course.extra_tools if role == 'task' for t in ts]
        self.assertIn('watch_blocks', flat_task_tools)
        self.assertIn('skill_build_nether_portal', flat_task_tools)

    def test_portal_layout_geometry_is_valid_10_obsidian_4x5(self):
        lay = compute_portal_layout((10, 63, 20), (1, 0, 0), (0, 0, 1))
        self.assertEqual(len(lay['obsidian_cells']), 10)
        self.assertEqual(len(set(lay['obsidian_cells'])), 10)
        self.assertEqual(len(lay['interior']), 6)
        self.assertTrue(set(lay['obsidian_cells']).isdisjoint(set(lay['interior'])))
        self.assertEqual(lay['bottom'], [(11, 63, 20), (12, 63, 20)])
        self.assertEqual(lay['top'], [(11, 67, 20), (12, 67, 20)])
        self.assertEqual(lay['top_scaffold'], (10, 67, 20))

    async def test_fails_cleanly_without_diamond_pickaxe(self):
        game = FakeWorldGame(inv={'iron_pickaxe': 2, 'water_bucket': 1, 'cobblestone': 16})
        ex = HybridSkillExecutor(game, game.execute)
        res = await ex({'id': 'c1', 'function': {'name': 'skill_build_nether_portal'}}, {})
        self.assertEqual(res['status'], 'failed')
        self.assertEqual(res['error']['code'], 'need_diamond_pickaxe')

    async def test_full_end_to_end_flint_water_cast_obsidian_build_light_and_enter_nether(self):
        # Underground flat cavern at y=-54 (floor y=-55) with a 4x4 lava pool (2 blocks deep!) + 1 gravel block
        blocks = {}
        for x in range(-10, 15):
            for z in range(-10, 15):
                blocks[(x, -56, z)] = 'deepslate'
                blocks[(x, -55, z)] = 'deepslate'
                for y in range(-54, -47):
                    blocks[(x, y, z)] = 'air'
        # 4x4 lava lake at y=-55 (with lava underneath at y=-56 too to verify water-cover safety!)
        for x in range(3, 7):
            for z in range(0, 4):
                blocks[(x, -55, z)] = 'lava'
                blocks[(x, -56, z)] = 'lava'
        # Single gravel block at (-2, -54, 0) -> requires place & re-dig 3 times to drop flint!
        blocks[(-2, -54, 0)] = 'gravel'

        game = FakeWorldGame(
            pos=(0.5, -54.0, 1.5),
            inv={
                'diamond_pickaxe': 1,
                'water_bucket': 1,
                'bucket': 1,  # spare bucket for Hot Stuff!
                'iron_ingot': 2,
                'cobblestone': 16,
            },
            blocks=blocks,
            gravel_flint_on=3,
        )
        ex = HybridSkillExecutor(game, game.execute)
        res = await ex({'id': 'c2', 'function': {'name': 'skill_build_nether_portal'}}, {})
        self.assertEqual(res['status'], 'succeeded', res)
        inner = res['data']['result']
        self.assertTrue(inner['built_frame'])
        self.assertTrue(inner['lit_portal'])
        self.assertTrue(inner['entered_nether'])
        self.assertEqual(inner['dimension'], 'the_nether')
        self.assertTrue(inner['hot_stuff_scooped'])
        self.assertTrue(inner['water_recovered'])
        self.assertEqual(game.inv.get('lava_bucket', 0), 1)
        self.assertEqual(game.inv.get('water_bucket', 0), 1)
        self.assertGreaterEqual(inner['obsidian_mined'], 10)
        self.assertGreaterEqual(game.gravel_digs, 3)

    async def test_fast_path_already_holding_10_obsidian_and_flint_and_steel(self):
        blocks = {}
        for x in range(-6, 8):
            for z in range(-6, 8):
                blocks[(x, 62, z)] = 'stone'
                blocks[(x, 63, z)] = 'grass_block'
                for y in range(64, 71):
                    blocks[(x, y, z)] = 'air'
        game = FakeWorldGame(
            pos=(0.5, 64.0, 0.5),
            inv={'obsidian': 10, 'flint_and_steel': 1, 'cobblestone': 4},
            blocks=blocks,
        )
        ex = HybridSkillExecutor(game, game.execute)
        res = await ex({'id': 'c3', 'function': {'name': 'skill_build_nether_portal'}}, {})
        self.assertEqual(res['status'], 'succeeded', res)
        self.assertEqual(game.dimension, 'the_nether')
        self.assertEqual(game.inv.get('obsidian', 0), 0)

    async def test_deepslate_no_gravel_mines_obsidian_first_then_ascends_to_stone_for_gravel(self):
        # Realistic deepslate Y=-54 lava pool with ZERO gravel anywhere below Y=10!
        # Gravel only exists up in the stone layer at Y=12 (outside 64-block radius from Y=-54!).
        blocks = {}
        for x in range(-10, 15):
            for z in range(-10, 15):
                blocks[(x, -56, z)] = 'deepslate'
                blocks[(x, -55, z)] = 'deepslate'
                for y in range(-54, -47):
                    blocks[(x, y, z)] = 'air'
        for x in range(3, 7):
            for z in range(0, 4):
                blocks[(x, -55, z)] = 'lava'
                blocks[(x, -56, z)] = 'lava'
        # Stone layer cavern at y=12..18 far above (66 blocks higher than Y=-54 -> invisible from Y=-54!)
        for x in range(-10, 15):
            for z in range(-80, -45):
                blocks[(x, 11, z)] = 'stone'
                for y in range(12, 18):
                    blocks[(x, y, z)] = 'air'
        blocks[(0, 12, -62)] = 'gravel'

        game = FakeWorldGame(
            pos=(0.5, -54.0, 1.5),
            inv={
                'diamond_pickaxe': 1,
                'water_bucket': 1,
                'iron_ingot': 2,
                'cobblestone': 16,
            },
            blocks=blocks,
            gravel_flint_on=2,
        )
        ex = HybridSkillExecutor(game, game.execute)
        res = await ex({'id': 'c4', 'function': {'name': 'skill_build_nether_portal'}}, {'get_hot_stuff': False})
        self.assertEqual(res['status'], 'succeeded', res)
        inner = res['data']['result']
        self.assertEqual(inner['ignition_mode'], 'flint_and_steel')
        self.assertTrue(inner['entered_nether'])
        self.assertGreaterEqual(inner['obsidian_mined'], 10)
        self.assertGreaterEqual(game.gravel_digs, 2)

    async def test_zero_flint_lava_and_wood_ignition_fallback(self):
        # Zero gravel, zero flint, zero iron anywhere, but holding 10 obsidian + lava_bucket + oak_planks!
        blocks = {}
        for x in range(-6, 8):
            for z in range(-6, 8):
                blocks[(x, 62, z)] = 'stone'
                blocks[(x, 63, z)] = 'stone'
                for y in range(64, 71):
                    blocks[(x, y, z)] = 'air'
        game = FakeWorldGame(
            pos=(0.5, 64.0, 0.5),
            inv={'obsidian': 10, 'lava_bucket': 1, 'oak_planks': 4, 'cobblestone': 4},
            blocks=blocks,
        )
        ex = HybridSkillExecutor(game, game.execute)
        res = await ex({'id': 'c5', 'function': {'name': 'skill_build_nether_portal'}}, {})
        self.assertEqual(res['status'], 'succeeded', res)
        inner = res['data']['result']
        self.assertEqual(inner['ignition_mode'], 'lava_wood_fallback')
        self.assertTrue(inner['entered_nether'])
        self.assertEqual(game.dimension, 'the_nether')
        self.assertEqual(game.inv.get('lava_bucket', 0), 1)


if __name__ == '__main__':
    unittest.main()
