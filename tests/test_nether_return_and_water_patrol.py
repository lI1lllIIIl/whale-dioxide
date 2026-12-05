import unittest

from harness.nether_portal import NetherPortalBuilder


class _FakeGame:
    async def wait_action(self, _seconds):
        return None


class _FakeCtx:
    def __init__(self, obs):
        self.obs = obs

    def inventory(self):
        return self.obs.setdefault('inventory', {})


class _FakeExecutor:
    def __init__(self, ctx, *, blocks=None, on_nav=None):
        self.ctx = ctx
        self.game = _FakeGame()
        self.blocks = dict(blocks or {})
        self.on_nav = on_nav
        self.calls = []
        self.refresh_count = 0

    async def _substep(self, ctx, tool, args, record_step=True):
        self.calls.append((tool, args))
        if tool == 'find_blocks':
            blk = args.get('block')
            found = [{'position': {'x': x, 'y': y, 'z': z}}
                     for (x, y, z), name in self.blocks.items() if name == blk]
            return True, found, None
        if tool in ('get_block', 'inspect_block'):
            p = args['position']
            name = self.blocks.get((int(p['x']), int(p['y']), int(p['z'])), 'air')
            return True, {'block': name, 'name': name}, None
        if tool == 'navigate_1321':
            if self.on_nav:
                self.on_nav(ctx, args['position'])
            return True, {'arrived': True}, None
        return True, {}, None

    async def _refresh_obs(self, ctx):
        self.refresh_count += 1
        return ctx.obs


class NetherReturnAndWaterPatrolTests(unittest.IsolatedAsyncioTestCase):
    async def test_already_in_nether_immediately_returns_to_overworld(self):
        ctx = _FakeCtx({
            'dimension': 'the_nether',
            'position': {'x': 10, 'y': 64, 'z': 10},
            'inventory': {},
        })
        blocks = {
            (10, 64, 10): 'nether_portal',
            (10, 63, 10): 'obsidian',
            (11, 63, 10): 'netherrack',
            (11, 64, 10): 'air',
            (11, 65, 10): 'air',
        }
        nav_positions = []

        def on_nav(c, pos):
            nav_positions.append((pos['x'], pos['y'], pos['z']))
            if len(nav_positions) >= 2 and (pos['x'], pos['y'], pos['z']) == (10, 64, 10):
                c.obs['dimension'] = 'overworld'

        ex = _FakeExecutor(ctx, blocks=blocks, on_nav=on_nav)
        ok, res = await NetherPortalBuilder(ex, ctx).run({})
        self.assertTrue(ok, res)
        self.assertTrue(res['returned_overworld'])
        self.assertEqual(res['dimension'], 'overworld')
        # First stepped out onto (11,64,10) to clear cooldown, then stepped back into (10,64,10)
        self.assertEqual(nav_positions[:2], [(11, 64, 10), (10, 64, 10)])

    async def test_existing_portal_enter_then_immediately_returns(self):
        ctx = _FakeCtx({
            'dimension': 'overworld',
            'position': {'x': 0, 'y': 64, 'z': 0},
            'inventory': {},
        })
        blocks = {
            (2, 64, 0): 'nether_portal',
            (2, 63, 0): 'obsidian',
            (3, 63, 0): 'stone',
            (3, 64, 0): 'air',
            (3, 65, 0): 'air',
        }
        entered_once = {'done': False}
        nav_count = {'n': 0}

        def on_nav(c, pos):
            nav_count['n'] += 1
            if not entered_once['done'] and (pos['x'], pos['y'], pos['z']) == (2, 64, 0):
                entered_once['done'] = True
                c.obs['dimension'] = 'the_nether'
            elif entered_once['done'] and nav_count['n'] >= 3 and (pos['x'], pos['y'], pos['z']) == (2, 64, 0):
                c.obs['dimension'] = 'overworld'

        ex = _FakeExecutor(ctx, blocks=blocks, on_nav=on_nav)
        ok, res = await NetherPortalBuilder(ex, ctx).run({'enter_nether': True})
        self.assertTrue(ok, res)
        self.assertTrue(res['entered_nether'])
        self.assertTrue(res['returned_overworld'])
        self.assertEqual(res['dimension'], 'overworld')
