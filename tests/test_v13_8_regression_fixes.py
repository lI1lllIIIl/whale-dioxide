import asyncio
import json
import unittest

from harness.hybrid_skills import HybridSkillExecutor, _SkillContext
from harness.nether_portal import NetherPortalBuilder
from harness.runner import ControllerTransition, Entry, Mode
from harness.task_controller import TaskBudgetController, TaskBudgetModel, ThinkingStateSyncModel


class _FakeInnerModel:
    def __init__(self):
        self.calls = 0

    def cancellation_metadata(self):
        return {}

    async def close(self):
        return None

    async def complete(self, messages, tools):
        self.calls += 1
        return {'message': {'role': 'assistant', 'content': 'ok', 'tool_calls': []}}


class _MockGame:
    pass


class _ScriptedExecutor(HybridSkillExecutor):
    def __init__(self, handler):
        super().__init__(_MockGame(), lambda call, args: None)
        self._handler = handler
        self.recorded = []

    async def _substep(self, ctx, tool_name, args, *, record_step=True):
        self.recorded.append((tool_name, dict(args)))
        return await self._handler(ctx, tool_name, args)


def _ctx(obs):
    return _SkillContext({'id': 't138'}, obs, dict(obs.get('inventory') or {}))


def _obs(pos=(0.5, 64.0, 0.5), inv=None, health=20.0, food=20.0, is_day=True, hostiles=None, held=None):
    return {
        'position': {'x': pos[0], 'y': pos[1], 'z': pos[2]},
        'inventory': dict(inv or {}),
        'health': health,
        'food': food,
        'is_day': is_day,
        'time': {'is_day': is_day},
        'held_item': held,
        'nearby_entities': list(hostiles or []),
        'nearby_blocks': {'names': []},
    }


class TestV138RegressionFixes(unittest.TestCase):
    # -----------------------------------------------------------------------
    # 1. nether_portal._ascend_staircase_steps: gravel must NOT stop climbs
    #    unless stop_on_gravel=True, and overhead falling gravel must be blocked.
    # -----------------------------------------------------------------------
    def test_ascend_staircase_ignores_gravel_by_default(self):
        blocks = {}

        async def handler(ctx, tool, args):
            if tool == 'observe':
                return True, ctx.obs, {}
            if tool == 'inspect_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                return True, {'name': blocks.get(tup, 'deepslate')}, {}
            if tool == 'dig_block':
                p = args['position']
                blocks[(p['x'], p['y'], p['z'])] = 'air'
                return True, {'dug': 'deepslate'}, {}
            if tool == 'navigate_1321':
                p = args['position']
                ctx.obs['position'] = {'x': p['x'] + 0.5, 'y': float(p['y']), 'z': p['z'] + 0.5}
                return True, {'pos': [p['x'] + 0.5, p['y'], p['z'] + 0.5]}, {}
            return True, {}, {}

        ex = _ScriptedExecutor(handler)
        # Bot already carries gravel=1 (world-01/04 exact state!)
        ctx = _ctx(_obs(pos=(0.5, -54.0, 0.5), inv={'gravel': 1, 'diamond_pickaxe': 1, 'cobblestone': 32}))
        builder = NetherPortalBuilder(ex, ctx)
        climbed = asyncio.run(builder._ascend_staircase_steps('east', steps=8))
        self.assertEqual(climbed, 8)
        self.assertEqual(ctx.obs['position']['y'], -46.0)

        # When stop_on_gravel=True (flint_and_steel only), still stops after 1 step if gravel is held!
        climbed_flint = asyncio.run(builder._ascend_staircase_steps('east', steps=8, stop_on_gravel=True))
        self.assertEqual(climbed_flint, 1)

    def test_ascend_staircase_blocks_overhead_falling_gravel(self):
        blocks = {
            (0, 7, 0): 'granite',
            (0, 8, 0): 'gravel',  # Directly above overhead cell -> digging (0,7,0) would suffocate bot!
        }

        async def handler(ctx, tool, args):
            if tool == 'observe':
                return True, ctx.obs, {}
            if tool == 'inspect_block':
                p = args['position']
                tup = (p['x'], p['y'], p['z'])
                return True, {'name': blocks.get(tup, 'stone')}, {}
            if tool == 'dig_block':
                p = args['position']
                blocks[(p['x'], p['y'], p['z'])] = 'air'
                return True, {'dug': 'stone'}, {}
            return True, {}, {}

        ex = _ScriptedExecutor(handler)
        ctx = _ctx(_obs(pos=(0.5, 5.0, 0.5), inv={'diamond_pickaxe': 1, 'cobblestone': 16}))
        builder = NetherPortalBuilder(ex, ctx)
        climbed = asyncio.run(builder._ascend_staircase_steps('east', steps=4))
        self.assertEqual(climbed, 0)
        # Must NOT have dug (0, 7, 0) underneath overhead gravel!
        self.assertEqual(blocks[(0, 7, 0)], 'granite')

    # -----------------------------------------------------------------------
    # 2. ThinkingStateSyncModel + TaskBudgetModel: eliminate false task_death bounce
    # -----------------------------------------------------------------------
    def test_thinking_state_sync_prevents_stale_task_death_bounce(self):
        ctrl = TaskBudgetController()
        # Simulate pre-death cached state inside TaskBudgetController
        ctrl.latest_state = {'health': 17, 'last_death': None}

        think_inner = _FakeInnerModel()
        task_inner = _FakeInnerModel()
        think_model = ThinkingStateSyncModel(think_inner, ctrl)
        task_model = TaskBudgetModel(task_inner, ctrl)

        # Case A: Bot died in interrupt (death_t=1000). Thinking observes death_t=1000 and plans recovery.
        post_respawn_msg = [{'role': 'user', 'content': json.dumps({
            'kind': 'observation',
            'state': {'health': 20, 'last_death': {'t': 1000}},
        })}]
        asyncio.run(think_model.complete(post_respawn_msg, []))
        self.assertEqual(ctrl._death_stamp(ctrl.latest_state), 1000)

        # Thinking switches to Task; Task enters with same death_t=1000 -> MUST NOT raise task_death!
        ctrl.prepare_entry(Entry(Mode.THINKING, Mode.TASK, json.dumps({'overall_goal': 'recover'})), 'switch_mode')
        asyncio.run(task_model.complete(post_respawn_msg, []))
        self.assertEqual(task_inner.calls, 1)

        # Case B: Bot genuinely dies DURING task execution (death_t=2000) -> MUST raise task_death!
        mid_task_death_msg = [{'role': 'user', 'content': json.dumps({
            'kind': 'observation',
            'state': {'health': 20, 'last_death': {'t': 2000}},
        })}]
        with self.assertRaises(ControllerTransition) as cm:
            asyncio.run(task_model.complete(mid_task_death_msg, []))
        self.assertEqual(cm.exception.reason, 'task_death')

        # Case C: Bot genuinely dies DURING Thinking generation (Thinking saw 2000, Task sees 3000) -> MUST raise task_death!
        asyncio.run(think_model.complete(mid_task_death_msg, []))
        ctrl.prepare_entry(Entry(Mode.THINKING, Mode.TASK, json.dumps({'overall_goal': 'recover2'})), 'switch_mode')
        mid_think_death_msg = [{'role': 'user', 'content': json.dumps({
            'kind': 'observation',
            'state': {'health': 20, 'last_death': {'t': 3000}},
        })}]
        with self.assertRaises(ControllerTransition) as cm2:
            asyncio.run(task_model.complete(mid_think_death_msg, []))
        self.assertEqual(cm2.exception.reason, 'task_death')

    # -----------------------------------------------------------------------
    # 3. _reclaim_nearby_crafting_table: low-HP safe cave (world-07) + furnace tunnel (world-06)
    # -----------------------------------------------------------------------
    def test_reclaim_crafting_table_at_low_hp_in_safe_cave(self):
        async def handler(ctx, tool, args):
            if tool == 'observe':
                return True, ctx.obs, {}
            if tool == 'find_blocks' and args.get('block') == 'crafting_table':
                return True, [{'position': {'x': 2, 'y': 21, 'z': 0}}], {}
            if tool == 'dig_block':
                ctx.obs['inventory']['crafting_table'] = 1
                return True, {'dug': 'crafting_table'}, {}
            return True, {}, {}

        ex = _ScriptedExecutor(handler)
        # world-07 exact scenario: safe cave Y=21, health=9, zero hostiles!
        ctx = _ctx(_obs(pos=(0.5, 21.0, 0.5), inv={'oak_planks': 2, 'iron_pickaxe': 2}, health=9.0))
        ok = asyncio.run(ex._reclaim_nearby_crafting_table(ctx, max_dist=20.0, max_dy=5.0))
        self.assertTrue(ok)
        self.assertEqual(ctx.inventory().get('crafting_table'), 1)

        # Unsafe hostile within 5m MUST still refuse!
        ctx_danger = _ctx(_obs(
            pos=(0.5, 21.0, 0.5), inv={'oak_planks': 2}, health=9.0,
            hostiles=[{'type': 'hostile', 'name': 'zombie', 'position': {'x': 4.0, 'y': 21.0, 'z': 0.5}}],
        ))
        ok_danger = asyncio.run(ex._reclaim_nearby_crafting_table(ctx_danger, max_dist=20.0, max_dy=5.0))
        self.assertFalse(ok_danger)

    def test_reclaim_crafting_table_clears_blocking_furnace(self):
        furnace_dug = {'done': False}

        async def handler(ctx, tool, args):
            if tool == 'observe':
                return True, ctx.obs, {}
            if tool == 'find_blocks':
                if args.get('block') == 'crafting_table':
                    return True, [{'position': {'x': 3, 'y': 14, 'z': 0}}], {}
                if args.get('block') == 'furnace' and not furnace_dug['done']:
                    return True, [{'position': {'x': 2, 'y': 14, 'z': 0}}], {}
                return True, [], {}
            if tool == 'dig_block':
                p = args['position']
                if p['x'] == 2:
                    furnace_dug['done'] = True
                    ctx.obs['inventory']['furnace'] = 1
                    return True, {'dug': 'furnace'}, {}
                # Crafting table dug, drop stuck behind furnace until furnace is dug!
                return True, {'dug': 'crafting_table'}, {}
            if tool == 'navigate_1321':
                if furnace_dug['done']:
                    ctx.obs['inventory']['crafting_table'] = 1
                return True, {}, {}
            return True, {}, {}

        ex = _ScriptedExecutor(handler)
        ctx = _ctx(_obs(pos=(0.5, 14.0, 0.5), inv={'iron_pickaxe': 2, 'oak_planks': 2}, health=20.0))
        ok = asyncio.run(ex._reclaim_nearby_crafting_table(ctx, max_dist=12.0, max_dy=4.0))
        self.assertTrue(ok)
        self.assertTrue(furnace_dug['done'])
        self.assertEqual(ctx.inventory().get('crafting_table'), 1)

    # -----------------------------------------------------------------------
    # 4. _place_station_nearby triggers alcove carving on path_not_found (world-02)
    # -----------------------------------------------------------------------
    def test_place_station_nearby_falls_back_to_alcove_on_path_not_found(self):
        alcove_called = {'count': 0}

        async def handler(ctx, tool, args):
            if tool == 'observe':
                return True, ctx.obs, {}
            if tool == 'place_nearby':
                return False, {'code': 'path_not_found', 'message': 'No path to the goal!'}, {}
            return True, {}, {}

        ex = _ScriptedExecutor(handler)

        async def fake_alcove(ctx, item):
            alcove_called['count'] += 1
            return True, {'placed': item}

        ex._carve_alcove_and_place = fake_alcove
        ctx = _ctx(_obs(pos=(72.5, 12.0, -12.5), inv={'crafting_table': 1, 'cobblestone': 16}))
        ok, _ = asyncio.run(ex._place_station_nearby(ctx, 'crafting_table'))
        self.assertTrue(ok)
        self.assertEqual(alcove_called['count'], 1)

    # -----------------------------------------------------------------------
    # 5. _run_gather_wood_and_tools plank reservation prevents stick=10 planks=0 (world-05)
    # -----------------------------------------------------------------------
    def test_gather_wood_reserves_planks_for_wooden_pickaxe(self):
        async def handler(ctx, tool, args):
            if tool == 'observe':
                return True, ctx.obs, {}
            if tool == 'craft':
                item = args['item']
                inv = ctx.obs['inventory']
                if item == 'stick':
                    if inv.get('oak_planks', 0) < 2:
                        return False, {'code': 'missing_ingredients'}, {}
                    n = args.get('count', 4) // 4
                    inv['oak_planks'] -= 2 * n
                    inv['stick'] = inv.get('stick', 0) + 4 * n
                    return True, {'crafted': 'stick'}, {}
                if item == 'wooden_pickaxe':
                    if inv.get('oak_planks', 0) < 3 or inv.get('stick', 0) < 2:
                        return False, {'code': 'missing_ingredients'}, {}
                    inv['oak_planks'] -= 3
                    inv['stick'] -= 2
                    inv['wooden_pickaxe'] = inv.get('wooden_pickaxe', 0) + 1
                    return True, {'crafted': 'wooden_pickaxe'}, {}
                return False, {'code': 'missing_ingredients'}, {}
            if tool in ('collect_blocks', 'find_blocks'):
                return True, [], {}
            return True, {}, {}

        ex = _ScriptedExecutor(handler)
        # Reproduces world-05: crafting_table=1, stick=2, oak_planks=4 (enough for wooden_pickaxe, NOT extra sticks!)
        ctx = _ctx(_obs(pos=(112.5, 65.0, -190.5), inv={'crafting_table': 1, 'stick': 2, 'oak_planks': 4}))
        # Skip surface exploration by setting logs already unmet -> force direct craft check via underground_no_trees? No, pass planks=12?
        # Even better: have 4 planks + 0 logs + no trees found -> after loop exits, must craft wooden_pickaxe without burning planks on sticks!
        ex._surface_explorer.propose_waypoint = lambda x, z, step=18: {'x': int(x), 'z': int(z)}
        ex._run_surface_food_patrol = lambda c: asyncio.sleep(0)
        ok, meta = asyncio.run(ex._run_gather_wood_and_tools(ctx, {'target_logs': 8}))
        self.assertTrue(ok)
        self.assertEqual(ctx.inventory().get('wooden_pickaxe', 0), 1)
        self.assertEqual(ctx.inventory().get('stick', 0), 0)  # Did NOT waste planks crafting 8 sticks!

    # -----------------------------------------------------------------------
    # 6. _run_mine_diamond_boots returns need_crafting_table immediately when diamond>=4 & 0 table
    # -----------------------------------------------------------------------
    def test_mine_diamond_boots_returns_need_crafting_table_without_wasting_50_steps(self):
        async def handler(ctx, tool, args):
            if tool == 'observe':
                return True, ctx.obs, {}
            if tool == 'craft':
                return False, {'code': 'need_crafting_table'}, {}
            if tool == 'find_blocks':
                return True, [], {}
            return True, {}, {}

        ex = _ScriptedExecutor(handler)
        # world-06/07 exact stuck state: 4 diamonds, 0 crafting_table, 2 oak_planks
        ctx = _ctx(_obs(pos=(24.5, -54.0, -108.5), inv={'diamond': 4, 'oak_planks': 2, 'iron_pickaxe': 2, 'stick': 4}))
        ok, meta = asyncio.run(ex._run_mine_diamond_boots(ctx, {}))
        self.assertFalse(ok)
        self.assertEqual(meta.get('reason'), 'need_crafting_table')
        # Verify mine_diamonds_step was NEVER called!
        mine_calls = [t for t, _ in ex.recorded if t == 'mine_diamonds_step']
        self.assertEqual(len(mine_calls), 0)


if __name__ == '__main__':
    unittest.main()
