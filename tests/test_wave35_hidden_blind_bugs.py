import asyncio
import json
import unittest

from harness.hybrid_skills import HybridSkillExecutor, _SkillCancelled
from harness.model import ChatModel


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []
        self.seq = 0
        self.call_id = 'test-w35'
        self.frame = None
        self.initial_inv = dict(obs.get('inventory') or {})

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


async def _noop(*args, **kwargs):
    return False


class TestWave35HiddenBlindBugs(unittest.TestCase):
    def test_35a_model_slims_oversized_memory_and_interrupt_before_context_budget(self):
        """Wave-35A (FB world-03): oversized observation.memory + interrupt_return must be slimmed before raising context_budget."""
        import sys, types
        if 'httpx' not in sys.modules:
            try:
                import httpx  # noqa: F401
            except ImportError:
                _fake_httpx = types.ModuleType('httpx')
                _fake_httpx.HTTPError = Exception
                sys.modules['httpx'] = _fake_httpx
        client = ChatModel({
            'provider': 'openai',
            'endpoint_env': 'TEST_EP',
            'model_env': 'TEST_MOD',
            'api_key_env': 'TEST_KEY',
            'max_completion_tokens': 512,
            'timeout_ms': 5000,
            'temperature': 0.0,
            'fit_context_tokens': True,
        }, env={'TEST_EP': 'http://127.0.0.1:19999/v1/chat/completions', 'TEST_MOD': 'hybrid-task', 'TEST_KEY': 'sk-test'})
        seen_payloads = []

        class FakeResp:
            def __init__(self, count, limit):
                self._data = {'count': count, 'max_model_len': limit}
            def raise_for_status(self):
                pass
            def json(self):
                return self._data

        class FakeHTTP:
            async def post(self, url, json=None, headers=None, timeout=None):
                seen_payloads.append(json)
                chars = len(str(json))
                # Simulate 16384 limit: raw prompt (>18000 chars) exceeds limit, slimmed (<12000 chars) fits!
                return FakeResp(16200 if chars > 14000 else 11000, 16384)

        client._client = lambda: FakeHTTP()
        big_mem = {'events': ['x' * 500 for _ in range(20)]}
        big_ir = json.dumps({
            'kind': 'interrupt_return',
            'reason': 'policy_handoff',
            'observation': {'local_map': 'm' * 4000, 'state': 's' * 3000},
            'report': {'ticks': 20, 'trace': 't' * 2500},
        })
        msgs = [
            {'role': 'system', 'content': 'sys'},
            {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'payload': big_ir})},
            {'role': 'user', 'content': json.dumps({'kind': 'observation', 'state': {'local_map': 'L' * 3000, 'hp': 20}, 'memory': big_mem})},
        ]
        prompt, trim = asyncio.run(client.fit_context(msgs, [], (1, ())))
        self.assertTrue(trim and trim.get('slimmed_last_resort'))
        self.assertGreaterEqual(len(seen_payloads), 2)
        obs_after = json.loads(prompt[-1]['content'])
        self.assertNotIn('local_map', obs_after.get('state', {}))
        self.assertLess(len(prompt[-1]['content']), 4000)

    def test_35b_surplus_diamond_gear_never_crafts_sword_before_diamond_pickaxe(self):
        """Wave-35B (FB world-02): must NOT burn 2 surplus diamonds + last stick on diamond_sword before owning diamond_pickaxe!"""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        crafted = []
        async def fake_craft(c, item, count=1):
            crafted.append(item)
            return True, {}
        ex._safe_craft = fake_craft

        ctx = FakeCtx({
            'position': {'x': -13.5, 'y': -32.0, 'z': -294.3},
            'health': 20.0, 'food': 20.0,
            'equipment': {'feet': {'name': 'diamond_boots', 'count': 1}},
            'inventory': {'diamond': 2, 'stick': 1, 'crafting_table': 1, 'iron_sword': 1},
            'nearby_entities': [],
        })
        res = asyncio.run(ex._craft_surplus_diamond_gear(ctx))
        self.assertEqual(res, [])
        self.assertEqual(crafted, [], 'Must NOT craft diamond_sword before diamond_pickaxe!')

    def test_35c_skill_cancelled_hurt_clears_suffocation_and_rescues_water(self):
        """Wave-35C (FB w04 drowning + R3 w01 gravel suffocation): except _SkillCancelled on hurt must dig head gravel & rescue water!"""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        obs = {
            'position': {'x': -113.5, 'y': 12.0, 'z': -65.6},
            'health': 18.0, 'food': 20.0, 'in_water': True, 'submerged': True, 'oxygen': 11.0,
            'inventory': {'cobblestone': 16}, 'nearby_entities': [],
        }
        ex._refresh_obs = lambda c: (setattr(c, 'obs', obs) or asyncio.sleep(0, result=obs))
        ex._safe_auto_eat = _noop
        dug_heads = []
        water_rescues = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'inspect_block':
                return True, {'name': 'air' if dug_heads else 'gravel'}, {}
            if tool == 'dig_block':
                dug_heads.append(args.get('position'))
                return True, {'dug': 'gravel'}, {}
            return True, {}, {}

        async def fake_esc(c):
            water_rescues.append(True)
            obs['in_water'] = False
            obs['submerged'] = False
            return True

        async def fake_stone(c, a):
            raise _SkillCancelled({'error': {'code': 'interrupted', 'message': 'stopped because of hurt', 'details': {'cause': 'hurt'}}})

        ex._substep = fake_substep
        ex._escape_water_to_dry_ground = fake_esc
        ex._run_stone_age = fake_stone
        res = asyncio.run(ex._execute_skill({'id': 'c35'}, 'skill_stone_age', {}))
        self.assertEqual(res['status'], 'cancelled')
        self.assertEqual(dug_heads, [{'x': -114, 'y': 13, 'z': -66}], 'Must dig suffocating gravel at head (feet+1)!')
        self.assertEqual(len(water_rescues), 1, 'Must rescue submerged water even on hurt-cancelled skill!')

    def test_35d_smelt_iron_underground_route_blocked_climbs_and_retries(self):
        """Wave-35D (R3 world-01 Y=17 aquifer): mine_iron route_blocked underground must prune local visited cells & climb underground."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._ensure_cover_blocks = _noop
        ex._escape_water_to_dry_ground = _noop
        ex._maintain_and_place_torch = _noop
        ex._equip_best_weapon = _noop
        ex._collect_dry_ore = _noop
        ex._step_into_solid_rock_fallback = _noop
        ex._reclaim_nearby_crafting_table = _noop
        ex._sync_bucket_state = lambda *a, **kw: asyncio.sleep(0, result={'hot_stuff': False})
        ex._try_grab_one_gravel = _noop
        ex._visited_iron_cells = {(-123, 17, -60), (-10, 17, -10)}

        ctx = FakeCtx({
            'position': {'x': -123.4, 'y': 17.0, 'z': -59.5},
            'health': 20.0, 'food': 20.0, 'is_day': False,
            'inventory': {'stone_pickaxe': 2, 'cobblestone': 32, 'crafting_table': 1, 'coal': 4},
            'nearby_entities': [],
        })
        mine_calls = 0
        from harness.nether_portal import NetherPortalBuilder
        orig_ascend = NetherPortalBuilder._ascend_staircase_steps
        climbs = []

        async def fake_ascend(self_nb, direction, steps=4, **kw):
            climbs.append((direction, steps))
            ctx.obs['position']['y'] += 3.0
            return 3

        async def fake_substep(c, tool, args, record_step=True):
            nonlocal mine_calls
            if tool == 'mine_iron':
                mine_calls += 1
                if mine_calls == 1:
                    return False, {'code': 'route_blocked'}, {}
                c.obs['inventory']['raw_iron'] = 3
                return True, {'raw_iron_mined': 3}, {}
            return False, {'code': 'path_not_found'}, {}

        ex._substep = fake_substep
        NetherPortalBuilder._ascend_staircase_steps = fake_ascend
        try:
            asyncio.run(ex._run_smelt_iron_gear(ctx, {'target_ingots': 6}))
        finally:
            NetherPortalBuilder._ascend_staircase_steps = orig_ascend
        self.assertGreaterEqual(len(climbs), 1, 'Must climb underground on Y<48 mine_iron route_blocked!')
        self.assertGreaterEqual(mine_calls, 2, 'Must retry mine_iron after underground climb!')
        self.assertNotIn((-123, 17, -60), ex._visited_iron_cells)

    def test_35e_backup_iron_pickaxe_reserves_two_sticks_for_diamond_pickaxe(self):
        """Wave-35E (R3 world-04): when already holding 1 iron_pickaxe and only 2 sticks remain, must NOT burn last 2 sticks on backup iron_pickaxe."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = lambda c: asyncio.sleep(0, result=c.obs)
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._ensure_cover_blocks = _noop
        ex._escape_water_to_dry_ground = _noop
        ex._maintain_and_place_torch = _noop
        ex._equip_best_weapon = _noop
        ex._collect_dry_ore = _noop
        ex._reclaim_nearby_crafting_table = _noop
        ex._sync_bucket_state = lambda *a, **kw: asyncio.sleep(0, result={'hot_stuff': False})
        ex._try_grab_one_gravel = _noop

        ctx = FakeCtx({
            'position': {'x': -274.5, 'y': -32.0, 'z': 19.5},
            'health': 20.0, 'food': 20.0, 'is_day': True,
            'inventory': {
                'iron_pickaxe': 2, 'iron_ingot': 6, 'stick': 2,
                'crafting_table': 1, 'cobblestone': 64, 'bucket': 2,
            },
            'nearby_entities': [],
        })
        crafted_items = []
        async def fake_craft(c, item, count=1):
            crafted_items.append(item)
            inv = c.obs['inventory']
            if item == 'iron_pickaxe':
                inv['iron_ingot'] -= 3
                inv['stick'] -= 2
                inv['iron_pickaxe'] += 1
            return True, {}
        ex._safe_craft = fake_craft
        ex._substep = lambda c, t, a, record_step=True: asyncio.sleep(0, result=(False, {'code': 'no_candidates'}, {}))
        asyncio.run(ex._run_smelt_iron_gear(ctx, {'target_ingots': 6}))
        self.assertNotIn('iron_pickaxe', crafted_items, 'Must reserve last 2 sticks for diamond_pickaxe instead of crafting backup iron_pickaxe!')
        self.assertEqual(ctx.obs['inventory']['stick'], 2)


if __name__ == '__main__':
    unittest.main()
