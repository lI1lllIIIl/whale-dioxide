import asyncio
import unittest

from harness.hybrid_skills import HybridSkillExecutor
from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs):
        self.obs = obs
        self.steps = []
        self.errors = []
        self.seq = 0
        self.call_id = 'test-w32'
        self.frame = None

    def inventory(self):
        return dict(self.obs.get('inventory') or {})


async def _noop(*args, **kwargs):
    return False


class TestWave32Fixes(unittest.TestCase):
    def test_32a_smelt_bucket_topup_no_unbound_furnace_when_raw_iron_zero(self):
        """Wave-32A: Entering _run_smelt_iron_gear with raw_iron==0 and crafting iron_pickaxe
        must not crash with UnboundLocalError on _ensure_local_furnace / _pick_fuel during bucket top-up."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = _noop
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._ensure_cover_blocks = _noop
        ex._reclaim_nearby_crafting_table = _noop
        ex._escape_water_to_dry_ground = _noop
        ex._sync_bucket_state = lambda *a, **kw: asyncio.sleep(0, result={'hot_stuff': False})
        ex._try_grab_one_gravel = _noop

        ctx = FakeCtx({
            'position': {'x': 61.5, 'y': 14.0, 'z': 22.5},
            'health': 20.0,
            'food': 20.0,
            'inventory': {
                'iron_ingot': 5,
                'iron_pickaxe': 1,
                'crafting_table': 1,
                'stick': 3,
                'coal': 4,
                'furnace': 1,
                'cobblestone': 32,
            },
            'nearby_entities': [],
        })
        smelt_calls = []

        async def fake_safe_craft(c, item, count=1):
            inv = c.obs['inventory']
            if item == 'iron_pickaxe' and inv.get('iron_ingot', 0) >= 3:
                inv['iron_ingot'] -= 3
                inv['iron_pickaxe'] = inv.get('iron_pickaxe', 0) + 1
                return True, {}
            if item == 'bucket' and inv.get('iron_ingot', 0) >= 3:
                inv['iron_ingot'] -= 3
                inv['bucket'] = inv.get('bucket', 0) + 1
                return True, {}
            return False, {}

        async def fake_substep(c, tool, args, record_step=True):
            inv = c.obs['inventory']
            if tool == 'mine_iron':
                inv['raw_iron'] = inv.get('raw_iron', 0) + 1
                return True, {'raw_iron_mined': 1}, {}
            if tool == 'find_blocks' and args.get('block') == 'furnace':
                return True, [{'name': 'furnace', 'position': {'x': 61, 'y': 14, 'z': 23}}], {}
            if tool == 'smelt':
                smelt_calls.append(dict(args))
                cnt = int(args.get('count', 1))
                inv['raw_iron'] = max(0, inv.get('raw_iron', 0) - cnt)
                inv['iron_ingot'] = inv.get('iron_ingot', 0) + cnt
                return True, {'smelted': cnt}, {}
            return True, {}, {}

        ex._safe_craft = fake_safe_craft
        ex._substep = fake_substep

        ok, meta = asyncio.run(ex._run_smelt_iron_gear(ctx, {'target_ingots': 12}))
        self.assertTrue(ok)
        self.assertEqual(len(smelt_calls), 1)
        self.assertEqual(ctx.obs['inventory'].get('bucket', 0), 1)

    def test_32b_craft_diamond_pickaxe_on_final_iron_pickaxe_break_without_boots(self):
        """Wave-32B: When iron_ready calls skill_mine_diamond_boots(craft_diamond_pickaxe=True)
        and breaks its last iron_pickaxe while holding 3 diamonds + 2 sticks (no boots yet),
        it crafts diamond_pickaxe immediately instead of failing with pickaxe_exhausted."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = _noop
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._maintain_and_place_torch = _noop
        ex._ensure_cover_blocks = _noop
        ex._reclaim_nearby_crafting_table = _noop

        ctx = FakeCtx({
            'position': {'x': 175.5, 'y': -54.0, 'z': -53.5},
            'health': 20.0,
            'food': 20.0,
            'inventory': {
                'diamond': 3,
                'stick': 2,
                'crafting_table': 1,
                'stone_pickaxe': 1,
                'cobblestone': 32,
            },
            'nearby_entities': [],
        })
        crafted_items = []

        async def fake_safe_craft(c, item, count=1):
            inv = c.obs['inventory']
            if item == 'diamond_pickaxe' and inv.get('diamond', 0) >= 3 and inv.get('stick', 0) >= 2:
                inv['diamond'] -= 3
                inv['stick'] -= 2
                inv['diamond_pickaxe'] = 1
                crafted_items.append(item)
                return True, {}
            return False, {}

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_diamonds_step':
                return False, {'code': 'need_pickaxe'}, {}
            return True, {}, {}

        ex._safe_craft = fake_safe_craft
        ex._substep = fake_substep

        ok, meta = asyncio.run(ex._run_mine_diamond_boots(ctx, {'target_y': -54, 'max_segments': 1, 'craft_diamond_pickaxe': True}))
        self.assertTrue(ok)
        self.assertIn('diamond_pickaxe', crafted_items)
        self.assertTrue(meta.get('diamond_pickaxe'))

    def test_32b_smelt_iron_reserves_2_sticks_for_diamond_pickaxe(self):
        """Wave-32B: _run_smelt_iron_gear must not spend the last 2 sticks on a 2nd stone_pickaxe
        when holding >=3 diamonds without diamond_pickaxe and already owning 1 stone_pickaxe."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = _noop
        ex._safe_auto_eat = _noop
        ex._drop_junk_if_full = _noop
        ex._ensure_cover_blocks = _noop
        ex._reclaim_nearby_crafting_table = _noop
        ex._escape_water_to_dry_ground = _noop
        ex._sync_bucket_state = lambda *a, **kw: asyncio.sleep(0, result={'hot_stuff': False})
        ex._try_grab_one_gravel = _noop

        ctx = FakeCtx({
            'position': {'x': 175.5, 'y': -41.0, 'z': -53.5},
            'health': 20.0,
            'food': 20.0,
            'inventory': {
                'diamond': 3,
                'stick': 2,
                'stone_pickaxe': 1,
                'crafting_table': 1,
                'cobblestone': 64,
            },
            'nearby_entities': [],
        })
        crafted_items = []

        async def fake_safe_craft(c, item, count=1):
            crafted_items.append(item)
            return True, {}

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'mine_iron':
                return False, {'code': 'no_iron_found'}, {}
            return True, {}, {}

        ex._safe_craft = fake_safe_craft
        ex._substep = fake_substep

        asyncio.run(ex._run_smelt_iron_gear(ctx, {'target_ingots': 6}))
        self.assertNotIn('stone_pickaxe', crafted_items)
        self.assertEqual(ctx.obs['inventory'].get('stick', 0), 2)

    def test_32c_rescue_submerged_water_scoops_overhead_source_and_plugs_if_needed(self):
        """Wave-32C: When submerged at Y=30 with oxygen<=14 and empty bucket under a water (level=0)
        source 2.1m overhead, directly scoop it ignoring stale blacklist instead of drowning."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = _noop
        ex._unreachable_liquid_coords.add(('water', 62, 32, -37))

        ctx = FakeCtx({
            'position': {'x': 62.5, 'y': 30.0, 'z': -36.5},
            'health': 20.0,
            'oxygen': 11,
            'in_water': True,
            'submerged': True,
            'inventory': {'bucket': 1, 'cobblestone': 32},
        })
        scoops = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == 'find_blocks' and args.get('block') == 'water':
                return True, [{'name': 'water', 'position': {'x': 62, 'y': 32, 'z': -37}, 'properties': {'level': 0}}], {}
            if tool == 'interact_with_item' and args.get('item') == 'bucket':
                scoops.append(args['position'])
                c.obs['inventory']['bucket'] = 0
                c.obs['inventory']['water_bucket'] = 1
                c.obs['submerged'] = False
                c.obs['oxygen'] = 20
                return True, {'changed': True}, {}
            return True, {}, {}

        ex._substep = fake_substep
        builder = NetherPortalBuilder(ex, ctx)
        res = asyncio.run(builder._rescue_submerged_in_water())
        self.assertTrue(res)
        self.assertEqual(scoops, [{'x': 62, 'y': 32, 'z': -37}])
        self.assertEqual(ctx.obs['inventory'].get('water_bucket', 0), 1)

    def test_32c_rescue_submerged_water_plugs_overhead_when_no_bucket(self):
        """Wave-32C: If submerged with oxygen<=14 and still submerged, plug overhead water cell."""
        ex = HybridSkillExecutor(game=None, base_execute=None)
        ex._refresh_obs = _noop
        plugged = []

        async def fake_plug(c, hole_pos=None):
            plugged.append(hole_pos)
            c.obs['submerged'] = False
            c.obs['oxygen'] = 20
            return True

        ex._plug_water_breach_hole = fake_plug
        ctx = FakeCtx({
            'position': {'x': 62.5, 'y': 30.0, 'z': -36.5},
            'health': 20.0,
            'oxygen': 10,
            'in_water': True,
            'submerged': True,
            'inventory': {'cobblestone': 32},
        })
        builder = NetherPortalBuilder(ex, ctx)

        async def inspect_fn(pos):
            # Note floor(-36.5) == -37, so (fx, fy+2, fz) == (62, 32, -37)!
            return 'water' if pos == (62, 32, -37) else 'stone'

        builder._inspect = inspect_fn
        asyncio.run(builder._rescue_submerged_in_water())
        self.assertEqual(plugged, [(62, 32, -37)])


if __name__ == '__main__':
    unittest.main()
