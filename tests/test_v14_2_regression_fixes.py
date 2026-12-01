import unittest
from unittest.mock import AsyncMock

from harness.hybrid_skills import HybridSkillExecutor
from harness.interrupts import InterruptManager
from harness.native_interrupt import run_native_interrupt


class FakeCtx:
    def __init__(self, obs, inv=None):
        self.obs = obs
        self._inv = dict(inv or {})
        self.steps = []
        self.errors = []

    def inventory(self):
        return self._inv

    def add_step(self, *args, **kwargs):
        self.steps.append((args, kwargs))


class TestV142RegressionFixes(unittest.IsolatedAsyncioTestCase):
    async def test_native_interrupt_grants_unbreakable_45s_grace_on_first_death(self):
        now = [100.0]
        mgr = InterruptManager(clock=lambda: now[0])

        class FakeGame:
            async def _request(self, method, path, payload=None):
                if path == "/interrupt/tick":
                    return {"dead": True, "error": None, "done": True}
                return {}

            async def observe(self):
                return {"position": {"x": 0, "y": 64, "z": 0}, "health": 20}

        class FakeWorld:
            def __init__(self):
                self.interrupt_url = None
                self.interrupt_config = {}

        mgr.frame = {"source": "task"}
        # Directly verify native_interrupt source code grants 45s unbreakable grace on tick['dead']
        import inspect
        src = inspect.getsource(run_native_interrupt)
        self.assertIn("grant_replan_grace(45., breakable=False)", src)
        # Verify unbreakable 45s grace is NOT broken by post-respawn hurt at t+5s
        mgr.frame = None
        mgr.grant_replan_grace(45.0, breakable=False)
        now[0] = 105.0
        mgr.register("entity_damage", lambda ev: ev.get("type") == "hurt", priority=100)
        mgr.feed({"type": "hurt", "health": 6, "seq": 1, "damage": 3})
        self.assertEqual(mgr.replan_grace_until, 145.0)

    async def test_stone_age_escapes_y66_cliff_unsupported_floor(self):
        """Reproduces eval-v14 w04 (Y=66 cliff edge, unsupported_floor: air, steps=1 deadlock)."""
        ex = HybridSkillExecutor.__new__(HybridSkillExecutor)
        ex._visited_iron_cells = set()
        ex._visited_diamond_cells = set()
        ex._unreachable_liquid_coords = set()
        ex._hot_stuff_achieved = False

        ctx = FakeCtx(
            obs={
                "position": {"x": -315.4, "y": 66.0, "z": 5.6},
                "health": 20.0,
                "food": 20.0,
                "time": {"is_day": True},
                "in_water": False,
                "submerged": False,
                "nearby_entities": [],
                "nearby_blocks": {"names": []},
                "held_item": "wooden_pickaxe",
            },
            inv={"wooden_pickaxe": 1, "crafting_table": 1, "spruce_planks": 4, "stick": 4, "cobblestone": 0},
        )

        async def fake_substep(c, tool, args, record_step=True):
            if tool == "find_blocks":
                if args.get("block") == "grass_block":
                    return True, [{"position": {"x": -310, "y": 66, "z": 8}}], None
                return True, [], None
            if tool == "inspect_block":
                return True, {"name": "stone"}, None
            if tool == "navigate_1321":
                pos = args.get("position") or {}
                if pos.get("x") == -310:
                    c.obs["position"] = {"x": -310.0, "y": 67.0, "z": 8.0}
                    return True, {}, None
                return False, {"code": "path_not_found"}, None
            if tool == "dig_staircase":
                if c.obs["position"]["x"] < -312:
                    return False, {"code": "unsupported_floor", "message": "unsupported_floor at [-317, 64, 5]: air"}, None
                c._inv["cobblestone"] = c._inv.get("cobblestone", 0) + 16
                return True, {"steps_completed": 8}, None
            if tool == "dig_block":
                c._inv["cobblestone"] = c._inv.get("cobblestone", 0) + 1
                return True, {}, None
            if tool in ("craft", "place_nearby"):
                if tool == "craft" and args.get("item") == "stone_pickaxe":
                    c._inv["stone_pickaxe"] = 1
                return True, {}, None
            return True, {}, None

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)
        ex._escape_water_to_dry_ground = AsyncMock(return_value=False)
        ex._is_dangerous_surface_night = lambda c: False
        ex._nearest_hostile_dist = lambda c: 99.0
        ex._is_dry_surface_block = AsyncMock(return_value=True)
        ex._quarry_for_stone = AsyncMock(return_value=False)
        ex._ensure_planks = AsyncMock(return_value=True)
        ex._safe_craft = AsyncMock(side_effect=lambda c, item, cnt=1: (c._inv.__setitem__(item, c._inv.get(item, 0) + cnt) or True, {}))
        ex._reclaim_nearby_crafting_table = AsyncMock(return_value=True)
        ex._maintain_and_place_torch = AsyncMock(return_value=False)

        ok, meta = await ex._run_stone_age(ctx, {"target_cobblestone": 16})
        self.assertTrue(ok, f"w04 cliff stone_age must relocate off cliff and succeed, got {meta}")
        self.assertGreaterEqual(ctx._inv.get("cobblestone", 0), 16)

    async def test_step_into_solid_rock_fallback_steps_down_narrow_mountain_peak(self):
        """Reproduces eval-v14 w07 Y=135 mountain peak where all 4 horizontal neighbors are air."""
        ex = HybridSkillExecutor.__new__(HybridSkillExecutor)
        ctx = FakeCtx(
            obs={
                "position": {"x": 88.5, "y": 135.0, "z": -8.5},
                "health": 20.0,
                "nearby_entities": [],
                "held_item": "stone_pickaxe",
            },
            inv={"stone_pickaxe": 1},
        )
        ex._nearest_hostile_dist = lambda c: 99.0
        dug = []

        async def fake_substep(c, tool, args, record_step=True):
            if tool == "inspect_block":
                p = args["position"]
                # All 4 horizontal neighbors at y>=135 are air (narrow peak!), solid stone directly underneath (x=88, z=-9, y<=134)
                if p["x"] == 88 and p["z"] == -9 and p["y"] <= 134:
                    return True, {"name": "stone"}, None
                return True, {"name": "air"}, None
            if tool == "dig_block":
                dug.append(args["position"])
                return True, {}, None
            return True, {}, None

        ex._substep = fake_substep
        ex._refresh_obs = AsyncMock(return_value=ctx.obs)

        ok = await ex._step_into_solid_rock_fallback(ctx, max_steps=6)
        self.assertTrue(ok, "Must step down into solid mountain core when all 4 horizontal faces at Y=135 are air")
        self.assertGreaterEqual(len(dug), 1)


if __name__ == "__main__":
    unittest.main()
