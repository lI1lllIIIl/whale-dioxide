import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from harness import hybrid_skills as hs
from harness import mine_iron as mi
from harness.runner import HarnessError


class _FakeGame:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    async def execute(self, call, args):
        name = call["function"]["name"]
        self.calls.append((name, dict(args or {})))
        return await self._handler(call, name, dict(args or {}))

    async def observe(self):
        res = await self.execute({"id": "obs", "function": {"name": "observe"}}, {})
        return (res.get("data") or {}).get("result") or {}


def _ok(call, name, result):
    return {"call_id": call["id"], "tool": name, "status": "succeeded", "data": {"result": result}}


def _fail(call, name, code, message="", details=None):
    err = {"code": code, "message": message}
    if details is not None:
        err["details"] = details
    return {"call_id": call["id"], "tool": name, "status": "failed", "error": err}


class MiningSprintFixesTests(unittest.IsolatedAsyncioTestCase):
    async def test_1_ensure_cover_blocks_uses_adjacent_floor_and_does_not_drop_distant_collect(self):
        """When dy=0,1 is open air, _ensure_cover_blocks must dig safe adjacent dy=-1 floor blocks
        and reach COVER_BLOCK_RESERVE >= 24, never breaking distant blocks with collect=False."""
        self.assertGreaterEqual(hs.COVER_BLOCK_RESERVE, 24)
        inv = {"stone_pickaxe": 1, "cobblestone": 0}
        pos = {"x": 10.5, "y": 64.0, "z": 10.5}
        dug_distant_no_collect = []

        async def handler(call, name, args):
            if name == "observe":
                return _ok(call, name, {"position": dict(pos), "inventory": dict(inv), "held_item": "stone_pickaxe", "health": 20, "food": 20, "nearby_entities": []})
            if name == "inspect_block":
                p = args["position"]
                # Open air at y>=64; solid stone floor at y==63; solid dirt below y<=62
                if p["y"] >= 64:
                    return _ok(call, name, {"name": "air"})
                return _ok(call, name, {"name": "stone"})
            if name == "dig_block":
                p = args["position"]
                dist = abs(p["x"] - 10) + abs(p["z"] - 10)
                if dist > 2 and not args.get("collect", True):
                    dug_distant_no_collect.append(p)
                if dist > 2 and args.get("collect", True):
                    return _fail(call, name, "unsafe_route", "far")
                inv["cobblestone"] = inv.get("cobblestone", 0) + 1
                return _ok(call, name, {"dug": "stone"})
            if name == "find_blocks":
                # Return distant stone blocks at distance 6
                return _ok(call, name, [{"position": {"x": 16 + i, "y": 64, "z": 10}} for i in range(6)])
            if name == "equip":
                return _ok(call, name, {})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({"id": "c1"}, {"position": dict(pos), "inventory": dict(inv), "held_item": "stone_pickaxe", "health": 20, "food": 20, "nearby_entities": []}, dict(inv))
        await ex._ensure_cover_blocks(ctx, min_blocks=hs.COVER_BLOCK_RESERVE)
        self.assertGreaterEqual(inv["cobblestone"], 8, "Should dig safe adjacent dy=-1 floor blocks instead of 0!")
        self.assertEqual(dug_distant_no_collect, [], "Must NOT dig distant blocks with collect=False!")

    async def test_2_carve_alcove_prefers_open_tunnel_air_when_pickaxe_broken(self):
        """With 0 pickaxes in a 1x2 stone tunnel, _carve_alcove_and_place must place crafting_table
        in the already-empty tunnel cell behind feet FIRST without bare-handing solid stone."""
        inv = {"crafting_table": 1, "cobblestone": 6}
        pos = {"x": 0.5, "y": 16.0, "z": 0.5}
        dig_calls = []

        async def handler(call, name, args):
            if name == "observe":
                return _ok(call, name, {"position": dict(pos), "inventory": dict(inv), "held_item": None, "health": 20, "food": 20})
            if name == "inspect_block":
                p = args["position"]
                # (1,16,0) and (1,17,0) are solid stone wall; (-1,16,0) and (-1,17,0) are empty tunnel behind feet; y=15 is solid stone floor
                if p["y"] == 15:
                    return _ok(call, name, {"name": "stone"})
                if (p["x"], p["z"]) == (-1, 0) and p["y"] in (16, 17):
                    return _ok(call, name, {"name": "air"})
                return _ok(call, name, {"name": "stone"})
            if name == "dig_block":
                dig_calls.append(args["position"])
                return _ok(call, name, {"dug": "stone"})
            if name == "place_block":
                inv["crafting_table"] = 0
                return _ok(call, name, {"placed": "crafting_table"})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({"id": "c2"}, {"position": dict(pos), "inventory": dict(inv), "held_item": None, "health": 20, "food": 20, "nearby_entities": []}, dict(inv))
        ok, res = await ex._carve_alcove_and_place(ctx, "crafting_table")
        self.assertTrue(ok)
        self.assertEqual(dig_calls, [], "Should place in open tunnel air cell FIRST instead of bare-handing solid stone!")

    async def test_3_smelt_iron_refills_cover_and_crafts_second_stone_pick_before_mine_iron(self):
        """Entering skill_smelt_iron_gear with 1 stone_pickaxe & 0 cobble (right after stone_age),
        executor must gather stone cover blocks FIRST and craft a 2nd backup stone_pickaxe BEFORE mine_iron."""
        inv = {"stone_pickaxe": 1, "oak_planks": 12, "stick": 4, "crafting_table": 1, "furnace": 1, "coal": 4}
        pos = {"x": 0.5, "y": 64.0, "z": 0.5}
        seen_picks_at_mine_iron = []

        async def handler(call, name, args):
            if name == "observe":
                return _ok(call, name, {"position": dict(pos), "inventory": dict(inv), "held_item": "stone_pickaxe", "health": 20, "food": 20, "nearby_entities": []})
            if name == "find_blocks":
                if args.get("block") == "crafting_table":
                    return _ok(call, name, [{"position": {"x": 1, "y": 64, "z": 0}}])
                if args.get("block") in ("furnace",):
                    return _ok(call, name, [{"position": {"x": 2, "y": 64, "z": 0}}])
                return _ok(call, name, [])
            if name == "inspect_block":
                p = args["position"]
                return _ok(call, name, {"name": "stone" if p["y"] <= 63 else "air"})
            if name == "dig_block":
                inv["cobblestone"] = inv.get("cobblestone", 0) + 2
                return _ok(call, name, {"dug": "stone"})
            if name == "craft":
                it = args["item"]
                cnt = int(args.get("count", 1))
                if it == "stone_pickaxe" and inv.get("cobblestone", 0) >= 3 * cnt and inv.get("stick", 0) >= 2 * cnt:
                    inv["cobblestone"] -= 3 * cnt
                    inv["stick"] -= 2 * cnt
                    inv["stone_pickaxe"] = inv.get("stone_pickaxe", 0) + cnt
                    return _ok(call, name, {"inventory": dict(inv)})
                if it == "iron_pickaxe" and inv.get("iron_ingot", 0) >= 3 and inv.get("stick", 0) >= 2:
                    inv["iron_ingot"] -= 3
                    inv["stick"] -= 2
                    inv["iron_pickaxe"] = inv.get("iron_pickaxe", 0) + 1
                    return _ok(call, name, {"inventory": dict(inv)})
                if it == "crafting_table" and inv.get("oak_planks", 0) >= 4:
                    inv["oak_planks"] -= 4
                    inv["crafting_table"] = inv.get("crafting_table", 0) + 1
                    return _ok(call, name, {"inventory": dict(inv)})
                return _ok(call, name, {"inventory": dict(inv)})
            if name == "mine_iron":
                seen_picks_at_mine_iron.append(inv.get("stone_pickaxe", 0))
                inv["raw_iron"] = inv.get("raw_iron", 0) + 9
                return _ok(call, name, {"raw_iron_mined": 9, "steps_completed": 10})
            if name == "smelt":
                c = int(args.get("count", 1))
                inv["raw_iron"] = max(0, inv.get("raw_iron", 0) - c)
                inv["iron_ingot"] = inv.get("iron_ingot", 0) + c
                return _ok(call, name, {"smelted": c})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({"id": "c3"}, {"position": dict(pos), "inventory": dict(inv), "held_item": "stone_pickaxe", "health": 20, "food": 20, "nearby_entities": []}, dict(inv))
        await ex._run_smelt_iron_gear(ctx, {"target_ingots": 9})
        self.assertTrue(seen_picks_at_mine_iron, "mine_iron should have been called")
        self.assertGreaterEqual(seen_picks_at_mine_iron[0], 2, f"Expected >=2 stone_pickaxes before mine_iron, got {seen_picks_at_mine_iron}")

    async def test_4_need_pickaxe_mid_mine_escapes_to_smelt_when_craft_fails_with_raw_iron(self):
        """If stone_pickaxe breaks mid-mining with raw_iron=4 and crafting_table placement fails,
        smelt_iron_gear must immediately break to smelt and craft iron_pickaxe instead of relocating pickaxeless."""
        inv = {"stone_pickaxe": 1, "cobblestone": 30, "oak_planks": 4, "stick": 4, "furnace": 1, "coal": 4, "crafting_table": 0}
        pos = {"x": 0.5, "y": 16.0, "z": 0.5}
        nav_calls = []

        async def handler(call, name, args):
            if name == "observe":
                return _ok(call, name, {"position": dict(pos), "inventory": dict(inv), "held_item": None, "health": 20, "food": 20, "nearby_entities": []})
            if name == "mine_iron":
                inv["stone_pickaxe"] = 0
                inv["raw_iron"] = 4
                return _fail(call, name, "need_pickaxe", "stone pick broke")
            if name == "craft":
                if args["item"] == "stone_pickaxe":
                    return _fail(call, name, "need_crafting_table", "no table")
                if args["item"] == "crafting_table":
                    return _fail(call, name, "no_support", "cannot craft")
                if args["item"] == "iron_pickaxe" and inv.get("iron_ingot", 0) >= 3:
                    inv["iron_ingot"] -= 3
                    inv["iron_pickaxe"] = 1
                    return _ok(call, name, {"inventory": dict(inv)})
                return _fail(call, name, "failed", "cannot craft")
            if name == "place_nearby":
                if args.get("item") == "furnace":
                    return _ok(call, name, {"position": {"x": 1, "y": 16, "z": 0}})
                return _fail(call, name, "no_support", "blocked")
            if name == "find_blocks":
                if args.get("block") == "furnace":
                    return _ok(call, name, [{"position": {"x": 1, "y": 16, "z": 0}}])
                return _ok(call, name, [])
            if name == "smelt":
                c = int(args.get("count", 1))
                inv["raw_iron"] = max(0, inv.get("raw_iron", 0) - c)
                inv["iron_ingot"] = inv.get("iron_ingot", 0) + c
                return _ok(call, name, {"smelted": c})
            if name in ("navigate", "navigate_1321"):
                nav_calls.append(args)
                return _ok(call, name, {"position": dict(pos)})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({"id": "c4"}, {"position": dict(pos), "inventory": dict(inv), "held_item": "stone_pickaxe", "health": 20, "food": 20, "nearby_entities": []}, dict(inv))
        await ex._run_smelt_iron_gear(ctx, {"target_ingots": 9})
        self.assertGreaterEqual(inv.get("iron_ingot", 0) + inv.get("iron_pickaxe", 0) * 3, 3, "Must smelt carried raw_iron after pickaxe craft failure!")
        self.assertEqual(nav_calls, [], "Must NOT waste time relocating with 0 pickaxes!")

    async def test_5_collect_dry_ore_stops_or_repairs_when_stone_pickaxe_breaks(self):
        """_collect_dry_ore must refresh pickaxe every iteration and never bare-hand mine iron_ore."""
        inv = {"stone_pickaxe": 1, "cobblestone": 0}
        pos = {"x": 0.5, "y": 64.0, "z": 0.5}
        digs = []

        async def handler(call, name, args):
            if name == "observe":
                held = "stone_pickaxe" if inv.get("stone_pickaxe", 0) > 0 else None
                return _ok(call, name, {"position": dict(pos), "inventory": dict(inv), "held_item": held, "health": 20, "food": 20, "nearby_entities": []})
            if name == "find_blocks":
                return _ok(call, name, [{"position": {"x": 2, "y": 64, "z": 0}}, {"position": {"x": 3, "y": 64, "z": 0}}])
            if name == "inspect_block":
                return _ok(call, name, {"name": "stone"})
            if name == "dig_block":
                digs.append((args["position"], inv.get("stone_pickaxe", 0)))
                inv["stone_pickaxe"] = 0  # Pick breaks on ore #1!
                inv["raw_iron"] = inv.get("raw_iron", 0) + 1
                return _ok(call, name, {"dug": "iron_ore"})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({"id": "c5"}, {"position": dict(pos), "inventory": dict(inv), "held_item": "stone_pickaxe", "health": 20, "food": 20, "nearby_entities": []}, dict(inv))
        await ex._collect_dry_ore(ctx, ("iron_ore",), 14, lambda: 4, surface=True)
        self.assertEqual(len(digs), 1, f"Must NOT bare-hand mine 2nd iron_ore after pickaxe broke! digs={digs}")

    async def test_6_mine_iron_y_aware_scan_and_no_building_blocks_fast_exit(self):
        """scan_face skips deepslate_iron_ore at Y>=24, and mine_iron re-raises no_building_blocks immediately."""
        searched_types = []

        class _ScanGame:
            async def _post(self, path, **kw):
                if path == "/find_blocks":
                    searched_types.extend(kw.get("types") or [])
                    return {"blocks": []}
                return {}

        await mi.scan_face(_ScanGame(), (0, 48, 0))
        self.assertIn("iron_ore", searched_types)
        self.assertNotIn("deepslate_iron_ore", searched_types, "Should skip impossible deepslate_iron_ore at Y=48!")

        # Test no_building_blocks fast exit without horizontal bypass
        cut_calls = []

        async def fake_cut(game, direction, descending, n, **kw):
            cut_calls.append(descending)
            e = HarnessError("route_blocked", "All four headings are blocked")
            e.details = {"attempts": [{"direction": d, "reason": "no_building_blocks"} for d in ("north", "east", "south", "west")]}
            raise e

        orig_cut = mi.cut_section
        orig_feet = mi.feet
        orig_eq = mi.equip_pick
        orig_scan = mi.scan_face
        try:
            mi.cut_section = fake_cut
            mi.feet = AsyncMock(return_value=(0, 48, 0))
            mi.equip_pick = AsyncMock(return_value="stone_pickaxe")
            mi.scan_face = AsyncMock(return_value=[])
            with self.assertRaises(HarnessError) as cm:
                await mi.mine_iron(_ScanGame(), {"target_y": 16, "count": 8, "max_steps": 32})
            self.assertEqual(cm.exception.code, "route_blocked")
            self.assertEqual(cut_calls, [True], f"Should NOT waste horizontal bypass on no_building_blocks! calls={cut_calls}")
        finally:
            mi.cut_section = orig_cut
            mi.feet = orig_feet
            mi.equip_pick = orig_eq
            mi.scan_face = orig_scan

    def test_7_run_v11_eval_root_is_dynamic_worktree(self):
        """scripts/run_v11_eval.py must resolve ROOT from __file__, not hardcoded /workspace/aimc-v9."""
        src = Path(__file__).resolve().parents[1].joinpath("scripts/run_v11_eval.py").read_text(encoding="utf-8")
        self.assertNotIn("ROOT = Path('/workspace/aimc-v9')", src)
        self.assertIn("Path(__file__).resolve().parents[1]", src)


    async def test_8_dirt_reserve_does_not_skip_real_stone_for_spare_pick(self):
        """Even with dirt=30 (>= COVER_BLOCK_RESERVE), min_stone=3 must dig real stone, not dirt."""
        inv = {"stone_pickaxe": 1, "dirt": 30, "cobblestone": 0}
        pos = {"x": 0.5, "y": 64.0, "z": 0.5}
        dug_names = []

        async def handler(call, name, args):
            if name == "observe":
                return _ok(call, name, {"position": dict(pos), "inventory": dict(inv), "held_item": "stone_pickaxe", "health": 20, "food": 20, "nearby_entities": []})
            if name == "inspect_block":
                p = args["position"]
                if p["y"] >= 64:
                    return _ok(call, name, {"name": "dirt" if p["x"] > 0 else "air"})
                return _ok(call, name, {"name": "stone"})
            if name == "dig_block":
                p = args["position"]
                b = "dirt" if p["y"] >= 64 else "stone"
                dug_names.append(b)
                if b == "stone":
                    inv["cobblestone"] += 1
                else:
                    inv["dirt"] += 1
                return _ok(call, name, {"dug": b})
            return _ok(call, name, {})

        game = _FakeGame(handler)
        ex = hs.HybridSkillExecutor(game, base_execute=game.execute)
        ctx = hs._SkillContext({"id": "c8"}, {"position": dict(pos), "inventory": dict(inv), "held_item": "stone_pickaxe", "health": 20, "food": 20, "nearby_entities": []}, dict(inv))
        ok = await ex._ensure_cover_blocks(ctx, min_blocks=hs.COVER_BLOCK_RESERVE, min_stone=3)
        self.assertTrue(ok)
        self.assertGreaterEqual(inv["cobblestone"], 3)
        self.assertNotIn("dirt", dug_names)

if __name__ == "__main__":
    unittest.main()
