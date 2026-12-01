import ast
import glob
import os
import unittest

from harness.nether_portal import NetherPortalBuilder


class FakeCtx:
    def __init__(self, obs, inv=None):
        self.obs = obs
        self._inv = dict(inv or {})

    def inventory(self):
        return self._inv


class FakeEx:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.moves = []

    async def _substep(self, ctx, tool, args, record_step=True):
        self.calls.append((tool, dict(args)))
        return await self.handler(ctx, tool, args)

    async def _refresh_obs(self, ctx):
        return ctx.obs

    async def _stepwise_move(self, ctx, target, max_hop=10.0, arrival_dist=2.5):
        self.moves.append(dict(target))
        if 'x' in target:
            ctx.obs['position']['x'] = float(target['x'])
        if 'y' in target:
            ctx.obs['position']['y'] = float(target['y'])
        if 'z' in target:
            ctx.obs['position']['z'] = float(target['z'])
        return True


class TestV1313PortalFixes(unittest.IsolatedAsyncioTestCase):
    def test_no_find_blocks_limit_exceeds_schema_max_40(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for path in glob.glob(os.path.join(repo_root, "harness", "*.py")):
            with open(path, "r", encoding="utf-8") as _f:
                src = _f.read()
            tree = ast.parse(src, filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Dict):
                    kv = {}
                    for k, v in zip(node.keys, node.values):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            kv[k.value] = v
                    if "block" in kv and "radius" in kv and "limit" in kv:
                        lim = kv["limit"]
                        if isinstance(lim, ast.Constant) and isinstance(lim.value, int):
                            self.assertLessEqual(
                                lim.value,
                                40,
                                f"{os.path.basename(path)}:{node.lineno} passes find_blocks limit={lim.value} > 40",
                            )

    async def test_find_lava_relocates_off_tree_canopy_leaves(self):
        ctx = FakeCtx(obs={"position": {"x": -6.5, "y": 90.0, "z": -3.5}})

        async def handler(c, tool, args):
            pos = c.obs["position"]
            if tool == "find_blocks":
                if args.get("block") == "lava":
                    self.assertLessEqual(args.get("limit", 0), 40)
                    if pos["y"] <= -48:
                        return True, [{"position": {"x": 10, "y": -54, "z": 10}, "properties": {"level": 0}}], None
                    return True, [], None
                if args.get("block") == "grass_block":
                    return True, [{"position": {"x": 2, "y": 72, "z": 4}}], None
            if tool == "inspect_block":
                return True, {"name": "air"}, None
            if tool == "dig_staircase":
                if pos["y"] >= 88:
                    return False, {"code": "unsupported_floor", "message": "unsupported_floor at [-8, 88, -4]: dark_oak_leaves"}, None
                pos["y"] -= 8.0
                return True, {}, None
            return True, {}, None

        ex = FakeEx(handler)
        builder = NetherPortalBuilder(ex, ctx)
        lava = await builder._find_lava_pool(max_segments=8)
        self.assertTrue(lava, "Should relocate off dark_oak_leaves and descend all the way to Y=-54 lava")
        self.assertLessEqual(ctx.obs["position"]["y"], -48.0)
        self.assertTrue(ex.moves, "Should have relocated off tree canopy onto grass_block")

    async def test_find_lava_escapes_underground_water_aquifer(self):
        ctx = FakeCtx(obs={"position": {"x": -106.5, "y": 56.0, "z": -83.5}})
        escaped = {"done": False}

        async def handler(c, tool, args):
            pos = c.obs["position"]
            if tool == "find_blocks":
                if args.get("block") == "lava":
                    if pos["y"] <= -48:
                        return True, [{"position": {"x": -90, "y": -54, "z": -80}, "properties": {"level": 0}}], None
                    return True, [], None
            if tool == "dig_staircase":
                if not escaped["done"]:
                    return False, {"code": "unsupported_floor", "message": "unsupported_floor at [-107, 55, -83]: water"}, None
                pos["y"] -= 8.0
                return True, {}, None
            if tool == "dig_tunnel":
                escaped["done"] = True
                pos["x"] += 8.0
                return True, {}, None
            return True, {}, None

        ex = FakeEx(handler)
        builder = NetherPortalBuilder(ex, ctx)
        lava = await builder._find_lava_pool(max_segments=8)
        self.assertTrue(lava, "Should tunnel out of underground water aquifer and reach Y=-54 lava")
        self.assertTrue(escaped["done"])
        self.assertLessEqual(ctx.obs["position"]["y"], -48.0)


    async def test_select_lava_casting_bank_ray_marches_submerged_lava_sea_to_shoreline(self):
        # Player at (10, -54, 0), submerged interior lava cell at (-10, -58, 0) in a sea covering x in [-20..-6], y in [-58..-55], solid deepslate at x >= -5!
        ctx = FakeCtx(obs={"position": {"x": 10.0, "y": -54.0, "z": 0.0}})

        async def handler(c, tool, args):
            if tool == "inspect_block":
                p = args["position"]
                x, y, z = int(p["x"]), int(p["y"]), int(p["z"])
                if -20 <= x <= -6 and -58 <= y <= -55:
                    return True, {"name": "lava"}, None
                if -20 <= x <= -6 and y >= -54:
                    return True, {"name": "air"}, None
                return True, {"name": "deepslate"}, None
            return True, {}, None

        ex = FakeEx(handler)
        builder = NetherPortalBuilder(ex, ctx)
        lava = [{"position": {"x": -10, "y": -58, "z": 0}, "properties": {"level": 0}}]
        bank = await builder._select_lava_casting_bank(lava)
        self.assertIsNotNone(bank, "Must climb to Y=-55 surface and ray-march east to solid deepslate shoreline at x=-5")
        self.assertEqual(bank["lava"], (-6, -55, 0))
        self.assertEqual(bank["bank"], (-5, -55, 0))
        self.assertEqual(bank["stand"], (-4, -54, 0))
        self.assertTrue(bank.get("tunnel_to_stand"))


    async def test_select_lava_casting_bank_accepts_deepslate_capped_deep_lava(self):
        # Reproduces w04 Y=-55 lava pocket covered by solid deepslate roof at Y=-54
        ctx = FakeCtx(obs={"position": {"x": -163.0, "y": -53.0, "z": -143.0}})

        async def handler(c, tool, args):
            if tool == "inspect_block":
                p = args["position"]
                x, y, z = int(p["x"]), int(p["y"]), int(p["z"])
                if x == -184 and y in (-56, -55) and z == -143:
                    return True, {"name": "lava"}, None
                return True, {"name": "deepslate"}, None
            return True, {}, None

        ex = FakeEx(handler)
        builder = NetherPortalBuilder(ex, ctx)
        lava = [{"position": {"x": -184, "y": -55, "z": -143}, "properties": {"level": 0}}]
        bank = await builder._select_lava_casting_bank(lava)
        self.assertIsNotNone(bank, "Must accept deepslate-capped Y=-55 lava pocket via Tier-4 carve")
        self.assertTrue(bank.get("capped_lava"))
        self.assertIn((-184, -54, -143), bank.get("carve", []))


    def test_no_dig_tunnel_or_staircase_exceeds_schema_steps(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for path in glob.glob(os.path.join(repo_root, "harness", "*.py")):
            with open(path, "r", encoding="utf-8") as _f:
                src = _f.read()
            tree = ast.parse(src, filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and len(node.args) >= 3:
                    tname = node.args[1]
                    targs = node.args[2]
                    if isinstance(tname, ast.Constant) and tname.value in ("dig_tunnel", "dig_staircase") and isinstance(targs, ast.Dict):
                        max_s = 4 if tname.value == "dig_tunnel" else 8
                        for k, v in zip(targs.keys, targs.values):
                            if isinstance(k, ast.Constant) and k.value == "steps" and isinstance(v, ast.Constant) and isinstance(v.value, int):
                                self.assertLessEqual(
                                    v.value, max_s,
                                    f"{os.path.basename(path)}:{node.lineno} passes {tname.value} steps={v.value} > {max_s}",
                                )


if __name__ == "__main__":
    unittest.main()
