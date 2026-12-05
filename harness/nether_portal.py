"""Deterministic survival Nether Portal builder (flint_and_steel + water-cast obsidian + 4x5 frame + light + enter).

Designed to run inside HybridSkillExecutor as the composite skill `skill_build_nether_portal`.
Uses only standard GameClient / HybridSkillExecutor substeps so every block interaction is
recorded cleanly in events.jsonl and remains cancellable by the interrupt manager.
"""
from __future__ import annotations

import asyncio
import math
import time

AIR_BLOCKS = frozenset(('air', 'cave_air', 'void_air'))
LIQUID_BLOCKS = frozenset(('lava', 'water'))
NON_SOLID_BLOCKS = AIR_BLOCKS | LIQUID_BLOCKS | frozenset((
    'short_grass', 'tall_grass', 'fern', 'large_fern', 'dead_bush', 'snow',
    'torch', 'wall_torch', 'soul_torch', 'redstone_torch', 'fire', 'soul_fire',
    'nether_portal', 'vine', 'glow_lichen', 'seagrass', 'tall_seagrass', 'kelp',
    'pointed_dripstone', 'small_amethyst_bud', 'medium_amethyst_bud', 'large_amethyst_bud',
    'amethyst_cluster', 'sculk_vein', 'moss_carpet', 'hanging_roots', 'spore_blossom',
    'cave_vines', 'cave_vines_plant', 'rail', 'powered_rail', 'detector_rail', 'activator_rail',
    'cobweb', 'lever', 'redstone_wire', 'big_dripleaf', 'small_dripleaf', 'lily_pad',
    'sugar_cane', 'bamboo', 'cactus', 'chain', 'iron_bars', 'ladder', 'scaffolding',
    'chest', 'trapped_chest', 'ender_chest', 'lantern', 'soul_lantern',
))
WATERLOGGABLE_BANK_SUFFIXES = (
    '_slab', '_stairs', '_fence', '_fence_gate', '_wall', '_trapdoor', '_door',
    '_sign', '_button', '_pressure_plate', '_pane', '_carpet', '_sapling',
    '_mushroom', '_coral', '_coral_fan',
)


def _is_non_solid_bank(name: str) -> bool:
    clean = str(name or '').removeprefix('minecraft:')
    return clean in NON_SOLID_BLOCKS or clean.endswith(WATERLOGGABLE_BANK_SUFFIXES)
UNDIGGABLE_BLOCKS = frozenset(('bedrock', 'barrier', 'end_portal_frame', 'command_block', 'reinforced_deepslate'))
FALLING_BLOCKS = frozenset(('gravel', 'sand', 'red_sand'))
SCAFFOLD_ITEMS = (
    'cobblestone', 'cobbled_deepslate', 'netherrack', 'stone', 'deepslate',
    'dirt', 'tuff', 'andesite', 'diorite', 'granite', 'oak_planks', 'spruce_planks',
    'birch_planks', 'jungle_planks', 'acacia_planks', 'dark_oak_planks',
)
FLAMMABLE_WOOD_ITEMS = (
    'oak_planks', 'spruce_planks', 'birch_planks', 'jungle_planks', 'acacia_planks',
    'dark_oak_planks', 'mangrove_planks', 'cherry_planks', 'bamboo_planks',
    'oak_log', 'spruce_log', 'birch_log', 'jungle_log', 'acacia_log', 'dark_oak_log',
    'crafting_table',
)
CARDINAL_2D = ((1, 0), (-1, 0), (0, 1), (0, -1))
CARDINAL_HEADINGS = ('north', 'east', 'south', 'west')
HEADING_DELTA = {
    'north': (0, -1),
    'south': (0, 1),
    'east': (1, 0),
    'west': (-1, 0),
}
FACE_FROM_DELTA = {
    (0, 1, 0): 'up',
    (0, -1, 0): 'down',
    (1, 0, 0): 'east',
    (-1, 0, 0): 'west',
    (0, 0, 1): 'south',
    (0, 0, -1): 'north',
}


def _pt(x: int, y: int, z: int) -> dict[str, int]:
    return {'x': int(x), 'y': int(y), 'z': int(z)}


def _add(p: tuple[int, int, int], d: tuple[int, int, int], scale: int = 1) -> tuple[int, int, int]:
    return (p[0] + d[0] * scale, p[1] + d[1] * scale, p[2] + d[2] * scale)


def _dist3(a: dict, b: tuple[int, int, int] | dict) -> float:
    bx, by, bz = (b['x'], b['y'], b['z']) if isinstance(b, dict) else b
    return math.sqrt(
        (float(a.get('x', 0)) - float(bx)) ** 2
        + (float(a.get('y', 0)) - float(by)) ** 2
        + (float(a.get('z', 0)) - float(bz)) ** 2
    )


def _in_nether(obs: dict) -> bool:
    dim = str((obs or {}).get('dimension') or '').lower()
    return 'nether' in dim


def _first_scaffold_item(inv: dict) -> str | None:
    for item in SCAFFOLD_ITEMS:
        if int(inv.get(item, 0)) > 0:
            return item
    return None


def _first_flammable_wood(inv: dict) -> str | None:
    for item in FLAMMABLE_WOOD_ITEMS:
        if int(inv.get(item, 0)) > 0:
            return item
    return None


def _is_liquid_source(entry: dict) -> bool:
    props = entry.get('properties') or {}
    lvl = props.get('level')
    return lvl is None or str(lvl) == '0'


def compute_portal_layout(
    origin: tuple[int, int, int],
    u: tuple[int, int, int],
    v: tuple[int, int, int],
) -> dict[str, list[tuple[int, int, int]] | tuple[int, int, int]]:
    """Compute exact 4x5 cornerless Nether Portal geometry with bottom obsidian flush in floor_y.

    Layout in (u, y) plane (bottom embedded at floor_y so bot walks straight in at floor_y + 1):
      y = floor_y + 4:  [SCAFFOLD] [OBS] [OBS] [ - ]
      y = floor_y + 3:  [OBS]      [AIR] [AIR] [OBS]
      y = floor_y + 2:  [OBS]      [AIR] [AIR] [OBS]
      y = floor_y + 1:  [OBS]      [AIR] [AIR] [OBS]
      y = floor_y + 0:  [CORNER]   [OBS] [OBS] [CORNER]
                         u=0        u=1   u=2   u=3
    """
    up = (0, 1, 0)
    bottom = [_add(origin, u, 1), _add(origin, u, 2)]
    bottom_corners = [_add(origin, u, 0), _add(origin, u, 3)]
    bottom_support = [_add(p, up, -1) for p in (*bottom_corners, *bottom)]
    left = [_add(_add(origin, u, 0), up, k) for k in (1, 2, 3)]
    right = [_add(_add(origin, u, 3), up, k) for k in (1, 2, 3)]
    top_scaffold = _add(_add(origin, u, 0), up, 4)
    top_right_scaffold = _add(_add(origin, u, 3), up, 4)
    top_corners = [top_scaffold, top_right_scaffold]
    top = [_add(_add(origin, u, 1), up, 4), _add(_add(origin, u, 2), up, 4)]
    interior = [_add(_add(origin, u, i), up, k) for i in (1, 2) for k in (1, 2, 3)]
    stand_floor = [_add(_add(origin, u, i), v, 1) for i in (1, 2)]
    stand_cells = [_add(p, up, 1) for p in stand_floor]
    stand_head = [_add(p, up, 2) for p in stand_floor]
    stand_clear = [_add(p, up, 3) for p in stand_floor]
    obsidian_cells = [*bottom, *left, *right, *top]
    return {
        'origin': origin,
        'u': u,
        'v': v,
        'bottom': bottom,
        'bottom_corners': bottom_corners,
        'bottom_support': bottom_support,
        'left': left,
        'right': right,
        'top_scaffold': top_scaffold,
        'top_right_scaffold': top_right_scaffold,
        'top_corners': top_corners,
        'top': top,
        'interior': interior,
        'stand_floor': stand_floor,
        'stand_cells': stand_cells,
        'stand_head': stand_head,
        'stand_clear': stand_clear,
        'obsidian_cells': obsidian_cells,
    }


class NetherPortalBuilder:
    """Bounded, liquid-safe Nether Portal workflow running over HybridSkillExecutor."""

    def __init__(self, executor, ctx):
        self.ex = executor
        self.ctx = ctx
        self._dry_origin_before_water: tuple[int, int, int] | None = None

    async def _has_solid_ceiling(self, max_h: int = 8) -> bool:
        """Return True if solid terrain blocks exist overhead (still inside a hill/mountain, not open sky)."""
        if not hasattr(self.ex, '_substep'):
            return False
        cur = self.ctx.obs.get('position') or {}
        if not isinstance(cur, dict) or 'x' not in cur:
            return False
        fx = math.floor(float(cur['x']))
        fy = math.floor(float(cur.get('y', 64)))
        fz = math.floor(float(cur['z']))
        for dy in range(2, max_h + 1):
            b = await self._inspect((fx, fy + dy, fz))
            if not b or b in AIR_BLOCKS or b in NON_SOLID_BLOCKS:
                continue
            if 'leaves' in b or 'log' in b or 'water' in b or 'ice' in b or 'vine' in b:
                continue
            return True
        return False

    async def _ensure_disposable_dig_pickaxe(self) -> None:
        """Auto-craft a stone_pickaxe when only diamond/netherite pickaxe remains, preserving diamond durability for obsidian."""
        if not (hasattr(self.ex, '_ensure_crafting_table') and hasattr(self.ex, '_safe_craft')):
            return
        inv = self.ctx.inventory()
        held = self.ctx.obs.get('held_item')
        if any(int(inv.get(p, 0)) > 0 or held == p for p in ('iron_pickaxe', 'stone_pickaxe')):
            return
        if not any(int(inv.get(p, 0)) > 0 or held == p for p in ('diamond_pickaxe', 'netherite_pickaxe')):
            return
        stone_cnt = (
            int(inv.get('cobblestone', 0))
            + int(inv.get('cobbled_deepslate', 0))
            + int(inv.get('blackstone', 0))
        )
        if stone_cnt < 3 or int(inv.get('crafting_table', 0)) <= 0:
            return
        obs = self.ctx.obs or {}
        if obs.get('in_water') or obs.get('submerged') or obs.get('in_lava'):
            return
        h_d, _, _ = self._nearest_same_level_hostile(max_dist=12.0)
        if h_d <= 12.0:
            return
        cur = obs.get('position') or {}
        fail_pos = getattr(self.ex, '_stone_pick_craft_fail_pos', None)
        if isinstance(fail_pos, dict) and isinstance(cur, dict) and 'x' in cur and _dist3(cur, fail_pos) < 3.0:
            return
        if int(inv.get('stick', 0)) < 2:
            wood_avail = sum(
                int(cnt) * (4 if name.endswith('_log') or name.endswith('_stem') else 1)
                for name, cnt in inv.items()
                if name.endswith('_planks') or name.endswith('_log') or name.endswith('_stem')
            )
            if wood_avail < 2:
                return
            if hasattr(self.ex, '_ensure_planks'):
                await self.ex._ensure_planks(self.ctx, 2)
            await self.ex._safe_craft(self.ctx, 'stick', 4)
            await self.ex._refresh_obs(self.ctx)
            if int(self.ctx.inventory().get('stick', 0)) < 2:
                self.ex._stone_pick_craft_fail_pos = dict(cur) if isinstance(cur, dict) else None
                return
        table_ok = await self.ex._ensure_crafting_table(self.ctx)
        if not table_ok:
            self.ex._stone_pick_craft_fail_pos = dict(cur) if isinstance(cur, dict) else None
            return
        try:
            await self.ex._safe_craft(self.ctx, 'stone_pickaxe', 1)
            await self.ex._refresh_obs(self.ctx)
        finally:
            if hasattr(self.ex, '_reclaim_nearby_crafting_table'):
                await self.ex._reclaim_nearby_crafting_table(self.ctx)
        if int(self.ctx.inventory().get('stone_pickaxe', 0)) > 0:
            self.ex._stone_pick_craft_fail_pos = None
        else:
            self.ex._stone_pick_craft_fail_pos = dict(cur) if isinstance(cur, dict) else None

    def _tunnel_dig_tool(self) -> str | None:
        inv = self.ctx.inventory()
        held = self.ctx.obs.get('held_item')
        has_dpick = any(int(inv.get(p, 0)) > 0 or held == p for p in ('diamond_pickaxe', 'netherite_pickaxe'))
        # ONLY use iron_pickaxe for tunneling AFTER owning diamond_pickaxe; before that, preserve iron_pickaxe for diamond ore!
        order = (
            ('iron_pickaxe', 'stone_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe')
            if has_dpick
            else ('stone_pickaxe', 'iron_pickaxe')
        )
        for pick in order:
            if int(inv.get(pick, 0)) > 0 or held == pick:
                return pick
        return None

    def _dig_tool_for(self, block_name: str | None) -> str | None:
        clean = str(block_name or '').removeprefix('minecraft:')
        if clean == 'obsidian':
            inv = self.ctx.inventory()
            held = self.ctx.obs.get('held_item')
            for pick in ('netherite_pickaxe', 'diamond_pickaxe'):
                if int(inv.get(pick, 0)) > 0 or held == pick:
                    return pick
            return 'diamond_pickaxe'
        if (
            clean in FALLING_BLOCKS
            or clean in ('dirt', 'grass_block', 'podzol', 'coarse_dirt', 'rooted_dirt', 'snow', 'snow_block', 'clay', 'mud')
            or 'leaves' in clean
        ):
            return 'hand'
        return self._tunnel_dig_tool()

    def _with_dig_tool(
        self, payload: dict, block_name: str | None = None, *, tunnel: bool = False, protected: bool = False,
    ) -> dict:
        out = dict(payload)
        tool = self._tunnel_dig_tool() if tunnel else self._dig_tool_for(block_name)
        if tool:
            out['tool'] = tool
        if protected and _first_scaffold_item(self.ctx.inventory()) is not None:
            out['protected'] = True
        return out

    async def _inspect(self, pos: tuple[int, int, int], *, allow_occluded: bool = False) -> str:
        section_cache = getattr(self.ex, '_section_cache', None)
        if section_cache is not None:
            cached = await section_cache.block_at(pos[0], pos[1], pos[2])
            if cached is not None and (cached != 'occluded' or allow_occluded):
                return cached
        ok, res, _ = await self.ex._substep(self.ctx, 'inspect_block', {'position': _pt(*pos)}, record_step=False)
        if ok and isinstance(res, dict):
            return str(res.get('name') or 'air')
        return 'unknown'

    async def _is_safe_to_dig(self, pos: tuple[int, int, int], *, allow_water_above: bool = False) -> bool:
        """Check block itself is diggable and no immediate liquid would flood the cut."""
        name = await self._inspect(pos)
        if name in AIR_BLOCKS or name in LIQUID_BLOCKS or name in UNDIGGABLE_BLOCKS or name == 'unknown':
            return False
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0)):
            if allow_water_above and (dx, dy, dz) == (0, 1, 0):
                continue
            nb = await self._inspect((pos[0] + dx, pos[1] + dy, pos[2] + dz), allow_occluded=True)
            if nb in LIQUID_BLOCKS:
                return False
        return True

    def _is_underfoot_block(self, pos: tuple[int, int, int]) -> bool:
        """Wave-44 (#2) pure-geometry check: True if `pos` supports the player's foot AABB (true overlap >= 0.01 blocks; half-block 0.5 + half-width 0.3 - 0.01 = 0.79)."""
        cur = self.ctx.obs.get('position') or {}
        if not isinstance(cur, dict) or 'x' not in cur or 'z' not in cur:
            return False
        px = float(cur['x'])
        py = float(cur.get('y', 0.0))
        pz = float(cur['z'])
        if pos[1] != math.floor(py) - 1:
            return False
        return abs(px - (pos[0] + 0.5)) < 0.79 and abs(pz - (pos[2] + 0.5)) < 0.79

    async def _place_at(self, item: str, target: tuple[int, int, int], ref: tuple[int, int, int] | None = None) -> bool:
        """Place `item` at exact coordinate `target` by choosing an existing solid neighbor face."""
        cur = await self._inspect(target)
        if cur == item:
            return True
        if cur not in AIR_BLOCKS and cur not in NON_SOLID_BLOCKS:
            return False

        candidates: list[tuple[tuple[int, int, int], str]] = []
        if ref is not None:
            delta = (target[0] - ref[0], target[1] - ref[1], target[2] - ref[2])
            face = FACE_FROM_DELTA.get(delta)
            if face:
                candidates.append((ref, face))
        for delta, face in (
            ((0, 1, 0), 'up'),
            ((1, 0, 0), 'east'),
            ((-1, 0, 0), 'west'),
            ((0, 0, 1), 'south'),
            ((0, 0, -1), 'north'),
            ((0, -1, 0), 'down'),
        ):
            rpos = (target[0] - delta[0], target[1] - delta[1], target[2] - delta[2])
            if all(rpos != c[0] for c in candidates):
                candidates.append((rpos, face))

        for rpos, face in candidates:
            rname = await self._inspect(rpos)
            if rname in NON_SOLID_BLOCKS or rname == 'unknown':
                continue
            ok, _, _ = await self.ex._substep(
                self.ctx,
                'place_block',
                {'item': item, 'reference_position': _pt(*rpos), 'face': face},
            )
            if ok:
                return True
            if await self._inspect(target) == item:
                return True
        return await self._inspect(target) == item

    async def _step_away_from(self, avoid_cells: set[tuple[int, int, int]], preferred: tuple[int, int, int] | None = None):
        pos = self.ctx.obs.get('position') or {}
        fx = math.floor(float(pos.get('x', 0)))
        fy = math.floor(float(pos.get('y', 64)))
        fz = math.floor(float(pos.get('z', 0)))
        if (fx, fy, fz) not in avoid_cells and (fx, fy + 1, fz) not in avoid_cells:
            return
        if preferred is not None and preferred not in avoid_cells:
            await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*preferred), 'range': 0.6, 'timeout': 8000}, record_step=False)
            await self.ex._refresh_obs(self.ctx)
            return
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
            cand = (fx + dx, fy, fz + dz)
            if cand in avoid_cells or (cand[0], cand[1] + 1, cand[2]) in avoid_cells:
                continue
            below = await self._inspect((cand[0], cand[1] - 1, cand[2]))
            at = await self._inspect(cand)
            head = await self._inspect((cand[0], cand[1] + 1, cand[2]))
            if below not in NON_SOLID_BLOCKS and at in AIR_BLOCKS and head in AIR_BLOCKS:
                await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*cand), 'range': 0.5, 'timeout': 8000}, record_step=False)
                await self.ex._refresh_obs(self.ctx)
                return

    async def _ensure_diamond_pickaxe(self) -> bool:
        inv = self.ctx.inventory()
        if int(inv.get('diamond_pickaxe', 0)) > 0:
            return True
        if int(inv.get('diamond', 0)) < 3:
            return False
        if int(inv.get('stick', 0)) < 2:
            await self.ex._ensure_planks(self.ctx, 2)
            await self.ex._safe_craft(self.ctx, 'stick', 4)
            await self.ex._refresh_obs(self.ctx)
        await self.ex._ensure_crafting_table(self.ctx)
        await self.ex._safe_craft(self.ctx, 'diamond_pickaxe', 1)
        await self.ex._refresh_obs(self.ctx)
        await self.ex._reclaim_nearby_crafting_table(self.ctx)
        return int(self.ctx.inventory().get('diamond_pickaxe', 0)) > 0

    async def _ensure_scaffold_blocks(self, min_count: int = 4) -> str | None:
        inv = self.ctx.inventory()
        existing = _first_scaffold_item(inv)
        if existing and int(inv.get(existing, 0)) >= min_count:
            return existing
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        for block_type in ('deepslate', 'stone', 'cobblestone', 'dirt'):
            ok, found, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': block_type, 'radius': 8, 'limit': 8}, record_step=False)
            if not (ok and isinstance(found, list)):
                continue
            for entry in found[:4]:
                p = entry.get('position') if isinstance(entry, dict) else None
                if not isinstance(p, dict):
                    continue
                tup = (int(p['x']), int(p['y']), int(p['z']))
                if _dist3(cur, tup) > 4.5:
                    continue
                if await self._is_safe_to_dig(tup):
                    await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*tup), 'collect': True})
                    await self.ex._refresh_obs(self.ctx)
                    item = _first_scaffold_item(self.ctx.inventory())
                    if item and int(self.ctx.inventory().get(item, 0)) >= min_count:
                        return item
        return _first_scaffold_item(self.ctx.inventory())

    async def _try_dig_nearby_gravel(self, *, radius: int = 64) -> bool:
        """Scan up to `radius` blocks for exposed gravel and dig one safely if found."""
        ok, found, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': 'gravel', 'radius': radius, 'limit': 24}, record_step=False)
        if not (ok and isinstance(found, list) and found):
            return False
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cands = []
        for entry in found:
            p = entry.get('position') if isinstance(entry, dict) else None
            if isinstance(p, dict):
                tup = (int(p['x']), int(p['y']), int(p['z']))
                cands.append((_dist3(cur, tup), tup))
        cands.sort(key=lambda x: x[0])
        for _, gpos in cands[:8]:
            if not await self._is_safe_to_dig(gpos):
                continue
            await self.ex._stepwise_move(self.ctx, _pt(*gpos), arrival_dist=3.0)
            await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*gpos), 'collect': True})
            await self.ex._refresh_obs(self.ctx)
            inv = self.ctx.inventory()
            if int(inv.get('flint', 0)) > 0 or int(inv.get('gravel', 0)) > 0:
                return True
        return False

    def _nearest_same_level_hostile(self, max_dist: float = 16.0) -> tuple[float, bool, dict | None]:
        """Return (dist, is_creeper, pos_dict_or_none) for nearest same-level hostile within max_dist."""
        pos = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(pos.get('y', 64))
        best_dist = float('inf')
        best_creeper = False
        best_pos: dict | None = None
        for ent in (self.ctx.obs.get('nearby_entities') or ()):
            if not isinstance(ent, dict):
                continue
            ename = str(ent.get('name') or '').lower()
            etype = str(ent.get('type') or '').lower()
            if etype != 'hostile' and ename not in (
                'creeper', 'skeleton', 'zombie', 'spider', 'cave_spider',
                'witch', 'bogged', 'stray', 'drowned', 'enderman',
            ):
                continue
            ep = ent.get('position') or ent.get('pos')
            ep_dict: dict | None = None
            if isinstance(ep, dict) and 'x' in ep and 'z' in ep:
                ey = float(ep.get('y', cur_y))
                edist = _dist3(pos, ep)
                ep_dict = {'x': float(ep['x']), 'y': ey, 'z': float(ep['z'])}
            elif isinstance(ep, (list, tuple)) and len(ep) >= 3:
                ey = float(ep[1])
                edist = _dist3(pos, ep)
                ep_dict = {'x': float(ep[0]), 'y': ey, 'z': float(ep[2])}
            else:
                ey = cur_y
                edist = float(ent.get('dist') or ent.get('distance') or 99.0)
            # Neutral enderman (>3.0m) is non-aggressive unless provoked; never deadlock underground water climbs!
            if ename == 'enderman' and edist > 3.0:
                continue
            if abs(ey - cur_y) <= 6.0 and edist <= max_dist and edist < best_dist:
                best_dist = edist
                best_creeper = 'creeper' in ename
                best_pos = ep_dict
        return best_dist, best_creeper, best_pos

    async def _handle_zero_climb_breakout(self, heading_idx: int) -> str:
        """Handle 4-direction ascent stall safely:
        - No hostile within 16m: genuine overhead gravel/water stall -> protected 4-block horizontal breakout.
        - Hostile within 16m: NEVER call dig_tunnel while exposed (mobs outrun tunneling)!
          Instead: immediately place a 2-block wall toward the mob (0.3s tunnel seal / arrow cover),
          run _run_escape_and_heal, and abort climbing if hostile remains within 12m.
        Returns 'continue' or 'abort'.
        """
        h_dist, is_creeper, h_pos = self._nearest_same_level_hostile(max_dist=16.0)
        if h_dist > 16.0:
            if self._tunnel_dig_tool() is None:
                return 'abort'
            cur_g = self.ctx.obs.get('position') or {'x': 0, 'y': 0, 'z': 0}
            fxg = math.floor(float(cur_g.get('x', 0)))
            fyg = math.floor(float(cur_g.get('y', 0)))
            fzg = math.floor(float(cur_g.get('z', 0)))
            for t_off in range(4):
                td_try = CARDINAL_HEADINGS[(heading_idx + t_off) % 4]
                gdx, gdz = HEADING_DELTA[td_try]
                # Wave-29A: NEVER tunnel horizontally directly underneath falling gravel/sand (fixes w02 Y=-32 suffocation!)
                has_falling_roof = False
                for step_g in (1, 2):
                    for dy_g in (1, 2, 3):
                        if (await self._inspect((fxg + gdx * step_g, fyg + dy_g, fzg + gdz * step_g))) in FALLING_BLOCKS:
                            has_falling_roof = True
                            break
                    if has_falling_roof:
                        break
                if has_falling_roof:
                    continue
                t_ok, _, _ = await self.ex._substep(
                    self.ctx, 'dig_tunnel',
                    self._with_dig_tool({'direction': td_try, 'steps': 4}, tunnel=True, protected=True),
                    record_step=False,
                )
                await self.ex._refresh_obs(self.ctx)
                if t_ok:
                    break
            return 'continue'

        # Hostile within 16m: NEVER dig_tunnel in front of a mob!
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': 0, 'z': 0}
        fx = math.floor(float(cur.get('x', 0)))
        fy = math.floor(float(cur.get('y', 0)))
        fz = math.floor(float(cur.get('z', 0)))
        inv = self.ctx.inventory()
        cover_item = None
        for min_cnt in (2, 1):
            for blk in (
                'cobblestone', 'cobbled_deepslate', 'dirt', 'deepslate', 'stone',
                'tuff', 'andesite', 'diorite', 'granite', 'netherrack',
            ):
                if int(inv.get(blk, 0)) >= min_cnt:
                    cover_item = blk
                    break
            if cover_item is not None:
                break

        sealed_corridor = False
        if cover_item is not None and h_pos is not None and h_dist > 1.8:
            dx_h = float(h_pos['x']) - float(cur.get('x', 0))
            dz_h = float(h_pos['z']) - float(cur.get('z', 0))
            if abs(dx_h) >= abs(dz_h):
                hdx, hdz = (1 if dx_h >= 0 else -1), 0
            else:
                hdx, hdz = 0, (1 if dz_h >= 0 else -1)
            c_low = (fx + hdx, fy, fz + hdz)
            c_high = (fx + hdx, fy + 1, fz + hdz)
            for cell in (c_low, c_high):
                cname = await self._inspect(cell)
                if cname in AIR_BLOCKS or cname in NON_SOLID_BLOCKS:
                    await self._place_at(cover_item, cell)
            await self.ex._refresh_obs(self.ctx)
            open_set = AIR_BLOCKS | NON_SOLID_BLOCKS | {'unknown'}
            low_solid = (await self._inspect(c_low)) not in open_set
            high_solid = (await self._inspect(c_high)) not in open_set
            if low_solid and high_solid:
                side_a = await self._inspect((fx - hdz, fy + 1, fz + hdx))
                side_b = await self._inspect((fx + hdz, fy + 1, fz - hdx))
                flank_a = await self._inspect((fx + hdx - hdz, fy + 1, fz + hdz + hdx))
                flank_b = await self._inspect((fx + hdx + hdz, fy + 1, fz + hdz - hdx))
                if (side_a not in open_set and side_b not in open_set) or (flank_a not in open_set and flank_b not in open_set):
                    sealed_corridor = True

        # Wave-27A: If safely sealed behind a solid 2-block wall inside a 1x2 corridor (and hostile > 3.5m,
        # not a creeper right on the wall <= 5m), STAY safely behind the wall on the 1st stall without sprinting down the staircase.
        # Wave-38A (fixes world-02 Y=-5 & world-04 Y=-32 15-30m need_water_bucket freeze!):
        # If STILL trapped at the exact same sealed cell on a 2nd+ call while mob lingers behind the rock wall,
        # safely dig a protected 6-block horizontal tunnel directly AWAY from the mob through solid rock!
        need_escape = (not sealed_corridor) or h_dist <= 3.5 or (is_creeper and h_dist <= 5.0)
        if need_escape:
            if hasattr(self.ex, '_run_escape_and_heal'):
                await self.ex._run_escape_and_heal(self.ctx, {'min_safe_distance': 16})
                await self.ex._refresh_obs(self.ctx)
        elif sealed_corridor:
            cur_cell_key = (fx, fy, fz)
            prev_key = getattr(self.ex, '_sealed_breakout_cell', None)
            prev_cnt = int(getattr(self.ex, '_sealed_breakout_streak', 0))
            streak = (prev_cnt + 1) if prev_key == cur_cell_key else 1
            self.ex._sealed_breakout_cell = cur_cell_key
            self.ex._sealed_breakout_streak = streak
            if streak >= 2 and float(self.ctx.obs.get('health', 20)) >= 4.0 and self._tunnel_dig_tool() is not None and h_pos is not None:
                dx_h2 = float(h_pos['x']) - float(cur.get('x', 0))
                dz_h2 = float(h_pos['z']) - float(cur.get('z', 0))
                if abs(dx_h2) >= abs(dz_h2):
                    away_order = [('west' if dx_h2 >= 0 else 'east'), 'north', 'south']
                else:
                    away_order = [('north' if dz_h2 >= 0 else 'south'), 'east', 'west']
                open_chk = AIR_BLOCKS | NON_SOLID_BLOCKS | {'unknown'}

                async def _has_falling_ahead(ox: int, oy: int, oz: int, adx_i: int, adz_i: int) -> bool:
                    for sg in (1, 2):
                        for dyg in (1, 2, 3):
                            if (await self._inspect((ox + adx_i * sg, oy + dyg, oz + adz_i * sg))) in FALLING_BLOCKS:
                                return True
                    return False

                broke_dir = None
                for require_solid in (True, False):
                    if broke_dir is not None:
                        break
                    for td_away in away_order:
                        adx, adz = HEADING_DELTA[td_away]
                        # Never dig toward the hostile!
                        if (adx * dx_h2 + adz * dz_h2) > 0.1:
                            continue
                        if require_solid:
                            a_lo = await self._inspect((fx + adx, fy, fz + adz))
                            a_hi = await self._inspect((fx + adx, fy + 1, fz + adz))
                            if a_lo in open_chk or a_hi in open_chk:
                                continue
                        if await _has_falling_ahead(fx, fy, fz, adx, adz):
                            continue
                        t_ok_aw, _, _ = await self.ex._substep(
                            self.ctx, 'dig_tunnel',
                            self._with_dig_tool({'direction': td_away, 'steps': 4}, tunnel=True, protected=True),
                            record_step=False,
                        )
                        await self.ex._refresh_obs(self.ctx)
                        if t_ok_aw:
                            broke_dir = td_away
                            break
                # Wave-39A: If mob was close (4-5m) behind the wall so 6 blocks only reached 10-11m <= 12m,
                # push ONE extra 6-block segment in the same safe direction so we actually clear the 12m threshold!
                if broke_dir is not None:
                    h_mid, _, _ = self._nearest_same_level_hostile(max_dist=16.0)
                    if h_mid <= 12.0 and float(self.ctx.obs.get('health', 20)) >= 4.0:
                        cur_m = self.ctx.obs.get('position') or cur
                        mx, my, mz = math.floor(float(cur_m.get('x', fx))), math.floor(float(cur_m.get('y', fy))), math.floor(float(cur_m.get('z', fz)))
                        madx, madz = HEADING_DELTA[broke_dir]
                        if not await _has_falling_ahead(mx, my, mz, madx, madz):
                            await self.ex._substep(
                                self.ctx, 'dig_tunnel',
                                self._with_dig_tool({'direction': broke_dir, 'steps': 4}, tunnel=True, protected=True),
                                record_step=False,
                            )
                            await self.ex._refresh_obs(self.ctx)
                elif h_pos is not None:
                    # Horizontal dig_tunnel blocked on all away headings (e.g. unsupported_floor drop or gravel):
                    # try ascending staircase away from hostile through solid rock!
                    for td_up in away_order:
                        udx, udz = HEADING_DELTA[td_up]
                        if (udx * dx_h2 + udz * dz_h2) > 0.1:
                            continue
                        if await _has_falling_ahead(fx, fy, fz, udx, udz):
                            continue
                        cl_up = await self._ascend_staircase_steps(td_up, steps=4, stop_on_gravel=True)
                        await self.ex._refresh_obs(self.ctx)
                        if cl_up > 0:
                            break

        h_after, c_after, _ = self._nearest_same_level_hostile(max_dist=16.0)
        if h_after <= 12.0 or (c_after and h_after <= 10.0):
            return 'abort'
        if hasattr(self.ex, '_sealed_breakout_streak'):
            self.ex._sealed_breakout_streak = 0
        return 'continue'

    async def _breakout_or_abort(self, heading_idx: int) -> bool:
        """Wave-39A: Run _handle_zero_climb_breakout; if 1st pass safely sealed a corridor behind solid rock,
        immediately invoke the 2nd-pass away-from-mob breakout inside the SAME skill call instead of
        returning need_water_bucket and burning a 45s Thinking bounce! Returns True to continue, False to abort."""
        res = await self._handle_zero_climb_breakout(heading_idx)
        if res != 'abort':
            return True
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': 0, 'z': 0}
        cur_cell = (
            math.floor(float(cur.get('x', 0))),
            math.floor(float(cur.get('y', 0))),
            math.floor(float(cur.get('z', 0))),
        )
        if (
            getattr(self.ex, '_sealed_breakout_cell', None) == cur_cell
            and int(getattr(self.ex, '_sealed_breakout_streak', 0)) >= 1
            and float(self.ctx.obs.get('health', 20)) >= 4.0
        ):
            res2 = await self._handle_zero_climb_breakout(heading_idx)
            if res2 != 'abort':
                return True
        return False

    async def _safe_descend_staircase(self, heading: str, steps: int = 8):
        """Wave-27B: Hostile-aware descending staircase toward lava:
        - If a same-level hostile is within 15m (e.g. w02 breaching a skeleton cave at Y=-18!),
          immediately seal any open 2-block doorway toward the hostile, rotate into SOLID rock away
          from the hostile (steps<=4), or abort cleanly if exposed within 8.5m (creeper 10.5m).
        """
        await self._ensure_disposable_dig_pickaxe()
        # Wave-31A: Extend cave skeleton awareness to 22m so dig_staircase never walks down open cave air into skeleton@19.5m!
        h_dist, is_creeper, h_pos = self._nearest_same_level_hostile(max_dist=22.0)
        use_heading = heading
        use_steps = steps
        if h_dist <= 22.0:
            cur = self.ctx.obs.get('position') or {'x': 0, 'y': 0, 'z': 0}
            fx = math.floor(float(cur.get('x', 0)))
            fy = math.floor(float(cur.get('y', 0)))
            fz = math.floor(float(cur.get('z', 0)))
            open_set = AIR_BLOCKS | NON_SOLID_BLOCKS | {'unknown'}
            # Seal open 2-block doorway toward hostile if breached into a cave!
            sealed_toward = False
            if h_pos is not None and h_dist <= 14.0 and h_dist > 1.8:
                dx_h = float(h_pos['x']) - float(cur.get('x', 0))
                dz_h = float(h_pos['z']) - float(cur.get('z', 0))
                if abs(dx_h) >= abs(dz_h):
                    hdx, hdz = (1 if dx_h >= 0 else -1), 0
                else:
                    hdx, hdz = 0, (1 if dz_h >= 0 else -1)
                c_low = (fx + hdx, fy, fz + hdz)
                c_high = (fx + hdx, fy + 1, fz + hdz)
                inv = self.ctx.inventory()
                cover_item = None
                for min_cnt in (2, 1):
                    for blk in (
                        'cobblestone', 'cobbled_deepslate', 'dirt', 'deepslate', 'stone',
                        'tuff', 'andesite', 'diorite', 'granite', 'netherrack',
                    ):
                        if int(inv.get(blk, 0)) >= min_cnt:
                            cover_item = blk
                            break
                    if cover_item is not None:
                        break
                if cover_item is not None:
                    for cell in (c_low, c_high):
                        if (await self._inspect(cell)) in (AIR_BLOCKS | NON_SOLID_BLOCKS):
                            await self._place_at(cover_item, cell)
                    await self.ex._refresh_obs(self.ctx)
                if (await self._inspect(c_low)) not in open_set and (await self._inspect(c_high)) not in open_set:
                    sealed_toward = True

            # Choose a solid-rock heading pointing AWAY from hostile so we never dig into the mob cavern!
            cand_dirs = list(CARDINAL_HEADINGS)
            if h_pos is not None:
                vx = float(h_pos['x']) - float(cur.get('x', 0))
                vz = float(h_pos['z']) - float(cur.get('z', 0))
                cand_dirs.sort(key=lambda d: HEADING_DELTA[d][0] * vx + HEADING_DELTA[d][1] * vz)
            solid_away = None
            for d_try in cand_dirs:
                ddx, ddz = HEADING_DELTA[d_try]
                c_mid = await self._inspect((fx + ddx, fy, fz + ddz))
                c_dn = await self._inspect((fx + ddx, fy - 1, fz + ddz))
                if c_mid not in open_set and c_dn not in open_set:
                    solid_away = d_try
                    break
            if (h_dist <= 8.5 or (is_creeper and h_dist <= 10.5)) and not sealed_toward:
                return False, {'code': 'hostile_nearby', 'message': f'hostile_nearby ({h_dist:.1f}m) during descent'}, {}
            if solid_away is None:
                return False, {'code': 'hostile_nearby', 'message': f'no solid-rock descent away from hostile ({h_dist:.1f}m)'}, {}
            use_heading = solid_away
            use_steps = min(steps, 4)

        return await self.ex._substep(
            self.ctx,
            'dig_staircase',
            self._with_dig_tool({'direction': use_heading, 'steps': use_steps}, tunnel=True, protected=True),
        )

    async def _ascend_staircase_steps(self, direction: str, steps: int = 8, *, stop_on_gravel: bool = False, allow_hand_escape: bool = False) -> int:
        """Safely carve an ascending 1x2 staircase (+1 forward, +1 up per step), guarding against falling gravel/sand."""
        dx, dz = HEADING_DELTA[direction]
        climbed = 0
        open_cavern_bridge_steps = 0
        for _ in range(steps):
            pos = self.ctx.obs.get('position') or {'x': 0, 'y': -54, 'z': 0}
            x = math.floor(float(pos['x']))
            y = math.floor(float(pos['y']))
            z = math.floor(float(pos['z']))
            # Wave-10A: Never blindly dig upward into a creeper (w02 dist=5.9m) or skeleton cave (w01 dist=9.9m)!
            near_creeper = float('inf')
            near_hostile = float('inf')
            for ent in (self.ctx.obs.get('nearby_entities') or ()):
                if not isinstance(ent, dict):
                    continue
                ename = str(ent.get('name') or '').lower()
                etype = str(ent.get('type') or '').lower()
                if etype != 'hostile' and ename not in ('creeper', 'skeleton', 'zombie', 'spider', 'cave_spider', 'witch', 'bogged', 'stray', 'drowned', 'enderman'):
                    continue
                ep = ent.get('position') or ent.get('pos')
                if isinstance(ep, dict) and 'y' in ep:
                    ey = float(ep['y'])
                    edist = _dist3(pos, ep)
                elif isinstance(ep, (list, tuple)) and len(ep) >= 3:
                    ey = float(ep[1])
                    edist = _dist3(pos, ep)
                else:
                    ey = float(y)
                    edist = float(ent.get('dist') or ent.get('distance') or 99.0)
                if ename == 'enderman' and edist > 3.0:
                    continue
                if abs(ey - float(y)) <= 6.0:
                    near_hostile = min(near_hostile, edist)
                    if 'creeper' in ename:
                        near_creeper = min(near_creeper, edist)
            if near_creeper <= 10.0 or near_hostile <= 8.0:
                break

            nx, ny, nz = x + dx, y + 1, z + dz
            overhead = (x, y + 2, z)
            need_clear = (overhead, (nx, ny, nz), (nx, ny + 1, nz))

            # If a hostile mob is within 16 blocks and this heading opens into cave air, turn 90 deg into solid rock instead of breaching the mob cavern!
            if near_hostile <= 16.0:
                ahead_cells = ((nx, ny, nz), (nx, ny + 1, nz), (nx + dx, ny, nz + dz), (nx + dx, ny + 1, nz + dz))
                opens_to_cave = False
                for ac in ahead_cells:
                    if (await self._inspect(ac)) in AIR_BLOCKS:
                        opens_to_cave = True
                        break
                if opens_to_cave:
                    break

            # Never spend 7.5s/block punching stone with a sword/fist if all pickaxes broke!
            if self._tunnel_dig_tool() is None:
                inv_pk = self.ctx.inventory()
                stone_mat = int(inv_pk.get('cobblestone', 0)) + int(inv_pk.get('cobbled_deepslate', 0)) + int(inv_pk.get('blackstone', 0))
                if stone_mat >= 3 and int(inv_pk.get('stick', 0)) >= 2 and hasattr(self.ex, '_safe_craft'):
                    if hasattr(self.ex, '_ensure_crafting_table'):
                        await self.ex._ensure_crafting_table(self.ctx)
                    await self.ex._safe_craft(self.ctx, 'stone_pickaxe', 1)
                    await self.ex._refresh_obs(self.ctx)
                    if hasattr(self.ex, '_reclaim_nearby_crafting_table'):
                        await self.ex._reclaim_nearby_crafting_table(self.ctx)
                if self._tunnel_dig_tool() is None and not allow_hand_escape:
                    break
            blocked = False
            for cpos in need_clear:
                name = await self._inspect(cpos)
                if name in AIR_BLOCKS:
                    continue
                if not await self._is_safe_to_dig(cpos):
                    blocked = True
                    break
                if allow_hand_escape and self._tunnel_dig_tool() is None and (
                    'deepslate' in name or 'obsidian' in name or name in ('crying_obsidian', 'ancient_debris', 'iron_block', 'raw_iron_block', 'reinforced_deepslate')
                ):
                    blocked = True
                    break
                # Never dig an overhead ceiling block directly supporting falling gravel/sand above player's head (fixes world-04 suffocation!).
                above_name = await self._inspect((cpos[0], cpos[1] + 1, cpos[2]))
                if cpos == overhead and above_name in FALLING_BLOCKS:
                    blocked = True
                    break
                # For forward cells, drain falling gravel/sand column safely before stepping in.
                had_falling = (name in FALLING_BLOCKS or above_name in FALLING_BLOCKS)
                for _fall_try in range(6):
                    cur_name = name if _fall_try == 0 else await self._inspect(cpos)
                    if cur_name in AIR_BLOCKS:
                        break
                    if _fall_try > 0 and not await self._is_safe_to_dig(cpos):
                        blocked = True
                        break
                    want_collect = (cur_name == 'gravel') and int(self.ctx.inventory().get('flint', 0)) <= 0 and int(self.ctx.inventory().get('gravel', 0)) <= 0
                    d_ok, d_err, _ = await self.ex._substep(
                        self.ctx, 'dig_block', self._with_dig_tool({'position': _pt(*cpos), 'collect': want_collect}, cur_name)
                    )
                    if not d_ok and isinstance(d_err, dict) and d_err.get('code') == 'missing_item':
                        # Wave-40 (P1-4): Pickaxe broke on previous block -> refresh inventory & retry once with remaining pickaxe!
                        await self.ex._refresh_obs(self.ctx)
                        if self._tunnel_dig_tool() is not None:
                            d_ok, _, _ = await self.ex._substep(
                                self.ctx, 'dig_block', self._with_dig_tool({'position': _pt(*cpos), 'collect': want_collect}, cur_name)
                            )
                    if not d_ok:
                        if await self._inspect(cpos) not in AIR_BLOCKS:
                            blocked = True
                        break
                    if had_falling or cur_name in FALLING_BLOCKS:
                        await asyncio.sleep(0.25)
                        if await self._inspect(cpos) not in AIR_BLOCKS:
                            continue
                    break
                if blocked:
                    break
            if blocked:
                break

            floor_pos = (nx, y, nz)
            if await self._inspect(floor_pos) in AIR_BLOCKS:
                scaf = _first_scaffold_item(self.ctx.inventory())
                if not scaf:
                    break
                # If climbing through an open cavern where (nx, y-1, nz) is also air, bridge from (x, y-1, z) first!
                under_floor = (nx, y - 1, nz)
                if await self._inspect(under_floor) in AIR_BLOCKS:
                    # Wave-40 (P0-4D): NEVER build an exposed skybridge across a dark monster cavern (fixes world-02 Y=10 -> -15 fall death!).
                    # Allow at most 1 single-block crack step (0 if a hostile is within 24m); on open cavern drop, break so caller turns 90 deg into solid rock!
                    if y < 56:
                        open_cavern_bridge_steps += 1
                        if open_cavern_bridge_steps >= 2 or near_hostile <= 24.0:
                            break
                    if not await self._place_at(scaf, under_floor, ref=(x, y - 1, z)):
                        break
                    scaf = _first_scaffold_item(self.ctx.inventory())
                    if not scaf:
                        break
                else:
                    open_cavern_bridge_steps = 0
                if not await self._place_at(scaf, floor_pos, ref=under_floor):
                    break
            else:
                open_cavern_bridge_steps = 0

            # Final suffocation guard: if gravel/sand sat above forward head cell, ensure it didn't refill before stepping in.
            if await self._inspect((nx, ny + 2, nz)) in FALLING_BLOCKS and await self._inspect((nx, ny + 1, nz)) not in AIR_BLOCKS:
                break

            m_ok, _, _ = await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(nx, ny, nz), 'range': 0.7, 'timeout': 8000}, record_step=False)
            await self.ex._refresh_obs(self.ctx)
            if not m_ok:
                break
            climbed += 1
            if stop_on_gravel and (int(self.ctx.inventory().get('flint', 0)) > 0 or int(self.ctx.inventory().get('gravel', 0)) > 0):
                break
        return climbed

    async def _ensure_flint_and_steel(self, *, max_ascend_segments: int = 10) -> tuple[bool, str | None]:
        if hasattr(self.ex, '_drop_junk_if_full'):
            await self.ex._drop_junk_if_full(self.ctx, min_empty_slots=4, max_drops=6)
        inv = self.ctx.inventory()
        if int(inv.get('flint_and_steel', 0)) > 0:
            return True, None

        # Step 1: Ensure at least 1 iron_ingot (drop excess deepslate first so inventory_full never blocks crafting/smelting!)
        if hasattr(self.ex, '_drop_junk_if_full'):
            await self.ex._drop_junk_if_full(self.ctx, min_empty_slots=4, max_drops=6)
            inv = self.ctx.inventory()
        if int(inv.get('iron_ingot', 0)) <= 0 and int(inv.get('raw_iron', 0)) > 0:
            # Craft furnace in place if carrying >=8 cobblestone/cobbled_deepslate so we don't climb 60 blocks unnecessarily
            # Convert 1 raw log into planks if no coal/planks/sticks ready yet for fuel
            fuel_opts = ('coal', 'charcoal', 'oak_planks', 'spruce_planks', 'birch_planks', 'dark_oak_planks', 'jungle_planks', 'acacia_planks', 'mangrove_planks', 'cherry_planks', 'stick')
            fuel = next((f for f in fuel_opts if int(inv.get(f, 0)) >= (2 if f == 'stick' else 1)), None)
            if fuel is None and hasattr(self.ex, '_safe_craft'):
                for log_n, plank_n in (
                    ('oak_log', 'oak_planks'), ('birch_log', 'birch_planks'), ('spruce_log', 'spruce_planks'),
                    ('dark_oak_log', 'dark_oak_planks'), ('jungle_log', 'jungle_planks'), ('acacia_log', 'acacia_planks'),
                    ('mangrove_log', 'mangrove_planks'), ('cherry_log', 'cherry_planks'),
                ):
                    if int(inv.get(log_n, 0)) > 0:
                        await self.ex._safe_craft(self.ctx, plank_n, 1)
                        await self.ex._refresh_obs(self.ctx)
                        inv = self.ctx.inventory()
                        fuel = next((f for f in fuel_opts if int(inv.get(f, 0)) >= (2 if f == 'stick' else 1)), None)
                        break
            if fuel:
                fpos = None
                # Reuse an already-placed furnace within 6 blocks if present, else craft/place our own!
                ok_fn, found_fn, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': 'furnace', 'radius': 6, 'limit': 2}, record_step=False)
                if ok_fn and isinstance(found_fn, list):
                    for ent in found_fn:
                        fp0 = ent.get('position') if isinstance(ent, dict) else None
                        if isinstance(fp0, dict) and {'x', 'y', 'z'} <= set(fp0):
                            fpos = {'x': int(fp0['x']), 'y': int(fp0['y']), 'z': int(fp0['z'])}
                            break
                if fpos is None:
                    if int(inv.get('furnace', 0)) <= 0 and (int(inv.get('cobblestone', 0)) + int(inv.get('cobbled_deepslate', 0))) >= 8:
                        if hasattr(self.ex, '_ensure_crafting_table'):
                            await self.ex._ensure_crafting_table(self.ctx)
                        if hasattr(self.ex, '_safe_craft'):
                            await self.ex._safe_craft(self.ctx, 'furnace', 1)
                            await self.ex._refresh_obs(self.ctx)
                            inv = self.ctx.inventory()
                        if hasattr(self.ex, '_reclaim_nearby_crafting_table'):
                            await self.ex._reclaim_nearby_crafting_table(self.ctx)
                    if int(inv.get('furnace', 0)) > 0:
                        p_ok, p_res = await self.ex._place_station_nearby(self.ctx, 'furnace')
                        if p_ok and isinstance(p_res, dict):
                            raw_fp = p_res.get('position')
                            if isinstance(raw_fp, dict) and {'x', 'y', 'z'} <= set(raw_fp):
                                fpos = {'x': int(raw_fp['x']), 'y': int(raw_fp['y']), 'z': int(raw_fp['z'])}
                            elif isinstance(p_res.get('pos'), (list, tuple)) and len(p_res['pos']) >= 3:
                                fpos = {'x': int(p_res['pos'][0]), 'y': int(p_res['pos'][1]), 'z': int(p_res['pos'][2])}
                if fpos is not None:
                    f_cnt = 2 if fuel == 'stick' else 1
                    await self.ex._substep(self.ctx, 'smelt', {'furnace_position': fpos, 'item': 'raw_iron', 'fuel': fuel, 'count': 1, 'fuel_count': f_cnt})
                    await self.ex._refresh_obs(self.ctx)
                    inv = self.ctx.inventory()
        if int(inv.get('iron_ingot', 0)) <= 0:
            has_pick = any(int(inv.get(p, 0)) > 0 for p in ('netherite_pickaxe', 'diamond_pickaxe', 'iron_pickaxe', 'stone_pickaxe'))
            if has_pick and hasattr(self.ex, '_run_smelt_iron_gear'):
                cur_y_i = float((self.ctx.obs.get('position') or {}).get('y', 64))
                if cur_y_i < -16.0:
                    hi = 0
                    for _ in range(8):
                        if float((self.ctx.obs.get('position') or {}).get('y', 64)) >= 4.0:
                            break
                        climbed_i = await self._ascend_staircase_steps(CARDINAL_HEADINGS[hi % 4], steps=8)
                        if climbed_i < 3:
                            hi += 1
                        await self.ex._refresh_obs(self.ctx)
                # CRITICAL (Wave-12): pass keep_ingots=1 so _run_smelt_iron_gear NEVER spends our freshly smelted iron on shield/iron_sword!
                await self.ex._run_smelt_iron_gear(self.ctx, {'target_ingots': 1, 'keep_ingots': 1})
                await self.ex._refresh_obs(self.ctx)
                inv = self.ctx.inventory()
        if int(inv.get('iron_ingot', 0)) <= 0:
            return False, 'need_iron_for_flint_and_steel'

        # Step 2: Ensure flint >= 1 via radius-64 gravel scan; if in deepslate (y<10) ascend to stone/surface layer!
        if int(inv.get('flint', 0)) <= 0:
            if int(inv.get('gravel', 0)) <= 0:
                found_gravel = await self._try_dig_nearby_gravel(radius=64)
                if not found_gravel:
                    heading_idx = 0
                    for _ in range(max_ascend_segments):
                        cur_y = float((self.ctx.obs.get('position') or {}).get('y', 64))
                        is_day_fl = (self.ctx.obs.get('time') or {}).get('is_day')
                        if is_day_fl is None:
                            is_day_fl = self.ctx.obs.get('is_day', False)
                        gravel_ceil_y = 60.0 if bool(is_day_fl) else 44.0
                        heading = CARDINAL_HEADINGS[heading_idx % 4]
                        if cur_y < gravel_ceil_y:
                            climbed = await self._ascend_staircase_steps(heading, steps=min(8, max(1, int(gravel_ceil_y - cur_y))), stop_on_gravel=True)
                            if climbed < 3:
                                heading_idx += 1
                        else:
                            ok_t, _, _ = await self.ex._substep(self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': heading, 'steps': 4}, tunnel=True, protected=True))
                            await self.ex._refresh_obs(self.ctx)
                            if not ok_t:
                                heading_idx += 1
                        inv = self.ctx.inventory()
                        if int(inv.get('flint', 0)) > 0 or int(inv.get('gravel', 0)) > 0:
                            break
                        if await self._try_dig_nearby_gravel(radius=64):
                            break

            # Place & re-dig single gravel block in place until flint drops (max 36 tries -> >97.7% success)
            if int(self.ctx.inventory().get('flint', 0)) <= 0 and int(self.ctx.inventory().get('gravel', 0)) > 0:
                pos = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                fx, fy, fz = math.floor(float(pos['x'])), math.floor(float(pos['y'])), math.floor(float(pos['z']))
                spot = None
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
                    cand = (fx + dx, fy, fz + dz)
                    below = await self._inspect((cand[0], cand[1] - 1, cand[2]))
                    at = await self._inspect(cand)
                    if below not in NON_SOLID_BLOCKS and at in AIR_BLOCKS:
                        spot = cand
                        break
                if spot is None:
                    # In a tight 1x2 tunnel or near water, safely carve 1 adjacent dry rock cell for gravel farming
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        cand = (fx + dx, fy, fz + dz)
                        below = await self._inspect((cand[0], cand[1] - 1, cand[2]))
                        if below not in NON_SOLID_BLOCKS and await self._is_safe_to_dig(cand):
                            d_ok, _, _ = await self.ex._substep(
                                self.ctx, 'dig_block',
                                self._with_dig_tool({'position': _pt(*cand), 'collect': False}, tunnel=True),
                                record_step=False,
                            )
                            await self.ex._refresh_obs(self.ctx)
                            if d_ok and (await self._inspect(cand)) in AIR_BLOCKS:
                                spot = cand
                                break
                if spot is not None:
                    stand_back = (fx, fy, fz) if (fx, fy, fz) != spot else None
                    for _ in range(36):
                        if int(self.ctx.inventory().get('flint', 0)) > 0 or int(self.ctx.inventory().get('gravel', 0)) <= 0:
                            break
                        await self._step_away_from({spot}, preferred=stand_back)
                        if not await self._place_at('gravel', spot, ref=(spot[0], spot[1] - 1, spot[2])):
                            break
                        await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*spot), 'collect': True, 'tool': 'hand'})
                        await self.ex._refresh_obs(self.ctx)
                        if int(self.ctx.inventory().get('flint', 0)) <= 0 and hasattr(self.ex, '_pickup_valuable_drops'):
                            await self.ex._pickup_valuable_drops(self.ctx, max_dist=3.5, targets=frozenset(('flint', 'gravel')))
                            await self.ex._refresh_obs(self.ctx)

        if int(self.ctx.inventory().get('flint', 0)) <= 0:
            return False, 'need_flint'

        # Step 3: Craft flint_and_steel (2x2 craft)
        await self.ex._safe_craft(self.ctx, 'flint_and_steel', 1)
        await self.ex._refresh_obs(self.ctx)
        if int(self.ctx.inventory().get('flint_and_steel', 0)) > 0:
            return True, None
        return False, 'craft_flint_and_steel_failed'

    async def _escape_surface_water_to_shore(self) -> bool:
        """If floating/standing in a surface river or ocean after scooping water (w01 Y=60.2!), move onto dry shore BEFORE dig_staircase!"""
        cur = self.ctx.obs.get('position') or {}
        if not isinstance(cur, dict) or 'x' not in cur:
            return False
        fx, fy, fz = math.floor(float(cur['x'])), math.floor(float(cur.get('y', 64))), math.floor(float(cur['z']))
        in_w = bool(self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged'))
        if not in_w and fy < 50:
            return False
        if not in_w:
            at_b = await self._inspect((fx, fy, fz))
            below_b = await self._inspect((fx, fy - 1, fz))
            in_w = (at_b == 'water' or below_b == 'water')
        if not in_w:
            return False
        # Find nearest dry solid shore block with air above it (Y >= 62) within 24 blocks!
        shore_cands = []
        for blk in ('grass_block', 'dirt', 'sand', 'stone', 'gravel'):
            ok_s, found_s, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': blk, 'radius': 24, 'limit': 16}, record_step=False)
            if not (ok_s and isinstance(found_s, list)):
                continue
            for ent in found_s:
                sp = ent.get('position') if isinstance(ent, dict) else None
                if not isinstance(sp, dict):
                    continue
                sx, sy, sz = int(sp['x']), int(sp['y']), int(sp['z'])
                if sy < 62 or sy > fy + 8:
                    continue
                above_s = await self._inspect((sx, sy + 1, sz))
                above2_s = await self._inspect((sx, sy + 2, sz))
                if above_s in AIR_BLOCKS and above2_s in AIR_BLOCKS:
                    shore_cands.append((_dist3(cur, (sx, sy + 1, sz)), (sx, sy + 1, sz)))
        shore_cands.sort(key=lambda item: item[0])
        for _, target in shore_cands[:4]:
            # Wave-45 (#1): 'navigate' schema forbids 'range' (was causing 69x invalid_arguments in w02!).
            # Try valid 'navigate' first (preserves Wave-11 test contract), then retry navigate_1321 with allow_water=True!
            nav_ok, nav_res, _ = await self.ex._substep(
                self.ctx, 'navigate', {'position': _pt(*target), 'timeout': 8000}, record_step=False
            )
            await self.ex._refresh_obs(self.ctx)
            p2 = self.ctx.obs.get('position') or {}
            if isinstance(p2, dict) and 'x' in p2:
                nx, ny, nz = math.floor(float(p2['x'])), math.floor(float(p2.get('y', 64))), math.floor(float(p2['z']))
                if not (self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged')) and (await self._inspect((nx, ny, nz))) != 'water':
                    return True
            nav_msg = str(nav_res.get('message', '')).lower() if isinstance(nav_res, dict) else ''
            if not nav_ok and 'lava' not in nav_msg:
                await self.ex._substep(
                    self.ctx, 'navigate_1321',
                    {'position': _pt(*target), 'range': 1.5, 'allow_partial': True, 'timeout': 6000, 'allow_water': True},
                    record_step=False,
                )
                await self.ex._refresh_obs(self.ctx)
                p3 = self.ctx.obs.get('position') or {}
                if isinstance(p3, dict) and 'x' in p3:
                    nx, ny, nz = math.floor(float(p3['x'])), math.floor(float(p3.get('y', 64))), math.floor(float(p3['z']))
                    if not (self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged')) and (await self._inspect((nx, ny, nz))) != 'water':
                        return True
        if hasattr(self.ex, '_escape_water_to_dry_ground') and (self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged')):
            if await self.ex._escape_water_to_dry_ground(self.ctx):
                return True
        return await self._relocate_for_descent(last_err_msg='water shore escape', attempt=0)

    async def _try_acquire_local_water(self, *, radius_water: int = 48, radius_ice: int = 36) -> bool:
        """Try to obtain water_bucket locally from water sources or ice melt, safely dumping lava_bucket if needed."""
        if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
            return True
        if hasattr(self.ex, '_recover_cached_water_pit'):
            if await self.ex._recover_cached_water_pit(self.ctx):
                return True
        inv = self.ctx.inventory()
        if int(inv.get('bucket', 0)) > 0:
            # Wave-45 (#3): Snapshot prior blacklist BEFORE _try_scoop_water_bucket so freshly failed
            # close water sources (like w02 Y=-53 -> Y=-54 step lip!) still get Wave-37A corner-clear rescue!
            unreach_pre = getattr(self.ex, '_unreachable_liquid_coords', None)
            prior_unreach = set(unreach_pre) if isinstance(unreach_pre, set) else set()
            await self.ex._try_scoop_water_bucket(self.ctx, radius=radius_water)
            await self.ex._refresh_obs(self.ctx)
            if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                return True
            # Wave-37A (world-01 lost_water_bucket at dist=2.4 behind 1-block cobble corner):
            # If our own level=0 water source is within 4.5m but raycast was blocked by a solid corner block,
            # clear the 1 safe obstructing block and retry scooping before giving up!
            cur_w = self.ctx.obs.get('position') or {'x': 0, 'y': -54, 'z': 0}
            ok_fw, found_fw, _ = await self.ex._substep(
                self.ctx, 'find_blocks',
                {'block': 'water', 'radius': 6, 'limit': 6, 'properties': {'level': 0}},
                record_step=False,
            )
            if ok_fw and isinstance(found_fw, list):
                px_w = int(math.floor(float(cur_w.get('x', 0))))
                py_w = int(math.floor(float(cur_w.get('y', -54))))
                pz_w = int(math.floor(float(cur_w.get('z', 0))))
                unreach_w = getattr(self.ex, '_unreachable_liquid_coords', None)
                if not isinstance(unreach_w, set):
                    unreach_w = set()
                    setattr(self.ex, '_unreachable_liquid_coords', unreach_w)
                tried_fw = 0
                for ent in found_fw:
                    if tried_fw >= 3:
                        break
                    ep = ent.get('position') if isinstance(ent, dict) else None
                    if not isinstance(ep, dict) or _dist3(cur_w, ep) > 4.8:
                        continue
                    wx, wy, wz = int(ep['x']), int(ep['y']), int(ep['z'])
                    # Wave-40/41/45: Skip only previously corner-failed water coords (prior_unreach) & unreachable ceiling water!
                    max_wy_ok = py_w + (3 if _dist3(cur_w, ep) <= 4.5 else 2)
                    if wy > max_wy_ok or ('water', wx, wy, wz) in prior_unreach:
                        continue
                    tried_fw += 1
                    mx = px_w + (1 if wx > px_w else (-1 if wx < px_w else 0))
                    mz = pz_w + (1 if wz > pz_w else (-1 if wz < pz_w else 0))
                    for obs_cell in (
                        (mx, py_w + 1, mz), (px_w, py_w + 1, mz), (mx, py_w + 1, pz_w),
                        (mx, wy, mz), (mx, wy, pz_w), (px_w, wy, mz),
                        (mx, py_w, pz_w), (px_w, py_w, mz),
                    ):
                        if obs_cell == (wx, wy, wz) or self._is_underfoot_block(obs_cell):
                            continue
                        b_nm = await self._inspect(obs_cell)
                        if b_nm in ('cobblestone', 'cobbled_deepslate', 'deepslate', 'stone', 'dirt', 'netherrack', 'tuff', 'granite', 'diorite', 'andesite'):
                            if await self._is_safe_to_dig(obs_cell):
                                await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*obs_cell), 'collect': False}, record_step=False)
                                await self.ex._refresh_obs(self.ctx)
                                break
                    await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(wx, wy, wz), 'item': 'bucket'})
                    await self.ex._refresh_obs(self.ctx)
                    if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                        return True
                    unreach_w.add(('water', wx, wy, wz))
            if hasattr(self.ex, '_try_melt_ice_for_water'):
                if await self.ex._try_melt_ice_for_water(self.ctx, radius=radius_ice):
                    return True
        elif int(inv.get('lava_bucket', 0)) > 0 and hasattr(self.ex, '_sync_bucket_state'):
            # Only dump lava_bucket once actual water or ice is confirmed nearby!
            await self.ex._sync_bucket_state(self.ctx, radius_lava=0, radius_water=radius_water, allow_ice_melt=True)
            await self.ex._refresh_obs(self.ctx)
            if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                return True
        return int(self.ctx.inventory().get('water_bucket', 0)) > 0

    async def _rescue_submerged_in_water(self) -> bool:
        """Wave-32C: Prevent drowning under overhead underground water pockets (e.g. w01 Y=30 sub=True oxy=14->0!).
        1) If carrying empty bucket, directly scoop any nearby water source (level=0, dist<=4.5) ignoring stale blacklist.
        2) If still submerged or oxygen<=14, plug overhead/adjacent water cells and relocate onto dry ground."""
        obs = self.ctx.obs or {}
        sub = bool(obs.get('submerged'))
        oxy_val = obs.get('oxygen')
        low_oxy = oxy_val is not None and float(oxy_val) <= 14.0
        if not (sub or low_oxy):
            return False
        cur = obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        inv = self.ctx.inventory()
        if int(inv.get('bucket', 0)) > 0 and int(inv.get('water_bucket', 0)) <= 0:
            ok_s, found_s, _ = await self.ex._substep(
                self.ctx, 'find_blocks',
                {'block': 'water', 'radius': 4, 'limit': 12, 'properties': {'level': 0}},
                record_step=False,
            )
            if ok_s and isinstance(found_s, list):
                cands_s = []
                for ent in found_s:
                    ep = ent.get('position') if isinstance(ent, dict) else None
                    if not isinstance(ep, dict):
                        continue
                    lvl = (ent.get('properties') or {}).get('level')
                    if lvl is not None and str(lvl) != '0':
                        continue
                    d3 = _dist3(cur, ep)
                    if d3 <= 4.5:
                        cands_s.append((d3, {'x': int(ep['x']), 'y': int(ep['y']), 'z': int(ep['z'])}))
                cands_s.sort(key=lambda item: item[0])
                for _, wpos in cands_s[:4]:
                    await self.ex._substep(self.ctx, 'interact_with_item', {'position': wpos, 'item': 'bucket'})
                    await self.ex._refresh_obs(self.ctx)
                    if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                        break
        obs = self.ctx.obs or {}
        still_sub = bool(obs.get('submerged')) or (obs.get('oxygen') is not None and float(obs.get('oxygen')) <= 14.0)
        if still_sub:
            cur = obs.get('position') or cur
            fx, fy, fz = int(math.floor(float(cur.get('x', 0)))), int(math.floor(float(cur.get('y', 64)))), int(math.floor(float(cur.get('z', 0))))
            # Try plugging overhead water cell (fy+2) or adjacent water-inflow cells (never feet/head!)
            if hasattr(self.ex, '_plug_water_breach_hole'):
                for dx, dy, dz in ((0, 2, 0), (1, 1, 0), (-1, 1, 0), (0, 1, 1), (0, 1, -1), (1, 2, 0), (-1, 2, 0), (0, 2, 1), (0, 2, -1)):
                    cand = (fx + dx, fy + dy, fz + dz)
                    bname = await self._inspect(cand)
                    if bname in ('water', 'flowing_water'):
                        if await self.ex._plug_water_breach_hole(self.ctx, hole_pos=cand):
                            if not bool((self.ctx.obs or {}).get('submerged')):
                                break
            obs = self.ctx.obs or {}
            if bool(obs.get('submerged')) or (obs.get('oxygen') is not None and float(obs.get('oxygen')) <= 14.0):
                dry_orig = getattr(self, '_dry_origin_before_water', None)
                if isinstance(dry_orig, tuple) and len(dry_orig) == 3:
                    d_orig = _dist3(obs.get('position') or cur, {'x': dry_orig[0], 'y': dry_orig[1], 'z': dry_orig[2]})
                    if 1.0 <= d_orig <= 16.0:
                        await self.ex._substep(
                            self.ctx, 'navigate_1321',
                            {'position': {'x': dry_orig[0], 'y': dry_orig[1], 'z': dry_orig[2]}, 'allow_partial': True, 'timeout': 4000},
                            record_step=False,
                        )
                        await self.ex._refresh_obs(self.ctx)
                if bool((self.ctx.obs or {}).get('submerged')) and hasattr(self.ex, '_escape_water_to_dry_ground'):
                    await self.ex._escape_water_to_dry_ground(self.ctx)
        return int(self.ctx.inventory().get('water_bucket', 0)) > 0

    async def _ensure_water_bucket(self) -> bool:
        inv = self.ctx.inventory()
        if int(inv.get('water_bucket', 0)) > 0:
            return True
        # Clear stale unreachable water coords on each new portal attempt so a transient hurt/interrupt
        # never permanently blacklists a water source right next to the bot (fixes seed20269304 dist=1.8!).
        if hasattr(self.ex, '_unreachable_liquid_coords') and isinstance(self.ex._unreachable_liquid_coords, set):
            self.ex._unreachable_liquid_coords.difference_update(
                {k for k in list(self.ex._unreachable_liquid_coords) if isinstance(k, tuple) and k and k[0] == 'water'}
            )
        cur0 = self.ctx.obs.get('position') or {}
        if isinstance(cur0, dict) and 'x' in cur0 and not (self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged')):
            self._dry_origin_before_water = (
                int(math.floor(float(cur0['x']))),
                int(math.floor(float(cur0.get('y', 64)))),
                int(math.floor(float(cur0['z']))),
            )
        init_y_w = float((self.ctx.obs.get('position') or {}).get('y', 64))
        init_buried = init_y_w < 63.0 or await self._has_solid_ceiling(max_h=6)
        init_rw = 10 if init_buried else 48
        init_ri = 8 if init_buried else 36
        if await self._try_acquire_local_water(radius_water=init_rw, radius_ice=init_ri):
            await self._escape_surface_water_to_shore()
            return True

        inv = self.ctx.inventory()
        has_any_b = int(inv.get('bucket', 0)) > 0 or int(inv.get('lava_bucket', 0)) > 0
        if not has_any_b:
            if int(inv.get('iron_ingot', 0)) < 3:
                # Reproduces eval-v13.5 world-01/03 at Y=-54 with 0 bucket: climb to iron/coal-rich Y>=0 BEFORE smelting 3 iron!
                has_pick = any(int(inv.get(p, 0)) > 0 for p in ('netherite_pickaxe', 'diamond_pickaxe', 'iron_pickaxe', 'stone_pickaxe'))
                if has_pick and hasattr(self.ex, '_run_smelt_iron_gear'):
                    cur_y0 = float((self.ctx.obs.get('position') or {}).get('y', 64))
                    if cur_y0 < -16.0 and int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0)) < 3:
                        h0 = 0
                        z0 = 0
                        for _ in range(14):
                            if float((self.ctx.obs.get('position') or {}).get('y', 64)) >= 4.0:
                                break
                            climbed0 = await self._ascend_staircase_steps(CARDINAL_HEADINGS[h0 % 4], steps=8)
                            if climbed0 == 0:
                                z0 += 1
                                h0 += 1
                                if z0 >= 4:
                                    if not await self._breakout_or_abort(h0):
                                        return False
                                    z0 = 0
                            elif climbed0 < 3:
                                z0 = 0
                                h0 += 1
                            else:
                                z0 = 0
                            await self.ex._refresh_obs(self.ctx)
                    await self.ex._run_smelt_iron_gear(self.ctx, {'target_ingots': 3, 'keep_ingots': 3})
                    await self.ex._refresh_obs(self.ctx)
                    inv = self.ctx.inventory()
            if int(inv.get('water_bucket', 0)) > 0:
                return True
            if int(inv.get('bucket', 0)) <= 0 and int(inv.get('lava_bucket', 0)) <= 0 and int(inv.get('iron_ingot', 0)) >= 3:
                if int(inv.get('crafting_table', 0)) <= 0 and hasattr(self.ex, '_reclaim_nearby_crafting_table'):
                    await self.ex._reclaim_nearby_crafting_table(self.ctx, max_dist=32.0, max_dy=12.0)
                await self.ex._ensure_crafting_table(self.ctx)
                await self.ex._safe_craft(self.ctx, 'bucket', 1)
                await self.ex._refresh_obs(self.ctx)
                await self.ex._reclaim_nearby_crafting_table(self.ctx)
        inv = self.ctx.inventory()
        if int(inv.get('bucket', 0)) <= 0 and int(inv.get('lava_bucket', 0)) <= 0:
            return False
        pre_y_w = float((self.ctx.obs.get('position') or {}).get('y', 64))
        pre_buried = pre_y_w < 63.0 or await self._has_solid_ceiling(max_h=6)
        if await self._try_acquire_local_water(radius_water=(10 if pre_buried else 48), radius_ice=(8 if pre_buried else 36)):
            return True
        await self._ensure_disposable_dig_pickaxe()

        # Ascend staircase bursts toward underground aquifers (Y=44 cap at night — NEVER expose to surface night!)
        # or surface rivers/oceans (Y=64 by day; 24 bursts reliably reaches surface from Y=-54 in a single call!).
        heading_idx = 0
        zero_climb_streak = 0
        for _ in range(32):
            cur_y = float((self.ctx.obs.get('position') or {}).get('y', 64))
            is_day_wb = (self.ctx.obs.get('time') or {}).get('is_day')
            if is_day_wb is None:
                is_day_wb = self.ctx.obs.get('is_day', True)
            ceil_y = 64.0 if bool(is_day_wb) else 44.0
            still_buried = bool(is_day_wb) and cur_y < 112.0 and await self._has_solid_ceiling(max_h=8)
            if cur_y >= ceil_y and not still_buried:
                break
            await self._ensure_disposable_dig_pickaxe()
            climbed = await self._ascend_staircase_steps(CARDINAL_HEADINGS[heading_idx % 4], steps=8)
            if climbed == 0:
                zero_climb_streak += 1
                heading_idx += 1
                if zero_climb_streak >= 4:
                    if not await self._breakout_or_abort(heading_idx):
                        return False
                    zero_climb_streak = 0
            elif climbed < 3:
                zero_climb_streak = 0
                heading_idx += 1
            else:
                zero_climb_streak = 0
            if await self._rescue_submerged_in_water():
                await self._relocate_for_descent(last_err_msg='submerged water direct scoop', attempt=0)
                return True
            post_y_w = float((self.ctx.obs.get('position') or {}).get('y', cur_y))
            # While underground (Y<58), only scoop water right next to the staircase (radius<=10)
            # so pathfinding NEVER chases surface water above solid rock and drags the bot 36 blocks back down!
            post_buried = post_y_w < 63.0 or await self._has_solid_ceiling(max_h=6)
            rw_step = 10 if post_buried else 48
            ri_step = 8 if post_buried else 36
            if await self._try_acquire_local_water(radius_water=rw_step, radius_ice=ri_step):
                if (
                    float((self.ctx.obs.get('position') or {}).get('y', 64)) < 58.0
                    or self.ctx.obs.get('in_water')
                    or self.ctx.obs.get('submerged')
                ):
                    await self._relocate_for_descent(last_err_msg='water aquifer after ascend scoop', attempt=0)
                return True

        # Nighttime underground safety rule: NEVER surface at night! Tunnel safely underground at Y<=44 searching for
        # aquifers (using dig_tunnel, NOT _stepwise_move inside solid rock!), and if dawn arrives mid-search, ascend in daylight!
        cur_y_after = float((self.ctx.obs.get('position') or {}).get('y', 64))
        is_day_after = (self.ctx.obs.get('time') or {}).get('is_day')
        if is_day_after is None:
            is_day_after = self.ctx.obs.get('is_day', True)
        if not bool(is_day_after) and cur_y_after < 58.0:
            tun_idx = 0
            night_water_start = time.monotonic()
            for _ in range(10):
                if (time.monotonic() - night_water_start) >= 95.0:
                    break
                # Re-check time: if dawn arrived while safely underground, break out and ascend to surface in daylight!
                is_day_now = (self.ctx.obs.get('time') or {}).get('is_day')
                if is_day_now is None:
                    is_day_now = self.ctx.obs.get('is_day', False)
                if bool(is_day_now):
                    dawn_zero = 0
                    for _ in range(10):
                        cur_yd = float((self.ctx.obs.get('position') or {}).get('y', 64))
                        if cur_yd >= 64.0:
                            break
                        cl_d = await self._ascend_staircase_steps(CARDINAL_HEADINGS[tun_idx % 4], steps=8)
                        if cl_d == 0:
                            dawn_zero += 1
                            tun_idx += 1
                            if dawn_zero >= 4:
                                if not await self._breakout_or_abort(tun_idx):
                                    return False
                                dawn_zero = 0
                        elif cl_d < 3:
                            dawn_zero = 0
                            tun_idx += 1
                        else:
                            dawn_zero = 0
                        post_yd = float((self.ctx.obs.get('position') or {}).get('y', cur_yd))
                        if await self._try_acquire_local_water(radius_water=(10 if post_yd < 63.0 else 64), radius_ice=(8 if post_yd < 63.0 else 36)):
                            await self._escape_surface_water_to_shore()
                            return True
                    break
                if await self._rescue_submerged_in_water():
                    await self._relocate_for_descent(last_err_msg='submerged night water scoop', attempt=0)
                    return True
                # Steer tunnel toward any underground water SOURCE (level=0) within 64 blocks (dy <= 14), else probe 4 headings
                t_dir = CARDINAL_HEADINGS[tun_idx % 4]
                ascended_to_aquifer = False
                ok_uw, found_uw, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': 'water', 'radius': 64, 'limit': 16, 'properties': {'level': 0}}, record_step=False)
                unreach_n = getattr(self.ex, '_unreachable_liquid_coords', None)
                if not isinstance(unreach_n, set):
                    unreach_n = set()
                    setattr(self.ex, '_unreachable_liquid_coords', unreach_n)
                uw_cands = []
                if ok_uw and isinstance(found_uw, list):
                    cp_u = self.ctx.obs.get('position') or {'x': 0, 'y': cur_y_after, 'z': 0}
                    uw_cands = [
                        e['position'] for e in found_uw
                        if isinstance(e, dict) and isinstance(e.get('position'), dict)
                        and ('water', int(e['position']['x']), int(e['position']['y']), int(e['position']['z'])) not in unreach_n
                        and abs(float(e['position'].get('y', cur_y_after)) - float(cp_u.get('y', cur_y_after))) <= 14.0
                        and float(e['position'].get('y', 64)) <= 56.0
                    ]
                    if uw_cands:
                        uw_cands.sort(key=lambda p: _dist3(cp_u, p))
                        dx_w = float(uw_cands[0]['x']) - float(cp_u.get('x', 0))
                        dz_w = float(uw_cands[0]['z']) - float(cp_u.get('z', 0))
                        dy_w = float(uw_cands[0].get('y', cp_u.get('y', cur_y_after))) - float(cp_u.get('y', cur_y_after))
                        t_dir = ('east' if dx_w > 0 else 'west') if abs(dx_w) >= abs(dz_w) else ('south' if dz_w > 0 else 'north')
                        # Wave-40 (P0-4C): If directly underneath an underground aquifer (strictly Y<=56 at night, safely below Y=62 surface),
                        # ascend up to meet it instead of stalling below it at Y=49/50!
                        if math.hypot(dx_w, dz_w) <= 8.0 and 2.0 <= dy_w <= 10.0 and float(uw_cands[0].get('y', 64)) <= 56.0:
                            climbed_aq = await self._ascend_staircase_steps(t_dir, steps=min(5, int(round(dy_w))))
                            if climbed_aq > 0:
                                ascended_to_aquifer = True
                        elif math.hypot(dx_w, dz_w) <= 10.0 and -10.0 <= dy_w <= -2.0:
                            # Wave-26: Underground aquifer directly below us at night (e.g. Y=40 while standing at Y=48):
                            # staircase safely DOWN to it instead of tunneling above it for 20 minutes!
                            d_ok_aq, _, _ = await self.ex._substep(
                                self.ctx, 'dig_staircase',
                                self._with_dig_tool({'direction': t_dir, 'steps': min(4, int(round(-dy_w)))}, tunnel=True, protected=True),
                                record_step=False,
                            )
                            await self.ex._refresh_obs(self.ctx)
                            if d_ok_aq:
                                ascended_to_aquifer = True
                    else:
                        # No aquifer at Y<=48: steer underground toward overhead river/ocean (Y<=63)
                        # and tap the riverbed from below without exposing to surface night mobs.
                        overhead_cands = [
                            e['position'] for e in found_uw
                            if isinstance(e, dict) and isinstance(e.get('position'), dict)
                            and 48.0 < float(e['position'].get('y', 64)) <= 63.0
                        ]
                        if overhead_cands:
                            overhead_cands.sort(key=lambda p: _dist3(cp_u, p))
                            dx_w = float(overhead_cands[0]['x']) - float(cp_u.get('x', 0))
                            dz_w = float(overhead_cands[0]['z']) - float(cp_u.get('z', 0))
                            dy_w = float(overhead_cands[0].get('y', 62)) - float(cp_u.get('y', cur_y_after))
                            t_dir = ('east' if dx_w > 0 else 'west') if abs(dx_w) >= abs(dz_w) else ('south' if dz_w > 0 else 'north')
                            if math.hypot(dx_w, dz_w) <= 8.0 and 2.0 <= dy_w <= 16.0:
                                climbed_aq = await self._ascend_staircase_steps(t_dir, steps=min(6, int(round(dy_w))))
                                if climbed_aq > 0:
                                    ascended_to_aquifer = True
                if not ascended_to_aquifer:
                    nh_night, _, _ = self._nearest_same_level_hostile(max_dist=12.0)
                    if nh_night <= 12.0:
                        if not await self._breakout_or_abort(tun_idx):
                            return False
                        continue
                    t_ok, t_err, _ = await self.ex._substep(
                        self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': t_dir, 'steps': 4}, tunnel=True, protected=True), record_step=False
                    )
                    await self.ex._refresh_obs(self.ctx)
                    if not t_ok:
                        # Struck an underground water aquifer right at the tunnel face! Scoop it immediately (breaching 1-block wall if blocked)!
                        if (
                            isinstance(t_err, dict)
                            and t_err.get('code') in ('liquid_at_cut', 'blocked_cut')
                            and (t_err.get('details') or {}).get('block') == 'water'
                            and isinstance((t_err.get('details') or {}).get('position'), dict)
                            and int(self.ctx.inventory().get('bucket', 0)) > 0
                        ):
                            wpos = t_err['details']['position']
                            i_ok, i_res, _ = await self.ex._substep(self.ctx, 'interact_with_item', {'position': wpos, 'item': 'bucket'})
                            await self.ex._refresh_obs(self.ctx)
                            if int(self.ctx.inventory().get('water_bucket', 0)) <= 0 and (
                                (i_ok and isinstance(i_res, dict) and i_res.get('changed') is False)
                                or (not i_ok and isinstance(i_res, dict) and i_res.get('code') == 'unsafe_route')
                            ):
                                if hasattr(self.ex, '_try_breach_1block_wall_to_water') and await self.ex._try_breach_1block_wall_to_water(self.ctx, wpos):
                                    await self.ex._substep(self.ctx, 'interact_with_item', {'position': wpos, 'item': 'bucket'})
                                    await self.ex._refresh_obs(self.ctx)
                                    if hasattr(self.ex, '_plug_water_breach_hole'):
                                        await self.ex._plug_water_breach_hole(self.ctx)
                            if int(self.ctx.inventory().get('water_bucket', 0)) <= 0 and int(self.ctx.inventory().get('bucket', 0)) > 0:
                                # Flowing water at cut face (e.g. w01 [62,31,-37]): directly scoop nearby level=0 source (e.g. [62,32,-37])!
                                ok_ls, found_ls, _ = await self.ex._substep(
                                    self.ctx, 'find_blocks',
                                    {'block': 'water', 'radius': 4, 'limit': 8, 'properties': {'level': 0}},
                                    record_step=False,
                                )
                                if ok_ls and isinstance(found_ls, list):
                                    cp_ls = self.ctx.obs.get('position') or {'x': 0, 'y': 0, 'z': 0}
                                    for ent_ls in sorted(
                                        (e for e in found_ls if isinstance(e, dict) and isinstance(e.get('position'), dict)),
                                        key=lambda e: _dist3(cp_ls, e['position']),
                                    )[:3]:
                                        ep_ls = ent_ls['position']
                                        if _dist3(cp_ls, ep_ls) <= 4.5:
                                            await self.ex._substep(
                                                self.ctx, 'interact_with_item',
                                                {'position': {'x': int(ep_ls['x']), 'y': int(ep_ls['y']), 'z': int(ep_ls['z'])}, 'item': 'bucket'},
                                            )
                                            await self.ex._refresh_obs(self.ctx)
                                            if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                                                break
                            if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                                await self._relocate_for_descent(last_err_msg='water aquifer direct scoop', attempt=0)
                                return True
                            # Wave-43 (W43-2B): Blacklist un-scoopable water cell (e.g. w04 [64,51,93]) and rotate heading!
                            unreach_n.add(('water', int(wpos['x']), int(wpos['y']), int(wpos['z'])))
                            if uw_cands:
                                unreach_n.add(('water', int(uw_cands[0]['x']), int(uw_cands[0]['y']), int(uw_cands[0]['z'])))
                            tun_idx += 1
                        if await self._rescue_submerged_in_water():
                            await self._relocate_for_descent(last_err_msg='submerged water tunnel rescue', attempt=0)
                            return True
                        tun_idx += 1
                if await self._try_acquire_local_water(radius_water=10, radius_ice=8):
                    await self._relocate_for_descent(last_err_msg='water aquifer after night tunnel scoop', attempt=0)
                    return True
            if not bool((self.ctx.obs.get('time') or {}).get('is_day', self.ctx.obs.get('is_day', False))):
                return int(self.ctx.inventory().get('water_bucket', 0)) > 0

        # Daytime high-cliff ocean edge (world-03 Y=79 above deep water): descend safely toward sea level Y=63!
        cur_y_after = float((self.ctx.obs.get('position') or {}).get('y', 64))
        if cur_y_after >= 70.0:
            for c_idx in range(2):
                if float((self.ctx.obs.get('position') or {}).get('y', 64)) <= 65.0:
                    break
                await self.ex._substep(
                    self.ctx, 'dig_staircase',
                    self._with_dig_tool({'direction': CARDINAL_HEADINGS[c_idx % 4], 'steps': 6}, tunnel=True, protected=True),
                    record_step=False,
                )
                await self.ex._refresh_obs(self.ctx)
                if await self._try_acquire_local_water(radius_water=48, radius_ice=36):
                    return True

        # Craft a fresh stone_pickaxe once safely on the surface before patrolling/descending
        await self._ensure_disposable_dig_pickaxe()

        # Surface arid-biome long-range water search (deserts/badlands/plains): use persistent SurfaceExplorer + low-elevation gradient toward Y=62 rivers/oceans!
        if cur_y_after >= 56.0 and hasattr(self.ex, '_surface_explorer') and not await self._has_solid_ceiling(max_h=6):
            explorer = self.ex._surface_explorer
            for _ in range(10):
                is_day_pat = (self.ctx.obs.get('time') or {}).get('is_day')
                if is_day_pat is None:
                    is_day_pat = self.ctx.obs.get('is_day', True)
                if not bool(is_day_pat):
                    break
                cur_p = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                sx, sy, sz = float(cur_p.get('x', 0)), float(cur_p.get('y', 64)), float(cur_p.get('z', 0))
                wp = explorer.propose_waypoint(sx, sz, step=26)
                await self.ex._stepwise_move(self.ctx, {'x': wp['x'], 'z': wp['z']}, max_hop=14.0)
                await self.ex._refresh_obs(self.ctx)
                end_p = self.ctx.obs.get('position') or cur_p
                explorer.record_move(
                    sx, sz, float(end_p.get('x', sx)), float(end_p.get('z', sz)), wp,
                    in_water=bool(self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged')),
                )
                if await self._try_acquire_local_water(radius_water=64, radius_ice=36):
                    return True
        return int(self.ctx.inventory().get('water_bucket', 0)) > 0

    async def _relocate_for_descent(self, last_err_msg: str = '', attempt: int = 0) -> bool:
        """Escape tree canopy (leaves), riverbanks, or underground water aquifers blocking all 4 staircase headings."""
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cx, cy, cz = float(cur.get('x', 0)), float(cur.get('y', 64)), float(cur.get('z', 0))
        msg_l = str(last_err_msg or '').lower()

        # Case A: Standing on tree canopy / leaves (e.g. dark_oak_leaves at Y=90) -> find real ground below or step off canopy!
        if cy >= 62.0 and ('leaves' in msg_l or 'log' in msg_l):
            for ground_blk in ('grass_block', 'dirt', 'stone', 'podzol', 'coarse_dirt'):
                ok_g, found_g, _ = await self.ex._substep(
                    self.ctx, 'find_blocks', {'block': ground_blk, 'radius': 24, 'limit': 24}, record_step=False
                )
                if ok_g and isinstance(found_g, list) and found_g:
                    cands = []
                    for ent in found_g:
                        p = ent.get('position') if isinstance(ent, dict) else None
                        if isinstance(p, dict) and float(p.get('y', cy)) <= cy - 2.0 and float(p.get('y', cy)) >= 58.0:
                            cands.append((_dist3(cur, p), p))
                    cands.sort(key=lambda x: x[0])
                    for _, gp in cands[:4]:
                        g_feet = (int(gp['x']), int(gp['y']) + 1, int(gp['z']))
                        if (await self._inspect(g_feet)) in AIR_BLOCKS:
                            await self.ex._stepwise_move(self.ctx, _pt(*g_feet), max_hop=10.0, arrival_dist=2.5)
                            await self.ex._refresh_obs(self.ctx)
                            new_p = self.ctx.obs.get('position') or cur
                            if float(new_p.get('y', cy)) <= cy - 2.0 or _dist3(cur, new_p) >= 5.0:
                                return True
            # Fallback: break leaf block directly beneath feet if solid/safe below, or walk outward 12 blocks
            below_pos = (int(math.floor(cx)), int(math.floor(cy)) - 1, int(math.floor(cz)))
            below_name = await self._inspect(below_pos)
            if 'leaves' in below_name:
                await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*below_pos), 'collect': False, 'tool': 'hand'}, record_step=False)
                await self.ex._refresh_obs(self.ctx)
                return True

        # Case B: Surface riverbank / coastal water (Y>=58) -> walk inland onto higher dry solid ground!
        if cy >= 58.0:
            for ground_blk in ('grass_block', 'stone', 'dirt', 'sandstone', 'sand'):
                ok_g, found_g, _ = await self.ex._substep(
                    self.ctx, 'find_blocks', {'block': ground_blk, 'radius': 32, 'limit': 32}, record_step=False
                )
                if ok_g and isinstance(found_g, list) and found_g:
                    cands = []
                    for ent in found_g:
                        p = ent.get('position') if isinstance(ent, dict) else None
                        if not isinstance(p, dict):
                            continue
                        d_h = math.hypot(float(p['x']) - cx, float(p['z']) - cz)
                        py = float(p.get('y', cy))
                        if d_h >= 8.0 and py >= max(63.0, cy):
                            # Prefer dry ground slightly higher than sea level Y=62
                            cands.append((abs(d_h - 14.0) - min(6.0, py - 62.0), p))
                    cands.sort(key=lambda x: x[0])
                    for _, gp in cands[:4]:
                        g_feet = (int(gp['x']), int(gp['y']) + 1, int(gp['z']))
                        if (await self._inspect(g_feet)) in AIR_BLOCKS:
                            await self.ex._stepwise_move(self.ctx, _pt(*g_feet), max_hop=12.0, arrival_dist=3.0)
                            await self.ex._refresh_obs(self.ctx)
                            new_p = self.ctx.obs.get('position') or cur
                            if math.hypot(float(new_p.get('x', cx)) - cx, float(new_p.get('z', cz)) - cz) >= 5.0:
                                return True
            # 8-direction peninsula-safe inland step fallback
            dirs = ((14, 0), (0, 14), (-14, 0), (0, -14), (12, 12), (-12, 12), (12, -12), (-12, -12))
            for k in range(len(dirs)):
                dx, dz = dirs[(attempt * 2 + k) % len(dirs)]
                await self.ex._substep(
                    self.ctx,
                    'navigate_1321',
                    {'position': {'x': int(round(cx + dx)), 'y': int(round(cy)), 'z': int(round(cz + dz))}, 'range': 3.0, 'allow_partial': True, 'timeout': 3500},
                    record_step=False,
                )
                await self.ex._refresh_obs(self.ctx)
                new_p = self.ctx.obs.get('position') or cur
                if math.hypot(float(new_p.get('x', cx)) - cx, float(new_p.get('z', cz)) - cz) >= 4.0:
                    return True
            return False

        # Case C: Underground water aquifer (Y<58)
        # C0) If water spilled from an overhead/side breach into our own head/ceiling cell (Wave-20 w01 [-195,38,-325]!), plug it first!
        if 'lava' not in msg_l and hasattr(self.ex, '_plug_water_breach_hole'):
            fx_r, fy_r, fz_r = int(math.floor(cx)), int(math.floor(cy)), int(math.floor(cz))
            plugged_any = False
            if getattr(self.ex, '_last_water_breach_pos', None) is not None:
                if await self.ex._plug_water_breach_hole(self.ctx):
                    plugged_any = True
            for p_cand in ((fx_r, fy_r + 2, fz_r), (fx_r + 1, fy_r + 2, fz_r), (fx_r - 1, fy_r + 2, fz_r), (fx_r, fy_r + 2, fz_r + 1), (fx_r, fy_r + 2, fz_r - 1)):
                if (await self._inspect(p_cand)) == 'water':
                    if await self.ex._plug_water_breach_hole(self.ctx, p_cand):
                        plugged_any = True
            if plugged_any:
                await self.ex.game.wait_action(0.45)
                await self.ex._refresh_obs(self.ctx)
        # C1) Fast /get_section dry-rock landing scan (<5ms): walk straight out of water onto confirmed dry rock!
        # NEVER run blind navigate_1321 near lava (fixes w01 @04:59:24 walking into lava fall on blocked_cut:lava!).
        section_cache = getattr(self.ex, '_section_cache', None)
        if section_cache is not None and 'lava' not in msg_l:
            dry_landings = await section_cache.find_dry_rock_landing(
                int(math.floor(cx)), int(math.floor(cy)), int(math.floor(cz)), radius=12,
            )
            if dry_landings:
                for lx, ly, lz in dry_landings[:4]:
                    c1_ok, c1_res, _ = await self.ex._substep(
                        self.ctx,
                        'navigate_1321',
                        {'position': _pt(lx, ly, lz), 'range': 1.5, 'allow_partial': True, 'timeout': 4500},
                        record_step=False,
                    )
                    await self.ex._refresh_obs(self.ctx)
                    new_p = self.ctx.obs.get('position') or cur
                    in_w = bool(self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged'))
                    if not in_w and math.hypot(float(new_p.get('x', cx)) - cx, float(new_p.get('z', cz)) - cz) >= 2.5:
                        return True
                    # Wave-45 (#1): If blocked by deep water while already in water (and no lava), retry with allow_water=True!
                    c1_msg = str(c1_res.get('message', '')).lower() if isinstance(c1_res, dict) else ''
                    if (
                        in_w
                        and not c1_ok
                        and isinstance(c1_res, dict)
                        and c1_res.get('code') == 'unsafe_route'
                        and 'water' in c1_msg
                        and 'lava' not in c1_msg
                    ):
                        await self.ex._substep(
                            self.ctx,
                            'navigate_1321',
                            {'position': _pt(lx, ly, lz), 'range': 1.5, 'allow_partial': True, 'timeout': 4500, 'allow_water': True},
                            record_step=False,
                        )
                        await self.ex._refresh_obs(self.ctx)
                        new_p = self.ctx.obs.get('position') or cur
                        in_w = bool(self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged'))
                        if not in_w and math.hypot(float(new_p.get('x', cx)) - cx, float(new_p.get('z', cz)) - cz) >= 2.5:
                            return True

        # C2) Tunnel horizontally 2x4 blocks (schema max steps=4!) across all 4 headings to bypass aquifer wall
        for k in range(4):
            t_dir = CARDINAL_HEADINGS[(attempt + k) % 4]
            t_ok, _, _ = await self.ex._substep(
                self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': t_dir, 'steps': 4}, tunnel=True, protected=True), record_step=False
            )
            await self.ex._refresh_obs(self.ctx)
            if t_ok:
                await self.ex._substep(
                    self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': t_dir, 'steps': 4}, tunnel=True, protected=True), record_step=False
                )
                await self.ex._refresh_obs(self.ctx)
            new_p = self.ctx.obs.get('position') or cur
            if t_ok or math.hypot(float(new_p.get('x', cx)) - cx, float(new_p.get('z', cz)) - cz) >= 3.0:
                return True

        # C3) Try ascending 4 steps out of flooded pocket across ALL 4 headings (strictly Y<=46 at night!), then tunnel horizontally
        is_day_rel = (self.ctx.obs.get('time') or {}).get('is_day')
        if is_day_rel is None:
            is_day_rel = self.ctx.obs.get('is_day', False)
        for a_rot in range(4):
            cur_y_rel = float((self.ctx.obs.get('position') or {}).get('y', cy))
            if not bool(is_day_rel) and cur_y_rel >= 44.0:
                break
            step_cap = 4 if bool(is_day_rel) else max(1, min(4, int(46.0 - cur_y_rel)))
            climbed = await self._ascend_staircase_steps(CARDINAL_HEADINGS[(attempt + a_rot) % 4], steps=step_cap)
            if climbed >= 2:
                for k in range(4):
                    t_dir = CARDINAL_HEADINGS[(attempt + a_rot + k + 1) % 4]
                    t_ok, _, _ = await self.ex._substep(
                        self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': t_dir, 'steps': 4}, tunnel=True, protected=True), record_step=False
                    )
                    await self.ex._refresh_obs(self.ctx)
                    if t_ok:
                        await self.ex._substep(
                            self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': t_dir, 'steps': 4}, tunnel=True, protected=True), record_step=False
                        )
                        await self.ex._refresh_obs(self.ctx)
                        return True
                return True

        # C4) Backtrack toward pre-water dry origin if recorded within 48 blocks
        dry_orig = getattr(self, '_dry_origin_before_water', None)
        if dry_orig is not None:
            d_orig = _dist3(cur, dry_orig)
            if 4.0 <= d_orig <= 48.0:
                await self.ex._stepwise_move(self.ctx, _pt(*dry_orig), max_hop=10.0, arrival_dist=2.5)
                await self.ex._refresh_obs(self.ctx)
                new_p = self.ctx.obs.get('position') or cur
                if not (self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged')) and _dist3(cur, new_p) >= 3.0:
                    return True
        return False

    async def _find_lava_pool(self, max_segments: int = 20, *, exclude: set[tuple[int, int, int]] | None = None) -> list[dict]:
        """Find nearby lava blocks, descending to Y=-54 and tunneling safely if needed."""
        excluded = exclude or set()
        async def _scan() -> list[dict]:
            ok, found, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': 'lava', 'radius': 64, 'limit': 40}, record_step=False)
            if ok and isinstance(found, list):
                out = []
                for e in found:
                    if not (isinstance(e, dict) and isinstance(e.get('position'), dict)):
                        continue
                    lp = e['position']
                    if (int(lp['x']), int(lp['y']), int(lp['z'])) in excluded:
                        continue
                    out.append(e)
                return out
            return []

        lava = await _scan()
        if lava:
            return lava

        cur_y0 = float((self.ctx.obs.get('position') or {}).get('y', 64))
        eff_segments = max(max_segments, min(28, int(max(0.0, cur_y0 + 54.0) / 7.0) + 6)) if cur_y0 > -40.0 else max_segments

        await self._escape_surface_water_to_shore()
        heading_idx = 0
        consecutive_blocked = 0
        relocate_attempts = 0
        last_err_msg = ''
        for _ in range(eff_segments):
            cur_y = float((self.ctx.obs.get('position') or {}).get('y', 64))
            if 55.0 <= cur_y <= 65.0:
                await self._escape_surface_water_to_shore()
                cur_y = float((self.ctx.obs.get('position') or {}).get('y', 64))
            heading = CARDINAL_HEADINGS[heading_idx % 4]
            if cur_y > -48:
                ok, res_or_err, _ = await self._safe_descend_staircase(heading, steps=8)
            else:
                ok, res_or_err, _ = await self.ex._substep(
                    self.ctx,
                    'dig_tunnel',
                    self._with_dig_tool({'direction': heading, 'steps': 4}, tunnel=True, protected=True),
                )
            await self.ex._refresh_obs(self.ctx)
            new_y = float((self.ctx.obs.get('position') or {}).get('y', cur_y))
            if not ok and isinstance(res_or_err, dict):
                code = res_or_err.get('code') or ''
                last_err_msg = str(res_or_err.get('message') or code)
                details = res_or_err.get('details') if isinstance(res_or_err.get('details'), dict) else {}
                if code in ('liquid_at_cut', 'blocked_cut') and (details.get('block') == 'lava' or 'lava' in last_err_msg.lower()):
                    lava = await _scan()
                    if lava:
                        return lava
                heading_idx += 1
                if cur_y > -48 and (cur_y - new_y) < 1.5:
                    consecutive_blocked += 1
                else:
                    consecutive_blocked = 0
            elif ok and isinstance(res_or_err, dict) and res_or_err.get('stopped') == 'iron_exposed':
                ore_p = res_or_err.get('ore_position')
                if isinstance(ore_p, dict) and {'x', 'y', 'z'} <= set(ore_p.keys()):
                    opos = (int(ore_p['x']), int(ore_p['y']), int(ore_p['z']))
                    if await self._is_safe_to_dig(opos):
                        await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*opos), 'collect': True}, record_step=False)
                        await self.ex._refresh_obs(self.ctx)
                if int(res_or_err.get('steps_completed') or 0) == 0:
                    heading_idx += 1
                    if cur_y > -48 and (cur_y - new_y) < 1.5:
                        consecutive_blocked += 1
                else:
                    consecutive_blocked = 0
            else:
                consecutive_blocked = 0

            if consecutive_blocked >= 4 and cur_y > -48 and relocate_attempts < 4:
                await self._relocate_for_descent(last_err_msg=last_err_msg, attempt=relocate_attempts)
                relocate_attempts += 1
                consecutive_blocked = 0

            lava = await _scan()
            if lava:
                return lava
            if cur_y <= -48:
                heading_idx += 1
        return []

    async def _select_lava_casting_bank(self, lava_entries: list[dict], *, exclude: set[tuple[int, int, int]] | None = None) -> dict | None:
        """Pick a safe solid bank beside a lava source with open air above lava; supports carving into solid deepslate lava-sea walls."""
        excluded = exclude or set()
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': -54, 'z': 0}
        cur_y = float(cur.get('y', -54))
        sources = [e for e in lava_entries if _is_liquid_source(e)] or list(lava_entries)
        # Prefer lava at same level or Y<=-48 lava sea over high mid-level waterfalls!
        def _lava_rank(e):
            p = e['position']
            ly = float(p.get('y', 0))
            dy_pen = abs(ly - cur_y) * 1.5
            sea_bonus = -12.0 if ly <= -48.0 else 0.0
            return _dist3(cur, p) + dy_pen + sea_bonus
        sources.sort(key=_lava_rank)

        carveable_open_stand = None
        carveable_wall_bank = None
        obsidian_crust_bank = None
        obsidian_crust_bank_obs_floor = None
        carveable_capped_bank = None
        checked_surface: set[tuple[int, int, int]] = set()

        async def _eval_bank_at(slx: int, sly: int, slz: int, dx: int, dz: int):
            nonlocal carveable_open_stand, carveable_wall_bank
            bank = (slx + dx, sly, slz + dz)
            pour = (slx + dx, sly + 1, slz + dz)
            pour_head = (slx + dx, sly + 2, slz + dz)
            stand_floor = (slx + 2 * dx, sly, slz + 2 * dz)
            stand_feet = (slx + 2 * dx, sly + 1, slz + 2 * dz)
            stand_head = (slx + 2 * dx, sly + 2, slz + 2 * dz)
            if _is_non_solid_bank(await self._inspect(bank)):
                return None
            if _is_non_solid_bank(await self._inspect(stand_floor)):
                return None
            sf_name = await self._inspect(stand_feet)
            sh_name = await self._inspect(stand_head)
            p_name = await self._inspect(pour)
            ph_name = await self._inspect(pour_head)
            if sf_name in AIR_BLOCKS and sh_name in AIR_BLOCKS:
                if p_name in AIR_BLOCKS and ph_name in AIR_BLOCKS:
                    return {'lava': (slx, sly, slz), 'bank': bank, 'pour': pour, 'stand': stand_feet, 'carve': []}
                if carveable_open_stand is None and p_name not in LIQUID_BLOCKS and ph_name not in LIQUID_BLOCKS:
                    to_carve = [c for c, n in ((pour, p_name), (pour_head, ph_name)) if n not in AIR_BLOCKS and n not in UNDIGGABLE_BLOCKS]
                    if to_carve:
                        carveable_open_stand = {'lava': (slx, sly, slz), 'bank': bank, 'pour': pour, 'stand': stand_feet, 'carve': to_carve}
            elif carveable_wall_bank is None:
                # Solid deepslate wall bordering a real Y=-55 lava sea: tunnel to stand, then carve pour/pour_head!
                wall_cells = ((stand_feet, sf_name), (stand_head, sh_name), (pour, p_name), (pour_head, ph_name))
                if all(n not in LIQUID_BLOCKS and n not in UNDIGGABLE_BLOCKS and n != 'unknown' for _, n in wall_cells):
                    to_carve = [c for c, n in ((pour, p_name), (pour_head, ph_name)) if n not in AIR_BLOCKS]
                    carveable_wall_bank = {
                        'lava': (slx, sly, slz), 'bank': bank, 'pour': pour, 'stand': stand_feet,
                        'carve': to_carve, 'tunnel_to_stand': True,
                    }
            return None

        surface_seeds: list[tuple[int, int, int]] = []
        for entry in sources[:32]:
            lp = entry['position']
            lx, ly, lz = int(lp['x']), int(lp['y']), int(lp['z'])
            if (lx, ly, lz) in excluded:
                continue
            # If find_blocks returned a submerged deep lava cell (Y=-58 under Y=-55 lava sea), climb up to the lava surface!
            above_lava = await self._inspect((lx, ly + 1, lz))
            steps_up = 0
            while above_lava == 'lava' and steps_up < 8:
                ly += 1
                steps_up += 1
                above_lava = await self._inspect((lx, ly + 1, lz))
            if (lx, ly, lz) in excluded or (lx, ly, lz) in checked_surface:
                continue
            if above_lava not in AIR_BLOCKS:
                # Wave-44 (#2 + #4C): Existing obsidian crust directly above lava (Y=-55 obsidian over Y=-56 lava):
                # NEVER dry-carve obsidian in Tier-4 (kills bot underfoot & burns drops in lava, and causes empty Y=-55 side pours!).
                # Instead, if open air sits above the crust (Y=ly+2) with a dry bank beside the crust, pour water ON TOP (Y=ly+2, carve=[])
                # so _mine_safe_obsidian_nearby safely mines the crust while water cools the lava below.
                if above_lava == 'obsidian':
                    if obsidian_crust_bank is None and (await self._inspect((lx, ly + 2, lz))) in AIR_BLOCKS:
                        crust_y = ly + 1
                        for dx, dz in CARDINAL_2D:
                            bank = (lx + dx, crust_y, lz + dz)
                            pour = (lx + dx, crust_y + 1, lz + dz)
                            pour_head = (lx + dx, crust_y + 2, lz + dz)
                            stand_floor = (lx + 2 * dx, crust_y, lz + 2 * dz)
                            stand_feet = (lx + 2 * dx, crust_y + 1, lz + 2 * dz)
                            stand_head = (lx + 2 * dx, crust_y + 2, lz + 2 * dz)
                            bank_n = await self._inspect(bank)
                            sfloor_n = await self._inspect(stand_floor)
                            if _is_non_solid_bank(bank_n) or _is_non_solid_bank(sfloor_n):
                                continue
                            if (
                                (await self._inspect(pour)) in AIR_BLOCKS
                                and (await self._inspect(pour_head)) in AIR_BLOCKS
                                and (await self._inspect(stand_feet)) in AIR_BLOCKS
                                and (await self._inspect(stand_head)) in AIR_BLOCKS
                            ):
                                cand_crust = {
                                    'lava': (lx, ly, lz), 'bank': bank, 'pour': pour, 'stand': stand_feet,
                                    'carve': [], 'obsidian_crust': True,
                                }
                                if bank_n != 'obsidian' and sfloor_n != 'obsidian':
                                    obsidian_crust_bank = cand_crust
                                    break
                                if obsidian_crust_bank_obs_floor is None:
                                    obsidian_crust_bank_obs_floor = cand_crust
                    continue
                # Tier-4: deepslate-capped Y<=-48 lava pocket/sea (w04 at Y=-55 with deepslate roof at Y=-54!).
                # Tunnel horizontally at Y=ly+1 (safely above lava), carve pour/pour_head + above_lava roof block!
                if (
                    carveable_capped_bank is None
                    and ly <= -48
                    and above_lava != 'obsidian'
                    and above_lava not in LIQUID_BLOCKS
                    and above_lava not in UNDIGGABLE_BLOCKS
                    and above_lava != 'unknown'
                ):
                    above2 = await self._inspect((lx, ly + 2, lz))
                    if above2 != 'obsidian' and above2 not in LIQUID_BLOCKS and above2 not in UNDIGGABLE_BLOCKS and above2 != 'unknown':
                        for dx, dz in CARDINAL_2D:
                            bank = (lx + dx, ly, lz + dz)
                            pour = (lx + dx, ly + 1, lz + dz)
                            pour_head = (lx + dx, ly + 2, lz + dz)
                            stand_floor = (lx + 2 * dx, ly, lz + 2 * dz)
                            stand_feet = (lx + 2 * dx, ly + 1, lz + 2 * dz)
                            stand_head = (lx + 2 * dx, ly + 2, lz + 2 * dz)
                            if _is_non_solid_bank(await self._inspect(bank)) or _is_non_solid_bank(await self._inspect(stand_floor)):
                                continue
                            sf_n = await self._inspect(stand_feet)
                            sh_n = await self._inspect(stand_head)
                            p_n = await self._inspect(pour)
                            ph_n = await self._inspect(pour_head)
                            cells = ((stand_feet, sf_n), (stand_head, sh_n), (pour, p_n), (pour_head, ph_n))
                            if all(n != 'obsidian' and n not in LIQUID_BLOCKS and n not in UNDIGGABLE_BLOCKS and n != 'unknown' for _, n in cells):
                                to_carve = [c for c, n in ((pour, p_n), (pour_head, ph_n), ((lx, ly + 1, lz), above_lava), ((lx, ly + 2, lz), above2)) if n not in AIR_BLOCKS]
                                carveable_capped_bank = {
                                    'lava': (lx, ly, lz), 'bank': bank, 'pour': pour, 'stand': stand_feet,
                                    'carve': to_carve, 'tunnel_to_stand': True, 'capped_lava': True,
                                }
                                break
                continue
            checked_surface.add((lx, ly, lz))
            surface_seeds.append((lx, ly, lz))
            for dx, dz in CARDINAL_2D:
                direct = await _eval_bank_at(lx, ly, lz, dx, dz)
                if direct is not None:
                    return direct

        if carveable_open_stand is not None:
            return carveable_open_stand
        if carveable_wall_bank is not None:
            return carveable_wall_bank

        # Shoreline ray-march for giant Y=-55 lava seas where all 40 returned blocks are interior sea cells!
        # Step outward from surface lava cells toward the player (and all 4 cardinal rays) until hitting the solid bank!
        px_c = float(cur.get('x', 0))
        pz_c = float(cur.get('z', 0))
        for lx, ly, lz in surface_seeds[:6]:
            dx_p = px_c - lx
            dz_p = pz_c - lz
            rays = sorted(CARDINAL_2D, key=lambda d: -(d[0] * dx_p + d[1] * dz_p))
            for rdx, rdz in rays:
                rx, rz = lx, lz
                for _step in range(1, 16):
                    nx, nz = rx + rdx, rz + rdz
                    bname = await self._inspect((nx, ly, nz))
                    if bname == 'lava':
                        rx, rz = nx, nz
                        continue
                    if bname == 'unknown' or bname in AIR_BLOCKS or bname in LIQUID_BLOCKS:
                        break
                    # Found a solid shoreline wall at (nx, ly, nz) directly bordering lava at (rx, ly, rz)!
                    if (rx, ly, rz) not in excluded and (await self._inspect((rx, ly + 1, rz))) in AIR_BLOCKS:
                        direct = await _eval_bank_at(rx, ly, rz, rdx, rdz)
                        if direct is not None:
                            return direct
                    break
            if carveable_open_stand is not None:
                return carveable_open_stand
            if carveable_wall_bank is not None:
                return carveable_wall_bank
        return carveable_open_stand or carveable_wall_bank or obsidian_crust_bank or obsidian_crust_bank_obs_floor or carveable_capped_bank

    async def _clear_path_and_pickup_obsidian(self, target_obsidian: int, *, max_dist: float = 6.0) -> int:
        """Wave-41 (W41-1A): Sweep obsidian drops AND clear 1-2 safe headroom rocks if path_not_found blocks
        walking to obsidian sitting on dry rock right in front of a 2-high tunnel (fixes world-04 leaving 12 obsidian 1.8m away!)."""
        before_tot = int(self.ctx.inventory().get('obsidian', 0))
        if before_tot >= target_obsidian:
            return 0
        if hasattr(self.ex, '_pickup_valuable_drops'):
            await self.ex._pickup_valuable_drops(self.ctx, max_dist=max_dist, targets=frozenset(('obsidian',)))
            await self.ex._refresh_obs(self.ctx)
        if int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian:
            return max(0, int(self.ctx.inventory().get('obsidian', 0)) - before_tot)
        # Inspect remaining obsidian drops on dry ground within max_dist
        cur_p = self.ctx.obs.get('position') or {'x': 0, 'y': 0, 'z': 0}
        fx = int(math.floor(float(cur_p.get('x', 0))))
        fy = int(math.floor(float(cur_p.get('y', 0))))
        fz = int(math.floor(float(cur_p.get('z', 0))))
        obs_drops = []
        for e in (self.ctx.obs.get('nearby_entities') or []):
            if not isinstance(e, dict):
                continue
            raw_it = str(e.get('item') or e.get('item_name') or '').removeprefix('minecraft:').lower()
            if not (raw_it == 'obsidian' or raw_it.startswith('obsidianx')):
                continue
            ep = e.get('position') or e.get('pos')
            if isinstance(ep, (list, tuple)) and len(ep) == 3:
                ep = {'x': ep[0], 'y': ep[1], 'z': ep[2]}
            if not isinstance(ep, dict) or 'x' not in ep:
                continue
            d3 = _dist3(cur_p, ep)
            if d3 <= max_dist:
                obs_drops.append((d3, int(math.floor(float(ep['x']))), int(math.floor(float(ep['y']))), int(math.floor(float(ep['z'])))))
        obs_drops.sort(key=lambda t: t[0])
        clearable_rock = {
            'stone', 'granite', 'diorite', 'andesite', 'deepslate', 'tuff',
            'cobblestone', 'cobbled_deepslate', 'dirt', 'gravel', 'netherrack', 'calcite', 'dripstone_block',
        }
        for _, tx, ty, tz in obs_drops[:3]:
            if int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian:
                break
            if ty < fy - 2 or ty > fy + 1:
                continue
            floor_b = await self._inspect((tx, ty - 1, tz))
            if floor_b in ('lava', 'flowing_lava', 'air', 'cave_air', 'void_air'):
                continue
            # Clear up to 2 safe headroom/lip rock blocks along the straight horizontal line (NEVER floor y-1!)
            dx_t, dz_t = tx - fx, tz - fz
            step_x = 1 if dx_t > 0 else (-1 if dx_t < 0 else 0)
            step_z = 1 if dz_t > 0 else (-1 if dz_t < 0 else 0)
            cand_cells = []
            for mult in (1, 2):
                cx_c = fx + step_x * mult if abs(dx_t) >= mult else tx
                cz_c = fz + step_z * mult if abs(dz_t) >= mult else tz
                for ch in (fy + 1, fy, ty + 1, ty):
                    if ch >= fy and (cx_c, ch, cz_c) not in cand_cells:
                        cand_cells.append((cx_c, ch, cz_c))
            cleared_any = False
            cleared_n = 0
            for cell in cand_cells:
                if cleared_n >= 3:
                    break
                cname = await self._inspect(cell)
                if cname in clearable_rock and await self._is_safe_to_dig(cell):
                    d_ok, _, _ = await self.ex._substep(
                        self.ctx, 'dig_block',
                        self._with_dig_tool({'position': _pt(*cell), 'collect': False}, cname),
                        record_step=False,
                    )
                    if d_ok:
                        cleared_any = True
                        cleared_n += 1
            if cleared_any:
                await self.ex._refresh_obs(self.ctx)
                await self.ex._substep(
                    self.ctx, 'navigate_1321',
                    {'position': _pt(tx, ty, tz), 'range': 1.1, 'allow_partial': True, 'timeout': 3000},
                    record_step=False,
                )
                await self.ex._refresh_obs(self.ctx)
                if hasattr(self.ex, '_pickup_valuable_drops'):
                    await self.ex._pickup_valuable_drops(self.ctx, max_dist=max_dist, targets=frozenset(('obsidian',)))
                    await self.ex._refresh_obs(self.ctx)
        return max(0, int(self.ctx.inventory().get('obsidian', 0)) - before_tot)

    async def _mine_safe_obsidian_nearby(
        self,
        target_obsidian: int,
        *,
        active_water_pos: tuple[int, int, int] | None = None,
        stand_pos: tuple[int, int, int] | None = None,
    ) -> int:
        # Wave-28A: NEVER mine obsidian with 36/36 full inventory (fixes w01 digging 27 obsidian & picking up 0!)
        if hasattr(self.ex, '_drop_junk_if_full'):
            await self.ex._drop_junk_if_full(self.ctx, min_empty_slots=5, max_drops=8)
        """Mine reachable obsidian blocks up to `target_obsidian`, protecting drops from lava underneath."""
        mined = 0
        pending_drops: list[tuple[int, int, int]] = []
        tried: set[tuple[int, int, int]] = set()
        dry_zero_gain_streak = 0
        stand_nav_fails = 0
        for _ in range(24):
            counted_pending = len(pending_drops) if active_water_pos is not None else 0
            if int(self.ctx.inventory().get('obsidian', 0)) + counted_pending >= target_obsidian:
                break
            ok, found, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': 'obsidian', 'radius': 10, 'limit': 32}, record_step=False)
            if not (ok and isinstance(found, list) and found):
                break
            ref_pos = _pt(*stand_pos) if stand_pos is not None else (self.ctx.obs.get('position') or {'x': 0, 'y': -54, 'z': 0})
            ref_y = int(math.floor(float(ref_pos.get('y', -54))))
            cands = []
            for e in found:
                p = e.get('position') if isinstance(e, dict) else None
                if not isinstance(p, dict):
                    continue
                tup = (int(p['x']), int(p['y']), int(p['z']))
                if tup in tried:
                    continue
                cands.append((_dist3(ref_pos, tup), tup))
            if not cands:
                break
            # Prefer flat/top obsidian layer (y >= ref_y - 1) before digging 2-3 block deep wet pits!
            cands.sort(key=lambda x: (0 if x[1][1] >= ref_y - 1 else 1, x[0]))

            progressed = False
            for dist, opos in cands[:12]:
                counted_pending = len(pending_drops) if active_water_pos is not None else 0
                if int(self.ctx.inventory().get('obsidian', 0)) + counted_pending >= target_obsidian:
                    break
                # When water is actively flowing over lava, ONLY mine obsidian directly within arm's reach (<=3.6) of dry bank
                # so /dig breaks it IN PLACE without walking onto the lava lake or into flowing water (fixes w02 Y=22 lava death!).
                max_d = 3.6 if active_water_pos is not None else 6.5
                if dist > max_d:
                    continue
                tried.add(opos)
                if self._is_underfoot_block(opos):
                    continue
                below = await self._inspect((opos[0], opos[1] - 1, opos[2]))
                above = await self._inspect((opos[0], opos[1] + 1, opos[2]))
                # If lava is directly below, ONLY mine while water covers the top so lava cools immediately on break!
                if below == 'lava' and above != 'water':
                    continue
                # Never breach a lower lava pocket by dry-digging obsidian beside uncovered lava;
                # HOWEVER when water sits directly on top (above == 'water') and we stay on dry bank (defer_collect=True),
                # water immediately pours into the mined cell and cools any adjacent lava safely (fixes natural w03 0/10 obsidian!).
                side_lava = False
                for dx, dz in CARDINAL_2D:
                    if await self._inspect((opos[0] + dx, opos[1], opos[2] + dz)) == 'lava':
                        side_lava = True
                        break
                if side_lava and above != 'water':
                    continue
                # Stand on dry bank when within reach so underwater dig slowdown (5x) & lava walks never trigger
                stand_nav_failed_this_iter = False
                if stand_pos is not None and _dist3(_pt(*stand_pos), opos) <= 4.2:
                    if (await self._inspect(stand_pos)) in AIR_BLOCKS:
                        sn_ok, sn_res, _ = await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*stand_pos), 'range': 0.8, 'timeout': 6000}, record_step=False)
                        await self.ex._refresh_obs(self.ctx)
                        if sn_ok:
                            stand_nav_fails = 0
                        else:
                            stand_nav_failed_this_iter = True
                            sn_code = sn_res.get('code') if isinstance(sn_res, dict) else ''
                            if sn_code in ('timeout', 'unsafe_route', 'path_not_found'):
                                stand_nav_fails += 1
                                # Wave-44 (#4A): Stop 64s timeout storms (11x navigate_1321 timeout) immediately so finally: reclaims water!
                                if stand_nav_fails >= 2 and (active_water_pos is not None or self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged')):
                                    break
                if active_water_pos is not None:
                    cur_chk = self.ctx.obs.get('position') or {}
                    # Never dig obsidian underwater (5x slower = 47s -> dig_unconfirmed) or while drifted onto lava lake!
                    if self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged'):
                        if stand_pos is not None and not stand_nav_failed_this_iter:
                            sn2_ok, sn2_res, _ = await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*stand_pos), 'range': 0.8, 'timeout': 5000}, record_step=False)
                            await self.ex._refresh_obs(self.ctx)
                            cur_chk = self.ctx.obs.get('position') or {}
                            if sn2_ok:
                                stand_nav_fails = 0
                            elif isinstance(sn2_res, dict) and sn2_res.get('code') in ('timeout', 'unsafe_route', 'path_not_found'):
                                stand_nav_fails += 1
                                if stand_nav_fails >= 2:
                                    break
                        if self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged'):
                            continue
                    if isinstance(cur_chk, dict) and 'x' in cur_chk and _dist3(cur_chk, opos) > 3.75:
                        continue
                # Wave-44 (#2): Re-check underfoot hitbox AFTER stand navigation so we NEVER mine out our own footing!
                if self._is_underfoot_block(opos):
                    continue
                before_cnt = int(self.ctx.inventory().get('obsidian', 0))
                # CRITICAL LAVA/WATER SAFETY: when water sits on top (natural waterfall over lava) OR lava is below/beside
                # OR active_water_pos is set, dig with collect=False so /dig breaks IN PLACE and never fails with
                # unsafe_route: lava and deep water while walking to pick up drops (fixes NATCKPT obsidian_ready stopping at 7/10!).
                defer_collect = (below == 'lava') or (active_water_pos is not None) or (above == 'water') or side_lava
                if defer_collect and active_water_pos is None and dist > 4.0:
                    continue
                d_ok, d_res, _ = await self.ex._substep(
                    self.ctx,
                    'dig_block',
                    self._with_dig_tool({'position': _pt(*opos), 'collect': not defer_collect}, 'obsidian'),
                )
                # Wave-44 (#4B): If dig_block broke obsidian and only failed during pickup (details.dug == 'obsidian'),
                # do NOT retry dig_block on air (nothing_to_dig); treat as broken so pending_drops recovers it!
                already_dug = (not d_ok) and isinstance(d_res, dict) and (
                    d_res.get('dug') == 'obsidian'
                    or (isinstance(d_res.get('details'), dict) and d_res['details'].get('dug') == 'obsidian')
                )
                if already_dug:
                    d_ok = True
                elif not d_ok and not defer_collect and dist <= 4.0 and isinstance(d_res, dict) and d_res.get('code') == 'unsafe_route':
                    defer_collect = True
                    d_ok, d_res, _ = await self.ex._substep(
                        self.ctx,
                        'dig_block',
                        self._with_dig_tool({'position': _pt(*opos), 'collect': False}, 'obsidian'),
                    )
                if (defer_collect or already_dug) and d_ok:
                    await self.ex.game.wait_action(0.45)
                await self.ex._refresh_obs(self.ctx)
                after_cnt = int(self.ctx.inventory().get('obsidian', 0))
                gained_now = max(0, after_cnt - before_cnt)
                if d_ok or gained_now > 0:
                    mined += gained_now
                    if gained_now > 0:
                        dry_zero_gain_streak = 0
                    elif active_water_pos is None and d_ok:
                        pending_drops.append(opos)
                        dry_zero_gain_streak += 1
                        if len(pending_drops) >= 2:
                            got_sw = await self._clear_path_and_pickup_obsidian(target_obsidian, max_dist=6.0)
                            mined += got_sw
                            if got_sw > 0:
                                dry_zero_gain_streak = 0
                            pending_drops.clear()
                    elif defer_collect and d_ok:
                        pending_drops.append(opos)
                    progressed = True
                    break
            if not progressed or (active_water_pos is None and dry_zero_gain_streak >= 4):
                break
        if active_water_pos is None and int(self.ctx.inventory().get('obsidian', 0)) < target_obsidian:
            mined += await self._clear_path_and_pickup_obsidian(target_obsidian, max_dist=6.0)
        self._last_pending_obsidian = pending_drops
        return mined

    async def _collect_obsidian(self, target_obsidian: int, *, max_segments: int = 20, get_hot_stuff: bool = True) -> tuple[bool, dict]:
        meta = {'obsidian_mined': 0, 'hot_stuff_scooped': False, 'water_recovered': True}
        if int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian:
            return True, meta

        # 1) First check if safe obsidian already exists nearby (prior cast, natural lava/water overlap, or ruined portal 鈥?0 water bucket needed!)
        meta['obsidian_mined'] += await self._mine_safe_obsidian_nearby(target_obsidian)
        if int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian:
            return True, meta
        # Wave-25A: Safe natural obsidian / ruined portal scan:
        # - Underground (Y < 48): NEVER march 46 blocks blindly through an unlit deepslate mob cavern (fixes w01 min-2 zombie death!)
        #   Only inspect/approach natural obsidian within 16 blocks & |dy| <= 4 when no same-level hostile is within 16 blocks.
        # - Surface daytime (Y >= 48 & is_day): still allows 48-block ruined portal shortcut; NEVER surface at night!
        cur_op0 = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y_ob = float(cur_op0.get('y', 64))
        is_day_ob = (self.ctx.obs.get('time') or {}).get('is_day')
        if is_day_ob is None:
            is_day_ob = self.ctx.obs.get('is_day', True)
        if cur_y_ob < 48.0:
            ob_scan_radius = 16
        elif bool(is_day_ob):
            ob_scan_radius = 48 if int(self.ctx.inventory().get('water_bucket', 0)) <= 0 else 28
        else:
            ob_scan_radius = 16
        nh_ob, _, _ = self._nearest_same_level_hostile(max_dist=16.0)
        ok_ob, found_ob, _ = (False, [], {})
        if nh_ob > 16.0:
            ok_ob, found_ob, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': 'obsidian', 'radius': ob_scan_radius, 'limit': 24}, record_step=False)
        if ok_ob and isinstance(found_ob, list) and found_ob:
            cur_op = self.ctx.obs.get('position') or cur_op0
            ob_pts = []
            for e in found_ob:
                pos_e = e.get('position') if isinstance(e, dict) else None
                if not isinstance(pos_e, dict):
                    continue
                oy_e = float(pos_e.get('y', cur_y_ob))
                if not bool(is_day_ob) and oy_e > 44.0:
                    continue
                if cur_y_ob < 48.0 and (abs(oy_e - cur_y_ob) > 4.0 or _dist3(cur_op, pos_e) > 16.0):
                    continue
                ob_pts.append(pos_e)
            ob_pts.sort(key=lambda pos: _dist3(cur_op, pos))
            if ob_pts:
                ob_t = ob_pts[0]
                if cur_y_ob < 48.0:
                    # Wave-30B: Underground, only take a direct <=2.5s path to nearby obsidian — NEVER route 23s around a dark skeleton cavern!
                    await self.ex._substep(
                        self.ctx, 'navigate_1321',
                        {'position': {'x': int(ob_t['x']), 'y': int(ob_t['y']), 'z': int(ob_t['z'])}, 'range': 2.5, 'timeout': 2500},
                        record_step=False,
                    )
                else:
                    await self.ex._stepwise_move(self.ctx, {'x': int(ob_t['x']), 'z': int(ob_t['z'])}, max_hop=10.0, arrival_dist=3.0)
                await self.ex._refresh_obs(self.ctx)
                cur_op2 = self.ctx.obs.get('position') or cur_op
                if _dist3(cur_op2, ob_t) > 4.5 and abs(float(ob_t.get('y', 0)) - float(cur_op2.get('y', 0))) <= 4.0 and _dist3(cur_op2, ob_t) <= 32.0:
                    for _ in range(4):
                        p_now = self.ctx.obs.get('position') or cur_op2
                        if _dist3(p_now, ob_t) <= 4.0:
                            break
                        dx_o = float(ob_t['x']) - float(p_now.get('x', 0))
                        dz_o = float(ob_t['z']) - float(p_now.get('z', 0))
                        tun_dir = ('east' if dx_o > 0 else 'west') if abs(dx_o) >= abs(dz_o) else ('south' if dz_o > 0 else 'north')
                        t_ok, _, _ = await self.ex._substep(self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': tun_dir, 'steps': 4}, tunnel=True, protected=True), record_step=False)
                        await self.ex._refresh_obs(self.ctx)
                        if not t_ok:
                            break
                meta['obsidian_mined'] += await self._mine_safe_obsidian_nearby(target_obsidian)
                if int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian:
                    return True, meta

        # 1.5) Opportunistic [Hot Stuff] (story/lava_bucket) BEFORE leaving nearby lava to search for water!
        # _sync_bucket_state safely scoops lava and dumps it back into the pool if it is our sole bucket.
        if (
            get_hot_stuff
            and hasattr(self.ex, '_sync_bucket_state')
            and hasattr(self.ex, '_hot_stuff_done')
            and not self.ex._hot_stuff_done(self.ctx)
            and int(self.ctx.inventory().get('water_bucket', 0)) <= 0
            and int(self.ctx.inventory().get('bucket', 0)) > 0
            and int(self.ctx.inventory().get('lava_bucket', 0)) <= 0
        ):
            sync_res = await self.ex._sync_bucket_state(self.ctx, radius_lava=16, radius_water=16, allow_ice_melt=False)
            await self.ex._refresh_obs(self.ctx)
            if isinstance(sync_res, dict) and sync_res.get('hot_stuff'):
                meta['hot_stuff_scooped'] = True

        # 2) Need water_bucket to cast lava into obsidian
        if not await self._ensure_water_bucket():
            return False, {**meta, 'reason': 'need_water_bucket'}

        # 3) Find lava pool and cast water -> mine obsidian -> always scoop water back
        if not hasattr(self.ex, '_rejected_portal_lava') or not isinstance(getattr(self.ex, '_rejected_portal_lava', None), set):
            self.ex._rejected_portal_lava = set()
        cur_y_entry = float((self.ctx.obs.get('position') or {}).get('y', 64))
        last_rej_y = getattr(self.ex, '_rejected_portal_lava_y', None)
        if last_rej_y is not None and (last_rej_y - cur_y_entry) >= 12.0:
            # Player descended >=12 blocks since prior rejection (e.g. Y=-15 -> Y=-53): un-blacklist deep lava sea!
            self.ex._rejected_portal_lava = {
                pos for pos in self.ex._rejected_portal_lava if abs(pos[1] - last_rej_y) <= 10
            }
        self.ex._rejected_portal_lava_y = cur_y_entry
        rejected_lava: set[tuple[int, int, int]] = self.ex._rejected_portal_lava
        cluster_fail_counts: dict[tuple[int, int, int], int] = {}
        last_lava_fail = 'no_lava_pool_found'
        max_cycles = 16
        for cycle in range(max_cycles):
            if int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian:
                break
            cur_y_cyc = float((self.ctx.obs.get('position') or {}).get('y', 64))
            if cur_y_cyc <= -46.0 and getattr(self.ex, '_rejected_portal_lava_y', cur_y_cyc) > -42.0:
                rejected_lava.difference_update({pos for pos in list(rejected_lava) if pos[1] <= -48})
                self.ex._rejected_portal_lava_y = cur_y_cyc
            lava = await self._find_lava_pool(max_segments=max_segments if cycle == 0 else 4, exclude=rejected_lava)
            if not lava:
                cur_y_empty = float((self.ctx.obs.get('position') or {}).get('y', 64))
                if cur_y_empty <= -55.0 and rejected_lava and cycle < max_cycles - 1:
                    # Wave-24B: Trapped in a deep obsidian/lava pit (Y=-59) with blacklisted lava above -> climb up 3 blocks & unblacklist!
                    climbed_pit = 0
                    for h_off in range(4):
                        c_now = await self._ascend_staircase_steps(CARDINAL_HEADINGS[(cycle + h_off) % 4], steps=4)
                        await self.ex._refresh_obs(self.ctx)
                        climbed_pit += c_now
                        if float((self.ctx.obs.get('position') or {}).get('y', cur_y_empty)) >= cur_y_empty + 2.0:
                            break
                    if climbed_pit > 0 or float((self.ctx.obs.get('position') or {}).get('y', cur_y_empty)) >= cur_y_empty + 1.5:
                        rejected_lava.difference_update({pos for pos in list(rejected_lava) if pos[1] <= -48})
                        continue
                return False, {**meta, 'reason': last_lava_fail if rejected_lava else 'no_lava_pool_found'}

            # Wave-29B: At mid-depths (Y > -40) when we still need >=4 obsidian, skip tiny 1-2 block cave lava drips
            # (like w01 Y=33 single drip!) that risk losing our only water_bucket; descend straight to a real lava pool/Y=-54 lake!
            need_obs_now = target_obsidian - int(self.ctx.inventory().get('obsidian', 0))
            cur_y_drip = float((self.ctx.obs.get('position') or {}).get('y', 64))
            has_lava_level_meta = any(
                isinstance(e, dict) and isinstance(e.get('properties'), dict) and 'level' in e['properties']
                for e in lava
            )
            src_lava_cnt = sum(
                1 for e in lava
                if isinstance(e, dict) and str((e.get('properties') or {}).get('level', '')) == '0'
            )
            # Wave-34C (world-01 Y=-43 overhead flowing lava waterfall): flowing lava (src_lava_cnt==0) NEVER forms obsidian;
            # skip flowing waterfalls at any depth and small mid-depth drips down to Y=-52 so we descend to real Y=-54 source pools!
            if has_lava_level_meta and (src_lava_cnt == 0 or (-52.0 < cur_y_drip < 50.0 and need_obs_now >= 4 and src_lava_cnt < 3)):
                bank = None
            else:
                bank = await self._select_lava_casting_bank(lava, exclude=rejected_lava)
            if bank is None:
                last_lava_fail = 'no_safe_lava_bank'
                cur_yl = float((self.ctx.obs.get('position') or {}).get('y', 64))
                lava_ys = [
                    int(entry['position']['y']) for entry in lava
                    if isinstance(entry, dict) and isinstance(entry.get('position'), dict) and 'y' in entry['position']
                ]
                min_lava_y = min(lava_ys) if lava_ys else -54
                # Wave-45 (#2): Only climb out of a DEEP lava-sea pit (Y<=-48 below Y<=-46 lava);
                # NEVER climb upward at mid-depths (e.g. Y=17) chasing an overhead Y=31 lava waterfall (fixes w01 yo-yo loop!).
                in_deep_lava_pit = (cur_yl <= -55.0) or (cur_yl <= -48.0 and min_lava_y <= -46 and (float(min_lava_y) - cur_yl) <= 6.0 and cur_yl < float(min_lava_y))
                if in_deep_lava_pit and cycle < max_cycles - 1:
                    # Wave-24B: Standing inside a deep pit BELOW the lava surface (e.g. Y=-59 vs lava Y=-58)!
                    # Climb back UP onto dry rock above lava FIRST instead of tunneling horizontally into lava & blacklisting the lake!
                    climbed_up = 0
                    for h_off in range(4):
                        c_now = await self._ascend_staircase_steps(CARDINAL_HEADINGS[(cycle + h_off) % 4], steps=4)
                        await self.ex._refresh_obs(self.ctx)
                        climbed_up += c_now
                        if float((self.ctx.obs.get('position') or {}).get('y', cur_yl)) >= max(cur_yl + 2.0, float(min_lava_y) + 1.0):
                            break
                    if climbed_up > 0 or float((self.ctx.obs.get('position') or {}).get('y', cur_yl)) >= cur_yl + 1.5:
                        rejected_lava.difference_update({pos for pos in list(rejected_lava) if pos[1] <= -48})
                        continue
                for entry in lava:
                    lp = entry.get('position') if isinstance(entry, dict) else None
                    if isinstance(lp, dict):
                        rejected_lava.add((int(lp['x']), int(lp['y']), int(lp['z'])))
                if cycle >= max_cycles - 1:
                    return False, {**meta, 'reason': 'no_safe_lava_bank'}
                # Enclosed mid-level lava has no safe bank: descend rapidly toward Y=-54 lava sea (up to 3 bursts = -24 blocks/cycle)!
                # If surrounded by water aquifer / leaves / cliff (0 descent), relocate onto dry rock FIRST!
                heading_l = CARDINAL_HEADINGS[cycle % 4]
                if cur_yl > -48:
                    hit_lava_desc = False
                    last_desc_err = ''
                    for _ in range(3):
                        if float((self.ctx.obs.get('position') or {}).get('y', 64)) <= -50:
                            break
                        d_ok, d_err, _ = await self._safe_descend_staircase(heading_l, steps=8)
                        await self.ex._refresh_obs(self.ctx)
                        if not d_ok:
                            if isinstance(d_err, dict):
                                last_desc_err = f"{d_err.get('code', '')} {d_err.get('message', '')} {(d_err.get('details') or {}).get('block', '')}"
                                if d_err.get('code') in ('liquid_at_cut', 'blocked_cut') and ((d_err.get('details') or {}).get('block') == 'lava' or 'lava' in last_desc_err.lower()):
                                    hit_lava_desc = True
                                    break
                            heading_l = CARDINAL_HEADINGS[(CARDINAL_HEADINGS.index(heading_l) + 1) % 4]
                    after_yl = float((self.ctx.obs.get('position') or {}).get('y', cur_yl))
                    if not hit_lava_desc and (cur_yl - after_yl) < 1.5:
                        relocated = await self._relocate_for_descent(last_err_msg=last_desc_err, attempt=cycle)
                        if relocated and float((self.ctx.obs.get('position') or {}).get('y', after_yl)) > -48:
                            await self._safe_descend_staircase(heading_l, steps=8)
                            await self.ex._refresh_obs(self.ctx)
                else:
                    t_ok_l, t_err_l, _ = await self.ex._substep(
                        self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': heading_l, 'steps': 4}, tunnel=True, protected=True)
                    )
                    await self.ex._refresh_obs(self.ctx)
                    if not t_ok_l:
                        err_txt = f"{t_err_l.get('code', '')} {t_err_l.get('message', '')}" if isinstance(t_err_l, dict) else ''
                        await self._relocate_for_descent(last_err_msg=err_txt, attempt=cycle)
                continue

            stand = bank['stand']
            pour = bank['pour']
            lava_pos = bank['lava']

            # 3a) If above ANY lava bank (surface lava lake Y=63 from hill Y=73, mid-cave Y=40, or Y=-55 lava sea!), staircase down to stand[1] FIRST!
            cur_pre = self.ctx.obs.get('position') or {'x': 0, 'y': 0, 'z': 0}
            if float(cur_pre.get('y', 0)) > float(stand[1]) + 1.8:
                for _ in range(8):
                    cp = self.ctx.obs.get('position') or cur_pre
                    dy_rem = float(cp.get('y', 0)) - float(stand[1])
                    if dy_rem <= 1.5:
                        break
                    dx_d = float(stand[0]) - float(cp.get('x', 0))
                    dz_d = float(stand[2]) - float(cp.get('z', 0))
                    d_dir = ('east' if dx_d > 0 else 'west') if abs(dx_d) >= abs(dz_d) else ('south' if dz_d > 0 else 'north')
                    d_idx = CARDINAL_HEADINGS.index(d_dir)
                    stepped = False
                    hit_lava_d = False
                    for rot in range(4):
                        try_dir = CARDINAL_HEADINGS[(d_idx + rot) % 4]
                        s_ok, s_err, _ = await self.ex._substep(
                            self.ctx, 'dig_staircase',
                            self._with_dig_tool({'direction': try_dir, 'steps': max(2, min(8, int(round(dy_rem))))}, tunnel=True, protected=True),
                        )
                        await self.ex._refresh_obs(self.ctx)
                        if s_ok:
                            stepped = True
                            break
                        if isinstance(s_err, dict) and s_err.get('code') == 'liquid_at_cut' and (s_err.get('details') or {}).get('block') == 'lava':
                            hit_lava_d = True
                            break
                    if hit_lava_d or not stepped:
                        break

            await self.ex._stepwise_move(self.ctx, _pt(*stand), arrival_dist=1.8)
            await self.ex._refresh_obs(self.ctx)
            cur_at_stand = self.ctx.obs.get('position') or {'x': 0, 'y': 0, 'z': 0}
            # 3b) If separated from stand by solid deepslate wall at same Y (Y=-54 lava sea!), dig a clean tunnel straight to stand!
            if (_dist3(cur_at_stand, stand) > 2.8 and abs(float(cur_at_stand.get('y', 0)) - float(stand[1])) <= 3.5 and _dist3(cur_at_stand, stand) <= 58.0):
                hit_lava_early = False
                for _ in range(16):
                    cp = self.ctx.obs.get('position') or cur_at_stand
                    if _dist3(cp, stand) <= 2.5:
                        break
                    dx_s = float(stand[0]) - float(cp.get('x', 0))
                    dz_s = float(stand[2]) - float(cp.get('z', 0))
                    t_dir = ('east' if dx_s > 0 else 'west') if abs(dx_s) >= abs(dz_s) else ('south' if dz_s > 0 else 'north')
                    t_steps = max(1, min(4, int(max(abs(dx_s), abs(dz_s)))))
                    t_ok, t_res, _ = await self.ex._substep(
                        self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': t_dir, 'steps': t_steps}, tunnel=True, protected=True), record_step=False
                    )
                    await self.ex._refresh_obs(self.ctx)
                    if not t_ok:
                        if isinstance(t_res, dict) and t_res.get('code') == 'liquid_at_cut' and (t_res.get('details') or {}).get('block') == 'lava':
                            hit_lava_early = True
                            break
                        # Try perpendicular axis if primary blocked
                        alt_t = ('south' if dz_s >= 0 else 'north') if t_dir in ('east', 'west') else ('east' if dx_s >= 0 else 'west')
                        t2_ok, t2_res, _ = await self.ex._substep(
                            self.ctx, 'dig_tunnel', self._with_dig_tool({'direction': alt_t, 'steps': 3}, tunnel=True, protected=True), record_step=False
                        )
                        await self.ex._refresh_obs(self.ctx)
                        if not t2_ok:
                            if isinstance(t2_res, dict) and t2_res.get('code') == 'liquid_at_cut' and (t2_res.get('details') or {}).get('block') == 'lava':
                                hit_lava_early = True
                            break
                    elif isinstance(t_res, dict) and t_res.get('stopped') == 'iron_exposed':
                        ore_p = t_res.get('ore_position')
                        if isinstance(ore_p, dict) and {'x', 'y', 'z'} <= set(ore_p.keys()):
                            opos = (int(ore_p['x']), int(ore_p['y']), int(ore_p['z']))
                            if await self._is_safe_to_dig(opos):
                                await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*opos), 'collect': True}, record_step=False)
                                await self.ex._refresh_obs(self.ctx)
                if hit_lava_early:
                    # We just broke directly into the lava sea edge! Re-select local open bank right at our feet!
                    ok_lv, found_lv, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': 'lava', 'radius': 8, 'limit': 16}, record_step=False)
                    if ok_lv and isinstance(found_lv, list) and found_lv:
                        local_bank = await self._select_lava_casting_bank(found_lv, exclude=rejected_lava)
                        if local_bank is not None:
                            bank = local_bank
                            stand = bank['stand']
                            pour = bank['pour']
                            lava_pos = bank['lava']
                await self.ex._stepwise_move(self.ctx, _pt(*stand), arrival_dist=1.8)
                await self.ex._refresh_obs(self.ctx)
                cur_at_stand = self.ctx.obs.get('position') or cur_at_stand
            cy_s2 = float(cur_at_stand.get('y', 0))
            # Wave-45 (#3): If standing >=1 block ABOVE stand/pour (e.g. w02 Y=-53 vs Y=-54), step down onto stand first
            # so a solid floor lip never blocks water reclaim raycast (lost_water_bucket)!
            if cy_s2 > float(pour[1]) + 0.5 and cy_s2 <= float(pour[1]) + 1.8 and _dist3(cur_at_stand, stand) <= 3.2:
                if (await self._inspect(stand)) in AIR_BLOCKS:
                    await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*stand), 'range': 0.8, 'timeout': 4000}, record_step=False)
                    await self.ex._refresh_obs(self.ctx)
                    cur_at_stand = self.ctx.obs.get('position') or cur_at_stand
                    cy_s2 = float(cur_at_stand.get('y', cy_s2))
            in_safe_pour_reach = (
                (_dist3(cur_at_stand, stand) <= 2.8 and -1.2 <= (cy_s2 - float(stand[1])) <= 0.6)
                or (_dist3(cur_at_stand, pour) <= 3.8 and -1.2 <= (cy_s2 - float(pour[1])) <= 0.6)
            )
            if not in_safe_pour_reach:
                # Never pour water from a high ledge or unreachable spot (world-01 Y=-51 -> Y=-54 lost_water_bucket!)
                rejected_lava.add(lava_pos)
                ckey = (lava_pos[0] // 14, lava_pos[1] // 6, lava_pos[2] // 14)
                cluster_fail_counts[ckey] = cluster_fail_counts.get(ckey, 0) + 1
                if cluster_fail_counts[ckey] >= 2:
                    # Reject the entire unreachable lava cluster so we never burn 10 cycles on 10 cells of the same chasm pool!
                    for entry in lava:
                        lp = entry.get('position') if isinstance(entry, dict) else None
                        if isinstance(lp, dict):
                            ex_x, ex_y, ex_z = int(lp['x']), int(lp['y']), int(lp['z'])
                            if math.hypot(ex_x - lava_pos[0], ex_z - lava_pos[2]) <= 16.0 and abs(ex_y - lava_pos[1]) <= 6:
                                rejected_lava.add((ex_x, ex_y, ex_z))
                    if cy_s2 > -48.0:
                        # Escape unreachable mid-level/surface lava pool by descending rapidly toward Y=-54 lava sea!
                        h_esc = cycle % 4
                        blocked_esc = 0
                        last_esc_msg = ''
                        for _ in range(3):
                            if float((self.ctx.obs.get('position') or {}).get('y', cy_s2)) <= -50.0:
                                break
                            e_ok, e_err, _ = await self._safe_descend_staircase(CARDINAL_HEADINGS[h_esc % 4], steps=8)
                            await self.ex._refresh_obs(self.ctx)
                            if not e_ok:
                                if isinstance(e_err, dict) and e_err.get('code') in ('liquid_at_cut', 'blocked_cut') and ((e_err.get('details') or {}).get('block') == 'lava' or 'lava' in str(e_err.get('message', '')).lower()):
                                    break
                                last_esc_msg = str((e_err or {}).get('message') or (e_err or {}).get('code') or '') if isinstance(e_err, dict) else ''
                                h_esc += 1
                                blocked_esc += 1
                        if blocked_esc >= 3:
                            await self._relocate_for_descent(last_err_msg=last_esc_msg, attempt=cycle)
                elif cy_s2 < float(stand[1]) - 1.5:
                    await self._ascend_staircase_steps(CARDINAL_HEADINGS[cycle % 4], steps=4)
                    await self.ex._refresh_obs(self.ctx)
                elif cy_s2 > float(stand[1]) + 1.8:
                    await self._safe_descend_staircase(CARDINAL_HEADINGS[cycle % 4], steps=4)
                    await self.ex._refresh_obs(self.ctx)
                continue

            for cpos in bank.get('carve') or ():
                # Wave-44 (#2): NEVER dry-carve a block supporting the bot's feet OR an obsidian crust over lava!
                if self._is_underfoot_block(cpos):
                    continue
                if await self._is_safe_to_dig(cpos):
                    cname = await self._inspect(cpos)
                    if cname == 'obsidian':
                        continue
                    await self.ex._substep(self.ctx, 'dig_block', self._with_dig_tool({'position': _pt(*cpos), 'collect': False}, cname))
            # Ensure stand cell (and head) are truly clear air; if still solid stone, fall back to current dry standing cell!
            active_stand = stand
            if (await self._inspect(stand)) not in AIR_BLOCKS:
                if await self._is_safe_to_dig(stand):
                    await self.ex._substep(self.ctx, 'dig_block', self._with_dig_tool({'position': _pt(*stand), 'collect': False}, await self._inspect(stand)))
                if (await self._inspect((stand[0], stand[1] + 1, stand[2]))) not in AIR_BLOCKS and await self._is_safe_to_dig((stand[0], stand[1] + 1, stand[2])):
                    await self.ex._substep(self.ctx, 'dig_block', self._with_dig_tool({'position': _pt(stand[0], stand[1] + 1, stand[2]), 'collect': False}, await self._inspect((stand[0], stand[1] + 1, stand[2]))))
                if (await self._inspect(stand)) not in AIR_BLOCKS:
                    cur_s = self.ctx.obs.get('position') or {}
                    if isinstance(cur_s, dict) and 'x' in cur_s:
                        active_stand = (math.floor(float(cur_s['x'])), math.floor(float(cur_s.get('y', stand[1]))), math.floor(float(cur_s['z'])))

            # Hot Stuff (+15 pts) bonus before casting water over the lava pool:
            hot_done = hasattr(self.ex, '_hot_stuff_done') and self.ex._hot_stuff_done(self.ctx)
            if get_hot_stuff and not meta['hot_stuff_scooped'] and not hot_done and not bank.get('obsidian_crust'):
                if (
                    int(self.ctx.inventory().get('lava_bucket', 0)) <= 0
                    and int(self.ctx.inventory().get('bucket', 0)) >= 1
                    and int(self.ctx.inventory().get('water_bucket', 0)) >= 1
                ):
                    await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*lava_pos), 'item': 'bucket'})
                    await self.ex._refresh_obs(self.ctx)
                    if int(self.ctx.inventory().get('lava_bucket', 0)) > 0:
                        meta['hot_stuff_scooped'] = True
                        if hasattr(self.ex, '_hot_stuff_achieved'):
                            self.ex._hot_stuff_achieved = True
                # With only 1 water_bucket (0 spare empty bucket), never risk lost_water_bucket on a pit swap right
                # before casting obsidian (fixes preportal2 world-03!). Only scoop Hot Stuff here when holding >=2 buckets.

            if int(self.ctx.inventory().get('water_bucket', 0)) <= 0:
                return False, {**meta, 'reason': 'lost_water_bucket'}

            # Re-verify bank is truly solid and pour cell is clean air right before pouring (never lose water to pointed_dripstone!)
            if _is_non_solid_bank(await self._inspect(bank['bank'])) or (await self._inspect(pour)) not in AIR_BLOCKS:
                rejected_lava.add(lava_pos)
                continue

            obs_before_cast = int(self.ctx.inventory().get('obsidian', 0))
            wb_before_pour = int(self.ctx.inventory().get('water_bucket', 0))
            # Pour water at bank edge so water flows across lava and converts surface to obsidian
            await self._step_away_from({pour}, preferred=active_stand)
            p_ok, p_res, _ = await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*pour), 'item': 'water_bucket'})
            await self.ex._refresh_obs(self.ctx)
            wb_after_pour = int(self.ctx.inventory().get('water_bucket', 0))
            changed_pour = not (isinstance(p_res, dict) and p_res.get('changed') is False)
            water_placed = (wb_after_pour < wb_before_pour) or (p_ok and changed_pour and wb_after_pour == 0)
            if not water_placed:
                rejected_lava.add(lava_pos)
                continue

            # Anchor strictly to our actual dry pouring position so neither obsidian digging nor water reclaim walks onto the lava lake!
            cur_after_pour = self.ctx.obs.get('position') or {}
            pour_anchor = active_stand
            if isinstance(cur_after_pour, dict) and 'x' in cur_after_pour and not (self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged')):
                pour_anchor = (
                    math.floor(float(cur_after_pour['x'])),
                    math.floor(float(cur_after_pour.get('y', active_stand[1]))),
                    math.floor(float(cur_after_pour['z'])),
                )

            try:
                await self.ex.game.wait_action(0.8)
                gained = await self._mine_safe_obsidian_nearby(target_obsidian, active_water_pos=pour, stand_pos=pour_anchor)
                meta['obsidian_mined'] += gained
            finally:
                # Return to dry pour_anchor BEFORE scooping water back so we NEVER walk out over lava (fixes w02 Y=21 lava death!)
                cur_rec = self.ctx.obs.get('position') or {}
                if isinstance(cur_rec, dict) and 'x' in cur_rec and _dist3(cur_rec, pour_anchor) > 2.2:
                    await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*pour_anchor), 'range': 1.0, 'timeout': 5000}, record_step=False)
                    await self.ex._refresh_obs(self.ctx)
                # ALWAYS scoop water source back! NEVER break early on r_ok when changed=False (fixes preportal world-04!).
                recovered = False
                reclaim_targets = [
                    pour,
                    (pour[0], pour[1] + 1, pour[2]),
                    (pour[0], pour[1] - 1, pour[2]),
                    (pour[0] + 1, pour[1], pour[2]),
                    (pour[0] - 1, pour[1], pour[2]),
                    (pour[0], pour[1], pour[2] + 1),
                    (pour[0], pour[1], pour[2] - 1),
                ]
                for attempt in range(3):
                    if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                        recovered = True
                        break
                    if attempt == 0:
                        await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*pour), 'item': 'bucket'})
                        await self.ex._refresh_obs(self.ctx)
                        if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                            recovered = True
                            break
                    elif attempt == 1:
                        # Wave-41 (W41-1B): Query level=0 water sources FIRST so we NEVER click 5 flowing water
                        # cells while getting swept into lava (fixes world-04 [3155..3171] death!).
                        if self.ctx.obs.get('in_water') or self.ctx.obs.get('submerged') or _dist3(self.ctx.obs.get('position') or _pt(*pour_anchor), pour_anchor) > 3.2:
                            await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*pour_anchor), 'range': 1.0, 'timeout': 4000}, record_step=False)
                            await self.ex._refresh_obs(self.ctx)
                        ok_s1, found_s1, _ = await self.ex._substep(
                            self.ctx, 'find_blocks',
                            {'block': 'water', 'radius': 6, 'limit': 12, 'properties': {'level': 0}},
                            record_step=False,
                        )
                        src_pts_1 = []
                        if ok_s1 and isinstance(found_s1, list):
                            for w_e in found_s1:
                                wp = w_e.get('position') if isinstance(w_e, dict) else None
                                wlvl = (w_e.get('properties') or {}).get('level') if isinstance(w_e, dict) else None
                                if isinstance(wp, dict) and (wlvl is None or str(wlvl) == '0'):
                                    wt = (int(wp['x']), int(wp['y']), int(wp['z']))
                                    if _dist3(self.ctx.obs.get('position') or _pt(*pour_anchor), wt) <= 4.3:
                                        src_pts_1.append((_dist3(_pt(*pour_anchor), wt), wt))
                            src_pts_1.sort(key=lambda t: t[0])
                        for _, alt in src_pts_1[:3]:
                            if _dist3(self.ctx.obs.get('position') or _pt(*pour_anchor), pour_anchor) > 3.5:
                                await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*pour_anchor), 'range': 1.0, 'timeout': 3000}, record_step=False)
                                await self.ex._refresh_obs(self.ctx)
                                break
                            await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*alt), 'item': 'bucket'})
                            await self.ex._refresh_obs(self.ctx)
                            if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                                recovered = True
                                break
                        if not recovered and not src_pts_1:
                            # Fallback only if find_blocks returned empty (e.g. unit-test mock without find_blocks): try up to 2 immediate vertical neighbors
                            for alt in ((pour[0], pour[1] + 1, pour[2]), (pour[0], pour[1] - 1, pour[2])):
                                if (await self._inspect(alt)) == 'water':
                                    await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*alt), 'item': 'bucket'})
                                    await self.ex._refresh_obs(self.ctx)
                                    if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                                        recovered = True
                                        break
                        if recovered:
                            break
                    else:
                        # Wave-24A: Server-side properties={'level': 0} so flowing water never blinds water-source reclaim,
                        # plus 1-block cobble wall breach fallback when water source shifted behind our bank block!
                        ok_fw, found_fw, _ = await self.ex._substep(
                            self.ctx, 'find_blocks',
                            {'block': 'water', 'radius': 8, 'limit': 16, 'properties': {'level': 0}},
                            record_step=False,
                        )
                        if ok_fw and isinstance(found_fw, list):
                            cur_fw = self.ctx.obs.get('position') or {'x': pour[0], 'y': pour[1], 'z': pour[2]}
                            w_cands = []
                            for w_ent in found_fw:
                                wp = w_ent.get('position') if isinstance(w_ent, dict) else None
                                wlvl = (w_ent.get('properties') or {}).get('level') if isinstance(w_ent, dict) else None
                                if isinstance(wp, dict) and (wlvl is None or str(wlvl) == '0'):
                                    w_cands.append((_dist3(cur_fw, wp), {'x': int(wp['x']), 'y': int(wp['y']), 'z': int(wp['z'])}))
                            w_cands.sort(key=lambda item: item[0])
                            for _, wpos in w_cands[:4]:
                                # NEVER walk out over a lava pool to chase distant water (fixes w02 Y=21 lava death!); only scoop within safe dry reach!
                                if _dist3(self.ctx.obs.get('position') or cur_fw, wpos) > 4.25:
                                    continue
                                r_ok, r_res, _ = await self.ex._substep(self.ctx, 'interact_with_item', {'position': wpos, 'item': 'bucket'})
                                await self.ex._refresh_obs(self.ctx)
                                if int(self.ctx.inventory().get('water_bucket', 0)) <= 0 and (
                                    (r_ok and isinstance(r_res, dict) and r_res.get('changed') is False)
                                    or (not r_ok and isinstance(r_res, dict) and r_res.get('code') == 'unsafe_route')
                                ):
                                    if hasattr(self.ex, '_try_breach_1block_wall_to_water') and await self.ex._try_breach_1block_wall_to_water(self.ctx, wpos):
                                        await self.ex._substep(self.ctx, 'interact_with_item', {'position': wpos, 'item': 'bucket'})
                                        await self.ex._refresh_obs(self.ctx)
                                        if hasattr(self.ex, '_plug_water_breach_hole'):
                                            await self.ex._plug_water_breach_hole(self.ctx)
                                if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                                    recovered = True
                                    break
                meta['water_recovered'] = recovered

            # Wait briefly for flowing water to recede, then do ONE dry sweep to pick up all dropped obsidian!
            await self.ex.game.wait_action(1.2)
            if hasattr(self.ex, '_drop_junk_if_full'):
                await self.ex._drop_junk_if_full(self.ctx, min_empty_slots=5, max_drops=8)
            before_sweep = int(self.ctx.inventory().get('obsidian', 0))
            await self._clear_path_and_pickup_obsidian(target_obsidian, max_dist=6.5)
            if int(self.ctx.inventory().get('obsidian', 0)) < target_obsidian:
                min_safe_sweep_y = max(pour_anchor[1] - 1, lava_pos[1])
                for dpos in getattr(self, '_last_pending_obsidian', ()):
                    if int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian:
                        break
                    # Wave-24A: NEVER drop down into an obsidian pit below the lava surface (fixes Y=-59 trap!)
                    if dpos[1] < min_safe_sweep_y:
                        continue
                    if await self._inspect(dpos) != 'lava' and await self._inspect((dpos[0], dpos[1] - 1, dpos[2])) != 'lava':
                        await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*dpos), 'range': 1.0, 'timeout': 5000}, record_step=False)
                        await self.ex._refresh_obs(self.ctx)
            cur_after_sw = self.ctx.obs.get('position') or {}
            if isinstance(cur_after_sw, dict) and float(cur_after_sw.get('y', pour_anchor[1])) < float(pour_anchor[1]) - 0.5:
                await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*pour_anchor), 'range': 1.0, 'timeout': 5000}, record_step=False)
                await self.ex._refresh_obs(self.ctx)
            # Wave-29B: If water was not reclaimed yet & we still need obsidian, try local scoop RIGHT HERE
            # before moving away (never descend 87 blocks to Y=-54 with an empty bucket!)
            if int(self.ctx.inventory().get('obsidian', 0)) < target_obsidian and int(self.ctx.inventory().get('water_bucket', 0)) <= 0:
                await self._try_acquire_local_water(radius_water=10, radius_ice=8)
                await self.ex._refresh_obs(self.ctx)
                if int(self.ctx.inventory().get('water_bucket', 0)) <= 0:
                    return False, {**meta, 'reason': 'lost_water_bucket'}
            await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*stand), 'range': 0.8, 'timeout': 6000}, record_step=False)
            await self.ex._refresh_obs(self.ctx)
            meta['obsidian_mined'] += max(0, int(self.ctx.inventory().get('obsidian', 0)) - before_sweep)

            if int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian:
                break
            meta['obsidian_mined'] += await self._mine_safe_obsidian_nearby(target_obsidian, stand_pos=stand)
            if int(self.ctx.inventory().get('obsidian', 0)) <= obs_before_cast:
                rejected_lava.add(lava_pos)
                ckey0 = (lava_pos[0] // 14, lava_pos[1] // 10, lava_pos[2] // 14)
                cluster_fail_counts[ckey0] = cluster_fail_counts.get(ckey0, 0) + 1
                if cluster_fail_counts[ckey0] >= 2:
                    for entry in lava:
                        lp = entry.get('position') if isinstance(entry, dict) else None
                        if isinstance(lp, dict):
                            ex_x, ex_y, ex_z = int(lp['x']), int(lp['y']), int(lp['z'])
                            if math.hypot(ex_x - lava_pos[0], ex_z - lava_pos[2]) <= 16.0 and abs(ex_y - lava_pos[1]) <= 8:
                                rejected_lava.add((ex_x, ex_y, ex_z))

        ok_final = int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian
        if not ok_final:
            meta['reason'] = f"insufficient_obsidian({int(self.ctx.inventory().get('obsidian', 0))}/{target_obsidian})"
        return ok_final, meta

    async def _select_portal_site(self) -> dict | None:
        """Pick the cleanest liquid-free 4x5 portal footprint near the bot (surface or underground)."""
        pos = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        bx = math.floor(float(pos['x']))
        by = math.floor(float(pos['y']))
        bz = math.floor(float(pos['z']))
        floor_y = by - 1

        orientations = (
            ((1, 0, 0), (0, 0, 1)),
            ((1, 0, 0), (0, 0, -1)),
            ((0, 0, 1), (1, 0, 0)),
            ((0, 0, 1), (-1, 0, 0)),
        )
        offsets = (
            (-1, -1), (-1, 1), (0, -2), (0, 2), (-2, -1), (-2, 1),
            (-1, -2), (-1, 2), (1, -1), (1, 1), (-2, 0), (1, 0), (0, 0),
        )

        best = None
        best_cost = 10**9
        cache: dict[tuple[int, int, int], str] = {}

        async def blk(p: tuple[int, int, int]) -> str:
            if p not in cache:
                cache[p] = await self._inspect(p)
            return cache[p]

        for u, v in orientations:
            for ox_off, oz_off in offsets:
                origin = (bx + ox_off, floor_y, bz + oz_off)
                layout = compute_portal_layout(origin, u, v)

                bad = False
                for sp in layout['bottom_support']:
                    n = await blk(sp)
                    if n in NON_SOLID_BLOCKS or n == 'unknown':
                        bad = True
                        break
                if bad:
                    continue

                for sf in layout['stand_floor']:
                    n = await blk(sf)
                    if n in LIQUID_BLOCKS or n == 'unknown':
                        bad = True
                        break
                if bad:
                    continue

                # Validate both bottom corners are not liquid/undiggable (they support left[0] and right[0])
                for bc in layout['bottom_corners']:
                    bn = await blk(bc)
                    if bn in LIQUID_BLOCKS or bn in UNDIGGABLE_BLOCKS or bn == 'unknown':
                        bad = True
                        break
                if bad:
                    continue

                cells_to_clear = [
                    *layout['bottom'],
                    *layout['left'],
                    *layout['right'],
                    *layout.get('top_corners', [layout['top_scaffold']]),
                    *layout['top'],
                    *layout['interior'],
                    *layout['stand_cells'],
                    *layout['stand_head'],
                    *layout['stand_clear'],
                ]
                dig_cost = 0
                for c in cells_to_clear:
                    n = await blk(c)
                    if n in LIQUID_BLOCKS or n in UNDIGGABLE_BLOCKS or n == 'unknown':
                        bad = True
                        break
                    if n not in AIR_BLOCKS and not (c in layout['obsidian_cells'] and n == 'obsidian'):
                        dig_cost += 1
                if bad:
                    continue

                if dig_cost > 0:
                    for c in cells_to_clear:
                        cn = cache.get(c)
                        if cn in AIR_BLOCKS or (c in layout['obsidian_cells'] and cn == 'obsidian'):
                            continue
                        for ddx, ddy, ddz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0)):
                            nb = await blk((c[0] + ddx, c[1] + ddy, c[2] + ddz))
                            if nb in LIQUID_BLOCKS:
                                bad = True
                                break
                        if bad:
                            break
                    if bad:
                        continue

                fill_cost = sum(1 for sf in layout['stand_floor'] if cache.get(sf) in AIR_BLOCKS) * 3
                dist_cost = abs(ox_off) + abs(oz_off)
                score = dig_cost * 4 + fill_cost + dist_cost
                if score < best_cost:
                    best_cost = score
                    best = layout
                    if dig_cost <= 2 and fill_cost == 0:
                        return best
        return best

    async def _build_portal_frame(self, layout: dict, scaffold_item: str) -> tuple[bool, str | None]:
        """Clear interior/frame, place 10 obsidian + 1 temp top-corner scaffold, and verify all 16 cells."""
        stand_target = layout['stand_cells'][0]

        for sf in layout['stand_floor']:
            if await self._inspect(sf) in AIR_BLOCKS:
                await self._place_at(scaffold_item, sf, ref=(sf[0], sf[1] - 1, sf[2]))
        for sc in (*layout['stand_cells'], *layout['stand_head'], *layout['stand_clear']):
            name = await self._inspect(sc)
            if name not in AIR_BLOCKS and name not in NON_SOLID_BLOCKS:
                if not await self._is_safe_to_dig(sc):
                    return False, 'unsafe_standing_carve'
                await self.ex._substep(self.ctx, 'dig_block', self._with_dig_tool({'position': _pt(*sc), 'collect': False}, name))

        await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*stand_target), 'range': 0.7, 'timeout': 10000}, record_step=False)
        await self.ex._refresh_obs(self.ctx)

        obs_set = set(layout['obsidian_cells'])
        top_corners = list(layout.get('top_corners') or [layout['top_scaffold']])
        top_left = top_corners[0]
        top_right = top_corners[1] if len(top_corners) > 1 else None
        to_clear = [
            *layout['bottom'],
            *layout['interior'],
            *layout['left'],
            *layout['right'],
            *top_corners,
            *layout['top'],
        ]
        for cell in to_clear:
            name = await self._inspect(cell)
            if name in AIR_BLOCKS:
                continue
            if cell in obs_set and name == 'obsidian':
                continue
            if not await self._is_safe_to_dig(cell):
                return False, f'unsafe_frame_carve_at_{cell}'
            await self.ex._substep(self.ctx, 'dig_block', self._with_dig_tool({'position': _pt(*cell), 'collect': False}, name))

        # Ensure BOTH bottom corners (u=0,y=0 and u=3,y=0) are solid 鈥?clear grass/snow/non-solid blocks too before placing scaffold!
        for bc in layout['bottom_corners']:
            bc_name = await self._inspect(bc)
            if bc_name in NON_SOLID_BLOCKS:
                if bc_name not in AIR_BLOCKS:
                    await self.ex._substep(self.ctx, 'dig_block', self._with_dig_tool({'position': _pt(*bc), 'collect': False}, bc_name))
                placed_bc = await self._place_at(scaffold_item, bc, ref=(bc[0], bc[1] - 1, bc[2]))
                if not placed_bc and await self._inspect(bc) in NON_SOLID_BLOCKS:
                    return False, f'bottom_corner_place_failed_at_{bc}'

        # Build all 10 obsidian + BOTH top-corner scaffold blocks (4 corners total: bottom_corners + top_left + top_right)
        # so top[1] has dual solid attachment faces (top[0] AND top_right) for maximum Mineflayer placement reliability!
        build_plan: list[tuple[str, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int] | None]] = [
            ('obsidian', layout['bottom'][0], (layout['bottom'][0][0], layout['bottom'][0][1] - 1, layout['bottom'][0][2]), None),
            ('obsidian', layout['bottom'][1], (layout['bottom'][1][0], layout['bottom'][1][1] - 1, layout['bottom'][1][2]), None),
            ('obsidian', layout['left'][0], layout['bottom_corners'][0], None),
            ('obsidian', layout['left'][1], layout['left'][0], None),
            ('obsidian', layout['left'][2], layout['left'][1], None),
            ('obsidian', layout['right'][0], layout['bottom_corners'][1], None),
            ('obsidian', layout['right'][1], layout['right'][0], None),
            ('obsidian', layout['right'][2], layout['right'][1], None),
            (scaffold_item, top_left, layout['left'][2], None),
        ]
        if top_right is not None:
            build_plan.append((scaffold_item, top_right, layout['right'][2], None))
        build_plan.extend([
            ('obsidian', layout['top'][0], top_left, None),
            ('obsidian', layout['top'][1], layout['top'][0], top_right),
        ])

        frame_block_set = set(layout['obsidian_cells']) | set(top_corners) | set(layout['bottom_corners'])
        stand_alt = layout['stand_cells'][1] if len(layout.get('stand_cells') or ()) > 1 else stand_target
        for item, target, ref, alt_ref in build_plan:
            await self._step_away_from({target}, preferred=stand_target)
            ok = await self._place_at(item, target, ref=ref)
            if not ok and alt_ref is not None:
                await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*stand_alt), 'range': 0.7, 'timeout': 8000}, record_step=False)
                await self.ex._refresh_obs(self.ctx)
                ok = await self._place_at(item, target, ref=alt_ref)
            if not ok:
                await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*stand_target), 'range': 0.7, 'timeout': 8000}, record_step=False)
                await self.ex._refresh_obs(self.ctx)
                ok = await self._place_at(item, target, ref=ref)
            if not ok and target == top_right:
                # Top-right corner is an optional reinforcement scaffold; only fail if obsidian placement itself fails!
                continue
            if not ok:
                return False, f'place_failed_{item}_at_{target}'

        for cell in layout['obsidian_cells']:
            if await self._inspect(cell) != 'obsidian':
                return False, f'missing_obsidian_at_{cell}'
        for cell in layout['interior']:
            name = await self._inspect(cell)
            if name not in AIR_BLOCKS and name != 'nether_portal':
                if name in frame_block_set:
                    return False, f'interior_blocked_at_{cell}'
                await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*cell), 'collect': False})
                if await self._inspect(cell) not in AIR_BLOCKS:
                    return False, f'interior_not_air_at_{cell}'
        return True, None

    async def _light_portal_with_lava_and_wood(self, layout: dict) -> tuple[bool, tuple[int, int, int] | None]:
        """Zero-flint speedrun fallback: place flammable wood behind portal interior and pour lava beside it."""
        inv = self.ctx.inventory()
        wood = _first_flammable_wood(inv)
        if not wood or int(inv.get('lava_bucket', 0)) <= 0:
            return False, None
        back = (-layout['v'][0], 0, -layout['v'][2])
        b0 = layout['bottom'][0]
        b1 = layout['bottom'][1]
        wood_pos = _add(_add(b0, (0, 1, 0)), back)
        lava_pos = _add(_add(b1, (0, 1, 0)), back)
        wood_floor = _add(b0, back)
        lava_floor = _add(b1, back)

        # Ensure dry air cells behind the frame with solid ground below so lava stays contained
        if await self._inspect(wood_floor) in NON_SOLID_BLOCKS or await self._inspect(lava_floor) in NON_SOLID_BLOCKS:
            return False, None
        if await self._inspect(wood_pos) not in AIR_BLOCKS or await self._inspect(lava_pos) not in AIR_BLOCKS:
            return False, None

        await self._step_away_from({wood_pos, lava_pos}, preferred=layout['stand_cells'][0])
        if not await self._place_at(wood, wood_pos, ref=wood_floor):
            return False, None
        if int(self.ctx.inventory().get(wood, 0)) > 0:
            upper_wood = _add(wood_pos, (0, 1, 0))
            if await self._inspect(upper_wood) in AIR_BLOCKS:
                await self._place_at(wood, upper_wood, ref=wood_pos)

        p_ok, _, _ = await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*lava_pos), 'item': 'lava_bucket'})
        await self.ex._refresh_obs(self.ctx)
        if not (p_ok or int(self.ctx.inventory().get('lava_bucket', 0)) == 0):
            return False, None

        lit_cell = None
        try:
            for _ in range(12):
                await self.ex.game.wait_action(1.0)
                for ipos in layout['interior']:
                    if await self._inspect(ipos) == 'nether_portal':
                        lit_cell = ipos
                        break
                if lit_cell is not None:
                    break
        finally:
            if int(self.ctx.inventory().get('bucket', 0)) > 0:
                await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*lava_pos), 'item': 'bucket'})
                await self.ex._refresh_obs(self.ctx)
        return (lit_cell is not None), lit_cell

    async def _light_portal(self, layout: dict) -> tuple[bool, tuple[int, int, int] | None]:
        """Ignite the verified 4x5 portal frame with flint_and_steel (or lava+wood fallback) and confirm nether_portal."""
        stand_target = layout['stand_cells'][0]
        await self.ex._substep(self.ctx, 'navigate_1321', {'position': _pt(*stand_target), 'range': 0.8, 'timeout': 8000}, record_step=False)
        await self.ex._refresh_obs(self.ctx)

        if int(self.ctx.inventory().get('flint_and_steel', 0)) > 0:
            for idx in (0, 1):
                bpos = layout['bottom'][idx]
                ipos = (bpos[0], bpos[1] + 1, bpos[2])
                if await self._inspect(ipos) == 'nether_portal':
                    return True, ipos

                await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*bpos), 'item': 'flint_and_steel'})
                await self.ex.game.wait_action(0.4)
                if await self._inspect(ipos) == 'nether_portal':
                    return True, ipos

                await self.ex._substep(self.ctx, 'use_item', {'item': 'flint_and_steel', 'position': _pt(*bpos)})
                await self.ex.game.wait_action(0.4)
                if await self._inspect(ipos) == 'nether_portal':
                    return True, ipos

        for ipos in layout['interior']:
            if await self._inspect(ipos) == 'nether_portal':
                return True, ipos

        # Fallback: zero-flint lava + flammable wood ignition if carrying lava_bucket and wood
        return await self._light_portal_with_lava_and_wood(layout)

    async def _enter_portal(
        self,
        portal_cell: tuple[int, int, int],
        wait_seconds: int = 14,
        exit_cell: tuple[int, int, int] | None = None,
    ) -> bool:
        """AltoClef EnterNetherPortalTask: walk onto the solid-floored portal block and wait for transfer,
        stepping out briefly on cooldown stall before re-entering."""
        target = portal_cell
        for _ in range(3):
            below = (target[0], target[1] - 1, target[2])
            if await self._inspect(below) == 'nether_portal':
                target = below
            else:
                break

        await self.ex._substep(
            self.ctx,
            'navigate_1321',
            {'position': _pt(*target), 'range': 0.30, 'timeout': 12000},
        )
        stepped_out = False
        for tick in range(wait_seconds):
            await self.ex.game.wait_action(1.0)
            try:
                await self.ex._refresh_obs(self.ctx)
            except Exception:
                continue
            if _in_nether(self.ctx.obs):
                return True
            if tick == 3:
                await self.ex._substep(
                    self.ctx,
                    'navigate_1321',
                    {'position': _pt(*target), 'range': 0.20, 'timeout': 6000},
                    record_step=False,
                )
            elif tick == 8 and not stepped_out:
                stepped_out = True
                out_pos = exit_cell
                if out_pos is None:
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        cand = (target[0] + dx, target[1], target[2] + dz)
                        if await self._inspect(cand) in AIR_BLOCKS and await self._inspect((cand[0], cand[1] - 1, cand[2])) not in NON_SOLID_BLOCKS:
                            out_pos = cand
                            break
                if out_pos is not None:
                    await self.ex._substep(
                        self.ctx,
                        'navigate_1321',
                        {'position': _pt(*out_pos), 'range': 0.5, 'timeout': 6000},
                        record_step=False,
                    )
                    await self.ex.game.wait_action(1.5)
                await self.ex._substep(
                    self.ctx,
                    'navigate_1321',
                    {'position': _pt(*target), 'range': 0.20, 'timeout': 8000},
                    record_step=False,
                )
        return _in_nether(self.ctx.obs)

    async def _return_to_overworld(self, wait_seconds: int = 20) -> bool:
        """Immediately return through the Nether portal to the overworld after entering the_nether.
        Steps off the portal block briefly to clear Minecraft's portal cooldown, then re-enters."""
        if not _in_nether(self.ctx.obs):
            return True
        ok_np, found_np, _ = await self.ex._substep(
            self.ctx, 'find_blocks', {'block': 'nether_portal', 'radius': 16, 'limit': 8}, record_step=False
        )
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        target = None
        if ok_np and isinstance(found_np, list):
            cands = [
                (int(e['position']['x']), int(e['position']['y']), int(e['position']['z']))
                for e in found_np if isinstance(e, dict) and isinstance(e.get('position'), dict)
            ]
            if cands:
                cands.sort(key=lambda c: (_dist3(cur, _pt(*c)), c[1]))
                target = cands[0]
        if target is None:
            target = (int(math.floor(float(cur.get('x', 0)))), int(math.floor(float(cur.get('y', 64)))), int(math.floor(float(cur.get('z', 0)))))
        for _ in range(3):
            below = (target[0], target[1] - 1, target[2])
            if await self._inspect(below) == 'nether_portal':
                target = below
            else:
                break

        async def _find_safe_stepout():
            for dist in (1, 2):
                for dx, dz in ((dist, 0), (-dist, 0), (0, dist), (0, -dist)):
                    cand = (target[0] + dx, target[1], target[2] + dz)
                    if (
                        await self._inspect(cand) in AIR_BLOCKS
                        and await self._inspect((cand[0], cand[1] + 1, cand[2])) in AIR_BLOCKS
                        and await self._inspect((cand[0], cand[1] - 1, cand[2])) not in NON_SOLID_BLOCKS
                    ):
                        return cand
            return None

        async def _wait_s(sec: float):
            if getattr(self.ex, 'game', None) is not None and hasattr(self.ex.game, 'wait_action'):
                await self.ex.game.wait_action(sec)

        # Step off the portal block briefly so Minecraft clears portalCooldown before re-entry.
        out_pos = await _find_safe_stepout()
        if out_pos is not None:
            await self.ex._substep(
                self.ctx, 'navigate_1321', {'position': _pt(*out_pos), 'range': 0.45, 'timeout': 6000}, record_step=False
            )
            await _wait_s(1.5)
        await self.ex._substep(
            self.ctx, 'navigate_1321', {'position': _pt(*target), 'range': 0.25, 'timeout': 8000}
        )
        retried_stepout = False
        for tick in range(wait_seconds):
            await _wait_s(1.0)
            try:
                await self.ex._refresh_obs(self.ctx)
            except Exception:
                continue
            if not _in_nether(self.ctx.obs):
                return True
            if tick == 4:
                await self.ex._substep(
                    self.ctx, 'navigate_1321', {'position': _pt(*target), 'range': 0.20, 'timeout': 6000}, record_step=False
                )
            elif tick == 10 and not retried_stepout:
                retried_stepout = True
                out_pos = out_pos or await _find_safe_stepout()
                if out_pos is not None:
                    await self.ex._substep(
                        self.ctx, 'navigate_1321', {'position': _pt(*out_pos), 'range': 0.45, 'timeout': 6000}, record_step=False
                    )
                    await _wait_s(2.0)
                await self.ex._substep(
                    self.ctx, 'navigate_1321', {'position': _pt(*target), 'range': 0.20, 'timeout': 8000}, record_step=False
                )
        return not _in_nether(self.ctx.obs)

    # ------------------------------------------------------------------
    # AltoClef Method 1: Per-Block Mini-Mold Bucket Cast (Zero Diamond Pickaxe!)
    # Ported from ConstructNetherPortalBucketTask + PlaceObsidianBucketTask,
    # adapted to mc-agent-api useBucket physics (solid floor beneath target).
    # ------------------------------------------------------------------

    def _total_buckets(self) -> int:
        inv = self.ctx.inventory()
        return int(inv.get('bucket', 0)) + int(inv.get('water_bucket', 0)) + int(inv.get('lava_bucket', 0))

    async def _ensure_two_buckets(self) -> bool:
        """Ensure >=2 total buckets (1 water_bucket + 1 lava/empty bucket), crafting the 2nd if iron >= 3."""
        if self._total_buckets() < 2:
            inv = self.ctx.inventory()
            if int(inv.get('iron_ingot', 0)) < 3 and int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0)) >= 3:
                need_smelt = 3 - int(inv.get('iron_ingot', 0))
                if hasattr(self.ex, '_run_smelt_iron_gear'):
                    await self.ex._run_smelt_iron_gear(self.ctx, {'target_ingots': max(3, need_smelt)})
                    await self.ex._refresh_obs(self.ctx)
            inv = self.ctx.inventory()
            while self._total_buckets() < 2 and int(inv.get('iron_ingot', 0)) >= 3:
                c_ok, _ = await self.ex._safe_craft(self.ctx, 'bucket', 1)
                await self.ex._refresh_obs(self.ctx)
                inv = self.ctx.inventory()
                if not c_ok:
                    break
        if self._total_buckets() < 2:
            return False
        if int(self.ctx.inventory().get('water_bucket', 0)) <= 0:
            if not await self._ensure_water_bucket():
                return False
        return self._total_buckets() >= 2 and int(self.ctx.inventory().get('water_bucket', 0)) >= 1

    async def _find_still_lava_pool(self, *, radius: int = 48, min_sources: int = 8) -> list[tuple[int, int, int]]:
        """AltoClef findLavaLake: locate nearest cluster of still lava source blocks (level==0)."""
        ok, found, _ = await self.ex._substep(
            self.ctx,
            'find_blocks',
            {'block': 'lava', 'radius': radius, 'limit': 40},
            record_step=False,
        )
        if not (ok and isinstance(found, list) and found):
            return []
        sources: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int, int]] = set()
        for entry in found:
            if not isinstance(entry, dict) or not _is_liquid_source(entry):
                continue
            pos = entry.get('position')
            if not isinstance(pos, dict):
                continue
            pt = (int(pos['x']), int(pos['y']), int(pos['z']))
            if pt not in seen:
                seen.add(pt)
                sources.append(pt)
        if not sources:
            return []
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        remaining = set(sources)
        clusters: list[list[tuple[int, int, int]]] = []
        while remaining:
            seed_pt = next(iter(remaining))
            remaining.remove(seed_pt)
            comp = [seed_pt]
            queue = [seed_pt]
            while queue:
                cx, cy, cz = queue.pop()
                to_add = [
                    p for p in remaining
                    if abs(p[0] - cx) <= 3 and abs(p[1] - cy) <= 1 and abs(p[2] - cz) <= 3
                ]
                for p in to_add:
                    remaining.remove(p)
                    comp.append(p)
                    queue.append(p)
            comp.sort(key=lambda pt: _dist3(cur, pt))
            clusters.append(comp)
        clusters.sort(key=lambda c: (0 if len(c) >= min_sources else 1, _dist3(cur, c[0]), -len(c)))
        best = clusters[0]
        if len(best) < min_sources and len(sources) < min_sources:
            return []
        return best if len(best) >= min_sources else sorted(sources, key=lambda pt: _dist3(cur, pt))

    async def _select_bucket_portal_site(self, lava_sources: list[tuple[int, int, int]]) -> dict | None:
        """AltoClef getPortalableRegion: find a dry solid-ground 4x6x6 site NEXT to the lava pool (zero lava/water/bedrock)."""
        if not lava_sources:
            return None
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        anchor = min(lava_sources, key=lambda pt: _dist3(cur, pt))
        lx, ly, lz = anchor
        candidates: list[tuple[float, dict]] = []
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if dx != 0:
                u = (0, 0, 1)
                v = (-dx, 0, 0)
            else:
                u = (1, 0, 0)
                v = (0, 0, -dz)
            for offs in (*range(9, 17), *range(6, 9)):
                for dy in (0, 1, -1):
                    origin = (lx + dx * offs, ly + dy, lz + dz * offs)
                    layout = compute_portal_layout(origin, u, v)
                    safe = True
                    solid_floor = 0
                    check_cells: set[tuple[int, int, int]] = set()
                    for cell in (
                        *layout['obsidian_cells'],
                        *layout['bottom_corners'],
                        *layout['interior'],
                        *layout['stand_cells'],
                        *layout['stand_head'],
                    ):
                        check_cells.add(cell)
                        check_cells.add(_add(cell, v, 1))
                        check_cells.add(_add(cell, v, -1))
                    for bsup in (*layout['bottom_support'], *layout['stand_floor']):
                        bname = await self._inspect(bsup)
                        if bname in LIQUID_BLOCKS or bname in UNDIGGABLE_BLOCKS or bname == 'unknown':
                            safe = False
                            break
                        if bname not in NON_SOLID_BLOCKS:
                            solid_floor += 1
                    if not safe or solid_floor < 4:
                        continue
                    for cell in check_cells:
                        cname = await self._inspect(cell)
                        if cname in LIQUID_BLOCKS or cname in UNDIGGABLE_BLOCKS or cname == 'unknown':
                            safe = False
                            break
                    if not safe:
                        continue
                    score = _dist3(cur, layout['stand_cells'][0]) + _dist3(_pt(*anchor), layout['origin']) * 0.5
                    candidates.append((score, layout))
                    break
                if any(c[1]['v'] == v for c in candidates):
                    break
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    async def _scoop_lava_from_pool(self, lava_pool: list[tuple[int, int, int]], used_sources: set[tuple[int, int, int]]) -> bool:
        """Walk to nearest fresh still lava source in lava_pool and scoop 1 lava_bucket while keeping water_bucket."""
        if int(self.ctx.inventory().get('lava_bucket', 0)) > 0:
            return True
        if int(self.ctx.inventory().get('bucket', 0)) <= 0:
            return False
        cur = self.ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        fresh = [p for p in lava_pool if p not in used_sources]
        if len(fresh) < 2:
            refreshed = await self._find_still_lava_pool(radius=48, min_sources=1)
            for p in refreshed:
                if p not in lava_pool:
                    lava_pool.append(p)
            fresh = [p for p in lava_pool if p not in used_sources]
        fresh.sort(key=lambda pt: _dist3(cur, pt))
        for lpos in fresh[:10]:
            if await self._inspect(lpos) != 'lava':
                used_sources.add(lpos)
                continue
            bank = None
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                for dy in (1, 0):
                    cand = (lpos[0] + dx, lpos[1] + dy, lpos[2] + dz)
                    below = (cand[0], cand[1] - 1, cand[2])
                    head = (cand[0], cand[1] + 1, cand[2])
                    bname = await self._inspect(below)
                    aname = await self._inspect(cand)
                    hname = await self._inspect(head)
                    if bname not in NON_SOLID_BLOCKS and bname not in LIQUID_BLOCKS and aname in AIR_BLOCKS and hname in AIR_BLOCKS:
                        bank = cand
                        break
                if bank is not None:
                    break
            if bank is not None:
                await self.ex._substep(
                    self.ctx,
                    'navigate_1321',
                    {'position': _pt(*bank), 'range': 1.2, 'timeout': 10000},
                    record_step=False,
                )
            await self.ex._substep(
                self.ctx,
                'interact_with_item',
                {'position': _pt(*lpos), 'item': 'bucket'},
            )
            await self.ex._refresh_obs(self.ctx)
            used_sources.add(lpos)
            if int(self.ctx.inventory().get('lava_bucket', 0)) > 0:
                return True
        # Second pass: refresh live still lava scan in case first cluster partially solidified
        refreshed2 = await self._find_still_lava_pool(radius=48, min_sources=1)
        for pt in refreshed2:
            if pt not in lava_pool:
                lava_pool.append(pt)
        fresh2 = [pt for pt in lava_pool if pt not in used_sources]
        fresh2.sort(key=lambda pt: _dist3(cur, pt))
        for lpos in fresh2[:6]:
            if await self._inspect(lpos) != 'lava':
                used_sources.add(lpos)
                continue
            await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*lpos), 'item': 'bucket'})
            await self.ex._refresh_obs(self.ctx)
            used_sources.add(lpos)
            if int(self.ctx.inventory().get('lava_bucket', 0)) > 0:
                return True
        return int(self.ctx.inventory().get('lava_bucket', 0)) > 0

    async def _ensure_bucket_cast_stairs(
        self,
        stand_pos: tuple[int, int, int],
        layout: dict,
        mold_item: str,
        protected: set[tuple[int, int, int]],
    ) -> None:
        """Build ONE shared stepped stair ramp at u=1 (+v side) plus a 1-wide catwalk at target_y-1
        to stand_pos, cutting scaffold usage by >50% across all 10 casts."""
        floor_y = layout['origin'][1]
        u = layout['u']
        v = layout['v']
        target_y = stand_pos[1]
        if target_y <= floor_y + 1:
            return
        # Anchor shared ramp at u=1, +v*1 (right in front of bottom[0]/top[0])
        ramp_top = _add(_add(layout['origin'], u, 1), v, 1)
        # 1) Shared stair ramp stepping outward along +v: h = floor_y+1 .. target_y-1
        for h in range(floor_y + 1, target_y):
            step_offset = target_y - h
            step_block = (ramp_top[0] + v[0] * step_offset, h, ramp_top[2] + v[2] * step_offset)
            for cy in range(floor_y + 1, h + 1):
                cpos = (step_block[0], cy, step_block[2])
                if cpos in protected:
                    continue
                if await self._inspect(cpos) in NON_SOLID_BLOCKS:
                    await self._step_away_from({cpos})
                    await self._place_at(mold_item, cpos)
            for hy in (h + 1, h + 2):
                hpos = (step_block[0], hy, step_block[2])
                if hpos not in protected and await self._inspect(hpos) not in AIR_BLOCKS:
                    if await self._is_safe_to_dig(hpos):
                        await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*hpos), 'collect': True}, record_step=False)
        # 2) Ensure top landing (ramp_top at height target_y-1) + 1-wide catwalk along u to stand_pos's floor
        walk_y = target_y - 1
        landing = (ramp_top[0], walk_y, ramp_top[2])
        stand_floor = (stand_pos[0], walk_y, stand_pos[2])
        du = (stand_floor[0] - landing[0]) * u[0] + (stand_floor[2] - landing[2]) * u[2]
        step_dir = 1 if du >= 0 else -1
        for k in range(0, abs(du) + 1):
            wpos = (landing[0] + u[0] * step_dir * k, walk_y, landing[2] + u[2] * step_dir * k)
            if wpos not in protected and await self._inspect(wpos) in NON_SOLID_BLOCKS:
                await self._step_away_from({wpos})
                if not await self._place_at(mold_item, wpos):
                    for cy in range(floor_y + 1, walk_y + 1):
                        sc = (wpos[0], cy, wpos[2])
                        if sc not in protected and await self._inspect(sc) in NON_SOLID_BLOCKS:
                            await self._step_away_from({sc})
                            await self._place_at(mold_item, sc)
            for hy in (walk_y + 1, walk_y + 2):
                hpos = (wpos[0], hy, wpos[2])
                if hpos not in protected and await self._inspect(hpos) not in AIR_BLOCKS:
                    if await self._is_safe_to_dig(hpos):
                        await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*hpos), 'collect': True}, record_step=False)

    async def _place_obsidian_with_buckets(
        self,
        target: tuple[int, int, int],
        layout: dict,
        lava_pool: list[tuple[int, int, int]],
        used_sources: set[tuple[int, int, int]],
        mold_item: str,
        protected_obsidian: set[tuple[int, int, int]],
    ) -> tuple[bool, str | None]:
        """AltoClef PlaceObsidianBucketTask adapted to mc-agent-api useBucket:
        1) Build 5-block sealed mini-mold around `target` (down, -u, +u, +v, -v).
        2) Clear `target`, `target+up`, `target+2up`, and `water_pad = target - v + up`.
        3) Stand safely on `stand_pos = target + v + up`.
        4) Pour `lava_bucket` into `target` (solid floor -> exact placement).
        5) Pour `water_bucket` onto `water_pad` (solid wall `target - v` below -> flows 1 block into `target+up` -> obsidian!).
        6) Immediately scoop water source back from `water_pad` so water never floods the site."""
        if await self._inspect(target) == 'obsidian':
            return True, None

        u = layout['u']
        v = layout['v']
        up = (0, 1, 0)
        p_down = (target[0], target[1] - 1, target[2])
        p_left = _add(target, u, -1)
        p_right = _add(target, u, 1)
        p_front = _add(target, v, 1)
        p_back = _add(target, v, -1)
        water_pad = _add(p_back, up, 1)
        stand_pos = _add(p_front, up, 1)

        if int(self.ctx.inventory().get('lava_bucket', 0)) <= 0:
            if not await self._scoop_lava_from_pool(lava_pool, used_sources):
                return False, 'lava_scoop_failed'
            await self.ex._substep(
                self.ctx,
                'navigate_1321',
                {'position': _pt(*layout['stand_cells'][0]), 'range': 2.0, 'timeout': 15000},
                record_step=False,
            )
        if int(self.ctx.inventory().get('water_bucket', 0)) <= 0:
            return False, 'lost_water_bucket'

        mold_now = await self._ensure_scaffold_blocks(min_count=16)
        if mold_now:
            mold_item = mold_now

        mold_cells = [p_down, p_left, p_right, p_front, p_back]
        for mcell in mold_cells:
            if await self._inspect(mcell) in NON_SOLID_BLOCKS:
                await self._step_away_from({mcell})
                # Attach directly to any existing solid neighbor first (saves >50% scaffold blocks on upper rows!).
                placed = await self._place_at(mold_item, mcell)
                if not placed and await self._inspect(mcell) in NON_SOLID_BLOCKS:
                    mbelow = (mcell[0], mcell[1] - 1, mcell[2])
                    if await self._inspect(mbelow) in NON_SOLID_BLOCKS and mbelow not in protected_obsidian:
                        for cy in range(layout['origin'][1], mcell[1]):
                            sc = (mcell[0], cy, mcell[2])
                            if sc not in protected_obsidian and await self._inspect(sc) in NON_SOLID_BLOCKS:
                                await self._step_away_from({sc})
                                await self._place_at(mold_item, sc, ref=(sc[0], sc[1] - 1, sc[2]))
                    await self._step_away_from({mcell})
                    placed = await self._place_at(mold_item, mcell, ref=mbelow)
                if not placed and await self._inspect(mcell) in NON_SOLID_BLOCKS:
                    return False, f'mold_place_failed_at_{mcell}'

        for clear_cell in (
            target,
            _add(target, up, 1),
            _add(target, up, 2),
            water_pad,
            _add(water_pad, up, 1),
            stand_pos,
            _add(stand_pos, up, 1),
        ):
            if clear_cell in protected_obsidian:
                continue
            cname = await self._inspect(clear_cell)
            if cname not in AIR_BLOCKS and cname != 'water':
                if cname == 'lava' and clear_cell == target:
                    continue
                if await self._is_safe_to_dig(clear_cell):
                    await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*clear_cell), 'collect': True}, record_step=False)

        mold_refill = await self._ensure_scaffold_blocks(min_count=12)
        if mold_refill:
            mold_item = mold_refill
        await self._ensure_bucket_cast_stairs(stand_pos, layout, mold_item, protected_obsidian)
        await self.ex._substep(
            self.ctx,
            'navigate_1321',
            {'position': _pt(*stand_pos), 'range': 0.55, 'timeout': 12000},
            record_step=False,
        )
        await self.ex._refresh_obs(self.ctx)

        if await self._inspect(target) not in ('lava', 'obsidian'):
            await self.ex._substep(
                self.ctx,
                'interact_with_item',
                {'position': _pt(*target), 'item': 'lava_bucket'},
            )
            await self.ex.game.wait_action(0.35)
            await self.ex._refresh_obs(self.ctx)
            cur_t = await self._inspect(target)
            if cur_t not in ('lava', 'obsidian'):
                return False, f'lava_cast_failed_at_{target}_got_{cur_t}'

        water_placed_at: tuple[int, int, int] | None = None
        if await self._inspect(target) != 'obsidian':
            await self.ex._substep(
                self.ctx,
                'interact_with_item',
                {'position': _pt(*water_pad), 'item': 'water_bucket'},
            )
            await self.ex._refresh_obs(self.ctx)
            if int(self.ctx.inventory().get('water_bucket', 0)) <= 0:
                water_placed_at = water_pad
            for _ in range(6):
                await self.ex.game.wait_action(0.25)
                if await self._inspect(target) == 'obsidian':
                    break

            if await self._inspect(target) != 'obsidian' and water_placed_at is not None:
                if int(self.ctx.inventory().get('bucket', 0)) > 0:
                    await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*water_placed_at), 'item': 'bucket'})
                    await self.ex._refresh_obs(self.ctx)
                curb = _add(water_pad, v, -1)
                if await self._inspect(curb) in NON_SOLID_BLOCKS:
                    await self._place_at(mold_item, curb, ref=(curb[0], curb[1] - 1, curb[2]))
                if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                    await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*water_pad), 'item': 'water_bucket'})
                    await self.ex._refresh_obs(self.ctx)
                    water_placed_at = water_pad if int(self.ctx.inventory().get('water_bucket', 0)) <= 0 else None
                    for _ in range(6):
                        await self.ex.game.wait_action(0.25)
                        if await self._inspect(target) == 'obsidian':
                            break

        if int(self.ctx.inventory().get('water_bucket', 0)) <= 0 and int(self.ctx.inventory().get('bucket', 0)) > 0:
            for wcand in (water_placed_at, water_pad, _add(target, up, 1)):
                if wcand is None:
                    continue
                if await self._inspect(wcand) == 'water':
                    await self.ex._substep(self.ctx, 'interact_with_item', {'position': _pt(*wcand), 'item': 'bucket'})
                    await self.ex._refresh_obs(self.ctx)
                    if int(self.ctx.inventory().get('water_bucket', 0)) > 0:
                        break
            await self.ex.game.wait_action(0.5)

        if await self._inspect(target) != 'obsidian':
            return False, f'obsidian_not_formed_at_{target}'

        # Step safely back down the stair ramp from high perches (>=3 blocks above floor) to prevent 1-HP fall damage!
        floor_y = layout['origin'][1]
        if stand_pos[1] >= floor_y + 3:
            ramp_top = _add(_add(layout['origin'], u, 1), v, 1)
            landing_stand = (ramp_top[0], stand_pos[1], ramp_top[2])
            await self.ex._substep(
                self.ctx,
                'navigate_1321',
                {'position': _pt(*landing_stand), 'range': 0.8, 'timeout': 6000},
                record_step=False,
            )
            for h in range(stand_pos[1] - 1, floor_y, -1):
                step_offset = stand_pos[1] - h
                step_pos = (ramp_top[0] + v[0] * step_offset, h + 1, ramp_top[2] + v[2] * step_offset)
                await self.ex._substep(
                    self.ctx,
                    'navigate_1321',
                    {'position': _pt(*step_pos), 'range': 0.8, 'timeout': 6000},
                    record_step=False,
                )
        return True, None

    async def _build_portal_bucket_cast(
        self,
        *,
        want_enter: bool = True,
        max_segments: int = 16,
    ) -> tuple[bool, dict]:
        """AltoClef Method 1 (ConstructNetherPortalBucketTask): build a full 4x5 portal using 2 buckets + lava lake,
        requiring ZERO diamond pickaxe and ZERO obsidian mining!"""
        if not await self._ensure_two_buckets():
            return False, {'mode': 'bucket', 'reason': 'need_two_buckets_and_water'}

        lava_pool = await self._find_still_lava_pool(radius=48, min_sources=8)
        if not lava_pool:
            lava_entries = await self._find_lava_pool(max_segments=max_segments)
            lava_pool = await self._find_still_lava_pool(radius=48, min_sources=8)
            if not lava_pool and lava_entries:
                lava_pool = [
                    (int(e['position']['x']), int(e['position']['y']), int(e['position']['z']))
                    for e in lava_entries
                    if isinstance(e, dict) and isinstance(e.get('position'), dict) and _is_liquid_source(e)
                ]
        if len(lava_pool) < 8:
            return False, {'mode': 'bucket', 'reason': 'no_lava_lake_for_bucket_cast', 'lava_sources_found': len(lava_pool)}

        fas_ok, fas_err = await self._ensure_flint_and_steel(max_ascend_segments=6)
        ignition_mode = 'flint_and_steel'
        if not fas_ok:
            if _first_flammable_wood(self.ctx.inventory()) is not None:
                ignition_mode = 'lava_wood_fallback'
            else:
                return False, {'mode': 'bucket', 'reason': fas_err or 'need_flint_and_steel'}

        mold_item = await self._ensure_scaffold_blocks(min_count=20)
        if not mold_item:
            return False, {'mode': 'bucket', 'reason': 'need_scaffold_block'}

        layout = await self._select_bucket_portal_site(lava_pool)
        if layout is None:
            return False, {'mode': 'bucket', 'reason': 'no_bucket_portal_site'}

        cast_order = [*layout['bottom'], *layout['left'], *layout['right'], *layout['top']]
        protected_obsidian: set[tuple[int, int, int]] = set()
        used_sources: set[tuple[int, int, int]] = set()
        cast_count = 0

        for frame_cell in cast_order:
            if await self._inspect(frame_cell) == 'obsidian':
                protected_obsidian.add(frame_cell)
                continue
            if int(self.ctx.inventory().get('obsidian', 0)) > 0:
                if await self._place_at('obsidian', frame_cell):
                    protected_obsidian.add(frame_cell)
                    continue
            ok_cast, cast_err = await self._place_obsidian_with_buckets(
                frame_cell,
                layout,
                lava_pool,
                used_sources,
                mold_item,
                protected_obsidian,
            )
            if not ok_cast:
                return False, {
                    'mode': 'bucket',
                    'portal_origin': _pt(*layout['origin']),
                    'cast_count': cast_count,
                    'reason': cast_err or f'bucket_cast_failed_at_{frame_cell}',
                }
            protected_obsidian.add(frame_cell)
            cast_count += 1

        for cell in (*layout['interior'], *layout['stand_cells'], *layout['stand_head']):
            if cell in protected_obsidian:
                continue
            cname = await self._inspect(cell)
            if cname not in AIR_BLOCKS:
                if await self._is_safe_to_dig(cell):
                    await self.ex._substep(self.ctx, 'dig_block', {'position': _pt(*cell), 'collect': False}, record_step=False)

        if ignition_mode == 'lava_wood_fallback' and int(self.ctx.inventory().get('lava_bucket', 0)) <= 0:
            await self._scoop_lava_from_pool(lava_pool, used_sources)

        lit, portal_cell = await self._light_portal(layout)
        if not lit or portal_cell is None:
            return False, {
                'mode': 'bucket',
                'portal_origin': _pt(*layout['origin']),
                'cast_count': cast_count,
                'built_frame': True,
                'ignition_mode': ignition_mode,
                'reason': 'portal_light_failed',
            }

        if not want_enter:
            return True, {
                'mode': 'bucket',
                'portal_origin': _pt(*layout['origin']),
                'portal_cell': _pt(*portal_cell),
                'cast_count': cast_count,
                'built_frame': True,
                'lit_portal': True,
                'ignition_mode': ignition_mode,
                'entered_nether': False,
            }

        entered = await self._enter_portal(portal_cell, exit_cell=layout['stand_cells'][0])
        returned = await self._return_to_overworld() if entered else False
        return entered, {
            'mode': 'bucket',
            'portal_origin': _pt(*layout['origin']),
            'portal_cell': _pt(*portal_cell),
            'cast_count': cast_count,
            'built_frame': True,
            'lit_portal': True,
            'ignition_mode': ignition_mode,
            'entered_nether': entered,
            'returned_overworld': returned,
            'dimension': self.ctx.obs.get('dimension'),
            **({} if entered else {'reason': 'portal_transfer_timeout'}),
        }

    async def run(self, args: dict) -> tuple[bool, dict]:
        target_obsidian = max(10, min(14, int((args or {}).get('target_obsidian', 10))))
        want_enter = bool((args or {}).get('enter_nether', True))
        max_segments = max(1, min(28, int((args or {}).get('max_search_segments', 20))))
        get_hot_stuff = bool((args or {}).get('get_hot_stuff', True))
        mode = str((args or {}).get('mode', 'auto')).strip().lower()

        if _in_nether(self.ctx.obs):
            returned = await self._return_to_overworld()
            return returned, {
                'already_in_nether': True,
                'entered_nether': True,
                'returned_overworld': returned,
                'dimension': self.ctx.obs.get('dimension'),
                **({} if returned else {'reason': 'portal_return_timeout'}),
            }
        if hasattr(self.ex, '_safe_auto_eat'):
            await self.ex._safe_auto_eat(self.ctx)
        if float((self.ctx.obs or {}).get('health', 20)) <= 15.0:
            if hasattr(self.ex, '_equip_best_weapon'):
                await self.ex._equip_best_weapon(self.ctx)
            if int(self.ctx.inventory().get('shield', 0)) > 0:
                await self.ex._substep(self.ctx, 'equip', {'item': 'shield', 'slot': 'off-hand'}, record_step=False)
        if int(self.ctx.inventory().get('crafting_table', 0)) <= 0 and hasattr(self.ex, '_reclaim_nearby_crafting_table'):
            await self.ex._reclaim_nearby_crafting_table(self.ctx, max_dist=16.0, max_dy=6.0)

        ok_np, found_np, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': 'nether_portal', 'radius': 24, 'limit': 4}, record_step=False)
        if ok_np and isinstance(found_np, list) and found_np:
            p = found_np[0].get('position') if isinstance(found_np[0], dict) else None
            if isinstance(p, dict):
                portal_cell = (int(p['x']), int(p['y']), int(p['z']))
                hot_scooped_np = False
                if (
                    get_hot_stuff
                    and hasattr(self.ex, '_sync_bucket_state')
                    and hasattr(self.ex, '_hot_stuff_done')
                    and not self.ex._hot_stuff_done(self.ctx)
                    and (int(self.ctx.inventory().get('bucket', 0)) > 0 or int(self.ctx.inventory().get('water_bucket', 0)) > 0)
                    and int(self.ctx.inventory().get('lava_bucket', 0)) <= 0
                ):
                    sync_np = await self.ex._sync_bucket_state(self.ctx, radius_lava=24, radius_water=16, allow_ice_melt=False)
                    await self.ex._refresh_obs(self.ctx)
                    hot_scooped_np = bool(isinstance(sync_np, dict) and sync_np.get('hot_stuff'))
                already_entered_adv = False
                for akey in ('advancements', 'completed_advancements'):
                    advs = self.ctx.obs.get(akey) or ()
                    if isinstance(advs, (list, tuple, set)):
                        for a in advs:
                            aname = a.get('id') if isinstance(a, dict) else str(a)
                            if 'story/enter_the_nether' in str(aname):
                                already_entered_adv = True
                                break
                if already_entered_adv:
                    return hot_scooped_np or (not get_hot_stuff) or (hasattr(self.ex, '_hot_stuff_done') and self.ex._hot_stuff_done(self.ctx)), {
                        'lit_portal': True, 'portal_cell': _pt(*portal_cell),
                        'entered_nether': True, 'hot_stuff_scooped': hot_scooped_np,
                    }
                if not want_enter:
                    return True, {'lit_portal': True, 'portal_cell': _pt(*portal_cell), 'entered_nether': False, 'hot_stuff_scooped': hot_scooped_np}
                entered = await self._enter_portal(portal_cell)
                returned = await self._return_to_overworld() if entered else False
                return entered, {
                    'lit_portal': True,
                    'portal_cell': _pt(*portal_cell),
                    'entered_nether': entered,
                    'returned_overworld': returned,
                    'dimension': self.ctx.obs.get('dimension'),
                    **({} if entered else {'reason': 'portal_transfer_timeout'}),
                }

        if mode == 'bucket':
            return await self._build_portal_bucket_cast(want_enter=want_enter, max_segments=max_segments)

        has_obsidian_ready = int(self.ctx.inventory().get('obsidian', 0)) >= target_obsidian
        if not has_obsidian_ready:
            has_dpick = await self._ensure_diamond_pickaxe()
            if not has_dpick:
                inv_chk = self.ctx.inventory()
                can_bucket_cast = (
                    mode != 'obsidian'
                    and (
                        self._total_buckets() >= 2
                        or (self._total_buckets() >= 1 and int(inv_chk.get('iron_ingot', 0)) >= 3)
                    )
                )
                if can_bucket_cast:
                    return await self._build_portal_bucket_cast(want_enter=want_enter, max_segments=max_segments)
                return False, {'reason': 'need_diamond_pickaxe'}

        # Phase 1 (Method 2): Collect >= 10 obsidian (+ optional Hot Stuff lava_bucket) while near lava!
        obs_ok, obs_meta = await self._collect_obsidian(
            target_obsidian,
            max_segments=max_segments,
            get_hot_stuff=get_hot_stuff,
        )
        if not obs_ok:
            inv_fb = self.ctx.inventory()
            if mode == 'auto' and (
                self._total_buckets() >= 2
                or (self._total_buckets() >= 1 and int(inv_fb.get('iron_ingot', 0)) >= 3)
            ):
                b_ok, b_meta = await self._build_portal_bucket_cast(want_enter=want_enter, max_segments=max(4, max_segments // 2))
                if b_ok:
                    return True, {**obs_meta, **b_meta, 'fallback_from': 'obsidian_collect'}
            return False, obs_meta

        # Phase 1.5: Opportunistic Hot Stuff (+15 pts) & backup lava ignition while still near the lava pool
        hot_done_now = hasattr(self.ex, '_hot_stuff_done') and self.ex._hot_stuff_done(self.ctx)
        if get_hot_stuff and not hot_done_now and int(self.ctx.inventory().get('lava_bucket', 0)) <= 0:
            if int(self.ctx.inventory().get('bucket', 0)) > 0 and hasattr(self.ex, '_try_scoop_lava_bucket'):
                if await self.ex._try_scoop_lava_bucket(self.ctx, radius=16):
                    obs_meta['hot_stuff_scooped'] = True
            elif int(self.ctx.inventory().get('water_bucket', 0)) > 0 and hasattr(self.ex, '_sync_bucket_state'):
                sync_p15 = await self.ex._sync_bucket_state(self.ctx, radius_lava=24, radius_water=16, allow_ice_melt=False)
                await self.ex._refresh_obs(self.ctx)
                if isinstance(sync_p15, dict) and sync_p15.get('hot_stuff'):
                    obs_meta['hot_stuff_scooped'] = True

        # Phase 2: Ensure ignition (fast lava+wood fallback at Y<-20 if already holding lava_bucket + flammable wood and no gravel nearby!)
        inv_p2 = self.ctx.inventory()
        cur_y_p2 = float((self.ctx.obs.get('position') or {}).get('y', 64))
        fast_lava_wood = False
        if (
            int(inv_p2.get('flint_and_steel', 0)) <= 0
            and int(inv_p2.get('flint', 0)) <= 0
            and int(inv_p2.get('gravel', 0)) <= 0
            and int(inv_p2.get('lava_bucket', 0)) > 0
            and _first_flammable_wood(inv_p2) is not None
            and cur_y_p2 < -20.0
        ):
            ok_g0, found_g0, _ = await self.ex._substep(self.ctx, 'find_blocks', {'block': 'gravel', 'radius': 48, 'limit': 8}, record_step=False)
            if not (ok_g0 and isinstance(found_g0, list) and found_g0):
                fast_lava_wood = True
        if fast_lava_wood:
            fas_ok, fas_err = False, 'fast_lava_wood_shortcut'
        else:
            fas_ok, fas_err = await self._ensure_flint_and_steel()
        ignition_mode = 'flint_and_steel'
        if not fas_ok:
            inv_now = self.ctx.inventory()
            if int(inv_now.get('lava_bucket', 0)) <= 0 and int(inv_now.get('bucket', 0)) > 0 and _first_flammable_wood(inv_now) is not None and hasattr(self.ex, '_try_scoop_lava_bucket'):
                await self.ex._try_scoop_lava_bucket(self.ctx, radius=24)
                await self.ex._refresh_obs(self.ctx)
                inv_now = self.ctx.inventory()
            if int(inv_now.get('lava_bucket', 0)) > 0 and _first_flammable_wood(inv_now) is not None:
                ignition_mode = 'lava_wood_fallback'
            else:
                return False, {**obs_meta, 'reason': fas_err or 'need_flint_and_steel'}

        scaffold_item = await self._ensure_scaffold_blocks(min_count=2)
        if not scaffold_item:
            return False, {**obs_meta, 'reason': 'need_scaffold_block'}

        layout = await self._select_portal_site()
        if layout is None:
            # When standing directly beside a lava lake or waterfall, tunnel 4-8 blocks into dry solid rock to find a clean 4x5 portal site!
            for h_site in CARDINAL_HEADINGS:
                t_ok, _, _ = await self.ex._substep(
                    self.ctx, 'dig_tunnel',
                    self._with_dig_tool({'direction': h_site, 'steps': 4}, tunnel=True, protected=True),
                    record_step=False,
                )
                await self.ex._refresh_obs(self.ctx)
                if t_ok:
                    layout = await self._select_portal_site()
                    if layout is not None:
                        break
                    t_ok2, _, _ = await self.ex._substep(
                        self.ctx, 'dig_tunnel',
                        self._with_dig_tool({'direction': h_site, 'steps': 4}, tunnel=True, protected=True),
                        record_step=False,
                    )
                    await self.ex._refresh_obs(self.ctx)
                    if t_ok2:
                        layout = await self._select_portal_site()
                        if layout is not None:
                            break
        if layout is None:
            return False, {**obs_meta, 'reason': 'no_safe_portal_site'}

        built, build_err = await self._build_portal_frame(layout, scaffold_item)
        if not built:
            return False, {**obs_meta, 'portal_origin': _pt(*layout['origin']), 'reason': build_err or 'portal_build_failed'}

        lit, portal_cell = await self._light_portal(layout)
        if not lit or portal_cell is None:
            return False, {**obs_meta, 'portal_origin': _pt(*layout['origin']), 'built_frame': True, 'ignition_mode': ignition_mode, 'reason': 'portal_light_failed'}

        if not want_enter:
            return True, {
                **obs_meta,
                'portal_origin': _pt(*layout['origin']),
                'portal_cell': _pt(*portal_cell),
                'built_frame': True,
                'lit_portal': True,
                'ignition_mode': ignition_mode,
                'entered_nether': False,
            }

        entered = await self._enter_portal(portal_cell, exit_cell=layout['stand_cells'][0])
        returned = await self._return_to_overworld() if entered else False
        return entered, {
            **obs_meta,
            'portal_origin': _pt(*layout['origin']),
            'portal_cell': _pt(*portal_cell),
            'built_frame': True,
            'lit_portal': True,
            'ignition_mode': ignition_mode,
            'entered_nether': entered,
            'returned_overworld': returned,
            'dimension': self.ctx.obs.get('dimension'),
            **({} if entered else {'reason': 'portal_transfer_timeout'}),
        }


async def run_build_nether_portal(executor, ctx, args: dict) -> tuple[bool, dict]:
    return await NetherPortalBuilder(executor, ctx).run(args or {})
