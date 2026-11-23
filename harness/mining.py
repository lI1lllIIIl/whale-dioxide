"""Shared dry-mining and safe iron-staircase steps for survival skill executors."""
import asyncio
import math
import time

from .game_tools import MINING_AIR, MINING_FALLING, dry_mining_face, unsafe_mining_block


MINING_SUPPORT_BLOCKS = {
    'stone', 'deepslate', 'andesite', 'diorite', 'granite', 'tuff', 'calcite',
    'dirt', 'grass_block', 'coarse_dirt', 'rooted_dirt', 'podzol', 'mud', 'clay',
    'cobblestone', 'cobbled_deepslate', 'basalt', 'sandstone', 'red_sandstone',
    'terracotta', 'moss_block', 'dripstone_block',
    'coal_ore', 'deepslate_coal_ore', 'copper_ore', 'deepslate_copper_ore',
    'iron_ore', 'deepslate_iron_ore', 'gold_ore', 'deepslate_gold_ore',
    'lapis_ore', 'deepslate_lapis_ore', 'redstone_ore', 'deepslate_redstone_ore',
    'diamond_ore', 'deepslate_diamond_ore', 'emerald_ore', 'deepslate_emerald_ore',
}

DIAMOND_PICKAXES = ('netherite_pickaxe', 'diamond_pickaxe', 'iron_pickaxe')
IRON_PICKAXES = ('netherite_pickaxe', 'diamond_pickaxe', 'iron_pickaxe', 'stone_pickaxe')
DIAMOND_TIER_ORES = frozenset((
    'diamond_ore', 'deepslate_diamond_ore',
    'gold_ore', 'deepslate_gold_ore',
    'redstone_ore', 'deepslate_redstone_ore',
    'emerald_ore', 'deepslate_emerald_ore',
))
_PLANK_NAMES = (
    'oak_planks', 'birch_planks', 'spruce_planks', 'jungle_planks', 'acacia_planks',
    'dark_oak_planks', 'mangrove_planks', 'cherry_planks', 'pale_oak_planks', 'bamboo_planks',
)
_LOG_NAMES = (
    'oak_log', 'birch_log', 'spruce_log', 'jungle_log', 'acacia_log',
    'dark_oak_log', 'mangrove_log', 'cherry_log', 'pale_oak_log',
)


def _mining_point_xyz(pos):
    if not isinstance(pos, dict):
        return None
    try:
        return (float(pos['x']), float(pos['y']), float(pos['z']))
    except (KeyError, TypeError, ValueError):
        return None


def _mining_dist3d(a, b):
    pa, pb = _mining_point_xyz(a), _mining_point_xyz(b)
    if pa is None or pb is None:
        return 9999.0
    return math.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2)


def _iter_nearby_hostiles(nearby_entities):
    if isinstance(nearby_entities, list):
        entities = nearby_entities
    elif isinstance(nearby_entities, dict):
        entities = []
        for value in nearby_entities.values():
            if isinstance(value, list):
                entities.extend(value)
            elif isinstance(value, dict):
                entities.append(value)
    else:
        entities = []
    return [e for e in entities if isinstance(e, dict) and e.get('type') == 'hostile']


_WOODEN_FUEL_TOOLS = ('wooden_hoe', 'wooden_shovel', 'wooden_axe', 'wooden_sword', 'wooden_pickaxe')


def _can_smelt_and_craft_in_place(inv):
    has_furnace = int(inv.get('furnace', 0)) > 0 or int(inv.get('cobblestone', 0)) >= 8
    planks = sum(int(inv.get(p, 0)) for p in _PLANK_NAMES)
    logs = sum(int(inv.get(l, 0)) for l in _LOG_NAMES)
    total_planks = planks + logs * 4
    has_table = int(inv.get('crafting_table', 0)) > 0 or total_planks >= 4
    has_sticks = int(inv.get('stick', 0)) >= 2 or total_planks >= 2
    wooden_tools = sum(int(inv.get(t, 0)) for t in _WOODEN_FUEL_TOOLS)
    surplus_sticks = max(0, int(inv.get('stick', 0)) - 2)
    has_fuel = (
        int(inv.get('coal', 0)) > 0
        or int(inv.get('charcoal', 0)) > 0
        or total_planks >= (2 + (0 if int(inv.get('crafting_table', 0)) > 0 else 4) + (0 if int(inv.get('stick', 0)) >= 2 else 2))
        or (wooden_tools + surplus_sticks // 2) >= 2
    )
    return has_furnace and has_table and has_sticks and has_fuel


class MiningSteps:
    def _invalidate_block_cache(self, ctx, position=None):
        cache = getattr(ctx, '_block_cache', None)
        if not isinstance(cache, dict):
            return
        if position is None:
            cache.clear()
            return
        if isinstance(position, dict):
            try:
                x, y, z = int(math.floor(float(position['x']))), int(math.floor(float(position['y']))), int(math.floor(float(position['z'])))
            except (KeyError, TypeError, ValueError):
                cache.clear()
                return
        else:
            x, y, z = int(position[0]), int(position[1]), int(position[2])
        for dx, dy, dz in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (0, 2, 0), (0, -2, 0)):
            cache.pop((x + dx, y + dy, z + dz), None)

    async def _inspect_mining_block(self, ctx, position):
        key = (int(position[0]), int(position[1]), int(position[2]))
        cache = getattr(ctx, '_block_cache', None)
        if cache is None:
            cache = {}
            try:
                ctx._block_cache = cache
            except Exception:
                cache = None
        if cache is not None and key in cache:
            return cache[key]
        point = dict(zip(('x', 'y', 'z'), key))
        ok, block, _ = await self._substep(ctx, 'inspect_block', {'position': point}, record_step=False)
        val = block if ok and isinstance(block, dict) else None
        if cache is not None and val is not None:
            cache[key] = val
        return val

    async def _climb_mining_route(self, ctx, *, target_y=55, max_steps=100, stop_if=None):
        """Retrace recorded underground mining tunnel cells back toward higher elevation or a crafting table."""
        history = getattr(self, '_mining_route_history', None) or []
        if not history:
            return False

        def cur_feet():
            pt = _mining_point_xyz(ctx.obs.get('position'))
            return tuple(map(math.floor, pt)) if pt else None

        cur = cur_feet()
        if cur is None:
            return False
        if cur[1] >= target_y:
            return True
        if stop_if is not None and await stop_if():
            return True

        # Find nearest cell in history to our current position
        best_idx = len(history) - 1
        best_dist = 999999.0
        for idx in range(len(history) - 1, -1, -1):
            d = math.dist(cur, history[idx])
            if d < best_dist:
                best_dist = d
                best_idx = idx
                if d <= 1.5:
                    break
        if best_dist > 16.0:
            return False

        fails = 0
        steps_taken = 0
        idx = best_idx
        while idx > 0 and steps_taken < max_steps:
            next_idx = max(0, idx - 2)
            wp = history[next_idx]
            ok, _, _ = await self._substep(
                ctx, 'navigate', {'position': {'x': wp[0], 'y': wp[1], 'z': wp[2]}, 'timeout': 4500},
            )
            await self._refresh_obs(ctx)
            steps_taken += 1
            if not ok:
                # Try single-step fallback before counting failure
                if next_idx != idx - 1:
                    wp1 = history[idx - 1]
                    ok, _, _ = await self._substep(
                        ctx, 'navigate', {'position': {'x': wp1[0], 'y': wp1[1], 'z': wp1[2]}, 'timeout': 4500},
                    )
                    await self._refresh_obs(ctx)
                    if ok:
                        idx = idx - 1
                        fails = 0
                    else:
                        fails += 1
                else:
                    fails += 1
                if fails >= 3:
                    break
            else:
                idx = next_idx
                fails = 0
            now = cur_feet()
            if now and now[1] >= target_y:
                return True
            if stop_if is not None and steps_taken % 3 == 0 and await stop_if():
                return True
        now = cur_feet()
        return bool((now and now[1] >= target_y) or (stop_if is not None and await stop_if()))

    async def _collect_dry_ore(self, ctx, ores, radius, remaining, *, surface=False):
        async def inspect(position):
            return await self._inspect_mining_block(ctx, position)

        cur_pos = ctx.obs.get('position')
        if not cur_pos:
            return
        origin_y = float(cur_pos['y'])
        for ore in ores:
            if remaining() <= 0:
                return
            ok, candidates, _ = await self._substep(
                ctx, 'find_blocks', {'block': ore, 'radius': radius, 'limit': 12}, record_step=False,
            )
            for candidate in (candidates or []) if ok else []:
                if remaining() <= 0:
                    return
                pos = candidate.get('position') if isinstance(candidate, dict) else None
                if not isinstance(pos, dict):
                    continue
                if surface and not (origin_y - 4.0 <= float(pos['y']) <= origin_y + 6.0):
                    continue
                if surface and _mining_dist3d(ctx.obs.get('position'), pos) > 20.0:
                    continue
                xyz = (int(math.floor(pos['x'])), int(math.floor(pos['y'])), int(math.floor(pos['z'])))
                if await dry_mining_face(inspect, xyz, require_air=True, check_above_two=True, forbid_falling_above=True):
                    dug, _, _ = await self._substep(ctx, 'dig_block', {'position': pos, 'collect': True, 'timeout': 14_000})
                    await self._refresh_obs(ctx)
                    if not dug:
                        continue

    async def _mine_iron_staircase(self, ctx, ores, remaining, *, timeout_sec=360.0):
        return await self._mine_ore_staircase(
            ctx, ores, remaining,
            timeout_sec=timeout_sec, target_y=16, max_route_len=220,
            require_iron_pick=False, prefer_stone_for_tunnel=False, scoop_lava=False,
        )

    async def _mine_ore_staircase(
        self, ctx, ores, remaining, *,
        timeout_sec=330.0, target_y=18, max_route_len=144,
        require_iron_pick=False, prefer_stone_for_tunnel=False, scoop_lava=False,
    ):
        """Safe 45-degree staircase to target_y (Y=18 for iron, Y=-54 for diamonds) + branch mining & vein extraction."""
        deadline = time.monotonic() + timeout_sec
        coal_ores = ('coal_ore', 'deepslate_coal_ore')
        collect_ores = set(ores) | set(coal_ores)
        solid = MINING_SUPPORT_BLOCKS | set(ores)
        required_picks = DIAMOND_PICKAXES if require_iron_pick else IRON_PICKAXES

        def feet():
            pt = _mining_point_xyz(ctx.obs.get('position'))
            return tuple(map(math.floor, pt)) if pt else None

        def has_iron_capable_pick():
            inv = ctx.inventory()
            held = ctx.obs.get('held_item')
            return any(inv.get(p, 0) > 0 or held == p for p in required_picks)

        def danger_nearby():
            pos = ctx.obs.get('position')
            if not pos:
                return False
            hp = float(ctx.obs.get('health', 20))
            if hp < 3.0:
                return True
            cur_y = float(pos.get('y', 64))
            # Underground enclosed tunnels only face danger from mobs in the same tunnel (<3.8 blocks); surface keeps wider margin.
            rad = 3.8 if cur_y <= 45.0 else (8.0 if hp < 10.0 else 5.5)
            return any(
                _mining_dist3d(pos, e.get('position') or e.get('pos')) < rad
                for e in _iter_nearby_hostiles(ctx.obs.get('nearby_entities'))
            )

        def safe_to_mine():
            pos = ctx.obs.get('position')
            if not pos or time.monotonic() >= deadline:
                return False
            if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
                return False
            hp = float(ctx.obs.get('health', 20))
            if hp < 3.0 or float(ctx.obs.get('food', 20)) <= 4:
                return False
            if not has_iron_capable_pick():
                return False
            cur_y = float(pos.get('y', 64))
            threat_radius = 3.8 if cur_y <= 45.0 else (8.0 if hp < 8.0 else 5.0)
            return not any(
                _mining_dist3d(pos, e.get('position') or e.get('pos')) < threat_radius
                for e in _iter_nearby_hostiles(ctx.obs.get('nearby_entities'))
            )

        async def inspect(position):
            return await self._inspect_mining_block(ctx, position)

        async def safe_face(point):
            return await dry_mining_face(
                inspect, point, require_air=False, check_above_two=True, forbid_falling_above=True,
            )

        async def settle():
            for _ in range(12):
                if ctx.obs.get('on_ground', True):
                    return True
                await asyncio.sleep(0.08)
                await self._refresh_obs(ctx)
            return bool(ctx.obs.get('on_ground', True))

        async def ensure_pick_equipped(*, force_iron=False, prefer_stone=False):
            held = ctx.obs.get('held_item')
            inv = ctx.inventory()
            if force_iron:
                if held in DIAMOND_PICKAXES:
                    return True
                pick = next((name for name in DIAMOND_PICKAXES if int(inv.get(name, 0)) > 0), None)
                if not pick:
                    return False
                eq_ok, _, _ = await self._substep(ctx, 'equip', {'item': pick, 'slot': 'hand'})
                await self._refresh_obs(ctx)
                # Hard safety verification: NEVER break diamond/gold/redstone ore without iron+ pickaxe in hand!
                return bool(eq_ok) and (ctx.obs.get('held_item') in DIAMOND_PICKAXES)
            if prefer_stone:
                if held == 'stone_pickaxe':
                    return True
                if int(inv.get('stone_pickaxe', 0)) > 0:
                    eq_ok, _, _ = await self._substep(ctx, 'equip', {'item': 'stone_pickaxe', 'slot': 'hand'})
                    await self._refresh_obs(ctx)
                    if eq_ok:
                        return True
            if held in IRON_PICKAXES:
                return True
            pick = next((name for name in IRON_PICKAXES if int(inv.get(name, 0)) > 0), None)
            if not pick:
                return False
            eq_ok, _, _ = await self._substep(ctx, 'equip', {'item': pick, 'slot': 'hand'})
            await self._refresh_obs(ctx)
            return bool(eq_ok)

        async def dig(point, *, collect, block_name=None):
            needs_iron = (block_name in DIAMOND_TIER_ORES) or (collect and require_iron_pick)
            if not await settle():
                return False
            if not await ensure_pick_equipped(force_iron=needs_iron, prefer_stone=(prefer_stone_for_tunnel and not needs_iron)):
                return False
            if needs_iron and ctx.obs.get('held_item') not in DIAMOND_PICKAXES:
                return False
            # Stone pickaxe takes ~4.55s on iron_ore and ~6.75s on deepslate_iron_ore before drop pickup.
            timeout = 14_000 if collect else 4500
            ok, _, _ = await self._substep(ctx, 'dig_block', {
                'position': dict(zip(('x', 'y', 'z'), point)), 'collect': collect, 'timeout': timeout,
            })
            if collect or not ok:
                await self._refresh_obs(ctx)
            return ok

        async def move(point, timeout=2800):
            if feet() == point:
                return await settle() and feet() == point
            await self._substep(ctx, 'navigate', {'position': dict(zip(('x', 'y', 'z'), point)), 'timeout': timeout})
            await self._refresh_obs(ctx)
            if not await settle():
                return False
            actual = feet()
            if (
                actual
                and actual != point
                and abs(actual[0] - point[0]) + abs(actual[2] - point[2]) == 1
                and abs(actual[1] - point[1]) <= 1
            ):
                # /move_to uses range=1 (distance <= 1.5 short-circuits on +x/+z steps, including descending stairs!).
                # Aim 1 block further horizontally at target y so current cell is outside range=1 while `point` is at distance 1.
                dx = point[0] - actual[0]
                dz = point[2] - actual[2]
                goal = (point[0] + dx, point[1], point[2] + dz)
                await self._substep(ctx, 'navigate', {'position': dict(zip(('x', 'y', 'z'), goal)), 'timeout': timeout})
                await self._refresh_obs(ctx)
            return await settle() and feet() == point

        async def find(name, radius, limit):
            ok, found, _ = await self._substep(ctx, 'find_blocks', {
                'block': name, 'radius': radius, 'limit': limit,
            }, record_step=False)
            return found if ok and isinstance(found, list) else []

        async def ore_lead(origin_pt, *, min_drop=2):
            # Use exposed/detected ore as a compass heading to excavate toward, never as a direct pathfind target.
            candidates = []
            for name in ores:
                for candidate in await find(name, 32, 24):
                    pos = _mining_point_xyz(candidate.get('position') if isinstance(candidate, dict) else None)
                    if not pos:
                        continue
                    pt = tuple(map(math.floor, pos))
                    if pt == origin_pt:
                        continue
                    if min_drop <= origin_pt[1] - pt[1] <= 48:
                        candidates.append(pt)
            return min(candidates, key=lambda pt: math.dist(origin_pt, pt), default=None)

        async def scan_adjacent(route, radius, names, need_fn):
            origin_pt = feet()
            if origin_pt is None:
                return
            walked = [origin_pt]
            # Up to 3 passes so mining the front block of an iron vein exposes and harvests the rest of the vein.
            for _ in range(3):
                mined_this_pass = False
                for name in names:
                    if not safe_to_mine() or need_fn() <= 0:
                        break
                    for candidate in await find(name, radius, 16):
                        if not safe_to_mine() or need_fn() <= 0:
                            break
                        pos = _mining_point_xyz(candidate.get('position') if isinstance(candidate, dict) else None)
                        if pos is None:
                            continue
                        pt = tuple(map(math.floor, pos))
                        current = feet()
                        if current is None or not (-1 <= pt[1] - current[1] <= 2):
                            continue
                        # Never undermine any step floor of our return staircase or our current standing block.
                        if pt == (current[0], current[1] - 1, current[2]):
                            continue
                        # Only protect the immediate previous return step floor if we are still descending shallowly
                        if len(route) <= 6 and any(pt == (rx, ry - 1, rz) for rx, ry, rz in route):
                            continue
                        if abs(pt[0] - current[0]) + abs(pt[2] - current[2]) > 2:
                            continue
                        if math.dist(current, origin_pt) > 2.5:
                            break
                        if await safe_face(pt):
                            if await dig(pt, collect=True, block_name=name):
                                mined_this_pass = True
                            actual = feet()
                            if actual and actual != walked[-1]:
                                walked.append(actual)
                if not mined_this_pass or need_fn() <= 0:
                    break
            # Retrace observed pickup cells back to the staircase step.
            for waypoint in reversed(walked[:-1]):
                if not await move(waypoint, timeout=4000):
                    break

        async def relocate_to_dry_ground(origin_pt):
            for block_name in ('stone', 'dirt', 'grass_block', 'andesite', 'diorite', 'granite'):
                for cand in await find(block_name, 24, 24):
                    pos = _mining_point_xyz(cand.get('position') if isinstance(cand, dict) else None)
                    if pos is None:
                        continue
                    pt = tuple(map(math.floor, pos))
                    dist_xz = math.hypot(pt[0] - origin_pt[0], pt[2] - origin_pt[2])
                    if not (3.0 <= dist_xz <= 20.0) or abs(pt[1] - origin_pt[1]) > 20:
                        continue
                    above1 = await inspect((pt[0], pt[1] + 1, pt[2]))
                    above2 = await inspect((pt[0], pt[1] + 2, pt[2]))
                    if (
                        above1 and above2
                        and not unsafe_mining_block(above1) and not unsafe_mining_block(above2)
                        and above1['name'] in MINING_AIR and above2['name'] in MINING_AIR
                    ):
                        target = (pt[0], pt[1] + 1, pt[2])
                        await self._substep(ctx, 'navigate', {'position': dict(zip(('x', 'y', 'z'), target)), 'timeout': 5000})
                        await self._refresh_obs(ctx)
                        landed = feet()
                        if landed and math.hypot(landed[0] - origin_pt[0], landed[2] - origin_pt[2]) >= 3.0 and safe_to_mine():
                            return True
            return False

        visited_global = getattr(self, '_mined_visited_cells', None)
        if visited_global is None:
            visited_global = set()
            self._mined_visited_cells = visited_global
        route_history = getattr(self, '_mining_route_history', None)
        if route_history is None:
            route_history = []
            self._mining_route_history = route_history

        def record_history(pt):
            if not route_history or route_history[-1] != pt:
                route_history.append(pt)
                if len(route_history) > 300:
                    del route_history[:len(route_history) - 300]

        async def check_side_opening(bp, dx, dz, level):
            sx, sy, sz = bp[0] + dx, (bp[1] if level else bp[1] - 1), bp[2] + dz
            if (sx, sy, sz) in visited_global:
                return False
            floor = await inspect((sx, sy - 1, sz))
            if unsafe_mining_block(floor) or floor['name'] not in solid:
                return False
            dy_tuple = (1, 0) if level else (2, 1, 0)
            for dy in dy_tuple:
                blk = await inspect((sx, sy + dy, sz))
                if (
                    unsafe_mining_block(blk)
                    or blk['name'] in MINING_FALLING
                    or not (blk['name'] in MINING_AIR or blk['name'] in solid or blk.get('diggable'))
                ):
                    return False
            return True

        async def find_unvisited_branch_cell(cells_list, cur_pt):
            """Search back along an existing tunnel for a cell with an unvisited, safe side wall."""
            n = len(cells_list)
            if n < 2:
                return None
            # Prefer spaced offsets (4, 8, 12, 16, 20, 26) to avoid hugging the dead end, then fill in nearby cells
            cand_indices = []
            seen_idx = set()
            for off in (4, 8, 12, 16, 20, 26, 2, 6, 10, 14, 18, 22, 30):
                idx = n - 1 - off
                if 0 <= idx < n and idx not in seen_idx:
                    seen_idx.add(idx)
                    cand_indices.append(idx)
            for idx in cand_indices:
                bp = cells_list[idx]
                if bp == cur_pt or math.dist(bp, cur_pt) > 28.0:
                    continue
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    if await check_side_opening(bp, dx, dz, True):
                        return (idx, bp, (dx, dz))
                    if bp[1] > target_y and await check_side_opening(bp, dx, dz, False):
                        return (idx, bp, (dx, dz))
            return None

        async def walk_back_along(cells_list, target_idx):
            cur = feet()
            if cur is None or not cells_list:
                return False
            # Locate nearest cell to cur in cells_list
            start_idx = len(cells_list) - 1
            best_d = 9999.0
            for i in range(len(cells_list) - 1, -1, -1):
                d = math.dist(cur, cells_list[i])
                if d < best_d:
                    best_d = d
                    start_idx = i
                    if d <= 1.5:
                        break
            if best_d > 8.0 or start_idx <= target_idx:
                return await move(cells_list[target_idx], timeout=5000)
            idx = start_idx
            while idx > target_idx:
                nxt = max(target_idx, idx - 2)
                if not await move(cells_list[nxt], timeout=4500):
                    if nxt != idx - 1 and await move(cells_list[idx - 1], timeout=4500):
                        idx = idx - 1
                        continue
                    return False
                idx = nxt
            now = feet()
            return bool(now and math.dist(now, cells_list[target_idx]) <= 1.5)

        async def run_shaft_from(origin):
            route = [origin]
            visited_global.add(origin)
            record_history(origin)
            lead = await ore_lead(origin, min_drop=(-2 if origin[1] <= target_y else 2))
            directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
            if lead:
                directions = tuple(sorted(
                    directions,
                    key=lambda step_dir: math.hypot(origin[0] + step_dir[0] - lead[0], origin[2] + step_dir[1] - lead[2]),
                ))

            deepest = 0
            branch_restarts = 0
            for initial_heading in directions:
                heading = initial_heading
                level_chase_steps = 0
                if not safe_to_mine() or remaining() <= 0 or feet() != origin:
                    break
                while safe_to_mine() and remaining() > 0 and len(route) <= max_route_len:
                    x, y, z = route[-1]
                    if feet() != route[-1]:
                        break
                    left = (-heading[1], heading[0])
                    right = (heading[1], -heading[0])
                    back = (-heading[0], -heading[1])
                    # Only steer toward `lead` when it is at/shallower than 45 deg ahead (or we are already at its Y).
                    # Steering directly toward an ore far underneath causes a tight 2x2 coil that traps the shaft!
                    horiz_to_lead = (abs(x - lead[0]) + abs(z - lead[2])) if lead else 999
                    drop_to_lead = max(0, y - lead[1]) if lead else 0
                    steer_lead = bool(lead and len(route) > 1 and (y <= lead[1] + 2 or horiz_to_lead >= drop_to_lead + 2))
                    if steer_lead:
                        headings = tuple(sorted(
                            directions,
                            key=lambda d: (math.hypot(x + d[0] - lead[0], z + d[1] - lead[2]), d != heading),
                        ))
                    else:
                        headings = (heading, left, right, back)
                    # At target elevation (Y <= target_y) branch-mine horizontally UNLESS ore_lead spotted a vein below us (down to target_y - 16)!
                    near_lead = bool(lead and y <= lead[1] and horiz_to_lead <= 6 and level_chase_steps < 6)
                    lead_below = bool(lead and lead[1] < y and lead[1] >= max(-54, target_y - 16) and horiz_to_lead <= 20)
                    base_level = (y <= target_y and not lead_below) or near_lead
                    # Try descending first when above target_y or chasing a spotted vein below; fallback to horizontal bypass if blocked.
                    level_modes = (True,) if base_level else (False, True)
                    advanced = False
                    for level in level_modes:
                        if advanced:
                            break
                        for dx, dz in headings:
                            step = (x + dx, y if level else y - 1, z + dz)
                            sx, sy, sz = step
                            # Prevent colliding with our own nearby staircase steps (current call OR prior calls!)
                            # At horizontal branch depth (level=True, y<=target_y), forbid cutting back within 2 blocks laterally of an old parallel corridor!
                            if any((px, pz) == (sx, sz) and abs(py - sy) <= 4 for px, py, pz in route):
                                continue
                            if (sx, sy, sz) in visited_global:
                                continue
                            if level and sy <= target_y and (dx, dz) != heading:
                                # When turning sideways at branch depth, avoid immediately turning alongside a recently visited cell
                                if any(abs(px - sx) <= 1 and abs(pz - sz) <= 1 and abs(py - sy) <= 2 for px, py, pz in route[:-3]):
                                    continue
                            floor = await inspect((sx, sy - 1, sz))
                            if unsafe_mining_block(floor) or floor['name'] not in solid:
                                continue
                            # Horizontal branch tunnels only need 2-high clearance; descending stairs need 3-high.
                            dy_tuple = (1, 0) if level else (2, 1, 0)
                            cells = [(sx, sy + dy, sz) for dy in dy_tuple]
                            shaft = [await inspect(pt) for pt in cells]
                            if not all(
                                not unsafe_mining_block(blk)
                                and blk['name'] not in MINING_FALLING
                                and (blk['name'] in MINING_AIR or blk['name'] in solid or blk.get('diggable'))
                                for blk in shaft
                            ):
                                continue
                            dug_all = True
                            for pt, blk in zip(cells, shaft):
                                if blk['name'] in MINING_AIR:
                                    continue
                                if not await safe_face(pt):
                                    dug_all = False
                                    break
                                is_ore = blk['name'] in collect_ores
                                if not await dig(pt, collect=is_ore, block_name=blk['name']):
                                    dug_all = False
                                    break
                            if dug_all and (await move(step) or (await settle() and feet() == step)):
                                heading = (dx, dz)
                                route.append(step)
                                visited_global.add(step)
                                record_history(step)
                                if level and y > target_y:
                                    level_chase_steps += 1
                                else:
                                    level_chase_steps = 0
                                advanced = True
                                break
                            if feet() != route[-1]:
                                break
                    if not advanced:
                        # Cul-de-sac escape: backtrack along our tunnel to open a fresh perpendicular branch!
                        if safe_to_mine() and remaining() > 0 and len(route) <= max_route_len and branch_restarts < 3:
                            branch = await find_unvisited_branch_cell(route, route[-1])
                            if branch is None and len(route_history) >= 4:
                                branch = await find_unvisited_branch_cell(route_history, route[-1])
                                if branch is not None and await walk_back_along(route_history, branch[0]):
                                    bp = feet() or branch[1]
                                    route = [bp]
                                    heading = branch[2]
                                    level_chase_steps = 0
                                    branch_restarts += 1
                                    continue
                            elif branch is not None and await walk_back_along(route, branch[0]):
                                bp = feet() or branch[1]
                                route = route[:branch[0] + 1]
                                if route[-1] != bp:
                                    route.append(bp)
                                heading = branch[2]
                                level_chase_steps = 0
                                branch_restarts += 1
                                continue
                        break
                    depth = max(0, origin[1] - step[1])
                    deepest = max(deepest, depth)
                    before_rem = remaining()
                    await scan_adjacent(route, 4, ores, remaining)
                    if remaining() <= 0:
                        break
                    # Refresh ore compass whenever we mined ore, reached the lead column, or every 6 steps.
                    if remaining() < before_rem or (lead and (step[0], step[2]) == (lead[0], lead[2])) or len(route) % 6 == 0:
                        if remaining() < before_rem:
                            level_chase_steps = 0
                        lead = await ore_lead(route[-1], min_drop=(-2 if route[-1][1] <= target_y else 0))
                    if scoop_lava and int(ctx.inventory().get('bucket', 0)) > 0 and int(ctx.inventory().get('lava_bucket', 0)) <= 0:
                        for lv in await find('lava', 4, 6):
                            lpos = _mining_point_xyz(lv.get('position') if isinstance(lv, dict) else None)
                            cpos = _mining_point_xyz(ctx.obs.get('position'))
                            if lpos and cpos and math.dist(lpos, cpos) <= 3.8:
                                eq_b, _, _ = await self._substep(ctx, 'equip', {'item': 'bucket', 'slot': 'hand'})
                                if eq_b:
                                    await self._substep(ctx, 'interact', {'position': dict(zip(('x', 'y', 'z'), map(math.floor, lpos)))})
                                    await self._refresh_obs(ctx)
                                    if int(ctx.inventory().get('lava_bucket', 0)) > 0:
                                        break
                    if depth == 1 or depth % 5 == 0 or (y >= 44 > step[1]):
                        need_coal = lambda: 0 if (ctx.inventory().get('coal', 0) or ctx.inventory().get('charcoal', 0)) else 1
                        if need_coal() > 0:
                            await scan_adjacent(route, 4, coal_ores, need_coal)

                # Decide whether to climb back up to origin:
                # 1) Always retreat on danger.
                # 2) If iron goal met: climb back up if shallow (<=10 steps) or missing underground smelt/craft kit.
                # 3) If still searching (remaining > 0) and safe at depth >= 6: stay underground so next call resumes deeper!
                should_climb = danger_nearby() or (
                    remaining() <= 0 and (len(route) <= 10 or not _can_smelt_and_craft_in_place(ctx.inventory()))
                ) or (remaining() > 0 and len(route) <= 6)
                if not should_climb:
                    return deepest
                if feet() != route[-1] and len(route) > 1 and not await move(route[-1], timeout=5200):
                    return deepest
                while len(route) > 1:
                    if not await move(route[-2], timeout=3200) and not await move(route[-2], timeout=3200):
                        return deepest
                    route.pop()
            return deepest

        origin = feet()
        if not safe_to_mine() or remaining() <= 0 or origin is None:
            return 0

        deepest = await run_shaft_from(origin)
        # Escape underground cul-de-sac on Call #2+ by backtracking along our recorded tunnel to an open side wall!
        if deepest == 0 and safe_to_mine() and remaining() > 0 and len(route_history) >= 3:
            branch = await find_unvisited_branch_cell(route_history, origin)
            if branch is not None and await walk_back_along(route_history, branch[0]):
                new_origin = feet()
                if new_origin and new_origin != origin:
                    deepest = await run_shaft_from(new_origin)
        # Escape surface blocked-origin trap (e.g. shore/cliff/old shaft where all 4 initial neighbors are unmineable).
        if deepest == 0 and safe_to_mine() and remaining() > 0:
            if await relocate_to_dry_ground(origin):
                new_origin = feet()
                if new_origin and new_origin != origin:
                    deepest = await run_shaft_from(new_origin)
        return deepest
