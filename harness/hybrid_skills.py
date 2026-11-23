"""Composite survival tools built on AIMC game actions."""
import asyncio
import math
import time
from .game_tools import dry_mining_face, stamped, unsafe_mining_block, validate, MINING_AIR, MINING_FALLING, unsafe_mining_block
from .mining import MiningSteps
from .runner import HarnessError

WOOD_LOGS = (
    'oak_log', 'birch_log', 'spruce_log', 'dark_oak_log',
    'acacia_log', 'jungle_log', 'cherry_log', 'mangrove_log', 'pale_oak_log',
)
LOG_TO_PLANKS = {log: f"{log[:-4]}_planks" for log in WOOD_LOGS}
PLANK_TYPES = tuple(LOG_TO_PLANKS.values()) + ('bamboo_planks', 'crimson_planks', 'warped_planks')

MELEE_SWORDS = ('netherite_sword', 'diamond_sword', 'iron_sword', 'stone_sword', 'wooden_sword')
MELEE_AXES = ('netherite_axe', 'diamond_axe', 'iron_axe', 'stone_axe', 'wooden_axe')
MELEE_WEAPONS = MELEE_SWORDS + MELEE_AXES
PICKAXES = ('netherite_pickaxe', 'diamond_pickaxe', 'iron_pickaxe', 'stone_pickaxe', 'wooden_pickaxe')

READY_FOODS = (
    'cooked_beef', 'cooked_porkchop', 'cooked_mutton', 'cooked_chicken',
    'cooked_salmon', 'cooked_cod', 'golden_carrot', 'bread', 'baked_potato',
    'apple', 'carrot', 'melon_slice', 'sweet_berries', 'beetroot', 'cookie',
    'pumpkin_pie',
)
RAW_MEATS = ('beef', 'porkchop', 'mutton', 'chicken', 'rabbit', 'cod', 'salmon')
EDIBLE_FOODS = READY_FOODS + RAW_MEATS + ('potato',)

HYBRID_TOOLS = [
    {
        'name': 'skill_escape_and_heal',
        'description': 'Composite survival reflex: equip best weapon, retreat away from nearby hostile threats using short bounded hops, and eat food to recover health.',
        'parameters': {
            'type': 'object',
            'properties': {
                'min_safe_distance': {'type': 'integer', 'minimum': 4, 'maximum': 24, 'description': 'Target retreat distance in blocks (default 12).'},
            },
            'required': [],
            'additionalProperties': False,
        },
    },
    {
        'name': 'skill_gather_wood_and_tools',
        'description': 'Composite skill: collect nearby wood logs, craft planks and sticks, place a crafting table if needed, and craft basic wooden tools (wooden_pickaxe, wooden_sword, wooden_axe).',
        'parameters': {
            'type': 'object',
            'properties': {
                'target_logs': {'type': 'integer', 'minimum': 1, 'maximum': 16, 'description': 'Target log count to gather before crafting (default 4).'},
            },
            'required': [],
            'additionalProperties': False,
        },
    },
    {
        'name': 'skill_stone_age',
        'description': 'Composite skill: ensure wooden pickaxe, gather cobblestone from exposed stone/cobblestone, and craft stone_pickaxe, stone_sword, stone_axe, and a furnace.',
        'parameters': {
            'type': 'object',
            'properties': {
                'target_cobblestone': {'type': 'integer', 'minimum': 1, 'maximum': 24, 'description': 'Target cobblestone count (default 16).'},
            },
            'required': [],
            'additionalProperties': False,
        },
    },
    {
        'name': 'skill_smelt_iron_gear',
        'description': 'Composite skill: locate and mine iron ore and coal/fuel if needed, place/use a furnace to smelt iron ingots, and craft iron_pickaxe, iron_sword, shield, or iron_chestplate.',
        'parameters': {
            'type': 'object',
            'properties': {
                'target_ingots': {'type': 'integer', 'minimum': 1, 'maximum': 12, 'description': 'Preferred iron ingot count from surface deposits (default 3).'},
            },
            'required': [],
            'additionalProperties': False,
        },
    },
    {
        'name': 'skill_safe_camp',
        'description': 'Composite stabilization skill: handle immediate lone melee threat or evade creepers, place owned crafting_table/furnace nearby, craft torches, and smelt raw meat if hungry.',
        'parameters': {
            'type': 'object',
            'properties': {},
            'required': [],
            'additionalProperties': False,
        },
    },
]
HYBRID_BY_NAME = {spec['name']: spec for spec in HYBRID_TOOLS}


def _point_xyz(value):
    if isinstance(value, dict) and 'x' in value and 'z' in value:
        return float(value['x']), float(value.get('y', 0.0)), float(value['z'])
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return float(value[0]), float(value[1]), float(value[2])
    return None


def _dist3d(a, b):
    pa, pb = _point_xyz(a), _point_xyz(b)
    if pa is None or pb is None:
        return float('inf')
    return math.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2)


def _count_matching(inv, names):
    if not isinstance(inv, dict):
        return 0
    return sum(int(inv.get(name, 0)) for name in names if int(inv.get(name, 0)) > 0)


def _best_item(inv, ordered_names):
    if not isinstance(inv, dict):
        return None
    for name in ordered_names:
        if int(inv.get(name, 0)) > 0:
            return name
    return None


def _has_any(inv, held_item, ordered_names):
    if held_item in ordered_names:
        return held_item
    return _best_item(inv, ordered_names)


def _inv_delta(before, after):
    keys = set(before or {}) | set(after or {})
    delta = {}
    for key in sorted(keys):
        diff = int((after or {}).get(key, 0)) - int((before or {}).get(key, 0))
        if diff > 0:
            delta[key] = diff
    return delta


def _iter_entities(nearby_entities):
    """Yield normalized entity dicts from either raw list observations or sectored dict observations."""
    if isinstance(nearby_entities, list):
        for ent in nearby_entities:
            if isinstance(ent, dict):
                yield ent
        return
    if not isinstance(nearby_entities, dict):
        return
    if isinstance(nearby_entities.get('entities'), list):
        for ent in nearby_entities['entities']:
            if isinstance(ent, dict):
                yield ent
        return
    sectors = nearby_entities.get('sectors')
    if not isinstance(sectors, dict):
        return
    for sector_group in sectors.values():
        if not isinstance(sector_group, dict):
            continue
        for ent_name, info in sector_group.items():
            if not isinstance(info, dict):
                continue
            etype = info.get('type')
            nearest = info.get('nearest')
            if not isinstance(nearest, list):
                continue
            for inst in nearest:
                if isinstance(inst, dict):
                    yield {**inst, 'name': inst.get('name') or ent_name, 'type': inst.get('type') or etype}


def _is_cancelled(raw):
    if not isinstance(raw, dict):
        return False
    if raw.get('status') == 'cancelled' or raw.get('cancelled'):
        return True
    err = raw.get('error')
    if isinstance(err, dict):
        if err.get('code') in ('interrupted', 'cancelled'):
            return True
        details = err.get('details')
        if isinstance(details, dict) and details.get('interrupted_by'):
            return True
    return False


def _repulsion_direction(pos, hostiles):
    rx, rz = 0.0, 0.0
    for h in hostiles:
        hp = h.get('position') or {}
        dx = float(pos['x']) - float(hp.get('x', pos['x']))
        dz = float(pos['z']) - float(hp.get('z', pos['z']))
        d = max(math.hypot(dx, dz), 0.5)
        w = 1.0 / (d * d)
        rx += (dx / d) * w
        rz += (dz / d) * w
    norm = math.hypot(rx, rz)
    return (rx / norm, rz / norm) if norm > 1e-6 else (1.0, 0.0)


class _SkillCancelled(Exception):
    def __init__(self, raw=None):
        super().__init__('Skill cancelled')
        self.raw = raw


class _SkillContext:
    def __init__(self, call, obs, initial_inv):
        self.call_id = call['id']
        self.frame = call.get('_coordinate_frame')
        self.seq = 0
        self.obs = obs or {}
        self.initial_inv = dict(initial_inv or {})
        self.steps = []
        self.errors = []

    def inventory(self):
        inv = self.obs.get('inventory')
        return inv if isinstance(inv, dict) else {}


class HybridSkillExecutor(MiningSteps):
    """Run configured composite skills over the existing game executor."""

    def __init__(self, game, base_execute, *, log=None, chunk_navigation=False):
        self.chunk_navigation = chunk_navigation
        self.game = game
        self.base_execute = base_execute
        self.log = log

    async def __call__(self, call, args):
        fn_name = (call.get('function') or {}).get('name')
        if self.chunk_navigation and fn_name == 'navigate' and isinstance(args, dict) and isinstance(args.get('position'), dict):
            return await self._execute_navigate_chunked(call, args)
        if fn_name not in HYBRID_BY_NAME:
            return await self.base_execute(call, args)
        validate(HYBRID_BY_NAME[fn_name]['parameters'], args or {})
        result = await self._execute_skill(call, fn_name, args or {})
        if self.log:
            self.log('game_tool_result', result)
        return result

    async def _substep(self, ctx, tool_name, args, *, record_step=True):
        ctx.seq += 1
        sub_call = {'id': f'{ctx.call_id}__s{ctx.seq}', 'function': {'name': tool_name}}
        if ctx.seq == 1 and ctx.frame is not None:
            sub_call['_coordinate_frame'] = ctx.frame
        raw = await self.game.execute(sub_call, args)
        if self.log:
            self.log('game_tool_result', raw)
        if _is_cancelled(raw):
            raise _SkillCancelled(raw)
        err = raw.get('error') if isinstance(raw.get('error'), dict) else {}
        if err.get('code') == 'stale_coordinate_frame' and ctx.seq == 1:
            raise HarnessError('stale_coordinate_frame', err.get('message') or 'Observation changed; re-observe')
        if tool_name == 'dig_block':
            self._invalidate_block_cache(ctx, args.get('position') if isinstance(args, dict) else None)
        elif tool_name in ('collect_blocks', 'place_block', 'place_nearby'):
            self._invalidate_block_cache(ctx)
        ok = raw.get('status') == 'succeeded'
        result = (raw.get('data') or {}).get('result') if isinstance(raw.get('data'), dict) else None
        if ok:
            if tool_name == 'observe' and isinstance(result, dict):
                ctx.obs = result
            elif tool_name == 'craft' and isinstance(result, dict) and isinstance(result.get('inventory'), dict):
                ctx.obs = {**ctx.obs, 'inventory': dict(result['inventory'])}
            elif tool_name == 'navigate' and isinstance(result, dict) and isinstance(result.get('position'), dict):
                ctx.obs = {**ctx.obs, 'position': dict(result['position'])}
            if record_step:
                ctx.steps.append({'tool': tool_name, 'ok': True})
        else:
            code = err.get('code', 'failed')
            ctx.errors.append({'tool': tool_name, 'code': code, 'message': err.get('message', '')})
            if record_step:
                ctx.steps.append({'tool': tool_name, 'ok': False, 'code': code})
        return ok, (result if ok else err), raw

    async def _refresh_obs(self, ctx):
        has_flag = hasattr(self.game, '_skip_local_map')
        prev = getattr(self.game, '_skip_local_map', False)
        try:
            if has_flag:
                self.game._skip_local_map = True
            ok, res, _ = await self._substep(ctx, 'observe', {}, record_step=False)
        finally:
            if has_flag:
                self.game._skip_local_map = prev
        if ok and isinstance(res, dict):
            ctx.obs = res
        return ctx.obs

    async def _stepwise_move(self, ctx, target_pos, *, max_hop=18.0, arrival_dist=2.5, stop_on=None):
        cur = _point_xyz(ctx.obs.get('position'))
        dst = _point_xyz(target_pos)
        if cur is None or dst is None:
            return False
        consecutive_stalls = 0
        for hop in range(10):
            cur = _point_xyz(ctx.obs.get('position')) or cur
            dx, dz = dst[0] - cur[0], dst[2] - cur[2]
            horiz = math.hypot(dx, dz)
            if horiz <= arrival_dist:
                return True
            final_hop = horiz <= max_hop
            if final_hop:
                goal = {'x': int(round(dst[0])), 'z': int(round(dst[2]))}
                if isinstance(target_pos, dict) and 'y' in target_pos:
                    goal['y'] = int(round(target_pos['y']))
            else:
                ux, uz = dx / horiz, dz / horiz
                goal = {'x': int(round(cur[0] + ux * max_hop)), 'z': int(round(cur[2] + uz * max_hop))}
            nav_args = {'position': goal}
            if stop_on:
                nav_args['stop_on'] = list(stop_on)
            ok, payload, _ = await self._substep(ctx, 'navigate', nav_args)
            if ok:
                consecutive_stalls = 0
                if final_hop:
                    return True
                continue
            consecutive_stalls += 1
            if consecutive_stalls >= 2:
                return False
            code = payload.get('code') if isinstance(payload, dict) else None
            if code in ('path_not_found', 'timeout', 'goal_not_reached') and horiz > arrival_dist:
                ux, uz = dx / max(horiz, 1e-6), dz / max(horiz, 1e-6)
                side_sign = 1.0 if hop % 2 == 0 else -1.0
                side = {
                    'x': int(round(cur[0] + (-uz * side_sign * 6.0))),
                    'z': int(round(cur[2] + (ux * side_sign * 6.0))),
                }
                side_ok, _, _ = await self._substep(ctx, 'navigate', {'position': side})
                if side_ok:
                    continue
            return False
        return False


    async def _execute_navigate_chunked(self, call, args):
        started = stamped()
        t0 = time.monotonic()
        ctx = _SkillContext(call, {}, {})
        try:
            obs = await self._refresh_obs(ctx)
            cur = _point_xyz(obs.get('position'))
            dst = _point_xyz(args['position'])
            if cur is None or dst is None or math.hypot(dst[0] - cur[0], dst[2] - cur[2]) <= 20.0:
                clean_call = {k: v for k, v in call.items() if k != '_coordinate_frame'} if (ctx.frame is not None and ctx.seq == 1) else call
                return await self.base_execute(clean_call, args)
            moved = await self._stepwise_move(ctx, args['position'], max_hop=18.0, arrival_dist=1.5, stop_on=args.get('stop_on'))
            obs = await self._refresh_obs(ctx)
            elapsed = round((time.monotonic() - t0) * 1000)
            if moved:
                return {
                    'call_id': call['id'], 'tool': 'navigate', 'started_at': started, 'status': 'succeeded',
                    'data': {'result': {'position': obs.get('position'), 'chunked': True, 'hops': len(ctx.steps)}},
                    'elapsed_ms': elapsed,
                }
            return {
                'call_id': call['id'], 'tool': 'navigate', 'started_at': started, 'status': 'failed',
                'error': {'code': 'path_not_found', 'message': 'Chunked navigation did not reach destination'},
                'elapsed_ms': elapsed,
            }
        except _SkillCancelled as exc:
            return {
                'call_id': call['id'], 'tool': 'navigate', 'started_at': started, 'status': 'cancelled',
                'error': (exc.raw or {}).get('error') or {'code': 'interrupted', 'message': 'Navigation interrupted'},
                'elapsed_ms': round((time.monotonic() - t0) * 1000),
            }

    async def _ensure_planks(self, ctx, min_planks):
        inv = ctx.inventory()
        have_planks = _count_matching(inv, PLANK_TYPES)
        for log_name, plank_name in LOG_TO_PLANKS.items():
            if have_planks >= min_planks:
                break
            log_cnt = int(inv.get(log_name, 0))
            if log_cnt <= 0:
                continue
            need = min(log_cnt * 4, ((min_planks - have_planks + 3) // 4) * 4)
            ok, _, _ = await self._substep(ctx, 'craft', {'item': plank_name, 'count': need})
            if ok:
                inv = ctx.inventory()
                have_planks = _count_matching(inv, PLANK_TYPES)
        return _count_matching(ctx.inventory(), PLANK_TYPES)

    async def _harvest_nearby_log(self, ctx, *, radius=12, max_dist=9.0):
        current = ctx.obs.get('position')
        nearby = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
        log_order = [w for w in WOOD_LOGS if w in nearby] or list(WOOD_LOGS[:4])
        for wood in log_order:
            ok_w, found_w, _ = await self._substep(
                ctx, 'find_blocks', {'block': wood, 'radius': radius, 'limit': 6}, record_step=False,
            )
            if not ok_w or not isinstance(found_w, list):
                continue
            for entry in found_w:
                pos = entry.get('position') if isinstance(entry, dict) else None
                if isinstance(pos, dict) and (current is None or _dist3d(current, pos) <= max_dist):
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': pos, 'collect': True, 'timeout': 6000})
                    await self._refresh_obs(ctx)
                    if d_ok and _best_item(ctx.inventory(), WOOD_LOGS):
                        return True
        return False

    async def _ensure_solid_floor_at(self, ctx, below, px, py, pz):
        bb = await self._inspect_mining_block(ctx, below)
        if bb and not unsafe_mining_block(bb) and bb.get('name') not in MINING_AIR:
            return True
        if not bb or bb.get('name') not in MINING_AIR:
            return False
        filler = _best_item(ctx.inventory(), ('cobblestone', 'cobbled_deepslate', 'dirt', 'diorite', 'granite', 'andesite'))
        if not filler:
            return False
        # Try placing filler on top of (below.x, below.y - 1, below.z), or off the block under the player's feet.
        refs = [
            ((below[0], below[1] - 1, below[2]), 'up'),
        ]
        dx, dz = below[0] - px, below[2] - pz
        face_map = {(1, 0): 'east', (-1, 0): 'west', (0, 1): 'south', (0, -1): 'north'}
        if (dx, dz) in face_map and below[1] == py - 1:
            refs.append(((px, py - 1, pz), face_map[(dx, dz)]))
        for ref_pt, face in refs:
            rb = await self._inspect_mining_block(ctx, ref_pt)
            if rb and not unsafe_mining_block(rb) and rb.get('name') not in MINING_AIR:
                f_ok, _, _ = await self._substep(
                    ctx, 'place_block',
                    {'item': filler, 'reference_position': {'x': ref_pt[0], 'y': ref_pt[1], 'z': ref_pt[2]}, 'face': face},
                )
                if f_ok:
                    self._invalidate_block_cache(ctx, {'x': below[0], 'y': below[1], 'z': below[2]})
                    await self._refresh_obs(ctx)
                    return True
        return False

    async def _place_with_alcove(self, ctx, item_name):
        p_ok, placed, _ = await self._substep(ctx, 'place_nearby', {'item': item_name})
        if p_ok:
            return True, placed
        if not ctx.obs.get('position'):
            return False, placed
        px = int(math.floor(float(ctx.obs['position']['x'])))
        py = int(math.floor(float(ctx.obs['position']['y'])))
        pz = int(math.floor(float(ctx.obs['position']['z'])))
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            side0 = (px + dx, py, pz + dz)
            side1 = (px + dx, py + 1, pz + dz)
            b0 = await self._inspect_mining_block(ctx, side0)
            b1 = await self._inspect_mining_block(ctx, side1)
            if b0 and not unsafe_mining_block(b0) and b0.get('name') not in MINING_AIR and b0.get('name') not in MINING_FALLING:
                if await dry_mining_face(lambda pt: self._inspect_mining_block(ctx, pt), side0, require_air=False, check_above_two=True, forbid_falling_above=True):
                    d0, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': side0[0], 'y': side0[1], 'z': side0[2]}, 'collect': False, 'timeout': 4500})
                    if d0 and b1 and b1.get('name') not in MINING_AIR and not unsafe_mining_block(b1):
                        await self._substep(ctx, 'dig_block', {'position': {'x': side1[0], 'y': side1[1], 'z': side1[2]}, 'collect': False, 'timeout': 4500})
                    if d0:
                        self._invalidate_block_cache(ctx, {'x': side0[0], 'y': side0[1], 'z': side0[2]})
                        self._invalidate_block_cache(ctx, {'x': side1[0], 'y': side1[1], 'z': side1[2]})
                        await self._refresh_obs(ctx)
                        p_ok, placed, _ = await self._substep(ctx, 'place_nearby', {'item': item_name})
                        if p_ok:
                            return True, placed
                        below_side = (side0[0], side0[1] - 1, side0[2])
                        if await self._ensure_solid_floor_at(ctx, below_side, px, py, pz):
                            pb_ok, pb_res, _ = await self._substep(
                                ctx, 'place_block',
                                {'item': item_name, 'reference_position': {'x': below_side[0], 'y': below_side[1], 'z': below_side[2]}, 'face': 'up'},
                            )
                            if pb_ok:
                                return True, pb_res
        # Direct place_block fallback onto solid (or cobblestone-padded) ground next to the player.
        # Checks dy in (0, 1, -1) so 45-degree underground staircases ALWAYS find the step behind (py+1) or ahead (py-1)!
        clearable_decor = ('short_grass', 'tall_grass', 'fern', 'snow', 'vine', 'glow_lichen', 'moss_carpet', 'leaf_litter')
        for dy in (0, 1, -1):
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                cell = (px + dx, py + dy, pz + dz)
                below = (px + dx, py + dy - 1, pz + dz)
                bc = await self._inspect_mining_block(ctx, cell)
                if bc and bc.get('name') not in MINING_AIR and bc.get('name') in clearable_decor:
                    await self._substep(ctx, 'dig_block', {'position': {'x': cell[0], 'y': cell[1], 'z': cell[2]}, 'collect': False, 'timeout': 2500})
                    self._invalidate_block_cache(ctx, {'x': cell[0], 'y': cell[1], 'z': cell[2]})
                    bc = await self._inspect_mining_block(ctx, cell)
                if not (bc and bc.get('name') in MINING_AIR):
                    continue
                if not await self._ensure_solid_floor_at(ctx, below, px, py, pz):
                    continue
                pb_ok, pb_res, _ = await self._substep(
                    ctx, 'place_block',
                    {'item': item_name, 'reference_position': {'x': below[0], 'y': below[1], 'z': below[2]}, 'face': 'up'},
                )
                if pb_ok:
                    return True, pb_res
        return False, placed

    async def _ensure_crafting_table(self, ctx, *, force_local=False):
        if not force_local:
            cur_y = float((ctx.obs.get('position') or {}).get('y', 64))
            ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': 'crafting_table', 'radius': 6, 'limit': 4}, record_step=False)
            if ok and isinstance(found, list):
                for entry in found:
                    pos = entry.get('position') if isinstance(entry, dict) else None
                    if isinstance(pos, dict) and abs(float(pos.get('y', cur_y)) - cur_y) <= 2.5:
                        return True
        if int(ctx.inventory().get('crafting_table', 0)) <= 0:
            await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) < 4:
                if await self._harvest_nearby_log(ctx):
                    await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) < 4:
                # Fallback 1: walk to an existing crafting_table placed earlier within 32 blocks (e.g. along tunnel)
                ok32, found32, _ = await self._substep(ctx, 'find_blocks', {'block': 'crafting_table', 'radius': 32, 'limit': 4}, record_step=False)
                if ok32 and isinstance(found32, list) and found32:
                    cur = ctx.obs.get('position')
                    cands = [e['position'] for e in found32 if isinstance(e, dict) and isinstance(e.get('position'), dict)]
                    cands.sort(key=lambda pt: _dist3d(cur, pt))
                    if cands:
                        nav_ok, _, _ = await self._substep(ctx, 'navigate', {'position': cands[0], 'timeout': 8000})
                        await self._refresh_obs(ctx)
                        if nav_ok or _dist3d(ctx.obs.get('position'), cands[0]) <= 28.0:
                            return True
                # Fallback 2: stranded underground without wood/table -> climb recorded tunnel toward surface/table!
                cur_y = float((ctx.obs.get('position') or {}).get('y', 64))
                if cur_y < 52.0 and getattr(self, '_mining_route_history', None):
                    async def _found_table_nearby():
                        ok_t, ft, _ = await self._substep(ctx, 'find_blocks', {'block': 'crafting_table', 'radius': 24, 'limit': 2}, record_step=False)
                        return bool(ok_t and isinstance(ft, list) and ft)
                    climbed = await self._climb_mining_route(ctx, target_y=55, max_steps=60, stop_if=_found_table_nearby)
                    if climbed:
                        ok_t, ft, _ = await self._substep(ctx, 'find_blocks', {'block': 'crafting_table', 'radius': 24, 'limit': 2}, record_step=False)
                        if ok_t and isinstance(ft, list) and ft and isinstance(ft[0], dict) and isinstance(ft[0].get('position'), dict):
                            await self._substep(ctx, 'navigate', {'position': ft[0]['position'], 'timeout': 8000})
                            await self._refresh_obs(ctx)
                            return True
                        if await self._harvest_nearby_log(ctx):
                            await self._ensure_planks(ctx, 4)
                if _count_matching(ctx.inventory(), PLANK_TYPES) < 4:
                    return False
            c_ok, _, _ = await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
            if not c_ok:
                return False
            await self._refresh_obs(ctx)
        p_ok, _ = await self._place_with_alcove(ctx, 'crafting_table')
        return p_ok

    async def _safe_craft(self, ctx, item, count=1):
        ok, res, _ = await self._substep(ctx, 'craft', {'item': item, 'count': count})
        if ok:
            if not (isinstance(res, dict) and isinstance(res.get('inventory'), dict)):
                await self._refresh_obs(ctx)
            return True, res
        code = res.get('code') if isinstance(res, dict) else None
        table_errors = ('need_crafting_table', 'path_not_found', 'no_window', 'stalled', 'out_of_reach', 'goal_not_reached')
        if code in table_errors:
            if await self._ensure_crafting_table(ctx, force_local=(code != 'need_crafting_table')):
                ok2, res2, _ = await self._substep(ctx, 'craft', {'item': item, 'count': count})
                if ok2:
                    if not (isinstance(res2, dict) and isinstance(res2.get('inventory'), dict)):
                        await self._refresh_obs(ctx)
                    return True, res2
                res = res2
                code = res2.get('code') if isinstance(res2, dict) else None
        if code == 'effect_unconfirmed':
            await asyncio.sleep(0.3)
            ok3, res3, _ = await self._substep(ctx, 'craft', {'item': item, 'count': count})
            if ok3 and not (isinstance(res3, dict) and isinstance(res3.get('inventory'), dict)):
                await self._refresh_obs(ctx)
            return ok3, res3
        return False, res

    async def _equip_best_weapon(self, ctx):
        weapon = _has_any(ctx.inventory(), ctx.obs.get('held_item'), MELEE_WEAPONS)
        if weapon and ctx.obs.get('held_item') != weapon:
            await self._substep(ctx, 'equip', {'item': weapon, 'slot': 'hand'})
        return weapon

    async def _eat_if_needed(self, ctx, *, max_health=18, force_if_hungry=False):
        health = float(ctx.obs.get('health', 20))
        food = float(ctx.obs.get('food', 20))
        if food >= 20 or (not force_if_hungry and health >= max_health):
            return False
        best_food = _best_item(ctx.inventory(), EDIBLE_FOODS)
        if not best_food:
            return False
        ok, _, _ = await self._substep(ctx, 'use_item', {'item': best_food})
        if ok:
            await self._refresh_obs(ctx)
        return ok

    async def _escape_water_to_dry_ground(self, ctx):
        """Relocate onto dry surface ground (Y>=62, air above) when in_water / submerged / low oxygen."""
        if not (ctx.obs.get('in_water') or ctx.obs.get('submerged') or float(ctx.obs.get('oxygen', 20) or 20) < 15):
            return False
        pos = ctx.obs.get('position') or {'x': 0, 'y': 62, 'z': 0}
        px, py, pz = float(pos.get('x', 0)), float(pos.get('y', 62)), float(pos.get('z', 0))
        candidates = []
        for blk in ('grass_block', 'dirt', 'sand', 'stone'):
            ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': blk, 'radius': 24, 'limit': 24}, record_step=False)
            if not ok or not isinstance(found, list):
                continue
            for item in found:
                bp = item.get('position') if isinstance(item, dict) else None
                if not isinstance(bp, dict) or float(bp.get('y', 0)) < 62.0:
                    continue
                d = math.hypot(float(bp['x']) - px, float(bp['z']) - pz)
                candidates.append((d, (int(math.floor(bp['x'])), int(math.floor(bp['y'])), int(math.floor(bp['z'])))))
        candidates.sort(key=lambda pair: pair[0])
        for _, (bx, by, bz) in candidates[:12]:
            above1 = await self._inspect_mining_block(ctx, (bx, by + 1, bz))
            above2 = await self._inspect_mining_block(ctx, (bx, by + 2, bz))
            if above1.get('name') in ('air', 'cave_air', 'void_air') and above2.get('name') in ('air', 'cave_air', 'void_air'):
                await self._substep(ctx, 'navigate', {'position': {'x': bx, 'y': by + 1, 'z': bz}, 'timeout': 6000})
                await self._refresh_obs(ctx)
                if not (ctx.obs.get('in_water') or ctx.obs.get('submerged')):
                    return True
        return False

    async def _run_escape_and_heal(self, ctx, args):
        safe_dist = int(args.get('min_safe_distance', 12))
        escaped_water = await self._escape_water_to_dry_ground(ctx)
        pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        hostiles = [e for e in _iter_entities(ctx.obs.get('nearby_entities'))
                    if e.get('type') == 'hostile' and _dist3d(pos, e.get('position') or e.get('pos')) <= 20.0]
        await self._equip_best_weapon(ctx)
        if int(ctx.inventory().get('shield', 0)) > 0 and ctx.obs.get('offhand_item') != 'shield':
            await self._substep(ctx, 'equip', {'item': 'shield', 'slot': 'off-hand'})
        nearest = min((_dist3d(pos, h.get('position')) for h in hostiles), default=float('inf'))
        ate = False
        if nearest > 5.0:
            ate = await self._eat_if_needed(ctx, max_health=16, force_if_hungry=True)
        ux, uz = _repulsion_direction(pos, hostiles)
        escape_pos = {'x': int(round(float(pos['x']) + ux * safe_dist)), 'z': int(round(float(pos['z']) + uz * safe_dist))}
        retreated = await self._stepwise_move(ctx, escape_pos, max_hop=10.0, arrival_dist=2.0)
        await self._refresh_obs(ctx)
        if not ate:
            ate = await self._eat_if_needed(ctx, max_health=18, force_if_hungry=True)
        pos_after = ctx.obs.get('position') or pos
        nearest_after = min(
            (_dist3d(pos_after, e.get('position') or e.get('pos')) for e in _iter_entities(ctx.obs.get('nearby_entities')) if e.get('type') == 'hostile'),
            default=None,
        )
        return True, {
            'retreated': retreated or escaped_water,
            'escaped_water': escaped_water,
            'ate': ate,
            'health': ctx.obs.get('health'),
            'food': ctx.obs.get('food'),
            'nearest_hostile_dist': round(nearest_after, 2) if nearest_after is not None else None,
        }

    async def _run_gather_wood_and_tools(self, ctx, args):
        await self._escape_water_to_dry_ground(ctx)
        pos_w = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        near_hostiles = [
            e for e in _iter_entities(ctx.obs.get('nearby_entities'))
            if e.get('type') == 'hostile' and _dist3d(pos_w, e.get('position') or e.get('pos')) <= 7.0
        ]
        if near_hostiles and (float(ctx.obs.get('health', 20)) < 14 or ctx.obs.get('is_day') is False):
            await self._run_escape_and_heal(ctx, {'min_safe_distance': 16})
            return False, {'reason': 'hostile_retreat'}
        target_logs = max(5, int(args.get('target_logs', 5)))
        existing_logs = _count_matching(ctx.inventory(), WOOD_LOGS)
        if existing_logs < target_logs and _count_matching(ctx.inventory(), PLANK_TYPES) < 12:
            nearby = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
            candidates = [b for b in WOOD_LOGS if b in nearby] + [b for b in WOOD_LOGS if b not in nearby]
            tried_trunks = set()
            explore_offsets = ((32, 0), (32, 0), (0, 40), (-48, 0))
            explored = 0
            while _count_matching(ctx.inventory(), WOOD_LOGS) < target_logs and explored <= len(explore_offsets):
                gathered_round = False
                need = max(1, target_logs - _count_matching(ctx.inventory(), WOOD_LOGS))
                for log_type in candidates:
                    ok, _, _ = await self._substep(ctx, 'collect_blocks', {'block': log_type, 'count': max(1, min(need, 16)), 'radius': 48})
                    await self._refresh_obs(ctx)
                    if ok or _count_matching(ctx.inventory(), WOOD_LOGS) > existing_logs:
                        existing_logs = _count_matching(ctx.inventory(), WOOD_LOGS)
                        gathered_round = True
                        break
                if _count_matching(ctx.inventory(), WOOD_LOGS) >= target_logs or _count_matching(ctx.inventory(), PLANK_TYPES) >= 12:
                    break
                # Walk to distinct tree trunks visible within 64 blocks before blind cardinal exploration.
                if not gathered_round:
                    for log_type in candidates:
                        if _count_matching(ctx.inventory(), WOOD_LOGS) >= target_logs:
                            break
                        f_ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': log_type, 'radius': 64, 'limit': 40}, record_step=False)
                        if not (f_ok and isinstance(found, list) and found):
                            continue
                        trunks = []
                        seen_cols = set()
                        for entry in found:
                            tp = entry.get('position') if isinstance(entry, dict) else None
                            if not isinstance(tp, dict):
                                continue
                            col = (log_type, int(tp['x']), int(tp['z']))
                            if col in seen_cols or col in tried_trunks:
                                continue
                            seen_cols.add(col)
                            trunks.append((col, tp))
                        for col, tp in trunks[:4]:
                            tried_trunks.add(col)
                            await self._stepwise_move(ctx, {'x': int(tp['x']), 'z': int(tp['z'])}, max_hop=18.0, arrival_dist=6.0)
                            await self._refresh_obs(ctx)
                            need = max(1, target_logs - _count_matching(ctx.inventory(), WOOD_LOGS))
                            c_ok, _, _ = await self._substep(ctx, 'collect_blocks', {'block': log_type, 'count': max(1, min(need, 16)), 'radius': 16})
                            await self._refresh_obs(ctx)
                            if c_ok or _count_matching(ctx.inventory(), WOOD_LOGS) > existing_logs:
                                existing_logs = _count_matching(ctx.inventory(), WOOD_LOGS)
                                gathered_round = True
                                break
                        if gathered_round:
                            break
                if _count_matching(ctx.inventory(), WOOD_LOGS) >= target_logs or _count_matching(ctx.inventory(), PLANK_TYPES) >= 12:
                    break
                if not gathered_round and explored < len(explore_offsets):
                    cur = ctx.obs.get('position') or {'x': 0, 'z': 0}
                    offset = explore_offsets[explored]
                    explored += 1
                    await self._stepwise_move(ctx, {'x': int(round(cur['x'] + offset[0])), 'z': int(round(cur['z'] + offset[1]))}, max_hop=18.0)
                    await self._refresh_obs(ctx)
                    nearby = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
                    candidates = [b for b in WOOD_LOGS if b in nearby] + [b for b in candidates if b not in nearby]
                else:
                    explored += 1
        await self._ensure_planks(ctx, 14)
        if int(ctx.inventory().get('stick', 0)) < 4 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
            await self._safe_craft(ctx, 'stick', 4)
        crafted = []
        for item_name in ('wooden_pickaxe', 'wooden_sword', 'wooden_axe'):
            if int(ctx.inventory().get(item_name, 0)) <= 0:
                if int(ctx.inventory().get('stick', 0)) < 2 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                    await self._safe_craft(ctx, 'stick', 4)
                c_ok, _ = await self._safe_craft(ctx, item_name, 1)
                if c_ok:
                    crafted.append(item_name)
                    await self._refresh_obs(ctx)
        # Phase 2 (fast axe harvest): stock >=4 spare logs (=16 planks) so underground stone/iron crafting & no-coal smelting never starve!
        spare_plank_equiv = _count_matching(ctx.inventory(), WOOD_LOGS) * 4 + _count_matching(ctx.inventory(), PLANK_TYPES)
        if spare_plank_equiv < 20 and _has_any(ctx.inventory(), ctx.obs.get('held_item'), MELEE_AXES):
            axe = _has_any(ctx.inventory(), ctx.obs.get('held_item'), MELEE_AXES)
            if axe and ctx.obs.get('held_item') != axe:
                await self._substep(ctx, 'equip', {'item': axe, 'slot': 'hand'})
            need_extra = max(1, min(6, (20 - spare_plank_equiv + 3) // 4))
            nearby_now = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
            extra_candidates = [b for b in WOOD_LOGS if b in nearby_now]
            if not extra_candidates:
                extra_candidates = list(WOOD_LOGS[:4])
            for log_type in extra_candidates:
                before_logs = _count_matching(ctx.inventory(), WOOD_LOGS)
                e_ok, _, _ = await self._substep(ctx, 'collect_blocks', {'block': log_type, 'count': need_extra, 'radius': 32})
                await self._refresh_obs(ctx)
                if e_ok or _count_matching(ctx.inventory(), WOOD_LOGS) > before_logs:
                    break
        # Reserve >=6 sticks and a spare portable crafting_table (keeping remaining wood as compact logs for underground use).
        if int(ctx.inventory().get('stick', 0)) < 6:
            await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                await self._substep(ctx, 'craft', {'item': 'stick', 'count': 4})
                await self._refresh_obs(ctx)
        if int(ctx.inventory().get('crafting_table', 0)) <= 0:
            await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                await self._refresh_obs(ctx)
        await self._equip_best_weapon(ctx)
        ok = bool(crafted or _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES))
        return ok, {'crafted_tools': crafted}

    async def _quarry_for_stone(self, ctx, target_cobble):
        if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        bx, by, bz = int(math.floor(float(cur['x']))), int(math.floor(float(cur.get('y', 64)))), int(math.floor(float(cur['z'])))
        async def inspect(position):
            return await self._inspect_mining_block(ctx, position)

        skip_air = {
            'air', 'cave_air', 'void_air', 'short_grass', 'tall_grass', 'fern', 'large_fern', 'snow',
            'vine', 'bamboo', 'bamboo_sapling', 'leaf_litter', 'wildflowers', 'pink_petals', 'moss_carpet',
            'dandelion', 'poppy', 'dead_bush', 'sugar_cane', 'sweet_berry_bush',
            'jungle_leaves', 'oak_leaves', 'birch_leaves', 'spruce_leaves', 'acacia_leaves',
            'dark_oak_leaves', 'mangrove_leaves', 'cherry_leaves', 'azalea_leaves', 'flowering_azalea_leaves',
        }
        hazard = {'water', 'lava', 'flowing_water', 'flowing_lava'}

        async def pick_quarry_dirs(ox, oy, oz):
            good = []
            for dx0, dz0 in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                safe = True
                for step in range(1, 3):
                    p = {'x': ox + dx0 * step, 'y': oy - step - 1, 'z': oz + dz0 * step}
                    ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': p}, record_step=False)
                    if not ok or not isinstance(info, dict):
                        safe = False
                        break
                    name = str(info.get('name', ''))
                    if unsafe_mining_block(info) or name in hazard or name in skip_air:
                        safe = False
                        break
                if safe:
                    good.append((dx0, dz0))
            return good

        candidates_dir = await pick_quarry_dirs(bx, by, bz)
        chosen = candidates_dir[0] if candidates_dir else None
        if chosen is None:
            # Relocate off tree-roots / steep slopes / shoreline onto nearby solid dry ground and retry!
            for blk in ('grass_block', 'dirt', 'stone'):
                ok_f, found, _ = await self._substep(ctx, 'find_blocks', {'block': blk, 'radius': 18, 'limit': 24}, record_step=False)
                if not ok_f or not isinstance(found, list):
                    continue
                for item in found:
                    bp = item.get('position') if isinstance(item, dict) else None
                    if not isinstance(bp, dict) or float(bp.get('y', 0)) < 62.0:
                        continue
                    dist_xz = math.hypot(float(bp['x']) - bx, float(bp['z']) - bz)
                    if not (4.0 <= dist_xz <= 16.0):
                        continue
                    tx, ty, tz = int(math.floor(bp['x'])), int(math.floor(bp['y'])), int(math.floor(bp['z']))
                    a1 = await self._inspect_mining_block(ctx, (tx, ty + 1, tz))
                    a2 = await self._inspect_mining_block(ctx, (tx, ty + 2, tz))
                    if a1.get('name') in skip_air and a2.get('name') in skip_air:
                        await self._substep(ctx, 'navigate', {'position': {'x': tx, 'y': ty + 1, 'z': tz}, 'timeout': 5000})
                        await self._refresh_obs(ctx)
                        cur2 = ctx.obs.get('position') or cur
                        bx, by, bz = int(math.floor(float(cur2['x']))), int(math.floor(float(cur2.get('y', 64)))), int(math.floor(float(cur2['z'])))
                        candidates_dir = await pick_quarry_dirs(bx, by, bz)
                        chosen = candidates_dir[0] if candidates_dir else None
                        if chosen is not None:
                            break
                if chosen is not None:
                    break
        if not candidates_dir:
            return False
        exposed_stone = False
        dx, dz = candidates_dir[0]
        stone_steps_deep = 0
        tunnel_floor = by - 1
        last_step = 0
        for cand_dx, cand_dz in candidates_dir:
            if exposed_stone or int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                break
            dx, dz = cand_dx, cand_dz
            stone_steps_deep = 0
            tunnel_floor = by - 1
            last_step = 0
            # Strict 1-block-per-step staircase down to at most 12 blocks deep so deep jungle/hill dirt reaches stone.
            for step in range(1, 13):
                if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                    break
                ceiling_y = min(by + 1, by - step + 3)
                floor_y = by - step
                step_failed = False
                for y in range(ceiling_y, floor_y - 1, -1):
                    if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                        break
                    dp = {'x': bx + dx * step, 'y': y, 'z': bz + dz * step}
                    i_ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': dp}, record_step=False)
                    if not i_ok or not isinstance(info, dict):
                        step_failed = True
                        break
                    bname = str(info.get('name', ''))
                    if bname in hazard or unsafe_mining_block(info):
                        step_failed = True
                        break
                    if bname in skip_air:
                        continue
                    shallow_dirt = (step <= 4 and bname in ('dirt', 'grass_block', 'podzol', 'coarse_dirt', 'rooted_dirt', 'clay', 'mud'))
                    if not await dry_mining_face(inspect, (dp['x'], dp['y'], dp['z']), require_air=False, check_above_two=not shallow_dirt, forbid_falling_above=True):
                        step_failed = True
                        break
                    is_stone = bname in ('stone', 'cobblestone', 'deepslate', 'cobbled_deepslate')
                    if is_stone:
                        exposed_stone = True
                        pick_q = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
                        if pick_q and ctx.obs.get('held_item') != pick_q:
                            await self._substep(ctx, 'equip', {'item': pick_q, 'slot': 'hand'})
                            await self._refresh_obs(ctx)
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': dp, 'collect': is_stone})
                    await self._refresh_obs(ctx)
                    if not d_ok:
                        step_failed = True
                        break
                if step_failed:
                    break
                # Step forward into the newly dug stair step (with range=1 overshoot) so deeper steps stay within reach!
                step_pos = {'x': bx + dx * step, 'y': floor_y, 'z': bz + dz * step}
                await self._substep(ctx, 'navigate', {'position': step_pos, 'timeout': 3000})
                await self._refresh_obs(ctx)
                cur_after = ctx.obs.get('position') or {}
                if (int(math.floor(float(cur_after.get('x', 0)))), int(math.floor(float(cur_after.get('z', 0))))) != (step_pos['x'], step_pos['z']):
                    await self._substep(ctx, 'navigate', {'position': {'x': step_pos['x'] + dx, 'y': floor_y, 'z': step_pos['z'] + dz}, 'timeout': 3000})
                    await self._refresh_obs(ctx)
                last_step = step
                tunnel_floor = floor_y
                if exposed_stone:
                    stone_steps_deep += 1
                    if stone_steps_deep >= 3:
                        break
            if not exposed_stone and last_step >= 1:
                await self._stepwise_move(ctx, {'x': bx, 'y': by, 'z': bz}, max_hop=12.0, arrival_dist=2.0)
                await self._refresh_obs(ctx)
        # Once inside the stone layer, mine horizontally forward instead of eroding the staircase behind us.
        if exposed_stone and last_step >= 1 and int(ctx.inventory().get('cobblestone', 0)) < target_cobble:
            for s in range(last_step + 1, last_step + 9):
                if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                    break
                for y in (tunnel_floor + 2, tunnel_floor + 1, tunnel_floor):
                    if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                        break
                    tp = {'x': bx + dx * s, 'y': y, 'z': bz + dz * s}
                    i_ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': tp}, record_step=False)
                    if not i_ok or not isinstance(info, dict):
                        break
                    bname = str(info.get('name', ''))
                    if bname in hazard or unsafe_mining_block(info):
                        return exposed_stone
                    if bname in skip_air:
                        continue
                    if not await dry_mining_face(inspect, (tp['x'], tp['y'], tp['z']), require_air=False, check_above_two=True, forbid_falling_above=True):
                        return exposed_stone
                    is_st2 = bname in ('stone', 'cobblestone', 'deepslate', 'cobbled_deepslate')
                    if is_st2:
                        pick_q2 = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
                        if pick_q2 and ctx.obs.get('held_item') != pick_q2:
                            await self._substep(ctx, 'equip', {'item': pick_q2, 'slot': 'hand'})
                            await self._refresh_obs(ctx)
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': tp, 'collect': is_st2})
                    await self._refresh_obs(ctx)
                    if not d_ok:
                        break
        # Walk back up the staircase to the surface entry point so nearby stations remain reachable.
        if last_step >= 1:
            await self._stepwise_move(ctx, {'x': bx, 'y': by, 'z': bz}, max_hop=12.0, arrival_dist=2.0)
            await self._refresh_obs(ctx)
        return exposed_stone

    async def _run_stone_age(self, ctx, args):
        target_cobble = int(args.get('target_cobblestone', 16))
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
            await self._ensure_planks(ctx, 6)
            if int(ctx.inventory().get('stick', 0)) < 2 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                await self._safe_craft(ctx, 'stick', 4)
            await self._safe_craft(ctx, 'wooden_pickaxe', 1)
            await self._refresh_obs(ctx)
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
            await self._run_gather_wood_and_tools(ctx, {'target_logs': 5})
            await self._refresh_obs(ctx)
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
            return False, {'reason': 'missing_wooden_pickaxe'}
        await self._escape_water_to_dry_ground(ctx)
        pick_st = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
        if pick_st and ctx.obs.get('held_item') != pick_st:
            await self._substep(ctx, 'equip', {'item': pick_st, 'slot': 'hand'})
            await self._refresh_obs(ctx)
        # First check for reachable surface stone/cobblestone (avoid stalling on deep y<cur_y-6 caves).
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        async def inspect(position):
            return await self._inspect_mining_block(ctx, position)

        for block_name in ('stone', 'cobblestone'):
            need = target_cobble - int(ctx.inventory().get('cobblestone', 0))
            if need <= 0:
                break
            f_ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': block_name, 'radius': 32, 'limit': 40}, record_step=False)
            if f_ok and isinstance(found, list) and found:
                surface = [c for c in found if isinstance(c.get('position'), dict) and cur_y - 6.0 <= float(c['position'].get('y', 0)) <= cur_y + 12.0]
                seen_cols = set()
                for cand in surface:
                    if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble or len(seen_cols) >= 4:
                        break
                    cp = cand['position']
                    col = (int(cp['x']), int(cp['z']))
                    if col in seen_cols:
                        continue
                    if not await dry_mining_face(inspect, (cp['x'], cp['y'], cp['z']), require_air=True, check_above_two=True):
                        continue
                    seen_cols.add(col)
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': cp, 'collect': True})
                    await self._refresh_obs(ctx)
                    if d_ok:
                        rem = target_cobble - int(ctx.inventory().get('cobblestone', 0))
                        if rem > 0:
                            await self._substep(ctx, 'collect_blocks', {'block': block_name, 'count': min(rem, 12), 'radius': 8})
                            await self._refresh_obs(ctx)
                        break
        # If no surface stone exists nearby, dig a safe shallow 4-step surface quarry or fall back once.
        if int(ctx.inventory().get('cobblestone', 0)) < target_cobble:
            quarry_exposed = await self._quarry_for_stone(ctx, target_cobble)
            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and not quarry_exposed:
                rem = target_cobble - int(ctx.inventory().get('cobblestone', 0))
                await self._substep(ctx, 'collect_blocks', {'block': 'stone', 'count': max(1, min(rem, 16)), 'radius': 24})
                await self._refresh_obs(ctx)
        crafted = []
        if int(ctx.inventory().get('stick', 0)) < 4:
            await self._ensure_planks(ctx, 4)
            if int(ctx.inventory().get('stick', 0)) < 2 and _count_matching(ctx.inventory(), PLANK_TYPES) < 2 and int(ctx.inventory().get('cobblestone', 0)) >= 3:
                if await self._harvest_nearby_log(ctx):
                    await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                await self._safe_craft(ctx, 'stick', 4)
        for item_name, min_cobble in (('stone_pickaxe', 3), ('furnace', 8), ('stone_sword', 2), ('stone_axe', 3)):
            # Never spend scarce cobblestone on sword/axe/furnace before a stone-or-better pickaxe is secured!
            if item_name != 'stone_pickaxe' and not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
                break
            if int(ctx.inventory().get(item_name, 0)) <= 0 and int(ctx.inventory().get('cobblestone', 0)) >= min_cobble:
                c_ok, _ = await self._safe_craft(ctx, item_name, 1)
                if c_ok:
                    crafted.append(item_name)
                    await self._refresh_obs(ctx)
        await self._equip_best_weapon(ctx)
        return bool(crafted) or _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]), {'crafted': crafted}

    async def _run_smelt_iron_gear(self, ctx, args):
        await self._escape_water_to_dry_ground(ctx)
        if float(ctx.obs.get('health', 20)) < 16 or float(ctx.obs.get('food', 20)) < 18:
            await self._eat_if_needed(ctx, max_health=18, force_if_hungry=True)
            await self._refresh_obs(ctx)
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
            if int(ctx.inventory().get('cobblestone', 0)) >= 3:
                if int(ctx.inventory().get('stick', 0)) < 2:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) < 2:
                        if float((ctx.obs.get('position') or {}).get('y', 64)) < 52.0 and getattr(self, '_mining_route_history', None):
                            await self._climb_mining_route(ctx, target_y=55, max_steps=70)
                        if await self._harvest_nearby_log(ctx):
                            await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 2:
                    await self._safe_craft(ctx, 'stone_pickaxe', 1)
                    await self._refresh_obs(ctx)
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
            # Respawned empty-handed after death -> auto-bootstrap wood tools -> stone age -> iron!
            await self._run_gather_wood_and_tools(ctx, {'target_logs': 5})
            await self._refresh_obs(ctx)
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
            if _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
                await self._run_stone_age(ctx, {'target_cobblestone': 16})
                await self._refresh_obs(ctx)
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
            return False, {'reason': 'need_stone_pickaxe'}
        if not ctx.obs.get('position'):
            return False, {'reason': 'missing_position'}

        target_ingots = max(3, int(args.get('target_ingots', 6)))
        # Craft the first iron_pickaxe as soon as 3 iron are secured; later calls mine for full gear.
        stair_target = target_ingots if int(ctx.inventory().get('iron_pickaxe', 0)) > 0 else 3

        def remaining():
            inv = ctx.inventory()
            return stair_target - int(inv.get('iron_ingot', 0)) - int(inv.get('raw_iron', 0))

        def remaining_surface():
            inv = ctx.inventory()
            return target_ingots - int(inv.get('iron_ingot', 0)) - int(inv.get('raw_iron', 0))

        # Before descending from surface, ALWAYS secure wood -> planks -> >=6 sticks + portable crafting_table + fuel!
        cur_pos = ctx.obs.get('position') or {}
        if remaining() > 0 and float(cur_pos.get('y', 64)) >= 52.0:
            for _ in range(4):
                inv0 = ctx.inventory()
                planks_equiv = _count_matching(inv0, PLANK_TYPES) + _count_matching(inv0, WOOD_LOGS) * 4
                need_planks = (
                    (0 if int(inv0.get('crafting_table', 0)) > 0 else 4)
                    + (0 if int(inv0.get('stick', 0)) >= 6 else 4)
                    + (0 if _best_item(inv0, ('coal', 'charcoal')) else 6)
                )
                if planks_equiv >= need_planks:
                    break
                if not await self._harvest_nearby_log(ctx):
                    break
            await self._ensure_planks(ctx, 12)
            if int(ctx.inventory().get('crafting_table', 0)) <= 0 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                await self._refresh_obs(ctx)
                await self._ensure_planks(ctx, 6)
            if int(ctx.inventory().get('stick', 0)) < 6 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                await self._safe_craft(ctx, 'stick', 4)
            await self._refresh_obs(ctx)

        # Bring 2 stone_pickaxes (262 durability) before descending so pickaxe #1 doesn't break right above Y=16!
        inv_pk = ctx.inventory()
        stone_picks = int(inv_pk.get('stone_pickaxe', 0))
        has_iron_plus = _has_any(inv_pk, ctx.obs.get('held_item'), PICKAXES[:3])
        if not has_iron_plus and stone_picks < 2 and int(inv_pk.get('cobblestone', 0)) >= 3 and int(inv_pk.get('stick', 0)) >= 4:
            await self._safe_craft(ctx, 'stone_pickaxe', 1)
            await self._refresh_obs(ctx)

        # Carry our crafting_table into the mine if we have 0 in inventory and one sits right next to us!
        if remaining() > 0 and int(ctx.inventory().get('crafting_table', 0)) <= 0:
            ok_ct, found_ct, _ = await self._substep(ctx, 'find_blocks', {'block': 'crafting_table', 'radius': 5, 'limit': 2}, record_step=False)
            if ok_ct and isinstance(found_ct, list) and found_ct:
                cur_p = ctx.obs.get('position')
                ct_pos = next((e['position'] for e in found_ct if isinstance(e, dict) and isinstance(e.get('position'), dict) and _dist3d(cur_p, e['position']) <= 4.5), None)
                if ct_pos:
                    await self._substep(ctx, 'dig_block', {'position': ct_pos, 'collect': True, 'timeout': 5000})
                    await self._refresh_obs(ctx)

        ores = ('iron_ore', 'deepslate_iron_ore')
        pick = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4])
        if pick != ctx.obs.get('held_item'):
            equipped, _, _ = await self._substep(ctx, 'equip', {'item': pick, 'slot': 'hand'})
            if not equipped:
                return False, {'reason': 'pickaxe_equip_failed'}

        if remaining_surface() > 0:
            await self._collect_dry_ore(ctx, ores, 32, remaining_surface, surface=True)
        staircase_depth = 0
        if remaining() > 0:
            staircase_depth = await self._mine_iron_staircase(ctx, ores, remaining, timeout_sec=360.0)
            # If pickaxe #1 broke mid-staircase while we have cobblestone & sticks/planks, craft a backup right in the tunnel and continue!
            if remaining() > 0 and not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]) and int(ctx.inventory().get('cobblestone', 0)) >= 3:
                if int(ctx.inventory().get('stick', 0)) < 2:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 2:
                    c_ok, _ = await self._safe_craft(ctx, 'stone_pickaxe', 1)
                    if c_ok:
                        await self._refresh_obs(ctx)
                        await self._substep(ctx, 'equip', {'item': 'stone_pickaxe', 'slot': 'hand'})
                        staircase_depth += await self._mine_iron_staircase(ctx, ores, remaining, timeout_sec=150.0)

        raw_iron = int(ctx.inventory().get('raw_iron', 0))
        if raw_iron > 0 and (
            int(ctx.inventory().get('stick', 0)) < 2
            or not _best_item(ctx.inventory(), ('coal', 'charcoal') + PLANK_TYPES)
        ):
            if _count_matching(ctx.inventory(), PLANK_TYPES) < 4 and not _best_item(ctx.inventory(), WOOD_LOGS):
                current = ctx.obs.get('position')
                nearby = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
                for wood in [w for w in WOOD_LOGS if w in nearby]:
                    ok_w, found_w, _ = await self._substep(
                        ctx, 'find_blocks', {'block': wood, 'radius': 7, 'limit': 4}, record_step=False,
                    )
                    if not ok_w or not isinstance(found_w, list):
                        continue
                    cands = [e['position'] for e in found_w if isinstance(e, dict) and _dist3d(current, e.get('position')) <= 5.0]
                    if cands:
                        await self._substep(ctx, 'dig_block', {'position': cands[0], 'collect': True, 'timeout': 4500})
                        await self._refresh_obs(ctx)
                        if _best_item(ctx.inventory(), WOOD_LOGS):
                            break

        def _pick_smelt_fuel(inv_cur, need_raw):
            f_coal = _best_item(inv_cur, ('coal', 'charcoal'))
            if f_coal:
                avail = int(inv_cur.get(f_coal, 0))
                b = min(8, need_raw, avail * 8)
                return f_coal, b, min(avail, (b + 7) // 8)
            f_plank = _best_item(inv_cur, PLANK_TYPES)
            if f_plank:
                avail = int(inv_cur.get(f_plank, 0))
                b = min(8, need_raw, (avail * 3) // 2)
                if b > 0:
                    return f_plank, b, min(avail, max(1, (b * 2 + 2) // 3))
            f_log = _best_item(inv_cur, WOOD_LOGS)
            if f_log:
                avail = int(inv_cur.get(f_log, 0))
                b = min(8, need_raw, (avail * 3) // 2)
                if b > 0:
                    return f_log, b, min(avail, max(1, (b * 2 + 2) // 3))
            # Emergency fuel: obsolete wooden tools (200 ticks = 1 item each, leaves furnace 100% empty!)
            has_stone_pick = bool(_has_any(inv_cur, ctx.obs.get('held_item'), PICKAXES[:4]))
            iron_total = int(inv_cur.get('raw_iron', 0)) + int(inv_cur.get('iron_ingot', 0))
            for wtool in ('wooden_hoe', 'wooden_shovel', 'wooden_axe', 'wooden_sword', 'wooden_pickaxe'):
                if int(inv_cur.get(wtool, 0)) > 0:
                    if wtool == 'wooden_pickaxe' and not (has_stone_pick or iron_total >= 3):
                        continue
                    return wtool, 1, 1
            # Emergency fuel: surplus sticks above 2 (always keep >=2 sticks for crafting iron_pickaxe!)
            surplus_sticks = max(0, int(inv_cur.get('stick', 0)) - 2)
            if surplus_sticks >= 2:
                b = min(8, need_raw, surplus_sticks // 2)
                return 'stick', b, b * 2
            return None, 0, 0

        smelted = 0
        if raw_iron > 0:
            if not _best_item(ctx.inventory(), ('coal', 'charcoal')):
                await self._collect_dry_ore(ctx, ('coal_ore', 'deepslate_coal_ore'), 8,
                                            lambda: 1 - int(ctx.inventory().get('coal', 0)))
            if not _best_item(ctx.inventory(), ('coal', 'charcoal')):
                await self._ensure_planks(ctx, min(6, (2 * min(raw_iron, 8) + 2) // 3))
            fuel, batch, fuel_cnt = _pick_smelt_fuel(ctx.inventory(), raw_iron)
            # If completely out of ALL fuel underground, climb back to surface and harvest logs!
            if batch <= 0 and float((ctx.obs.get('position') or {}).get('y', 64)) < 52.0 and getattr(self, '_mining_route_history', None):
                if await self._climb_mining_route(ctx, target_y=55, max_steps=90):
                    if await self._harvest_nearby_log(ctx):
                        await self._ensure_planks(ctx, 6)
                    fuel, batch, fuel_cnt = _pick_smelt_fuel(ctx.inventory(), int(ctx.inventory().get('raw_iron', 0)))

            furnace_pos = None
            if batch > 0:
                cur = ctx.obs.get('position')
                ok_f, found_f, _ = await self._substep(ctx, 'find_blocks', {'block': 'furnace', 'radius': 5, 'limit': 4}, record_step=False)
                if ok_f and isinstance(found_f, list):
                    furnace_pos = next((x['position'] for x in found_f if isinstance(x, dict) and _dist3d(cur, x.get('position')) <= 4.0), None)
                if furnace_pos is None:
                    if int(ctx.inventory().get('furnace', 0)) <= 0 and int(ctx.inventory().get('cobblestone', 0)) < 8:
                        need_c = 8 - int(ctx.inventory().get('cobblestone', 0))
                        await self._substep(ctx, 'collect_blocks', {'block': 'stone', 'count': max(1, min(need_c, 12)), 'radius': 16})
                        await self._refresh_obs(ctx)
                        if int(ctx.inventory().get('cobblestone', 0)) < 8:
                            await self._quarry_for_stone(ctx, 8)
                            await self._refresh_obs(ctx)
                    if int(ctx.inventory().get('furnace', 0)) <= 0 and int(ctx.inventory().get('cobblestone', 0)) >= 8:
                        await self._safe_craft(ctx, 'furnace', 1)
                    if int(ctx.inventory().get('furnace', 0)) > 0:
                        p_ok, placed = await self._place_with_alcove(ctx, 'furnace')
                        if p_ok and isinstance(placed, dict):
                            furnace_pos = placed.get('position')
                        if p_ok and furnace_pos is None:
                            ok_f2, found_f2, _ = await self._substep(ctx, 'find_blocks', {'block': 'furnace', 'radius': 5, 'limit': 4}, record_step=False)
                            if ok_f2 and isinstance(found_f2, list) and found_f2:
                                furnace_pos = found_f2[0].get('position')
            if furnace_pos:
                for _ in range(6):
                    cur_raw = int(ctx.inventory().get('raw_iron', 0))
                    if cur_raw <= 0:
                        break
                    if not _best_item(ctx.inventory(), ('coal', 'charcoal') + PLANK_TYPES) and _best_item(ctx.inventory(), WOOD_LOGS):
                        await self._ensure_planks(ctx, 4)
                    fuel, batch, fuel_cnt = _pick_smelt_fuel(ctx.inventory(), cur_raw)
                    if not fuel or batch <= 0:
                        break
                    s_ok, _, _ = await self._substep(ctx, 'smelt', {
                        'item': 'raw_iron', 'fuel': fuel, 'count': batch,
                        'furnace_position': furnace_pos, 'fuel_count': fuel_cnt,
                    })
                    await self._refresh_obs(ctx)
                    if not s_ok:
                        break
                    smelted += batch

        crafted = []
        if int(ctx.inventory().get('iron_ingot', 0)) >= 2 and int(ctx.inventory().get('stick', 0)) < 2:
            await self._ensure_planks(ctx, 2)
            if _count_matching(ctx.inventory(), PLANK_TYPES) < 2:
                if await self._harvest_nearby_log(ctx):
                    await self._ensure_planks(ctx, 2)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                await self._safe_craft(ctx, 'stick', 4)
        # Optimal advancement ROI iron allocation:
        # 1) iron_pickaxe (3, +1.0 story/iron_tools + unlocks diamonds) - STRICTLY FIRST
        # 2) iron_boots (4, +1.0 story/obtain_armor - half the iron of chestplate!) + auto-equip
        # 3) bucket (3, unlocks +1.0 story/lava_bucket)
        # 4) shield (1), iron_sword (2), iron_helmet (5), iron_chestplate (8) only after top 3.
        iron_priority = (
            ('iron_pickaxe', 3, None),
            ('iron_boots', 4, 'feet'),
            ('bucket', 3, None),
            ('shield', 1, None),
            ('iron_sword', 2, None),
            ('iron_helmet', 5, 'head'),
            ('iron_chestplate', 8, 'torso'),
        )
        for item_name, need_iron, equip_slot in iron_priority:
            # Strictly forbid spending iron ingots on anything before holding iron_pickaxe (or better)!
            if item_name != 'iron_pickaxe' and not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:3]):
                break
            if int(ctx.inventory().get(item_name, 0)) <= 0 and int(ctx.inventory().get('iron_ingot', 0)) >= need_iron:
                c_ok, _ = await self._safe_craft(ctx, item_name, 1)
                if c_ok:
                    crafted.append(item_name)
                    await self._refresh_obs(ctx)
                    if equip_slot:
                        await self._substep(ctx, 'equip', {'item': item_name, 'slot': equip_slot})
                        await self._refresh_obs(ctx)
        await self._equip_best_weapon(ctx)
        has_iron_pick = bool(_has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:3]))
        cur_ingots = int(ctx.inventory().get('iron_ingot', 0))
        ok_iron = has_iron_pick or bool(crafted) or cur_ingots >= 3
        details = {
            'smelted': smelted, 'crafted': crafted, 'staircase_depth': staircase_depth,
            'raw_iron': int(ctx.inventory().get('raw_iron', 0)),
            'iron_ingot': cur_ingots,
        }
        if not has_iron_pick:
            details['shortfall_for_iron_pickaxe'] = max(0, 3 - cur_ingots)
        return ok_iron, details

    async def _run_mine_diamonds(self, ctx, args):
        """Prepared post-iron diamond/lava skill (hard-locks iron_pickaxe+ for diamond-tier ores; dormant until enabled)."""
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:3]):
            return False, {'reason': 'need_iron_pickaxe'}
        await self._escape_water_to_dry_ground(ctx)
        target_diamonds = max(1, min(8, int(args.get('target_diamonds', 4))))
        initial_diamonds = int(ctx.inventory().get('diamond', 0))
        initial_lava = int(ctx.inventory().get('lava_bucket', 0))

        def remaining_diamonds():
            return max(0, (initial_diamonds + target_diamonds) - int(ctx.inventory().get('diamond', 0)))

        inv = ctx.inventory()
        if int(inv.get('stone_pickaxe', 0)) <= 0 and int(inv.get('cobblestone', 0)) >= 3 and int(inv.get('stick', 0)) >= 2:
            await self._safe_craft(ctx, 'stone_pickaxe', 1)
            await self._refresh_obs(ctx)

        depth = await self._mine_ore_staircase(
            ctx, ('deepslate_diamond_ore', 'diamond_ore'), remaining_diamonds,
            timeout_sec=360.0, target_y=-54, max_route_len=180,
            require_iron_pick=True, prefer_stone_for_tunnel=True, scoop_lava=True,
        )
        crafted = []
        if int(ctx.inventory().get('diamond', 0)) >= 4 and int(ctx.inventory().get('diamond_boots', 0)) <= 0:
            c_ok, _ = await self._safe_craft(ctx, 'diamond_boots', 1)
            if c_ok:
                crafted.append('diamond_boots')
                await self._refresh_obs(ctx)
                await self._substep(ctx, 'equip', {'item': 'diamond_boots', 'slot': 'feet'})
                await self._refresh_obs(ctx)
        elif int(ctx.inventory().get('diamond', 0)) >= 3 and int(ctx.inventory().get('diamond_pickaxe', 0)) <= 0 and int(ctx.inventory().get('stick', 0)) >= 2:
            c_ok, _ = await self._safe_craft(ctx, 'diamond_pickaxe', 1)
            if c_ok:
                crafted.append('diamond_pickaxe')
                await self._refresh_obs(ctx)
        gained_d = max(0, int(ctx.inventory().get('diamond', 0)) - initial_diamonds)
        gained_l = max(0, int(ctx.inventory().get('lava_bucket', 0)) - initial_lava)
        return bool(gained_d or gained_l or crafted), {
            'depth': depth, 'diamonds_gained': gained_d, 'lava_bucket_gained': gained_l, 'crafted': crafted,
        }

    async def _run_safe_camp(self, ctx, args):
        pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        hostiles = sorted(
            [e for e in _iter_entities(ctx.obs.get('nearby_entities')) if e.get('type') == 'hostile'],
            key=lambda e: _dist3d(pos, e.get('position') or e.get('pos')),
        )
        weapon = await self._equip_best_weapon(ctx)
        if hostiles and _dist3d(pos, hostiles[0].get('position')) <= 6.0:
            if hostiles[0].get('name') == 'creeper' or not weapon or len(hostiles) >= 2 or float(ctx.obs.get('health', 20)) < 10:
                await self._run_escape_and_heal(ctx, {'min_safe_distance': 12})
            else:
                await self._substep(ctx, 'attack_entity', {'entity_id': hostiles[0]['id']})
                await self._refresh_obs(ctx)
        nearby_names = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
        for station in ('crafting_table', 'furnace'):
            if station not in nearby_names and int(ctx.inventory().get(station, 0)) > 0:
                await self._substep(ctx, 'place_nearby', {'item': station})
        if int(ctx.inventory().get('torch', 0)) < 4 and int(ctx.inventory().get('coal', 0)) >= 1 and int(ctx.inventory().get('stick', 0)) >= 1:
            await self._substep(ctx, 'craft', {'item': 'torch', 'count': 4})
        if float(ctx.obs.get('food', 20)) <= 16 and not _best_item(ctx.inventory(), READY_FOODS):
            raw_meat = _best_item(ctx.inventory(), RAW_MEATS)
            fuel = _best_item(ctx.inventory(), ('coal', 'charcoal') + PLANK_TYPES)
            ok_f, found_f, _ = await self._substep(ctx, 'find_blocks', {'block': 'furnace', 'radius': 12, 'limit': 1}, record_step=False)
            if raw_meat and fuel and ok_f and isinstance(found_f, list) and found_f:
                batch = min(4, int(ctx.inventory().get(raw_meat, 0)))
                await self._substep(ctx, 'smelt', {
                    'item': raw_meat, 'fuel': fuel, 'count': batch,
                    'furnace_position': found_f[0]['position'], 'fuel_count': 1,
                })
                await self._refresh_obs(ctx)
        await self._eat_if_needed(ctx, max_health=18, force_if_hungry=True)
        return True, {'health': ctx.obs.get('health'), 'food': ctx.obs.get('food')}

    async def _execute_skill(self, call, skill_name, args):
        started = stamped()
        t0 = time.monotonic()
        ctx = _SkillContext(call, {}, {})
        try:
            obs = await self._refresh_obs(ctx)
            ctx.initial_inv = dict(obs.get('inventory') or {})
            handlers = {
                'skill_escape_and_heal': self._run_escape_and_heal,
                'skill_gather_wood_and_tools': self._run_gather_wood_and_tools,
                'skill_stone_age': self._run_stone_age,
                'skill_smelt_iron_gear': self._run_smelt_iron_gear,
                'skill_safe_camp': self._run_safe_camp,
            }
            ok, details = await handlers[skill_name](ctx, args)
            final_obs = await self._refresh_obs(ctx)
            summary = {
                'skill': skill_name,
                'ok': bool(ok),
                'steps_total': len(ctx.steps),
                'steps': ctx.steps[-12:],
                'gained': _inv_delta(ctx.initial_inv, final_obs.get('inventory')),
                'final_inventory': final_obs.get('inventory') or {},
                'health': final_obs.get('health'),
                'food': final_obs.get('food'),
                **({'errors': ctx.errors[-6:]} if ctx.errors else {}),
                **(details or {}),
            }
            elapsed = round((time.monotonic() - t0) * 1000)
            if ok:
                return {'call_id': call['id'], 'tool': skill_name, 'started_at': started, 'status': 'succeeded',
                        'data': {'result': summary}, 'elapsed_ms': elapsed}
            reason = (details or {}).get('reason') or 'skill_incomplete'
            return {'call_id': call['id'], 'tool': skill_name, 'started_at': started, 'status': 'failed',
                    'error': {'code': reason, 'message': f'{skill_name}: {reason}', 'details': summary},
                    'elapsed_ms': elapsed}
        except _SkillCancelled as exc:
            raw_err = (exc.raw or {}).get('error') if isinstance(exc.raw, dict) else None
            partial = {
                'skill': skill_name, 'cancelled': True,
                'steps_total': len(ctx.steps), 'steps': ctx.steps[-12:],
                'gained': _inv_delta(ctx.initial_inv, ctx.inventory()),
            }
            return {'call_id': call['id'], 'tool': skill_name, 'started_at': started, 'status': 'cancelled',
                    'data': {'result': partial},
                    'error': raw_err or {'code': 'interrupted', 'message': f'{skill_name} interrupted'},
                    'elapsed_ms': round((time.monotonic() - t0) * 1000)}
