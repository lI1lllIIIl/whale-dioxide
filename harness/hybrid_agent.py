"""Hybrid L0 reflex + L1 composite survival skills layered under LLM planning."""
from datetime import datetime, timezone
import asyncio
import json
import math
import time
from .game_tools import dry_mining_face, unsafe_mining_block, validate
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
HYBRID_TOOL_NAMES = set(HYBRID_BY_NAME)
HYBRID_INTERRUPT_TOOL_NAMES = {'skill_escape_and_heal'}

HYBRID_PROMPT_ADDENDUM = (
    "[HYBRID MODE PRIORITY - READ FIRST]\n"
    "You have fast composite script skills (skill_*). DO NOT waste turns micro-stepping wood/stone/iron with find_blocks -> collect_blocks -> craft:\n"
    "- In thinking mode: write subgoals that direct Task mode to execute one matching composite skill directly:\n"
    "  1) Wood/wooden tools -> call skill_gather_wood_and_tools directly first.\n"
    "  2) Stone/stone tools/furnace -> call skill_stone_age directly first.\n"
    "  3) Iron mining/smelting/iron gear -> call skill_smelt_iron_gear directly first.\n"
    "  4) Retreat/heal -> call skill_escape_and_heal; base setup/cook -> skill_safe_camp.\n"
    "- In task mode: call the matching skill_* tool on Turn 1 directly (no preliminary find_blocks needed unless a skill explicitly reported needing fallback).\n"
    "- Long navigate calls (>20 blocks) are automatically chunked into bounded surface hops, and L0 reflexes handle urgent combat in interrupt mode."
)


def _stamped():
    return datetime.now(timezone.utc).isoformat()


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


def _latest_observation(messages):
    for message in reversed(messages or []):
        if message.get('role') != 'user' or not isinstance(message.get('content'), str):
            continue
        try:
            parsed = json.loads(message['content'])
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, dict) and parsed.get('kind') == 'observation' and isinstance(parsed.get('state'), dict):
            return parsed['state']
    return None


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


def _entry_source_and_death(messages):
    for message in reversed(messages or []):
        if message.get('role') != 'user' or not isinstance(message.get('content'), str):
            continue
        try:
            parsed = json.loads(message['content'])
        except (TypeError, ValueError):
            continue
        if not isinstance(parsed, dict):
            continue
        kind = parsed.get('kind')
        if kind == 'interrupt_entry':
            entry_obs = parsed.get('entry_observation') if isinstance(parsed.get('entry_observation'), dict) else {}
            return parsed.get('source') or parsed.get('from'), entry_obs.get('last_death')
        if kind == 'mode_entry':
            raw_payload = parsed.get('payload')
            inner = raw_payload if isinstance(raw_payload, dict) else None
            if isinstance(raw_payload, str):
                try:
                    decoded = json.loads(raw_payload)
                    inner = decoded if isinstance(decoded, dict) else None
                except (TypeError, ValueError):
                    inner = None
            source = (inner or {}).get('source') or parsed.get('from')
            entry_obs = (inner or {}).get('entry_observation') if isinstance((inner or {}).get('entry_observation'), dict) else parsed.get('entry_observation')
            entry_obs = entry_obs if isinstance(entry_obs, dict) else {}
            return source, entry_obs.get('last_death')
    return None, None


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
    """Executes composite L1 skills and splits long navigate calls into bounded hops."""

    def __init__(self, game, base_execute, *, log=None, automatic_observation=True):
        self.game = game
        self.base_execute = base_execute
        self.log = log
        self.automatic_observation = automatic_observation

    async def __call__(self, call, args):
        fn_name = (call.get('function') or {}).get('name')
        if fn_name == 'navigate' and isinstance(args, dict) and isinstance(args.get('position'), dict):
            return await self._execute_navigate_chunked(call, args)
        if fn_name not in HYBRID_TOOL_NAMES:
            return await self.base_execute(call, args)
        validate(HYBRID_BY_NAME[fn_name]['parameters'], args or {})
        return await self._execute_skill(call, fn_name, args or {})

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
        ok, res, _ = await self._substep(ctx, 'observe', {}, record_step=False)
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
        started = _stamped()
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
                return False
            c_ok, _, _ = await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
            if not c_ok:
                return False
        p_ok, _, _ = await self._substep(ctx, 'place_nearby', {'item': 'crafting_table'})
        return p_ok

    async def _safe_craft(self, ctx, item, count=1):
        ok, res, _ = await self._substep(ctx, 'craft', {'item': item, 'count': count})
        if ok:
            return True, res
        code = res.get('code') if isinstance(res, dict) else None
        table_errors = ('need_crafting_table', 'path_not_found', 'unsafe_route', 'stalled', 'timeout', 'no_window', 'out_of_reach', 'goal_not_reached')
        if code in table_errors:
            if await self._ensure_crafting_table(ctx, force_local=(code != 'need_crafting_table')):
                ok2, res2, _ = await self._substep(ctx, 'craft', {'item': item, 'count': count})
                if ok2:
                    return True, res2
                res = res2
                code = res2.get('code') if isinstance(res2, dict) else None
        if code == 'effect_unconfirmed':
            await asyncio.sleep(0.3)
            ok3, res3, _ = await self._substep(ctx, 'craft', {'item': item, 'count': count})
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

    async def _run_escape_and_heal(self, ctx, args):
        safe_dist = int(args.get('min_safe_distance', 12))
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
            'retreated': retreated,
            'ate': ate,
            'health': ctx.obs.get('health'),
            'food': ctx.obs.get('food'),
            'nearest_hostile_dist': round(nearest_after, 2) if nearest_after is not None else None,
        }

    async def _run_gather_wood_and_tools(self, ctx, args):
        target_logs = int(args.get('target_logs', 4))
        existing_logs = _count_matching(ctx.inventory(), WOOD_LOGS)
        if existing_logs < target_logs and _count_matching(ctx.inventory(), PLANK_TYPES) < 12:
            nearby = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
            candidates = [b for b in WOOD_LOGS if b in nearby] + [b for b in ('oak_log', 'birch_log', 'spruce_log', 'dark_oak_log', 'acacia_log') if b not in nearby]
            tried_trunks = set()
            explore_offsets = ((24, 0), (0, 24), (-24, 0), (0, -24))
            explored = 0
            while _count_matching(ctx.inventory(), WOOD_LOGS) < target_logs and explored <= len(explore_offsets):
                gathered_round = False
                need = max(1, target_logs - _count_matching(ctx.inventory(), WOOD_LOGS))
                for log_type in candidates:
                    ok, _, _ = await self._substep(ctx, 'collect_blocks', {'block': log_type, 'count': need, 'radius': 48})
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
                            c_ok, _, _ = await self._substep(ctx, 'collect_blocks', {'block': log_type, 'count': need, 'radius': 24})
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
        await self._equip_best_weapon(ctx)
        ok = bool(crafted or _count_matching(ctx.inventory(), WOOD_LOGS) > 0 or _count_matching(ctx.inventory(), PLANK_TYPES) > 0)
        return ok, {'crafted_tools': crafted}

    async def _quarry_for_stone(self, ctx, target_cobble):
        if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        bx, by, bz = int(math.floor(float(cur['x']))), int(math.floor(float(cur.get('y', 64)))), int(math.floor(float(cur['z'])))
        async def inspect(position):
            return await self._inspect_mining_block(ctx, position)

        skip_air = {'air', 'cave_air', 'void_air', 'short_grass', 'tall_grass', 'fern', 'snow'}
        hazard = {'water', 'lava', 'flowing_water', 'flowing_lava'}
        chosen = None
        for dx, dz in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            safe = True
            for step in range(1, 5):
                p = {'x': bx + dx * step, 'y': by - 1, 'z': bz + dz * step}
                ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': p}, record_step=False)
                if not ok or not isinstance(info, dict):
                    safe = False
                    break
                name = str(info.get('name', ''))
                if unsafe_mining_block(info) or name in hazard or name in skip_air:
                    safe = False
                    break
            if safe:
                chosen = (dx, dz)
                break
        if chosen is None:
            return False
        dx, dz = chosen
        exposed_stone = False
        stone_steps_deep = 0
        tunnel_floor = by - 1
        last_step = 0
        # Strict 1-block-per-step staircase down to at most 6 blocks deep so return path stays walkable.
        for step in range(1, 7):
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
                if not await dry_mining_face(inspect, (dp['x'], dp['y'], dp['z']), require_air=False, check_above_two=True, forbid_falling_above=True):
                    step_failed = True
                    break
                if bname in ('stone', 'cobblestone'):
                    exposed_stone = True
                d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': dp, 'collect': True})
                await self._refresh_obs(ctx)
                if not d_ok:
                    step_failed = True
                    break
            if step_failed:
                break
            last_step = step
            tunnel_floor = floor_y
            if exposed_stone:
                stone_steps_deep += 1
                if stone_steps_deep >= 3:
                    break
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
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': tp, 'collect': True})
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
            return False, {'reason': 'missing_wooden_pickaxe'}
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
                            await self._substep(ctx, 'collect_blocks', {'block': block_name, 'count': rem, 'radius': 14})
                            await self._refresh_obs(ctx)
                        break
        # If no surface stone exists nearby, dig a safe shallow 4-step surface quarry or fall back once.
        if int(ctx.inventory().get('cobblestone', 0)) < target_cobble:
            quarry_exposed = await self._quarry_for_stone(ctx, target_cobble)
            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and not quarry_exposed:
                rem = target_cobble - int(ctx.inventory().get('cobblestone', 0))
                await self._substep(ctx, 'collect_blocks', {'block': 'stone', 'count': rem, 'radius': 24})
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
            if int(ctx.inventory().get(item_name, 0)) <= 0 and int(ctx.inventory().get('cobblestone', 0)) >= min_cobble:
                c_ok, _ = await self._safe_craft(ctx, item_name, 1)
                if c_ok:
                    crafted.append(item_name)
                    await self._refresh_obs(ctx)
        await self._equip_best_weapon(ctx)
        return int(ctx.inventory().get('cobblestone', 0)) > 0 or bool(crafted), {'crafted': crafted}

    async def _run_smelt_iron_gear(self, ctx, args):
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
            if int(ctx.inventory().get('cobblestone', 0)) >= 3:
                if int(ctx.inventory().get('stick', 0)) < 2:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) < 2:
                        if await self._harvest_nearby_log(ctx):
                            await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 2:
                    await self._safe_craft(ctx, 'stone_pickaxe', 1)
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
            staircase_depth = await self._mine_iron_staircase(ctx, ores, remaining, timeout_sec=90.0)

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

        smelted = 0
        if raw_iron > 0:
            fuel = _best_item(ctx.inventory(), ('coal', 'charcoal'))
            if not fuel:
                await self._collect_dry_ore(ctx, ('coal_ore', 'deepslate_coal_ore'), 6,
                                            lambda: 1 - int(ctx.inventory().get('coal', 0)))
                fuel = _best_item(ctx.inventory(), ('coal', 'charcoal'))
            if not fuel:
                await self._ensure_planks(ctx, min(6, (2 * min(raw_iron, 8) + 2) // 3))
                fuel = _best_item(ctx.inventory(), PLANK_TYPES)
            fuel_available = int(ctx.inventory().get(fuel, 0)) if fuel else 0
            coal_fuel = fuel in ('coal', 'charcoal')
            capacity = fuel_available * 8 if coal_fuel else (fuel_available * 3) // 2
            batch = min(8, raw_iron, capacity) if fuel_available > 0 else 0
            furnace_pos = None
            if batch > 0:
                cur = ctx.obs.get('position')
                ok_f, found_f, _ = await self._substep(ctx, 'find_blocks', {'block': 'furnace', 'radius': 5, 'limit': 4}, record_step=False)
                if ok_f and isinstance(found_f, list):
                    furnace_pos = next((x['position'] for x in found_f if isinstance(x, dict) and _dist3d(cur, x.get('position')) <= 4.0), None)
                if furnace_pos is None:
                    if int(ctx.inventory().get('furnace', 0)) <= 0 and int(ctx.inventory().get('cobblestone', 0)) >= 8:
                        await self._safe_craft(ctx, 'furnace', 1)
                    if int(ctx.inventory().get('furnace', 0)) > 0:
                        p_ok, placed, _ = await self._substep(ctx, 'place_nearby', {'item': 'furnace'})
                        if p_ok and isinstance(placed, dict):
                            furnace_pos = placed.get('position')
            if furnace_pos and fuel and batch > 0:
                fuel_cnt = (batch + 7) // 8 if coal_fuel else max(1, (batch * 2 + 2) // 3)
                fuel_cnt = min(fuel_available, fuel_cnt)
                s_ok, _, _ = await self._substep(ctx, 'smelt', {
                    'item': 'raw_iron', 'fuel': fuel, 'count': batch,
                    'furnace_position': furnace_pos, 'fuel_count': fuel_cnt,
                })
                await self._refresh_obs(ctx)
                if s_ok:
                    smelted = batch

        crafted = []
        if int(ctx.inventory().get('iron_ingot', 0)) >= 2 and int(ctx.inventory().get('stick', 0)) < 2:
            await self._ensure_planks(ctx, 2)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                await self._safe_craft(ctx, 'stick', 4)
        for item_name, need_iron in (('iron_pickaxe', 3), ('iron_sword', 2), ('shield', 1), ('iron_chestplate', 8)):
            if int(ctx.inventory().get(item_name, 0)) <= 0 and int(ctx.inventory().get('iron_ingot', 0)) >= need_iron:
                c_ok, _ = await self._safe_craft(ctx, item_name, 1)
                if c_ok:
                    crafted.append(item_name)
                    await self._refresh_obs(ctx)
        await self._equip_best_weapon(ctx)
        return int(ctx.inventory().get('iron_ingot', 0)) > 0 or smelted > 0 or bool(crafted), {
            'smelted': smelted, 'crafted': crafted, 'staircase_depth': staircase_depth,
            'raw_iron': int(ctx.inventory().get('raw_iron', 0)),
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
        started = _stamped()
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
                'steps': ctx.steps,
                'gained': _inv_delta(ctx.initial_inv, final_obs.get('inventory')),
                'final_inventory': final_obs.get('inventory') or {},
                'health': final_obs.get('health'),
                'food': final_obs.get('food'),
                **({'errors': ctx.errors} if ctx.errors else {}),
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
                'skill': skill_name, 'cancelled': True, 'steps': ctx.steps,
                'gained': _inv_delta(ctx.initial_inv, ctx.inventory()),
            }
            return {'call_id': call['id'], 'tool': skill_name, 'started_at': started, 'status': 'cancelled',
                    'data': {'result': partial},
                    'error': raw_err or {'code': 'interrupted', 'message': f'{skill_name} interrupted'},
                    'elapsed_ms': round((time.monotonic() - t0) * 1000)}


class HybridInterruptModel:
    """Layer-0 deterministic combat and survival reflex wrapper around Mode.INTERRUPT."""

    def __init__(self, inner, *, max_reflex_turns=6, max_reflex_errors=2):
        self.model = inner
        self.max_reflex_turns = max_reflex_turns
        self.max_reflex_errors = max_reflex_errors
        self._seq = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _recent_session_stats(self, messages):
        reflex_turns = 0
        errors = 0
        not_quiet = 0
        for msg in reversed(messages or []):
            role = msg.get('role')
            if role == 'user':
                try:
                    parsed = json.loads(msg.get('content') or '')
                except (TypeError, ValueError):
                    parsed = None
                if isinstance(parsed, dict) and parsed.get('kind') in ('mode_entry', 'interrupt_entry'):
                    break
            elif role == 'assistant':
                for call in msg.get('tool_calls') or []:
                    if str(call.get('id', '')).startswith('reflex_'):
                        reflex_turns += 1
            elif role == 'tool':
                try:
                    res = json.loads(msg.get('content') or '')
                except (TypeError, ValueError):
                    res = None
                if isinstance(res, dict) and res.get('status') == 'failed':
                    errors += 1
                    err_obj = res.get('error') if isinstance(res.get('error'), dict) else {}
                    if err_obj.get('code') == 'interrupt_not_quiet':
                        not_quiet += 1
        return reflex_turns, errors, not_quiet

    def _build_reply(self, tool_name, arguments, rule_name):
        self._seq += 1
        return {
            'message': {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': f'reflex_{self._seq}',
                    'type': 'function',
                    'function': {
                        'name': tool_name,
                        'arguments': json.dumps(arguments, ensure_ascii=False, separators=(',', ':')),
                    },
                }],
            },
            'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
            'provider': 'hybrid_reflex',
            'reflex': rule_name,
        }

    async def complete(self, messages, tools):
        allowed = {tool['name'] for tool in tools}
        obs = _latest_observation(messages)
        if not isinstance(obs, dict) or not isinstance(obs.get('position'), dict):
            return await self.model.complete(messages, tools)

        reflex_turns, errors, not_quiet = self._recent_session_stats(messages)
        if reflex_turns >= self.max_reflex_turns or errors >= self.max_reflex_errors:
            return await self.model.complete(messages, tools)

        health = float(obs.get('health', 20))
        food = float(obs.get('food', 20))
        pos = obs['position']
        inv = obs.get('inventory') if isinstance(obs.get('inventory'), dict) else {}
        held = obs.get('held_item')
        hostiles = sorted(
            [e for e in _iter_entities(obs.get('nearby_entities'))
             if e.get('type') == 'hostile' and e.get('id') is not None],
            key=lambda e: _dist3d(pos, e.get('position') or e.get('pos')),
        )
        nearest_dist = _dist3d(pos, hostiles[0].get('position') or hostiles[0].get('pos')) if hostiles else float('inf')
        close_hostiles_10 = [e for e in hostiles if _dist3d(pos, e.get('position') or e.get('pos')) <= 10.0]
        close_hostiles_14 = [e for e in hostiles if _dist3d(pos, e.get('position') or e.get('pos')) <= 14.0]
        weapon = _has_any(inv, held, MELEE_WEAPONS)
        edible = _best_item(inv, EDIBLE_FOODS)

        if health < 14 and food < 20 and edible and nearest_dist > 5.0 and 'use_item' in allowed:
            return self._build_reply('use_item', {'item': edible}, 'l0_eat_food')

        if hostiles and hostiles[0].get('name') == 'creeper' and nearest_dist <= 6.0:
            if 'skill_escape_and_heal' in allowed:
                return self._build_reply('skill_escape_and_heal', {'min_safe_distance': 14}, 'l0_evade_creeper')
            if 'navigate' in allowed:
                ux, uz = _repulsion_direction(pos, hostiles)
                return self._build_reply('navigate', {'position': {'x': int(round(pos['x'] + ux * 14)), 'z': int(round(pos['z'] + uz * 14))}}, 'l0_evade_creeper')

        if close_hostiles_10 and (health <= 7 or len(close_hostiles_10) >= 2 or weapon is None):
            if 'skill_escape_and_heal' in allowed:
                return self._build_reply('skill_escape_and_heal', {'min_safe_distance': 12}, 'l0_tactical_retreat')
            if 'navigate' in allowed:
                ux, uz = _repulsion_direction(pos, close_hostiles_10)
                return self._build_reply('navigate', {'position': {'x': int(round(pos['x'] + ux * 12)), 'z': int(round(pos['z'] + uz * 12))}}, 'l0_tactical_retreat')

        if weapon is not None and health > 7 and len(close_hostiles_10) == 1 and nearest_dist <= 12.0 and 'attack_entity' in allowed:
            return self._build_reply('attack_entity', {'entity_id': int(hostiles[0]['id'])}, 'l0_melee_1v1')

        if not close_hostiles_14 and (health >= 12 or not edible or food >= 20) and 'switch_mode' in allowed:
            if not_quiet >= 1:
                await asyncio.sleep(1.1)
            source, entry_death = _entry_source_and_death(messages)
            died = obs.get('last_death') is not None and obs.get('last_death') != entry_death
            target_mode = 'task' if source == 'task' and not died else 'thinking'
            return self._build_reply('switch_mode', {'mode': target_mode, 'payload': None}, 'l0_clear_return')

        return await self.model.complete(messages, tools)


class HybridTaskModel:
    """Prevents Mode.TASK from ending the entire overnight run on an empty-tool-call reply."""

    def __init__(self, inner):
        self.model = inner
        self._seq = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def complete(self, messages, tools):
        reply = await self.model.complete(messages, tools)
        msg = reply.get('message') if isinstance(reply, dict) else None
        calls = (msg or {}).get('tool_calls') or []
        allowed = {tool['name'] for tool in tools}
        if not calls and 'switch_mode' in allowed:
            self._seq += 1
            patched = dict(reply)
            patched['message'] = {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': f'hybrid_task_switch_{self._seq}',
                    'type': 'function',
                    'function': {
                        'name': 'switch_mode',
                        'arguments': json.dumps({'mode': 'thinking', 'payload': None}, separators=(',', ':')),
                    },
                }],
            }
            patched['hybrid_task_handoff'] = True
            return patched
        return reply
