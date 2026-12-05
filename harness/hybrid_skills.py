"""Composite survival tools built on AIMC game actions."""
import asyncio
import math
import re
import time
from .game_tools import stamped, validate
from .surface_explorer import (
    ALL_WOOD_BLOCKS,
    FOREST_BEACON_BLOCKS,
    LOWLAND_TERRAIN_BLOCKS,
    SurfaceExplorer,
    VILLAGE_PLANK_BLOCKS,
)
from .runner import HarnessError
from .section_cache import SectionCache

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
DIAMOND_PICKAXES = ('netherite_pickaxe', 'diamond_pickaxe', 'iron_pickaxe')
AXES = ('netherite_axe', 'diamond_axe', 'iron_axe', 'stone_axe', 'wooden_axe')
VALUABLE_DROP_ITEMS = frozenset((
    'raw_iron', 'iron_ingot', 'diamond', 'coal', 'charcoal', 'crafting_table', 'furnace',
    'beef', 'porkchop', 'mutton', 'chicken', 'cooked_beef', 'cooked_porkchop', 'cooked_mutton', 'cooked_chicken',
    'hay_block', 'wheat', 'bread', 'apple', 'sweet_berries',
    'bucket', 'water_bucket', 'lava_bucket', 'shield',
    'flint', 'flint_and_steel', 'obsidian',
))
JUNK_DROP_PRIORITY = (
    'leaf_litter', 'rotten_flesh', 'wheat_seeds', 'melon_seeds', 'pumpkin_seeds', 'beetroot_seeds',
    'short_grass', 'tall_grass', 'fern', 'large_fern', 'dandelion', 'poppy', 'azure_bluet',
    'oxeye_daisy', 'spider_eye', 'bone', 'string', 'sand', 'diorite', 'granite',
    'andesite', 'tuff', 'dirt', 'cobbled_deepslate', 'raw_copper',
)
COVER_BLOCK_ITEMS = (
    'dirt', 'cobblestone', 'stone', 'cobbled_deepslate', 'deepslate',
    'andesite', 'granite', 'diorite', 'tuff',
)
COVER_BLOCK_RESERVE = 24
BASIC_2X2_ITEMS = frozenset((*PLANK_TYPES, 'stick', 'crafting_table', 'torch', 'wheat', 'flint_and_steel'))
COAL_TARGET_SURFACE = 10
COAL_TARGET_UNDERGROUND = 12
SURFACE_FOOD_PATROL_MIN_Y = 56.0
SURFACE_FOOD_PATROL_DEFAULT_SEC = 45.0
SURFACE_FOOD_PATROL_TARGET = 8
SURFACE_FOOD_PATROL_COOLDOWN_SEC = 300.0

READY_FOODS = (
    'cooked_beef', 'cooked_porkchop', 'cooked_mutton', 'cooked_chicken',
    'cooked_salmon', 'cooked_cod', 'golden_carrot', 'bread', 'baked_potato',
    'apple', 'carrot', 'melon_slice', 'sweet_berries', 'beetroot', 'cookie',
    'pumpkin_pie',
)
RAW_MEATS = ('beef', 'porkchop', 'mutton', 'chicken', 'rabbit', 'cod', 'salmon')
# Emergency raw meats safe to eat when starving (food <= 6): excludes raw chicken (hunger effect) and rotten_flesh.
SAFE_EMERGENCY_RAW_MEATS = ('beef', 'porkchop', 'mutton', 'rabbit', 'cod', 'salmon')
HUNT_MEAT = {
    'cow': ('beef', 'cooked_beef'), 'sheep': ('mutton', 'cooked_mutton'),
    'pig': ('porkchop', 'cooked_porkchop'), 'chicken': ('chicken', 'cooked_chicken'),
}
EDIBLE_FOODS = READY_FOODS + SAFE_EMERGENCY_RAW_MEATS + ('potato',)
SURFACE_FOOD_DROPS = frozenset(READY_FOODS + RAW_MEATS + ('hay_block', 'wheat', 'potato'))
IRON_ARMOR_PLAN = (
    ('iron_chestplate', 8, 'torso'),
    ('iron_leggings', 7, 'legs'),
    ('iron_helmet', 5, 'head'),
    ('iron_boots', 4, 'feet'),
)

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
        'description': 'Composite skill: collect nearby wood logs, craft planks and sticks, place a crafting table if needed, craft basic wooden tools (wooden_pickaxe, wooden_sword, wooden_axe), and if on the surface with zero food perform one bounded surface food patrol (animals, hay_block->bread, sweet berries, apples).',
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
        'description': 'Composite skill: ensure wooden pickaxe, gather cobblestone from exposed stone/cobblestone, and craft stone_pickaxe, stone_sword, stone_axe, and a furnace. Stone usually lies beneath the surface soil. If no exposed stone is reachable, dig a short staircase down yourself until you expose a stone face, then use this skill there.',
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
        'name': 'skill_hunt_food',
        'description': 'Collect nearby food from animals (cow, sheep, pig, chicken), hay_block (crafted into bread), sweet_berry_bush, or dropped food items and verify food gained.',
        'parameters': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False},
    },
    {
        'name': 'skill_smelt_iron_gear',
        'description': 'Composite skill: mine iron ore if needed, gather fuel, smelt iron ingots and cook raw meat with spare fuel, then craft progressively: iron_pickaxe, bucket (and scoop nearby lava_bucket), shield (off-hand), progressive iron armor pieces, and backup iron tools.',
        'parameters': {
            'type': 'object',
            'properties': {
                'target_ingots': {'type': 'integer', 'minimum': 1, 'maximum': 24, 'description': 'Target iron ingot count (default 8).'},
            },
            'required': [],
            'additionalProperties': False,
        },
    },
    {
        'name': 'skill_safe_camp',
        'description': 'Composite stabilization skill: handle immediate lone melee threat or evade creepers, place owned crafting_table/furnace nearby, craft torches, convert hay_block to bread, and smelt raw meat if hungry.',
        'parameters': {
            'type': 'object',
            'properties': {},
            'required': [],
            'additionalProperties': False,
        },
    },
    {
        'name': 'skill_mine_diamond_boots',
        'description': 'Composite deep-mining skill: requires iron_pickaxe (or better). Safely descends via liquid-checked staircase to Y=-54, fishbone-mines diamond_ore/deepslate_diamond_ore (with safe non-combat auto-eat, torches, junk cleanup, and opportunistic lava_bucket), and immediately crafts and equips diamond_boots once 4 diamonds are collected.',
        'parameters': {
            'type': 'object',
            'properties': {
                'target_y': {'type': 'integer', 'minimum': -58, 'maximum': -32, 'description': 'Target deep mining Y level (default -54).'},
                'max_segments': {'type': 'integer', 'minimum': 1, 'maximum': 40, 'description': 'Max bounded mining segments (default 24).'},
                'craft_diamond_pickaxe': {'type': 'boolean', 'description': 'If true, continue mining after diamond_boots until diamond_pickaxe (3 more diamonds) is also crafted.'},
            },
            'required': [],
            'additionalProperties': False,
        },
    },
    {
        'name': 'skill_build_nether_portal',
        'description': (
            'Deterministic Nether Portal workflow: obtains flint_and_steel (gravel place/dig loop + iron), '
            'ensures water_bucket, finds an underground lava pool (optional Hot Stuff lava_bucket with spare bucket), '
            'water-casts and mines >=10 obsidian with diamond_pickaxe, builds a 4x5 obsidian portal frame, '
            'lights it with flint_and_steel, and walks inside to enter the_nether.'
        ),
        'parameters': {
            'type': 'object',
            'properties': {
                'target_obsidian': {'type': 'integer', 'minimum': 10, 'maximum': 14, 'description': 'Obsidian count to collect before building (default 10).'},
                'enter_nether': {'type': 'boolean', 'description': 'If true (default), walk into the lit portal until dimension becomes the_nether.'},
                'max_search_segments': {'type': 'integer', 'minimum': 1, 'maximum': 16, 'description': 'Max bounded staircase/tunnel segments when searching for lava (default 8).'},
                'get_hot_stuff': {'type': 'boolean', 'description': 'If true (default) and holding a spare empty bucket, scoop 1 lava_bucket before water-casting.'},
                'mode': {'type': 'string', 'enum': ['auto', 'bucket', 'obsidian'], 'description': 'Portal construction mode: auto (default), bucket (AltoClef 2-bucket mini-mold cast), or obsidian (10-obsidian frame).'},
            },
            'required': [],
            'additionalProperties': False,
        },
    },
    {
        'name': 'watch_blocks',
        'description': (
            'Add, replace, or remove block names in the observation watch list (e.g. ["lava", "gravel", "obsidian", "nether_portal"]). '
            'Whenever watched blocks are within 32 blocks, observation.state.watched_blocks reports one nearest coordinate per watched block type. '
            'Pass blocks=[] with mode="replace" to clear.'
        ),
        'parameters': {
            'type': 'object',
            'additionalProperties': False,
            'required': ['blocks'],
            'properties': {
                'blocks': {
                    'type': 'array',
                    'items': {'type': 'string', 'minLength': 1, 'maxLength': 64},
                    'maxItems': 8,
                },
                'mode': {'type': 'string', 'enum': ['replace', 'add', 'remove']},
            },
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


def _total_food_portions(inv):
    """Count total usable food portions, including craftable bread from hay_block (3 each) and wheat (1 per 3)."""
    if not isinstance(inv, dict):
        return 0
    direct = _count_matching(inv, READY_FOODS) + _count_matching(inv, RAW_MEATS) + int(inv.get('potato', 0))
    from_hay = int(inv.get('hay_block', 0)) * 3
    from_wheat = int(inv.get('wheat', 0)) // 3
    return direct + from_hay + from_wheat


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


def _count_item_owned(obs, inv, item):
    cnt = int((inv or {}).get(item, 0))
    if (obs or {}).get('held_item') == item and cnt < 1:
        cnt = 1
    return cnt


def _cover_block_count(inv):
    return sum(int(inv.get(item, 0)) for item in COVER_BLOCK_ITEMS)


def _has_no_building_blocks_reason(err):
    if not isinstance(err, dict):
        return False
    if err.get('code') == 'no_building_blocks':
        return True
    details = err.get('details')
    if isinstance(details, dict):
        for att in details.get('attempts') or ():
            if isinstance(att, dict) and att.get('reason') == 'no_building_blocks':
                return True
    return False


def _stone_material_count(inv):
    return int((inv or {}).get('cobblestone', 0)) + int((inv or {}).get('cobbled_deepslate', 0))


def _slot_item_name(slot_val):
    if isinstance(slot_val, str):
        return slot_val
    if isinstance(slot_val, dict):
        name = slot_val.get('name')
        return name if isinstance(name, str) else None
    return None


def _has_equipped_or_inv(obs, inv, item_name):
    if int((inv or {}).get(item_name, 0)) > 0:
        return True
    obs = obs or {}
    for key in ('held_item', 'held', 'offhand_item', 'offhand'):
        if _slot_item_name(obs.get(key)) == item_name:
            return True
    for key in ('equipment', 'armor'):
        eq = obs.get(key)
        if isinstance(eq, dict):
            for slot_val in eq.values():
                if _slot_item_name(slot_val) == item_name:
                    return True
    return False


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


class HybridSkillExecutor:
    """Run configured composite skills over the existing game executor."""

    def __init__(self, game, base_execute, *, log=None, chunk_navigation=False,
                 food_patrol_budget_sec=SURFACE_FOOD_PATROL_DEFAULT_SEC,
                 food_patrol_target=SURFACE_FOOD_PATROL_TARGET,
                 food_patrol_cooldown_sec=SURFACE_FOOD_PATROL_COOLDOWN_SEC):
        self.chunk_navigation = chunk_navigation
        self.game = game
        self.base_execute = base_execute
        self.log = log
        self.food_patrol_budget_sec = max(60.0, min(90.0, float(food_patrol_budget_sec)))
        self.food_patrol_target = int(food_patrol_target)
        self.food_patrol_cooldown_sec = float(food_patrol_cooldown_sec)
        self._food_patrol_cooldown_until = 0.0
        self._visited_iron_cells = set()
        self._visited_diamond_cells = set()
        self._surface_explorer = SurfaceExplorer(cell_size=24)
        self._hot_stuff_achieved = False
        self._cached_water_pit = None
        self._last_creeper_reflex_ts = 0.0
        self._unreachable_liquid_coords = set()
        self._section_cache = SectionCache(game)
        self._recent_hostile_zones = []  # list of (x, y, z, ts) remembered after flee/box-up
        self._placed_crafting_tables = []  # list of (x, y, z) tables we placed and MUST reclaim
        self._stall_history = []         # recent non-exempt skill outcomes for deadlock detection
        self._soft_unstick_strikes = 0
        self._allow_low_hp_once = False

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
        ok = raw.get('status') == 'succeeded'
        result = (raw.get('data') or {}).get('result') if isinstance(raw.get('data'), dict) else None
        if ok:
            if tool_name == 'observe' and isinstance(result, dict):
                ctx.obs = result
            elif tool_name == 'craft' and isinstance(result, dict) and isinstance(result.get('inventory'), dict):
                ctx.obs = {**ctx.obs, 'inventory': dict(result['inventory'])}
            elif tool_name == 'navigate' and isinstance(result, dict) and isinstance(result.get('position'), dict):
                ctx.obs = {**ctx.obs, 'position': dict(result['position'])}
            elif tool_name in (
                'dig_block', 'place_block', 'place_nearby', 'interact_with_item', 'use_item',
                'dig_staircase', 'dig_tunnel', 'collect_blocks', 'mine_iron', 'mine_diamonds_step',
            ) and getattr(self, '_section_cache', None) is not None:
                if tool_name in ('dig_staircase', 'dig_tunnel', 'collect_blocks', 'mine_iron', 'mine_diamonds_step'):
                    self._section_cache.clear()
                else:
                    p_inv = None
                    if isinstance(result, dict) and isinstance(result.get('position'), dict):
                        p_inv = result['position']
                    elif isinstance(args, dict) and isinstance(args.get('position'), dict):
                        p_inv = args['position']
                    elif isinstance(args, dict) and isinstance(args.get('reference_position'), dict):
                        p_inv = args['reference_position']
                    if isinstance(p_inv, dict) and {'x', 'y', 'z'} <= set(p_inv):
                        self._section_cache.invalidate(p_inv['x'], p_inv['y'], p_inv['z'])
                    else:
                        self._section_cache.clear()
            if record_step:
                ctx.steps.append({'tool': tool_name, 'ok': True})
        else:
            code = err.get('code', 'failed')
            ctx.errors.append({'tool': tool_name, 'code': code, 'message': err.get('message', '')})
            if record_step:
                ctx.steps.append({'tool': tool_name, 'ok': False, 'code': code})
        return ok, (result if ok else err), raw

    def _find_close_creeper(self, ctx, *, max_dist=4.5, max_dy=2.5):
        pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        by = float(pos.get('y', 64))
        best = None
        for ent in _iter_entities(ctx.obs.get('nearby_entities')):
            name = str(ent.get('name') or '').lower()
            if name != 'creeper':
                continue
            ep = ent.get('position') or ent.get('pos')
            if not isinstance(ep, dict):
                continue
            if abs(float(ep.get('y', by)) - by) > max_dy:
                continue
            d = _dist3d(pos, ep)
            if d <= max_dist and (best is None or d < best[0]):
                best = (d, ent)
        return best if best is not None else (None, None)

    async def _place_creeper_blast_shield(self, ctx, creeper):
        """Place 1 cheap solid non-gravity block between player and creeper (closer to player's feet)."""
        inv = ctx.inventory()
        shield_blocks = (*COVER_BLOCK_ITEMS, 'netherrack', 'sandstone', *PLANK_TYPES)
        block_item = next((b for b in shield_blocks if int(inv.get(b, 0)) > 0), None)
        if not block_item:
            return False
        bot_pos = ctx.obs.get('position')
        ep = creeper.get('position') or creeper.get('pos') if isinstance(creeper, dict) else None
        if not isinstance(bot_pos, dict) or not isinstance(ep, dict):
            return False

        bx, by, bz = float(bot_pos.get('x', 0)), float(bot_pos.get('y', 64)), float(bot_pos.get('z', 0))
        cx, cz = float(ep.get('x', bx)), float(ep.get('z', bz))
        bfx, bfy, bfz = int(math.floor(bx)), int(math.floor(by)), int(math.floor(bz))
        dx, dz = cx - bx, cz - bz
        horiz = math.hypot(dx, dz)
        nx, nz = (dx / horiz, dz / horiz) if horiz > 0.05 else (1.0, 0.0)

        # Candidate 1: 1 block directly in front of player (closer to bot -> zero gap, blocks blast rays cleanly!)
        candidates = []
        close_x, close_z = int(math.floor(bx + nx * 1.0)), int(math.floor(bz + nz * 1.0))
        if (close_x, close_z) != (bfx, bfz):
            candidates.append((close_x, close_z))
        # Candidate 2: midpoint fallback
        mid_x, mid_z = int(math.floor((bx + cx) / 2.0)), int(math.floor((bz + cz) / 2.0))
        if (mid_x, mid_z) != (bfx, bfz) and (mid_x, mid_z) not in candidates:
            candidates.append((mid_x, mid_z))

        air_like = {'air', 'cave_air', 'void_air', 'short_grass', 'tall_grass', 'snow', 'fern'}
        non_support = air_like | {'water', 'flowing_water', 'lava', 'flowing_lava', 'bedrock'}
        for tx, tz in candidates:
            for dy in (0, -1, 1):
                ty = bfy + dy
                ok_t, t_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty, 'z': tz}}, record_step=False)
                if ok_t and isinstance(t_res, dict):
                    tname = str(t_res.get('name') or t_res.get('block') or '')
                    if tname and tname not in air_like:
                        continue
                ok_u, u_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty - 1, 'z': tz}}, record_step=False)
                if ok_u and isinstance(u_res, dict):
                    uname = str(u_res.get('name') or u_res.get('block') or '')
                    if uname and uname in non_support:
                        continue
                p_ok, _, _ = await self._substep(ctx, 'place_block', {
                    'item': block_item,
                    'reference_position': {'x': tx, 'y': ty - 1, 'z': tz},
                    'face': 'up',
                })
                if p_ok:
                    return True
        return False

    async def _creeper_blast_shield_reflex(self, ctx, creeper=None, *, dist=None):
        """3-tier Creeper defense: block blast-shield (closer to bot) + off-hand shield raise + step back."""
        if getattr(ctx, '_in_creeper_reflex', False):
            return False
        now = time.monotonic()
        if now - self._last_creeper_reflex_ts < 1.5:
            return False
        if creeper is None:
            dist, creeper = self._find_close_creeper(ctx, max_dist=4.8)
        if creeper is None or dist is None:
            return False

        ctx._in_creeper_reflex = True
        self._last_creeper_reflex_ts = now
        try:
            inv = ctx.inventory()
            has_shield = _has_equipped_or_inv(ctx.obs, inv, 'shield')
            placed = False
            # Rule from battle-tested L0 reflex: at point-blank (<2.5m) WITH shield, NEVER waste ticks swapping to dirt!
            if not has_shield or dist >= 2.5:
                placed = await self._place_creeper_blast_shield(ctx, creeper)

            # Tier 2: Raise offhand shield facing creeper via official /look + /posture {'shield': True}
            if has_shield:
                if await self._raise_shield_facing(ctx, creeper, hold_sec=2.0):
                    return True
                # Fallback for unit-test mocks without game._post('/posture'): keep legacy use_item path
                if int(inv.get('shield', 0)) > 0 and _slot_item_name(ctx.obs.get('offhand_item')) != 'shield':
                    await self._substep(ctx, 'equip', {'item': 'shield', 'slot': 'off-hand'}, record_step=False)
                use_args = {'item': 'shield', 'ms': 2200}
                if creeper.get('id') is not None:
                    use_args['entity_id'] = int(creeper['id'])
                elif isinstance(creeper.get('position') or creeper.get('pos'), dict):
                    ep = creeper.get('position') or creeper.get('pos')
                    use_args['position'] = {'x': int(round(float(ep['x']))), 'y': int(round(float(ep['y']))), 'z': int(round(float(ep['z'])))}
                await self._substep(ctx, 'use_item', use_args)
                return True

            # Tier 3: Step directly backward behind the blast-shield block (or sprint away if 0 blocks & 0 shield)
            bot_pos = ctx.obs.get('position')
            ep = creeper.get('position') or creeper.get('pos')
            if isinstance(bot_pos, dict) and isinstance(ep, dict):
                bx, bz = float(bot_pos.get('x', 0)), float(bot_pos.get('z', 0))
                dx, dz = bx - float(ep.get('x', bx)), bz - float(ep.get('z', bz))
                horiz = math.hypot(dx, dz) or 1.0
                retreat_dist = 5.0 if placed else 12.0
                await self._substep(ctx, 'navigate_1321', {
                    'position': {'x': int(round(bx + (dx / horiz) * retreat_dist)), 'z': int(round(bz + (dz / horiz) * retreat_dist))},
                    'allow_partial': True, 'timeout': 2500 if placed else 4000, 'stop_on': ['death'],
                }, record_step=False)
            return placed or True
        finally:
            ctx._in_creeper_reflex = False

    async def _refresh_obs(self, ctx):
        ok, res, _ = await self._substep(ctx, 'observe', {}, record_step=False)
        if ok and isinstance(res, dict):
            ctx.obs = res
            if not getattr(ctx, '_in_creeper_reflex', False):
                c_dist, c_ent = self._find_close_creeper(ctx, max_dist=4.5, max_dy=2.5)
                if c_ent is not None:
                    await self._creeper_blast_shield_reflex(ctx, c_ent, dist=c_dist)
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
            if code == 'unsafe_route':
                return False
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
            hazard = next((error for error in reversed(ctx.errors)
                           if error['tool'] == 'navigate' and error['code'] == 'unsafe_route'), None)
            return {
                'call_id': call['id'], 'tool': 'navigate', 'started_at': started, 'status': 'failed',
                'error': {'code': hazard['code'], 'message': hazard['message']} if hazard else
                         {'code': 'path_not_found', 'message': 'Chunked navigation did not reach destination'},
                'elapsed_ms': elapsed,
            }
        except _SkillCancelled as exc:
            return {
                'call_id': call['id'], 'tool': 'navigate', 'started_at': started, 'status': 'cancelled',
                'error': (exc.raw or {}).get('error') or {'code': 'interrupted', 'message': 'Navigation interrupted'},
                'elapsed_ms': round((time.monotonic() - t0) * 1000),
            }

    async def _escape_water_to_dry_ground(self, ctx):
        """Relocate onto dry ground (surface Y>=62 OR underground aquifer scoop/plug/dry-ledge rescue) when in_water/submerged/low oxygen."""
        in_water = bool(ctx.obs.get('in_water') or ctx.obs.get('submerged'))
        oxy_val = ctx.obs.get('oxygen')
        low_oxy = (oxy_val is not None) and float(oxy_val) < 16.0
        if not (in_water or low_oxy):
            return False
        # Never refuse to escape water just because health is low (drowning lowers health!).
        # Only skip if a hostile is in melee range while we still have full air.
        if self._nearest_hostile_dist(ctx) <= 5.0 and not (ctx.obs.get('submerged') or low_oxy):
            return False
        pos = ctx.obs.get('position') or {'x': 0, 'y': 62, 'z': 0}
        px, py, pz = float(pos.get('x', 0)), float(pos.get('y', 62)), float(pos.get('z', 0))
        air = {'air', 'cave_air', 'void_air'}

        # 1) Underground / aquifer immediate breathing rescue (Wave-33: fixes world-02 Y=38/Y=53 drownings!)
        if py < 60.0 or bool(ctx.obs.get('submerged')) or low_oxy:
            inv = ctx.inventory()
            if int(inv.get('bucket', 0)) > 0 and int(inv.get('water_bucket', 0)) <= 0:
                ok_s, found_s, _ = await self._substep(
                    ctx, 'find_blocks',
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
                        d3 = _dist3d(pos, ep)
                        if d3 <= 4.5:
                            cands_s.append((d3, {'x': int(ep['x']), 'y': int(ep['y']), 'z': int(ep['z'])}))
                    cands_s.sort(key=lambda item: item[0])
                    for _, wpos in cands_s[:4]:
                        await self._substep(ctx, 'interact_with_item', {'position': wpos, 'item': 'bucket'}, record_step=False)
                        await self._refresh_obs(ctx)
                        if not (ctx.obs.get('in_water') or ctx.obs.get('submerged')):
                            return True
                        if int(ctx.inventory().get('water_bucket', 0)) > 0:
                            break
            if bool(ctx.obs.get('submerged')) or (ctx.obs.get('oxygen') is not None and float(ctx.obs.get('oxygen')) < 16.0):
                fx, fy, fz = int(math.floor(px)), int(math.floor(py)), int(math.floor(pz))
                if hasattr(self, '_plug_water_breach_hole'):
                    for dx, dy, dz in ((0, 2, 0), (1, 1, 0), (-1, 1, 0), (0, 1, 1), (0, 1, -1), (1, 2, 0), (-1, 2, 0), (0, 2, 1), (0, 2, -1)):
                        cand = (fx + dx, fy + dy, fz + dz)
                        i_ok, binfo, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cand[0], 'y': cand[1], 'z': cand[2]}}, record_step=False)
                        if i_ok and isinstance(binfo, dict) and str(binfo.get('name', '')) in ('water', 'flowing_water'):
                            if await self._plug_water_breach_hole(ctx, hole_pos=cand):
                                await self._refresh_obs(ctx)
                                if not (ctx.obs.get('in_water') or ctx.obs.get('submerged')):
                                    return True

        # 2) Relocate onto nearby dry footing (surface Y>=62 if near surface; underground dry ledge capped at Y<=42 at night)
        is_night = self._is_dangerous_surface_night(ctx)
        min_y_cand = 62.0 if py >= 58.0 else max(-60.0, py - 2.0)
        max_y_cand = (42.0 if (is_night and py < 44.0) else (py + 12.0 if py < 58.0 else 128.0))
        search_blocks = ('grass_block', 'dirt', 'sand', 'stone') if py >= 58.0 else ('stone', 'deepslate', 'dirt', 'cobblestone', 'granite', 'diorite', 'andesite', 'tuff')
        search_rad = 24 if py >= 58.0 else 12
        candidates = []
        for blk in search_blocks:
            ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': blk, 'radius': search_rad, 'limit': 20}, record_step=False)
            if not ok or not isinstance(found, list):
                continue
            for item in found:
                bp = item.get('position') if isinstance(item, dict) else None
                if not isinstance(bp, dict):
                    continue
                by_f = float(bp.get('y', 0))
                if by_f < min_y_cand or by_f > max_y_cand:
                    continue
                d = math.hypot(float(bp['x']) - px, float(bp['z']) - pz) + abs(by_f - py) * 0.5
                candidates.append((d, (int(math.floor(bp['x'])), int(math.floor(by_f)), int(math.floor(bp['z'])))))
        candidates.sort(key=lambda pair: pair[0])
        saw_deep_water_unsafe = False
        for _, (bx, by, bz) in candidates[:10]:
            ok1, a1, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx, 'y': by + 1, 'z': bz}}, record_step=False)
            ok2, a2, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx, 'y': by + 2, 'z': bz}}, record_step=False)
            if ok1 and ok2 and isinstance(a1, dict) and isinstance(a2, dict) and a1.get('name') in air and a2.get('name') in air:
                nav_ok, nav_res, _ = await self._substep(
                    ctx, 'navigate_1321',
                    {'position': {'x': bx, 'y': by + 1, 'z': bz}, 'allow_partial': True, 'timeout': 6000},
                    record_step=False,
                )
                await self._refresh_obs(ctx)
                if not (ctx.obs.get('in_water') or ctx.obs.get('submerged')):
                    return True
                # Wave-44 (#1): When already standing in water and Mineflayer blocks dry pathing with
                # 'unsafe_route: deep water' (swamp/river/lake deadlock in w04), retry with allow_water=True
                # (session.js still strictly blocks lava even when allow_water=True).
                if (
                    not nav_ok
                    and isinstance(nav_res, dict)
                    and nav_res.get('code') == 'unsafe_route'
                    and 'water' in str(nav_res.get('message', '')).lower()
                    and 'lava' not in str(nav_res.get('message', '')).lower()
                ):
                    saw_deep_water_unsafe = True
                    await self._substep(
                        ctx, 'navigate_1321',
                        {'position': {'x': bx, 'y': by + 1, 'z': bz}, 'allow_partial': True, 'timeout': 6000, 'allow_water': True},
                        record_step=False,
                    )
                    await self._refresh_obs(ctx)
                    if not (ctx.obs.get('in_water') or ctx.obs.get('submerged')):
                        return True
        # Wave-44 (#1) fallback: if all 10 surface dry shore candidates failed while still stuck in surface water,
        # swim outward along cardinal headings with allow_water=True (daytime or actively submerged/low oxygen, no close hostiles).
        if (
            py >= 58.0
            and (saw_deep_water_unsafe or not candidates)
            and (ctx.obs.get('in_water') or ctx.obs.get('submerged'))
            and self._nearest_hostile_dist(ctx) > 8.0
            and (not is_night or bool(ctx.obs.get('submerged')) or low_oxy)
        ):
            fx, fy, fz = int(math.floor(px)), max(63, int(math.floor(py))), int(math.floor(pz))
            for dx, dz in ((10, 0), (-10, 0), (0, 10), (0, -10)):
                await self._substep(
                    ctx, 'navigate_1321',
                    {'position': {'x': fx + dx, 'y': fy, 'z': fz + dz}, 'allow_partial': True, 'timeout': 6000, 'allow_water': True},
                    record_step=False,
                )
                await self._refresh_obs(ctx)
                if not (ctx.obs.get('in_water') or ctx.obs.get('submerged')):
                    return True
        return False

    async def _harvest_nearby_log(self, ctx, *, radius=16, max_dist=12.0):
        current = ctx.obs.get('position')
        nearby = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
        log_order = [w for w in WOOD_LOGS if w in nearby] or list(WOOD_LOGS[:4])
        for wood in log_order:
            ok_w, found_w, _ = await self._substep(ctx, 'find_blocks', {'block': wood, 'radius': radius, 'limit': 6}, record_step=False)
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

    async def _is_dry_surface_block(self, ctx, pos):
        """Verify a surface stone/ore block is not underwater or riverbed-adjacent (avoids unsafe_route: deep water)."""
        px, py, pz = int(pos['x']), int(pos['y']), int(pos['z'])
        hazards = {'water', 'lava', 'flowing_water', 'flowing_lava'}
        for dx, dy, dz in ((0, 1, 0), (0, 2, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)):
            ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': px + dx, 'y': py + dy, 'z': pz + dz}}, record_step=False)
            if ok and isinstance(info, dict):
                if str(info.get('name', '')) in hazards or (info.get('properties') or {}).get('waterlogged') in (True, 'true'):
                    return False
        return True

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

    async def _craft_bread_from_hay_and_wheat(self, ctx):
        """Convert hay_block -> wheat (1->9 in 2x2 grid) and wheat -> bread (3->1 via crafting table)."""
        crafted_bread = 0
        for _ in range(4):
            hay_cnt = int(ctx.inventory().get('hay_block', 0))
            if hay_cnt <= 0:
                break
            want_wheat = min(hay_cnt, 3) * 9
            ok, _, _ = await self._substep(ctx, 'craft', {'item': 'wheat', 'count': want_wheat})
            await self._refresh_obs(ctx)
            if not ok:
                break
        for _ in range(4):
            wheat_cnt = int(ctx.inventory().get('wheat', 0))
            if wheat_cnt < 3:
                break
            want_bread = min(wheat_cnt // 3, 16)
            ok, _ = await self._safe_craft(ctx, 'bread', want_bread)
            await self._refresh_obs(ctx)
            if not ok:
                break
            crafted_bread += want_bread
        return crafted_bread

    def _is_dangerous_surface_night(self, ctx):
        obs = ctx.obs or {}
        cur_y = float((obs.get('position') or {}).get('y', 64))
        if cur_y < 56.0:
            return False
        tod = obs.get('time_of_day')
        is_night = (obs.get('is_day') is False) or (isinstance(tod, (int, float)) and 12500 <= (int(tod) % 24000) <= 23500)
        if not is_night:
            return False
        inv = ctx.inventory()
        has_shield = _has_equipped_or_inv(obs, inv, 'shield')
        armor_pts = int(obs.get('armor_points') or 0)
        if armor_pts >= 4 or has_shield:
            return False
        return self._nearest_hostile_dist(ctx) <= 16.0 or float(obs.get('health', 20)) < 16.0

    def _nearest_hostile_dist(self, ctx):
        pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        return min(
            (_dist3d(pos, e.get('position') or e.get('pos'))
             for e in _iter_entities(ctx.obs.get('nearby_entities'))
             if e.get('type') == 'hostile'),
            default=float('inf'),
        )

    def _nearest_same_level_hostile_dist(self, ctx, *, max_dy=3.5):
        pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        py = float(pos.get('y', 64))
        best = float('inf')
        for ent in _iter_entities(ctx.obs.get('nearby_entities')):
            if ent.get('type') != 'hostile':
                continue
            ep = ent.get('position') or ent.get('pos')
            if isinstance(ep, dict):
                ey = float(ep.get('y', py))
            elif isinstance(ep, (list, tuple)) and len(ep) >= 3:
                ey = float(ep[1])
            else:
                continue
            if abs(ey - py) > max_dy:
                continue
            d = _dist3d(pos, ep)
            if d < best:
                best = d
        return best

    def _has_edible_food(self, inv):
        return bool(_best_item(inv or {}, READY_FOODS) or _best_item(inv or {}, RAW_MEATS))

    def _nearest_immediate_hostile_dist(self, ctx, *, max_dy=3.5):
        """Distance to nearest hostile that is point-blank (<=3.0m) or not blocked by a solid wall."""
        pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        py = float(pos.get('y', 64))
        best = float('inf')
        for ent in _iter_entities(ctx.obs.get('nearby_entities')):
            if ent.get('type') != 'hostile':
                continue
            ep = ent.get('position') or ent.get('pos')
            if isinstance(ep, dict):
                ey = float(ep.get('y', py))
            elif isinstance(ep, (list, tuple)) and len(ep) >= 3:
                ey = float(ep[1])
            else:
                continue
            d = _dist3d(pos, ep)
            if d <= 3.0 or (abs(ey - py) <= max_dy and ent.get('line_of_sight') is not False):
                if d < best:
                    best = d
        return best

    def _record_hostile_zones(self, ctx, *, max_dist=18.0, ttl_sec=180.0):
        """Record nearby hostile positions into cross-skill short-term hazard memory."""
        now = time.monotonic()
        zones = getattr(self, '_recent_hostile_zones', None)
        if not isinstance(zones, list):
            zones = []
        self._recent_hostile_zones = [
            z for z in zones if (now - z[3]) <= ttl_sec
        ]
        pos = ctx.obs.get('position') or {}
        for ent in _iter_entities(ctx.obs.get('nearby_entities')):
            if ent.get('type') != 'hostile':
                continue
            ep = ent.get('position') or ent.get('pos')
            if isinstance(ep, dict) and 'x' in ep and 'y' in ep and 'z' in ep:
                hx, hy, hz = float(ep['x']), float(ep['y']), float(ep['z'])
            elif isinstance(ep, (list, tuple)) and len(ep) >= 3:
                hx, hy, hz = float(ep[0]), float(ep[1]), float(ep[2])
            else:
                continue
            if _dist3d(pos, {'x': hx, 'y': hy, 'z': hz}) > max_dist:
                continue
            if not any(math.hypot(hx - ox, hz - oz) <= 3.0 and abs(hy - oy) <= 3.0 for ox, oy, oz, _ in self._recent_hostile_zones):
                self._recent_hostile_zones.append((hx, hy, hz, now))

    def _active_hostile_zones(self, pos, *, max_dist=20.0, max_dy=6.0, ttl_sec=180.0):
        now = time.monotonic()
        zones = getattr(self, '_recent_hostile_zones', None)
        if not isinstance(zones, list):
            zones = []
        self._recent_hostile_zones = [
            z for z in zones if (now - z[3]) <= ttl_sec
        ]
        if not isinstance(pos, dict) or 'x' not in pos:
            return []
        px, py, pz = float(pos['x']), float(pos.get('y', 0)), float(pos['z'])
        return [
            (ox, oy, oz) for ox, oy, oz, _ in self._recent_hostile_zones
            if math.hypot(ox - px, oz - pz) <= max_dist and abs(oy - py) <= max_dy
        ]

    async def _try_heal_if_low_hp(self, ctx, *, target_hp=10.0, max_wait_sec=9.0):
        """Default low-HP recovery: eat carried food and briefly wait for regen if food>=18 and safe."""
        hp = float(ctx.obs.get('health', 20))
        if hp < 12.0:
            await self._safe_auto_eat(ctx)
            hp = float(ctx.obs.get('health', 20))
        food = float(ctx.obs.get('food', 20))
        if hp >= target_hp or food < 18.0:
            return hp >= target_hp
        if self._nearest_immediate_hostile_dist(ctx) <= 4.0:
            return False
        if self.game is None or not hasattr(self.game, 'wait_action'):
            return hp >= target_hp
        waited = 0.0
        no_gain = 0
        last_hp = hp
        while waited < max_wait_sec:
            await self.game.wait_action(1.5)
            waited += 1.5
            await self._refresh_obs(ctx)
            hp = float(ctx.obs.get('health', 20))
            food = float(ctx.obs.get('food', 20))
            if hp >= target_hp:
                return True
            if food < 18.0 or self._nearest_immediate_hostile_dist(ctx) <= 4.0:
                break
            if hp > last_hp + 0.05:
                no_gain = 0
                last_hp = hp
            else:
                no_gain += 1
                if no_gain >= 2:
                    break
        return float(ctx.obs.get('health', 20)) >= target_hp

    async def _choose_safe_heading_away_from_hazards(self, ctx, candidates, *, inspect_fn=None):
        """Pick a heading avoiding both live hostiles and remembered hostile zones, preferring solid rock."""
        from .nether_portal import HEADING_DELTA, AIR_BLOCKS, NON_SOLID_BLOCKS
        pos = ctx.obs.get('position') or {'x': 0, 'y': 0, 'z': 0}
        px, py, pz = float(pos.get('x', 0)), float(pos.get('y', 0)), float(pos.get('z', 0))
        hazards = list(self._active_hostile_zones(pos))
        for ent in _iter_entities(ctx.obs.get('nearby_entities')):
            if ent.get('type') != 'hostile':
                continue
            ep = ent.get('position') or ent.get('pos')
            if isinstance(ep, dict) and 'x' in ep and 'y' in ep and 'z' in ep:
                hx, hy, hz = float(ep['x']), float(ep['y']), float(ep['z'])
            elif isinstance(ep, (list, tuple)) and len(ep) >= 3:
                hx, hy, hz = float(ep[0]), float(ep[1]), float(ep[2])
            else:
                continue
            if abs(hy - py) <= 6.0 and _dist3d(pos, {'x': hx, 'y': hy, 'z': hz}) <= 20.0:
                hazards.append((hx, hy, hz))

        def _hazard_score(heading):
            dx, dz = HEADING_DELTA[heading]
            score = 0.0
            for hx, _, hz in hazards:
                vx, vz = hx - px, hz - pz
                dist = max(1.0, math.hypot(vx, vz))
                cos_sim = (dx * vx + dz * vz) / dist
                if cos_sim > 0.5:
                    score += (cos_sim * 20.0) / dist
                else:
                    score += (cos_sim * 5.0) / dist
            return score

        ranked = sorted(candidates, key=_hazard_score)
        if inspect_fn is None:
            return ranked[0] if ranked else None, False
        open_blk = AIR_BLOCKS | NON_SOLID_BLOCKS | {'unknown'}
        fx, fy, fz = math.floor(px), math.floor(py), math.floor(pz)
        for h in ranked:
            dx, dz = HEADING_DELTA[h]
            b0 = await inspect_fn((fx + dx, fy, fz + dz))
            b1 = await inspect_fn((fx + dx, fy + 1, fz + dz))
            if b0 not in open_blk and b1 not in open_blk:
                return h, True
        return ranked[0] if ranked else None, False

    def _is_intentional_night_wait(self, obs, skill_name):
        """Exclude legitimate overnight surface shelter/waiting from deadlock detection."""
        tod = (obs or {}).get('time_of_day')
        is_night = ((obs or {}).get('is_day') is False) or (isinstance(tod, (int, float)) and 12500 <= float(tod) <= 23500)
        y = float(((obs or {}).get('position') or {}).get('y', 64))
        return bool(is_night and y >= 52.0 and skill_name in ('skill_safe_camp', 'skill_escape_and_heal'))

    def _is_trapped_zero_pickaxe_underground(self, ctx) -> bool:
        pos = ctx.obs.get('position') or {}
        if float(pos.get('y', 64)) >= 56.0:
            return False
        inv = ctx.inventory()
        if _has_any(inv, ctx.obs.get('held_item'), PICKAXES) is not None:
            return False
        # Can still craft a pickaxe right here?
        wood_eq = _count_matching(inv, PLANK_TYPES) + _count_matching(inv, WOOD_LOGS) * 4
        sticks = int(inv.get('stick', 0))
        has_table = int(inv.get('crafting_table', 0)) > 0 or wood_eq >= 4
        can_make_pick = has_table and (sticks >= 2 or wood_eq >= (2 if int(inv.get('crafting_table', 0)) > 0 else 6)) and (_stone_material_count(inv) >= 3 or wood_eq >= 3)
        return not can_make_pick

    _TIER3_WAIT_POLL_SEC = 2.0

    async def _emergency_zero_pickaxe_underground_escape(self, ctx, *, allow_respawn: bool = False) -> dict:
        """3-tier escape when trapped underground (Y<56) with 0 pickaxes & 0 wood/sticks to craft one:
        Tier 1: Pathfind up existing tunnels/caves toward surface Y=64 (or Y=52 shelter if night).
        Tier 2: Hand-punch upward staircase through stone (Y>=0) with allow_hand_escape=True.
        Tier 3: Conflict-free environmental respawn (lava -> water drowning -> gravel/sand suffocation).
                Never targets hostile mobs (avoids InterruptManager combat-flee conflict) and waits in-place
                until respawned (avoids Wave-33 water-rescue conflict).
        """
        from .nether_portal import CARDINAL_HEADINGS, NetherPortalBuilder
        pos = ctx.obs.get('position') or {'x': 0, 'y': 20, 'z': 0}
        start_pos = dict(pos)
        start_y = float(pos.get('y', 20))
        initial_last_death = ctx.obs.get('last_death')
        is_night = self._is_dangerous_surface_night(ctx)
        target_y = 52 if is_night else 64

        def _is_respawned(obs_now) -> bool:
            if not isinstance(obs_now, dict):
                return False
            if obs_now.get('alive') is False:
                return True
            if obs_now.get('last_death') != initial_last_death:
                return True
            p_cur = obs_now.get('position') or {}
            if float(p_cur.get('y', start_y)) >= 56.0:
                return True
            if _dist3d(start_pos, p_cur) >= 24.0:
                return True
            return False

        # Tier 1: Try walking out existing staircase / cave shafts (zero punching, ~5s!)
        for dx, dz in ((0, 0), (16, 0), (-16, 0), (0, 16), (0, -16), (24, 24), (-24, -24)):
            cur = ctx.obs.get('position') or pos
            if float(cur.get('y', start_y)) >= target_y:
                return {'tier': 1, 'escaped': True, 'y': float(cur.get('y', start_y))}
            await self._substep(ctx, 'navigate_1321', {
                'position': {'x': int(round(float(cur['x']) + dx)), 'y': target_y, 'z': int(round(float(cur['z']) + dz))},
                'allow_partial': True, 'timeout': 5000, 'stop_on': ['death'],
            }, record_step=False)
            await self._refresh_obs(ctx)
            cur_after = ctx.obs.get('position') or cur
            if float(cur_after.get('y', start_y)) >= target_y:
                return {'tier': 1, 'escaped': True, 'y': float(cur_after.get('y', start_y))}

        # Also try block-staircase climbing if open vertical cavern exists overhead
        climbed_pit = await self._climb_out_of_pit_with_blocks(ctx, target_y=float(target_y), max_steps=12)
        if climbed_pit > 0:
            await self._refresh_obs(ctx)
            cur_y = float((ctx.obs.get('position') or pos).get('y', start_y))
            if cur_y >= target_y:
                return {'tier': 1, 'escaped': True, 'y': cur_y}

        # Tier 2: Emergency bare-hand upward staircase through stone (Y >= 0 only; never punch deepslate!)
        cur = ctx.obs.get('position') or pos
        cur_y = float(cur.get('y', start_y))
        if cur_y >= 0.0 and cur_y < target_y:
            climber = NetherPortalBuilder(self, ctx)
            total_up = 0
            for h_idx in range(4):
                if float((ctx.obs.get('position') or cur).get('y', cur_y)) >= target_y:
                    break
                up = await climber._ascend_staircase_steps(CARDINAL_HEADINGS[h_idx], steps=4, allow_hand_escape=True)
                await self._refresh_obs(ctx)
                total_up += up
                if up >= 2:
                    # Keep climbing in the working dry direction for up to 12 more steps per skill call
                    more = await climber._ascend_staircase_steps(CARDINAL_HEADINGS[h_idx], steps=12, allow_hand_escape=True)
                    await self._refresh_obs(ctx)
                    total_up += more
                    break
            cur_y = float((ctx.obs.get('position') or cur).get('y', cur_y))
            if total_up > 0 or cur_y >= start_y + 2.0:
                return {'tier': 2, 'escaped': cur_y >= target_y, 'climbed': total_up, 'y': cur_y}

        # Tier 3: Conflict-isolated environmental respawn (ONLY on hard_unstick after Tier 1 & Tier 2 gained 0 height!)
        # Environmental hazards (lava/water/gravel) have source_entity=None -> NEVER trigger InterruptManager combat flee.
        # Waiting in-place until _is_respawned() finishes before _execute_skill exits -> NEVER fights Wave-33 water rescue.
        if allow_respawn and self._is_trapped_zero_pickaxe_underground(ctx):
            inv = ctx.inventory()
            poll_sec = float(getattr(self, '_TIER3_WAIT_POLL_SEC', 2.0))

            # 3a. Walk into exposed nearby lava within 24 blocks (fastest environmental respawn)
            ok_lv, found_lv, _ = await self._substep(ctx, 'find_blocks', {'block': 'lava', 'radius': 24, 'limit': 4}, record_step=False)
            if ok_lv and isinstance(found_lv, list) and found_lv:
                lp = found_lv[0].get('position') if isinstance(found_lv[0], dict) else None
                if isinstance(lp, dict):
                    hp_before = float(ctx.obs.get('health', 20) or 20)
                    await self._substep(ctx, 'navigate_1321', {
                        'position': lp, 'allow_partial': True, 'allow_water': True, 'timeout': 8000, 'stop_on': ['death'],
                    }, record_step=False)
                    await self._refresh_obs(ctx)
                    burning = bool(ctx.obs.get('in_lava') or ctx.obs.get('on_fire'))
                    hurt = float(ctx.obs.get('health', hp_before) or hp_before) < hp_before
                    if _is_respawned(ctx.obs) or burning or hurt:
                        prev_hp = float(ctx.obs.get('health', hp_before) or hp_before)
                        for _ in range(6):
                            if _is_respawned(ctx.obs):
                                break
                            cur_hp = float(ctx.obs.get('health', prev_hp) or prev_hp)
                            if not (ctx.obs.get('in_lava') or ctx.obs.get('on_fire') or cur_hp < prev_hp):
                                break
                            prev_hp = min(prev_hp, cur_hp)
                            if poll_sec > 0:
                                await asyncio.sleep(poll_sec)
                            await self._refresh_obs(ctx)
                        return {
                            'tier': 3, 'respawn_method': 'lava', 'respawned': _is_respawned(ctx.obs),
                            'y': float((ctx.obs.get('position') or pos).get('y', start_y)),
                        }

            # 3b. Walk into nearby deep water within 24 blocks and wait in-place to drown cleanly -> surface respawn
            ok_wt, found_wt, _ = await self._substep(ctx, 'find_blocks', {'block': 'water', 'radius': 24, 'limit': 12}, record_step=False)
            if ok_wt and isinstance(found_wt, list) and found_wt:
                wt_positions = [
                    e.get('position') for e in found_wt
                    if isinstance(e, dict) and isinstance(e.get('position'), dict)
                ]
                if wt_positions:
                    wt_set = {(int(p['x']), int(p['y']), int(p['z'])) for p in wt_positions}
                    p_now = ctx.obs.get('position') or pos
                    # Prefer water blocks with water directly above (head submerged) and lowest Y
                    wt_positions.sort(key=lambda p: (
                        0 if (int(p['x']), int(p['y']) + 1, int(p['z'])) in wt_set else 1,
                        int(p['y']),
                        _dist3d(p_now, p),
                    ))
                    wp = wt_positions[0]
                    hp_before = float(ctx.obs.get('health', 20) or 20)
                    await self._substep(ctx, 'navigate_1321', {
                        'position': wp, 'allow_partial': True, 'allow_water': True, 'timeout': 8000, 'stop_on': ['death'],
                    }, record_step=False)
                    await self._refresh_obs(ctx)
                    in_wt = bool(ctx.obs.get('in_water') or ctx.obs.get('submerged'))
                    oxy_now = ctx.obs.get('oxygen')
                    low_oxy = (oxy_now is not None) and float(oxy_now) < 20.0
                    hurt = float(ctx.obs.get('health', hp_before) or hp_before) < hp_before
                    if _is_respawned(ctx.obs) or in_wt or low_oxy or hurt:
                        prev_hp = float(ctx.obs.get('health', hp_before) or hp_before)
                        for poll_i in range(16):
                            if _is_respawned(ctx.obs):
                                break
                            cur_hp = float(ctx.obs.get('health', prev_hp) or prev_hp)
                            cur_oxy = ctx.obs.get('oxygen')
                            submerged = bool(ctx.obs.get('submerged'))
                            still_wet = bool(ctx.obs.get('in_water'))
                            draining = submerged or (cur_oxy is not None and float(cur_oxy) < 20.0) or (cur_hp < prev_hp)
                            # Allow 2 initial polls for oxygen to start ticking down; abort early if shallow 1-block water won't drown us
                            if not draining and not (still_wet and poll_i < 2):
                                break
                            prev_hp = min(prev_hp, cur_hp)
                            if poll_sec > 0:
                                await asyncio.sleep(poll_sec)
                            await self._refresh_obs(ctx)
                        if _is_respawned(ctx.obs) or bool(ctx.obs.get('submerged')) or float(ctx.obs.get('health', hp_before) or hp_before) < hp_before:
                            return {
                                'tier': 3, 'respawn_method': 'water', 'respawned': _is_respawned(ctx.obs),
                                'y': float((ctx.obs.get('position') or pos).get('y', start_y)),
                            }

            # 3c. Drop carried gravel/sand from y+2 onto own head to suffocate cleanly -> full-HP surface respawn
            fall_blk = next((b for b in ('gravel', 'sand', 'red_sand') if int(inv.get(b, 0)) >= 2), None)
            if fall_blk:
                p_now = ctx.obs.get('position') or pos
                fx, fy, fz = int(math.floor(float(p_now['x']))), int(math.floor(float(p_now['y']))), int(math.floor(float(p_now['z'])))
                for dx, dz, face in ((1, 0, 'west'), (-1, 0, 'east'), (0, 1, 'north'), (0, -1, 'south')):
                    hp_before = float(ctx.obs.get('health', 20) or 20)
                    p_ok, _, _ = await self._substep(ctx, 'place_block', {
                        'item': fall_blk,
                        'reference_position': {'x': fx + dx, 'y': fy + 2, 'z': fz + dz},
                        'face': face,
                    }, record_step=False)
                    if p_ok:
                        if poll_sec > 0:
                            await asyncio.sleep(min(1.0, poll_sec))
                        await self._substep(ctx, 'place_block', {
                            'item': fall_blk,
                            'reference_position': {'x': fx + dx, 'y': fy + 2, 'z': fz + dz},
                            'face': face,
                        }, record_step=False)
                        await self._refresh_obs(ctx)
                        prev_hp = float(ctx.obs.get('health', hp_before) or hp_before)
                        for poll_i in range(8):
                            if _is_respawned(ctx.obs):
                                break
                            cur_hp = float(ctx.obs.get('health', prev_hp) or prev_hp)
                            if poll_i >= 2 and cur_hp >= prev_hp:
                                break
                            prev_hp = min(prev_hp, cur_hp)
                            if poll_sec > 0:
                                await asyncio.sleep(poll_sec)
                            await self._refresh_obs(ctx)
                        return {
                            'tier': 3, 'respawn_method': 'gravel_suffocate', 'respawned': _is_respawned(ctx.obs),
                            'y': float((ctx.obs.get('position') or pos).get('y', start_y)),
                        }
        return {'tier': 0, 'escaped': False, 'y': float((ctx.obs.get('position') or pos).get('y', start_y))}

    async def _force_unstick_relocate(self, ctx, *, hard=False):
        """Forced escape when repeated skills make zero progress: dig away into fresh solid rock or relocate on surface.
        Schema-safe: uses dig_tunnel steps=4 (1x4 soft, 2x4 hard, protected=True), never illegal steps=5/8!"""
        from .nether_portal import CARDINAL_HEADINGS, NetherPortalBuilder
        pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        y = float(pos.get('y', 64))
        if y < 52.0:
            if self._is_trapped_zero_pickaxe_underground(ctx):
                esc = await self._emergency_zero_pickaxe_underground_escape(ctx, allow_respawn=hard)
                return {'mode': 'zero_pickaxe_escape', 'hard': hard, **esc}
            nb = NetherPortalBuilder(self, ctx)
            heading, is_solid = await self._choose_safe_heading_away_from_hazards(
                ctx, list(CARDINAL_HEADINGS), inspect_fn=nb._inspect
            )
            heading = heading or 'north'
            headings_try = [heading, *(h for h in CARDINAL_HEADINGS if h != heading)]
            used_heading = heading
            if hard and not is_solid:
                for h_try in headings_try:
                    ok_st, _, _ = await self._substep(
                        ctx, 'dig_staircase',
                        nb._with_dig_tool({'direction': h_try, 'steps': 4}, tunnel=True, protected=True),
                        record_step=False,
                    )
                    await self._refresh_obs(ctx)
                    if ok_st:
                        used_heading = h_try
                        break
            needed_legs = 2 if hard else 1
            completed_legs = 0
            for h_try in headings_try:
                if completed_legs >= needed_legs:
                    break
                p_before = ctx.obs.get('position') or pos
                ok_tun, _, _ = await self._substep(
                    ctx, 'dig_tunnel',
                    nb._with_dig_tool({'direction': h_try, 'steps': 4}, tunnel=True, protected=True),
                    record_step=False,
                )
                await self._refresh_obs(ctx)
                p_after = ctx.obs.get('position') or p_before
                moved_h = _dist3d(p_before, p_after) if ('x' in p_before and 'x' in p_after) else 0.0
                if ok_tun or moved_h >= 1.5:
                    used_heading = h_try
                    completed_legs += 1
                    if completed_legs < needed_legs:
                        await self._substep(
                            ctx, 'dig_tunnel',
                            nb._with_dig_tool({'direction': h_try, 'steps': 4}, tunnel=True, protected=True),
                            record_step=False,
                        )
                        await self._refresh_obs(ctx)
                        completed_legs += 1
            return {'mode': 'underground_unstick', 'heading': used_heading, 'hard': hard, 'legs': completed_legs}
        sx, sz = float(pos.get('x', 0)), float(pos.get('z', 0))
        wp = self._surface_explorer.propose_waypoint(sx, sz, step=(24 if hard else 16))
        await self._stepwise_move(ctx, {'x': wp['x'], 'z': wp['z']}, max_hop=14.0)
        await self._refresh_obs(ctx)
        return {'mode': 'surface_unstick', 'waypoint': wp, 'hard': hard}

    async def _mine_local_stone_for_furnace(self, ctx, target=8):
        """Safely mine up to `target` local stone/deepslate blocks so we can craft a furnace on-site."""
        if _stone_material_count(ctx.inventory()) >= target:
            return True
        if self._nearest_hostile_dist(ctx) <= 8.0 or float(ctx.obs.get('health', 20)) < 12.0:
            return False
        pick = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
        if not pick:
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        hazard = {'water', 'lava', 'flowing_water', 'flowing_lava'}
        for bname in ('stone', 'deepslate', 'cobblestone'):
            if _stone_material_count(ctx.inventory()) >= target:
                break
            ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': bname, 'radius': 8, 'limit': 20}, record_step=False)
            if not (ok and isinstance(found, list)):
                continue
            for entry in found:
                if _stone_material_count(ctx.inventory()) >= target:
                    break
                if self._nearest_hostile_dist(ctx) <= 8.0 or float(ctx.obs.get('health', 20)) < 12.0:
                    break
                bp = entry.get('position') if isinstance(entry, dict) else None
                if not isinstance(bp, dict):
                    continue
                bx, by, bz = int(bp['x']), int(bp['y']), int(bp['z'])
                if abs(by - cur_y) > 2.5 or _dist3d(cur, bp) > 6.0:
                    continue
                safe = True
                for dx, dy, dz in ((0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)):
                    i_ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx + dx, 'y': by + dy, 'z': bz + dz}}, record_step=False)
                    if i_ok and isinstance(info, dict) and str(info.get('name', '')) in hazard:
                        safe = False
                        break
                if not safe:
                    continue
                if ctx.obs.get('held_item') != pick:
                    await self._substep(ctx, 'equip', {'item': pick, 'slot': 'hand'}, record_step=False)
                d_ok, d_err, _ = await self._substep(ctx, 'dig_block', {'position': {'x': bx, 'y': by, 'z': bz}, 'collect': True})
                if not d_ok and isinstance(d_err, dict) and d_err.get('code') in ('unsafe_route', 'path_not_found'):
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': bx, 'y': by, 'z': bz}, 'collect': False})
                    if d_ok:
                        await asyncio.sleep(0.25)
                await self._refresh_obs(ctx)
        if _stone_material_count(ctx.inventory()) < target and cur_y >= 48.0:
            await self._quarry_for_stone(ctx, target)
            await self._refresh_obs(ctx)
        return _stone_material_count(ctx.inventory()) >= target

    async def _step_into_solid_rock_fallback(self, ctx, max_steps=6):
        """When mine_iron hits route_blocked on a steep cliff/shoreline, tunnel a few liquid-checked steps into solid rock to create a clean landing."""
        if self._nearest_hostile_dist(ctx) <= 8.0 or float(ctx.obs.get('health', 20)) < 12.0:
            return False
        pick = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4])
        if not pick:
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        bx, by, bz = int(math.floor(float(cur['x']))), int(math.floor(float(cur.get('y', 64)))), int(math.floor(float(cur['z'])))
        air = {'air', 'cave_air', 'void_air', 'short_grass', 'tall_grass', 'fern', 'snow'}
        hazard = {'water', 'lava', 'flowing_water', 'flowing_lava'}
        unbreakable = hazard | {'bedrock', 'crafting_table', 'furnace', 'chest', 'barrel'}

        # Find a heading with solid non-hazard floor and diggable rock/dirt at feet+head level.
        chosen = None
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ok_fl, fl, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx + dx, 'y': by - 1, 'z': bz + dz}}, record_step=False)
            ok_lo, lo, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx + dx, 'y': by, 'z': bz + dz}}, record_step=False)
            ok_hi, hi, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx + dx, 'y': by + 1, 'z': bz + dz}}, record_step=False)
            if not (ok_fl and ok_lo and ok_hi and isinstance(fl, dict) and isinstance(lo, dict) and isinstance(hi, dict)):
                continue
            fl_n, lo_n, hi_n = str(fl.get('name', '')), str(lo.get('name', '')), str(hi.get('name', ''))
            if fl_n in air or fl_n in hazard or lo_n in unbreakable or hi_n in unbreakable:
                continue
            if lo_n not in air or hi_n not in air:
                chosen = (dx, dz)
                break
        if chosen is None:
            # Narrow mountain peak / ridge fallback (w07 Y=135): all 4 horizontal faces are air -> safely dig a 2x1 step-down 2-3 blocks into mountain core!
            if by >= 68:
                ok_f1, inf_f1, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx, 'y': by - 1, 'z': bz}}, record_step=False)
                ok_f2, inf_f2, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx, 'y': by - 2, 'z': bz}}, record_step=False)
                n_f1 = str(inf_f1.get('name', '')) if (ok_f1 and isinstance(inf_f1, dict)) else ''
                n_f2 = str(inf_f2.get('name', '')) if (ok_f2 and isinstance(inf_f2, dict)) else ''
                if n_f1 and n_f2 and n_f1 not in (air | unbreakable) and n_f2 not in (air | unbreakable):
                    dug_v = 0
                    for drop_i in range(1, 4):
                        ty = by - drop_i
                        ok_below, inf_below, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx, 'y': ty - 1, 'z': bz}}, record_step=False)
                        nb = str(inf_below.get('name', '')) if (ok_below and isinstance(inf_below, dict)) else ''
                        if not nb or nb in (air | hazard):
                            break
                        d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': bx, 'y': ty, 'z': bz}, 'collect': True})
                        await self._refresh_obs(ctx)
                        if not d_ok:
                            break
                        dug_v += 1
                    if dug_v >= 1:
                        return True
            return False

        dx, dz = chosen
        moved_steps = 0
        for step in range(1, max_steps + 1):
            if self._nearest_hostile_dist(ctx) <= 8.0 or float(ctx.obs.get('health', 20)) < 12.0:
                break
            tx, ty, tz = bx + dx * step, by, bz + dz * step
            # Verify solid non-liquid floor & safe neighbors around feet+head before digging.
            ok_fl, fl, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty - 1, 'z': tz}}, record_step=False)
            if not (ok_fl and isinstance(fl, dict)) or str(fl.get('name', '')) in (air | hazard):
                break
            safe = True
            to_dig = []
            for y_off in (1, 0):
                i_ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty + y_off, 'z': tz}}, record_step=False)
                if not (i_ok and isinstance(info, dict)):
                    safe = False
                    break
                bn = str(info.get('name', ''))
                if bn in unbreakable:
                    safe = False
                    break
                if bn not in air:
                    # Check 6 neighbors for water/lava
                    for nx, ny, nz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        n_ok, n_info, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx + nx, 'y': ty + y_off + ny, 'z': tz + nz}}, record_step=False)
                        if n_ok and isinstance(n_info, dict) and str(n_info.get('name', '')) in hazard:
                            safe = False
                            break
                    if not safe:
                        break
                    to_dig.append((tx, ty + y_off, tz))
            if not safe:
                break
            if to_dig and ctx.obs.get('held_item') != pick:
                await self._substep(ctx, 'equip', {'item': pick, 'slot': 'hand'}, record_step=False)
            dug_all = True
            for dpx, dpy, dpz in to_dig:
                d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': dpx, 'y': dpy, 'z': dpz}, 'collect': False})
                if not d_ok:
                    dug_all = False
                    break
            if not dug_all:
                break
            await self._substep(ctx, 'navigate_1321', {'position': {'x': tx, 'y': ty, 'z': tz}, 'allow_partial': True, 'timeout': 2500}, record_step=False)
            await self._refresh_obs(ctx)
            moved_steps += 1
        return moved_steps >= 2

    async def _pickup_valuable_drops(self, ctx, *, max_dist=5.0, targets=VALUABLE_DROP_ITEMS):
        if self._nearest_hostile_dist(ctx) <= 5.5:
            return 0
        pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        drops = []
        for e in _iter_entities(ctx.obs.get('nearby_entities')):
            is_item_ent = (
                e.get('type') in ('item', 'object', 'drop')
                or e.get('name') == 'item'
                or bool(e.get('item') or e.get('item_name'))
            )
            if not is_item_ent:
                continue
            raw_item = str(e.get('item') or e.get('item_name') or e.get('name') or '').removeprefix('minecraft:')
            # mc-agent-api encodes dropped stacks as 'obsidianx7' or 'diamondx1'
            m_cnt = re.match(r'^(.+?)x(\d+)$', raw_item)
            item_name = m_cnt.group(1) if m_cnt else raw_item
            stack_cnt = int(m_cnt.group(2)) if m_cnt else 1
            if targets and item_name not in targets:
                continue
            epos = e.get('position') or e.get('pos')
            d = _dist3d(pos, epos)
            if d <= max_dist and e.get('id') is not None:
                drops.append((d, -stack_cnt, e['id'], epos))
        picked = 0
        for _, _, eid, epos in sorted(drops)[:6]:
            if self._nearest_hostile_dist(ctx) <= 5.5:
                break
            ok, err_r, _ = await self._substep(ctx, 'navigate_1321', {'entity_id': int(eid), 'range': 0.5, 'timeout': 2500}, record_step=False)
            if ok:
                picked += 1
                await self._refresh_obs(ctx)
            elif (
                not ok
                and isinstance(err_r, dict)
                and err_r.get('code') == 'unsafe_route'
                and isinstance(epos, dict)
                and {'x', 'y', 'z'} <= set(epos)
            ):
                # If drop rests in a shallow wet pit (e.g. obsidianx7 at Y=-56..57), approach safe dry rim (range=1.3) to magnet-collect without entering deep water/lava!
                tx, ty, tz = int(math.floor(float(epos['x']))), int(math.floor(float(epos['y']))), int(math.floor(float(epos['z'])))
                rim_y = max(ty, int(math.floor(float(pos.get('y', ty)))) - 1)
                ok_b, b_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': rim_y - 1, 'z': tz}}, record_step=False)
                b_below = str((b_res or {}).get('name') or '').removeprefix('minecraft:') if (ok_b and isinstance(b_res, dict)) else ''
                if b_below not in ('lava', 'flowing_lava'):
                    ok2, _, _ = await self._substep(
                        ctx, 'navigate_1321',
                        {'position': {'x': tx, 'y': rim_y, 'z': tz}, 'range': 1.3, 'allow_partial': True, 'timeout': 2500},
                        record_step=False,
                    )
                    if ok2:
                        picked += 1
                        await self._refresh_obs(ctx)
        return picked

    async def _drop_junk_if_full(self, ctx, *, min_empty_slots=4, max_drops=3):
        inv = ctx.inventory()
        empty = ctx.obs.get('empty_slots')
        if empty is None:
            occupied = sum(max(1, (int(cnt) + 63) // 64) for cnt in inv.values() if int(cnt) > 0)
            empty = max(0, 36 - occupied)
        if int(empty) >= min_empty_slots:
            return 0
        dropped = 0
        # Wave-29C: Trim multi-stack bulk stone (>64) FIRST so a single drop frees 5-6 slots immediately
        # instead of burning max_drops on 1-slot items that bounce off tunnel walls!
        for item in ('cobbled_deepslate', 'cobblestone', 'tuff', 'deepslate', 'dirt', 'andesite', 'diorite', 'granite'):
            if dropped >= max_drops or int(empty) >= min_empty_slots:
                break
            inv_now = ctx.inventory()
            cnt = int(inv_now.get(item, 0))
            if cnt > 64:
                excess = cnt - 64
                ok, _, _ = await self._substep(ctx, 'drop_item', {'item': item, 'count': excess}, record_step=False)
                if ok:
                    dropped += 1
                    empty += max(1, excess // 64)
                    await self._refresh_obs(ctx)
        for item in JUNK_DROP_PRIORITY:
            if dropped >= max_drops or int(empty) >= min_empty_slots:
                break
            inv_now = ctx.inventory()
            cnt = int(inv_now.get(item, 0))
            if cnt <= 0:
                continue
            if item in COVER_BLOCK_ITEMS and item != 'dirt' and (_cover_block_count(inv_now) - cnt) < 16:
                # Wave-28A: Even if this is our ONLY cover block (e.g. cobbled_deepslate: 448 = 7 stacks!),
                # drop excess stacks down to 64 instead of skipping and leaving empty_slots=0!
                if cnt > 64:
                    excess = cnt - 64
                    ok, _, _ = await self._substep(ctx, 'drop_item', {'item': item, 'count': excess}, record_step=False)
                    if ok:
                        dropped += 1
                        empty += max(1, excess // 64)
                        await self._refresh_obs(ctx)
                continue
            ok, _, _ = await self._substep(ctx, 'drop_item', {'item': item, 'all': True}, record_step=False)
            if ok:
                dropped += 1
                empty += max(1, (cnt + 63) // 64)
                await self._refresh_obs(ctx)
        # Wave-28A pass 2: If still full, trim any multi-stack cover blocks (incl. cobblestone) down to 64
        if int(empty) < min_empty_slots and dropped < max_drops:
            for item in ('cobbled_deepslate', 'cobblestone', 'tuff', 'deepslate', 'dirt', 'andesite', 'diorite', 'granite'):
                if dropped >= max_drops or int(empty) >= min_empty_slots:
                    break
                inv_now = ctx.inventory()
                cnt = int(inv_now.get(item, 0))
                if cnt > 64:
                    excess = cnt - 64
                    ok, _, _ = await self._substep(ctx, 'drop_item', {'item': item, 'count': excess}, record_step=False)
                    if ok:
                        dropped += 1
                        empty += max(1, excess // 64)
                        await self._refresh_obs(ctx)
        return dropped

    def _is_under_table_reclaim_threat(self, ctx) -> bool:
        """Strict threat check: ONLY refuse table reclaim when a hostile is actively threatening us (<=5m reachable).

        Never refuse solely due to low HP when safe, and never refuse due to a mob 7-8m behind a wall!
        """
        pos = ctx.obs.get('position')
        if not isinstance(pos, dict):
            return False
        py = float(pos.get('y', 64))
        for ent in _iter_entities(ctx.obs.get('nearby_entities')):
            if ent.get('type') != 'hostile':
                continue
            epos = ent.get('position') or ent.get('pos')
            if epos is None:
                continue
            d3 = _dist3d(pos, epos)
            ey = float(epos['y']) if isinstance(epos, dict) else float(epos[1])
            if d3 <= 3.5 or (d3 <= 5.0 and abs(ey - py) <= 3.5):
                return True
        return False

    def _record_placed_crafting_table(self, pos) -> None:
        if isinstance(pos, dict) and all(k in pos for k in ('x', 'y', 'z')):
            coord = (int(math.floor(float(pos['x']))), int(math.floor(float(pos['y']))), int(math.floor(float(pos['z']))))
        elif isinstance(pos, (list, tuple)) and len(pos) >= 3:
            coord = (int(math.floor(float(pos[0]))), int(math.floor(float(pos[1]))), int(math.floor(float(pos[2]))))
        else:
            return
        tracked = getattr(self, '_placed_crafting_tables', None)
        if tracked is None:
            tracked = []
            self._placed_crafting_tables = tracked
        if coord in tracked:
            tracked.remove(coord)
        tracked.append(coord)
        if len(tracked) > 8:
            del tracked[:-8]

    def _has_tracked_table_nearby(self, ctx, *, max_dist=16.0, max_dy=5.0) -> bool:
        tracked = getattr(self, '_placed_crafting_tables', None) or []
        if not tracked:
            return False
        cur = ctx.obs.get('position')
        if not isinstance(cur, dict):
            return False
        cur_y = float(cur.get('y', 64))
        for tx, ty, tz in tracked:
            if abs(ty - cur_y) <= max_dy and _dist3d(cur, {'x': tx, 'y': ty, 'z': tz}) <= max_dist:
                return True
        return False

    async def _reclaim_nearby_crafting_table(self, ctx, *, max_dist=4.5, max_dy=1.2):
        # Strict no-abandoned-table invariant: ONLY refuse when actively threatened by a close hostile (<=5m).
        # Never refuse due to low HP in a safe cave, and NEVER abandon a table we placed even if pocket >= 1!
        if self._is_under_table_reclaim_threat(ctx):
            return False
        start_ct_count = int(ctx.inventory().get('crafting_table', 0))
        tracked = getattr(self, '_placed_crafting_tables', None)
        if tracked is None:
            tracked = []
            self._placed_crafting_tables = tracked
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        eff_max_dist = float(max_dist)

        has_nearby_tracked = self._has_tracked_table_nearby(ctx, max_dist=eff_max_dist, max_dy=max_dy)
        if start_ct_count > 0 and not has_nearby_tracked:
            return True

        candidates = []
        seen_coords = set()
        for tx, ty, tz in reversed(list(tracked)):
            if abs(ty - cur_y) <= max_dy and _dist3d(cur, {'x': tx, 'y': ty, 'z': tz}) <= eff_max_dist:
                candidates.append({'x': tx, 'y': ty, 'z': tz})
                seen_coords.add((tx, ty, tz))

        if start_ct_count <= 0:
            ok, found, _ = await self._substep(
                ctx, 'find_blocks',
                {'block': 'crafting_table', 'radius': min(64, int(math.ceil(eff_max_dist))), 'limit': 4},
                record_step=False,
            )
            if ok and isinstance(found, list):
                for entry in found:
                    pos = entry.get('position') if isinstance(entry, dict) else None
                    if not isinstance(pos, dict):
                        continue
                    key = (int(pos['x']), int(pos['y']), int(pos['z']))
                    if key in seen_coords:
                        continue
                    if abs(float(pos.get('y', cur_y)) - cur_y) <= max_dy and _dist3d(cur, pos) <= eff_max_dist:
                        candidates.append({'x': key[0], 'y': key[1], 'z': key[2]})
                        seen_coords.add(key)

        if not candidates:
            return start_ct_count > 0

        reclaimed_any = False
        for pos_i in candidates:
            if self._is_under_table_reclaim_threat(ctx):
                return reclaimed_any
            coord_key = (pos_i['x'], pos_i['y'], pos_i['z'])
            before_count = int(ctx.inventory().get('crafting_table', 0))
            target_count = before_count + 1
            cur = ctx.obs.get('position') or cur
            cur_y = float(cur.get('y', cur_y))

            if _dist3d(cur, pos_i) > 2.2:
                if eff_max_dist > 6.0:
                    await self._stepwise_move(ctx, {'x': pos_i['x'], 'z': pos_i['z']}, max_hop=10.0, arrival_dist=2.5)
                else:
                    await self._substep(ctx, 'navigate_1321', {'position': pos_i, 'allow_partial': True, 'timeout': 2500}, record_step=False)
                await self._refresh_obs(ctx)
                if self._is_under_table_reclaim_threat(ctx):
                    return reclaimed_any
            if ctx.obs.get('empty_slots') == 0:
                await self._drop_junk_if_full(ctx, min_empty_slots=1, max_drops=2)
            axe = _has_any(ctx.inventory(), ctx.obs.get('held_item'), AXES)
            if axe and ctx.obs.get('held_item') != axe:
                await self._substep(ctx, 'equip', {'item': axe, 'slot': 'hand'}, record_step=False)
            d_ok, d_res, _ = await self._substep(ctx, 'dig_block', {'position': pos_i, 'collect': True})
            if not d_ok:
                d_code = d_res.get('code') if isinstance(d_res, dict) else None
                already_dug = isinstance(d_res, dict) and bool((d_res.get('details') or {}).get('dug'))
                if d_code == 'nothing_to_dig':
                    if coord_key in tracked:
                        tracked.remove(coord_key)
                    continue
                if already_dug:
                    d_ok = True
                    await asyncio.sleep(0.35)
                elif d_code == 'out_of_reach':
                    await self._substep(ctx, 'navigate_1321', {'position': pos_i, 'allow_partial': True, 'timeout': 4500}, record_step=False)
                    await self._refresh_obs(ctx)
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': pos_i, 'collect': True})
                elif d_code in ('unsafe_route', 'path_not_found', 'timeout', 'route_blocked'):
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': pos_i, 'collect': False})
                    if d_ok:
                        await asyncio.sleep(0.35)
            await self._refresh_obs(ctx)
            if d_ok and int(ctx.inventory().get('crafting_table', 0)) < target_count:
                await self._substep(ctx, 'navigate_1321', {'position': pos_i, 'allow_partial': True, 'timeout': 2500}, record_step=False)
                await self._refresh_obs(ctx)
                if int(ctx.inventory().get('crafting_table', 0)) < target_count:
                    for alt_y in (pos_i['y'] - 1, int(math.floor(cur_y))):
                        if alt_y != pos_i['y']:
                            await self._substep(ctx, 'navigate_1321', {'position': {'x': pos_i['x'], 'y': alt_y, 'z': pos_i['z']}, 'allow_partial': True, 'timeout': 2500}, record_step=False)
                            await self._refresh_obs(ctx)
                            if int(ctx.inventory().get('crafting_table', 0)) >= target_count:
                                break
            if d_ok and int(ctx.inventory().get('crafting_table', 0)) < target_count:
                await self._pickup_valuable_drops(ctx, max_dist=6.5, targets=frozenset(('crafting_table',)))
            if d_ok and int(ctx.inventory().get('crafting_table', 0)) < target_count:
                f_ok, f_found, _ = await self._substep(ctx, 'find_blocks', {'block': 'furnace', 'radius': 4, 'limit': 2}, record_step=False)
                if f_ok and isinstance(f_found, list) and f_found:
                    for fe in f_found:
                        fp = fe.get('position') if isinstance(fe, dict) else None
                        if isinstance(fp, dict) and _dist3d(cur, fp) <= 4.0 and _dist3d(fp, pos_i) <= 3.5:
                            pick = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
                            if pick and ctx.obs.get('held_item') != pick:
                                await self._substep(ctx, 'equip', {'item': pick, 'slot': 'hand'}, record_step=False)
                            await self._substep(ctx, 'dig_block', {'position': {k: int(fp[k]) for k in ('x', 'y', 'z')}, 'collect': True})
                            await self._refresh_obs(ctx)
                            await self._substep(ctx, 'navigate_1321', {'position': pos_i, 'allow_partial': True, 'timeout': 2500}, record_step=False)
                            await self._refresh_obs(ctx)
                            break
            if int(ctx.inventory().get('crafting_table', 0)) < target_count:
                await self._pickup_valuable_drops(ctx, max_dist=5.5, targets=frozenset(('crafting_table',)))
            if int(ctx.inventory().get('crafting_table', 0)) < target_count:
                await self._drop_junk_if_full(ctx, min_empty_slots=1, max_drops=2)
                await self._substep(ctx, 'navigate_1321', {'position': pos_i, 'range': 0.8, 'timeout': 2500}, record_step=False)
                await self._refresh_obs(ctx)
                if int(ctx.inventory().get('crafting_table', 0)) < target_count:
                    await self._pickup_valuable_drops(ctx, max_dist=5.5, targets=frozenset(('crafting_table',)))
                    await self._refresh_obs(ctx)
            if d_ok or int(ctx.inventory().get('crafting_table', 0)) >= target_count:
                if coord_key in tracked:
                    tracked.remove(coord_key)
                if int(ctx.inventory().get('crafting_table', 0)) >= target_count:
                    reclaimed_any = True
            if start_ct_count <= 0 and int(ctx.inventory().get('crafting_table', 0)) > 0 and not self._has_tracked_table_nearby(ctx, max_dist=eff_max_dist, max_dy=max_dy):
                return True
        return reclaimed_any or int(ctx.inventory().get('crafting_table', 0)) > start_ct_count

    async def _mine_reach_coal_opportunistic(self, ctx, *, max_dist=5.0, max_dy=2.5, max_blocks=4, target_coal=12):
        """Mine ONLY arm's-reach exposed coal_ore/deepslate_coal_ore (<=5m) and pick up drops; ignore distant coal."""
        inv = ctx.inventory()
        if int(inv.get('coal', 0)) + int(inv.get('charcoal', 0)) >= target_coal:
            return 0
        if self._is_under_table_reclaim_threat(ctx):
            return 0
        if bool(ctx.obs.get('in_water') or ctx.obs.get('submerged') or ctx.obs.get('in_lava')):
            return 0
        pick = _has_any(inv, ctx.obs.get('held_item'), PICKAXES)
        if not pick:
            return 0
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        rad = max(2, min(6, int(math.ceil(max_dist))))
        cands = []
        seen = set()
        for bname in ('coal_ore', 'deepslate_coal_ore'):
            ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': bname, 'radius': rad, 'limit': 6}, record_step=False)
            if not (ok and isinstance(found, list)):
                continue
            for entry in found:
                pos = entry.get('position') if isinstance(entry, dict) else None
                if not isinstance(pos, dict):
                    continue
                d3 = _dist3d(cur, pos)
                if d3 > float(max_dist) or abs(float(pos.get('y', cur_y)) - cur_y) > float(max_dy):
                    continue
                key = (int(pos['x']), int(pos['y']), int(pos['z']))
                if key in seen:
                    continue
                seen.add(key)
                cands.append((d3, {'x': key[0], 'y': key[1], 'z': key[2]}))
        if not cands:
            return 0
        cands.sort(key=lambda item: item[0])
        mined = 0
        for _, pos_i in cands:
            if mined >= max_blocks:
                break
            inv_now = ctx.inventory()
            if int(inv_now.get('coal', 0)) + int(inv_now.get('charcoal', 0)) >= target_coal:
                break
            if self._is_under_table_reclaim_threat(ctx):
                break
            pick_now = _has_any(inv_now, ctx.obs.get('held_item'), PICKAXES)
            if not pick_now:
                break
            # Liquid safety guard: NEVER dig coal_ore touching water/lava on top or any side!
            haz_liq = {'water', 'lava', 'flowing_water', 'flowing_lava'}
            liq_unsafe = False
            px_c, py_c, pz_c = pos_i['x'], pos_i['y'], pos_i['z']
            sc = getattr(self, '_section_cache', None)
            for dx, dy, dz in ((0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = px_c + dx, py_c + dy, pz_c + dz
                nb = await sc.block_at(nx, ny, nz) if sc is not None else None
                if nb is None:
                    ok_nb, info_nb, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': nx, 'y': ny, 'z': nz}}, record_step=False)
                    nb = str(info_nb.get('name', '')) if (ok_nb and isinstance(info_nb, dict)) else ''
                if nb in haz_liq:
                    liq_unsafe = True
                    break
            if liq_unsafe:
                continue
            if ctx.obs.get('held_item') != pick_now:
                await self._substep(ctx, 'equip', {'item': pick_now, 'slot': 'hand'}, record_step=False)
            d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': pos_i, 'collect': True, 'tool': pick_now}, record_step=False)
            await self._refresh_obs(ctx)
            if d_ok:
                mined += 1
        if mined > 0 and not self._is_under_table_reclaim_threat(ctx):
            await self._pickup_valuable_drops(ctx, max_dist=5.5, targets=frozenset(('coal',)))
            await self._refresh_obs(ctx)
        return mined

    async def _collect_dry_ore(self, ctx, block_names, radius, remaining_fn, *, surface=False):
        if remaining_fn() <= 0:
            return 0
        need_stone_plus = any(('iron' in b or 'diamond' in b or 'gold' in b or 'redstone' in b) for b in block_names)
        req_picks = PICKAXES[:4] if need_stone_plus else PICKAXES
        pick = _has_any(ctx.inventory(), ctx.obs.get('held_item'), req_picks)
        if not pick:
            return 0
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        hazard = {'water', 'lava', 'flowing_water', 'flowing_lava'}
        mined = 0
        fail_streak = 0
        for bname in block_names:
            if remaining_fn() <= 0 or self._nearest_hostile_dist(ctx) <= 8.0 or float(ctx.obs.get('health', 20)) < 12.0:
                break
            ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': bname, 'radius': radius, 'limit': 12}, record_step=False)
            if not (ok and isinstance(found, list)):
                continue
            for entry in found:
                if remaining_fn() <= 0 or mined >= 10 or self._nearest_hostile_dist(ctx) <= 8.0 or float(ctx.obs.get('health', 20)) < 12.0:
                    break
                # Refresh current pickaxe every iteration so broken pickaxe never bare-hands ore!
                pick = _has_any(ctx.inventory(), ctx.obs.get('held_item'), req_picks)
                if not pick and _stone_material_count(ctx.inventory()) >= 3:
                    if int(ctx.inventory().get('stick', 0)) < 2:
                        await self._ensure_planks(ctx, 2)
                        if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                            await self._safe_craft(ctx, 'stick', 4)
                    if int(ctx.inventory().get('stick', 0)) >= 2:
                        c_ok, _ = await self._safe_craft(ctx, 'stone_pickaxe', 1)
                        await self._refresh_obs(ctx)
                        await self._reclaim_nearby_crafting_table(ctx)
                        if c_ok:
                            pick = _has_any(ctx.inventory(), ctx.obs.get('held_item'), req_picks)
                if not pick:
                    break
                pos = entry.get('position') if isinstance(entry, dict) else None
                if not isinstance(pos, dict):
                    continue
                px, py, pz = int(pos['x']), int(pos['y']), int(pos['z'])
                if surface and not (cur_y - 6.0 <= py <= cur_y + 10.0):
                    continue
                if (entry.get('properties') or {}).get('waterlogged') in (True, 'true'):
                    continue
                safe = True
                for dx, dy, dz in ((0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)):
                    i_ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': px + dx, 'y': py + dy, 'z': pz + dz}}, record_step=False)
                    if i_ok and isinstance(info, dict) and str(info.get('name', '')) in hazard:
                        safe = False
                        break
                if not safe:
                    continue
                if ctx.obs.get('held_item') != pick:
                    await self._substep(ctx, 'equip', {'item': pick, 'slot': 'hand'}, record_step=False)
                d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': px, 'y': py, 'z': pz}, 'collect': True})
                await self._refresh_obs(ctx)
                if d_ok:
                    mined += 1
                    fail_streak = 0
                else:
                    fail_streak += 1
                    if fail_streak >= 2:
                        break
        if mined > 0:
            await self._pickup_valuable_drops(ctx, max_dist=5.0, targets=frozenset(('coal', 'raw_iron', 'diamond')))
        return mined

    async def _maintain_and_place_torch(self, ctx, *, min_spacing=9, place_pos=None):
        inv = ctx.inventory()
        # Craft 4 torches in 2x2 inventory grid while preserving pickaxe sticks (>=5 sticks if <2 iron_pickaxe and <4 planks).
        wood_left = _count_matching(inv, PLANK_TYPES) + _count_matching(inv, WOOD_LOGS) * 4
        need_dpick_sticks = not _has_equipped_or_inv(ctx.obs, inv, 'diamond_pickaxe') and wood_left < 4
        min_sticks_for_torch = 5 if (_count_item_owned(ctx.obs, inv, 'iron_pickaxe') < 2 and wood_left < 4) else (4 if need_dpick_sticks else 3)
        if int(inv.get('torch', 0)) < 4 and int(inv.get('coal', 0)) >= 2 and int(inv.get('stick', 0)) >= min_sticks_for_torch:
            await self._substep(ctx, 'craft', {'item': 'torch', 'count': 4})
            await self._refresh_obs(ctx)
            inv = ctx.inventory()
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = int(math.floor(float(cur.get('y', 64))))
        if int(inv.get('torch', 0)) <= 0 or cur_y >= 56 or self._nearest_hostile_dist(ctx) <= 6.0:
            return False
        for tname in ('torch', 'wall_torch'):
            ok_t, found_t, _ = await self._substep(ctx, 'find_blocks', {'block': tname, 'radius': min_spacing, 'limit': 1}, record_step=False)
            if ok_t and isinstance(found_t, list) and found_t:
                return False
        if place_pos is not None:
            candidates = [place_pos]
        else:
            px, py, pz = int(math.floor(float(cur['x']))), cur_y, int(math.floor(float(cur['z'])))
            # Try adjacent cells at feet Y or previous stair step at Y+1 (never bot's own occupied cell).
            candidates = [
                (px - 1, py, pz), (px + 1, py, pz), (px, py, pz - 1), (px, py, pz + 1),
                (px - 1, py + 1, pz), (px + 1, py + 1, pz), (px, py + 1, pz - 1), (px, py + 1, pz + 1),
            ]
        for tx, ty, tz in candidates:
            ok_air, info_air, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty, 'z': tz}}, record_step=False)
            if not (ok_air and isinstance(info_air, dict) and str(info_air.get('name', '')) in ('air', 'cave_air', 'void_air')):
                continue
            ok_floor, info_floor, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty - 1, 'z': tz}}, record_step=False)
            if not (ok_floor and isinstance(info_floor, dict) and str(info_floor.get('name', '')) not in ('air', 'cave_air', 'void_air', 'water', 'lava', 'flowing_water', 'flowing_lava')):
                continue
            if int(ctx.inventory().get('torch', 0)) <= 0:
                return False
            p_ok, p_res, _ = await self._substep(ctx, 'place_block', {
                'item': 'torch',
                'reference_position': {'x': tx, 'y': ty - 1, 'z': tz},
                'face': 'up',
            })
            if p_ok:
                await self._refresh_obs(ctx)
                return True
            p_msg = str((p_res or {}).get('message', '') if isinstance(p_res, dict) else '').lower()
            if 'still torch' in p_msg or 'still wall_torch' in p_msg:
                await self._refresh_obs(ctx)
                return True
            if isinstance(p_res, dict) and p_res.get('code') == 'missing_item':
                return False
        return False

    async def _ensure_cover_blocks(self, ctx, *, min_blocks=COVER_BLOCK_RESERVE, min_stone=0):
        """Ensure enough solid cover blocks (and optional real stone for spare stone_pickaxe) so mining never fails with no_building_blocks."""
        def _ready():
            return _cover_block_count(ctx.inventory()) >= min_blocks and _stone_material_count(ctx.inventory()) >= min_stone

        if _ready():
            return True
        if self._nearest_hostile_dist(ctx) <= 5.0 or float(ctx.obs.get('health', 20)) < 8.0:
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        px = int(math.floor(float(cur['x'])))
        py = int(math.floor(float(cur.get('y', 64))))
        pz = int(math.floor(float(cur['z'])))
        pick = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
        hazards = {'water', 'lava', 'flowing_water', 'flowing_lava'}
        diggable = {'dirt', 'grass_block'}
        if pick:
            diggable |= {'stone', 'cobblestone', 'deepslate', 'cobbled_deepslate', 'andesite', 'granite', 'diorite', 'tuff'}

        async def _is_safe_cover_target(bx, by, bz):
            if (bx, by, bz) == (px, py - 1, pz):
                return False
            for nx, ny, nz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                i_ok, n_info, _ = await self._substep(
                    ctx, 'inspect_block', {'position': {'x': bx + nx, 'y': by + ny, 'z': bz + nz}}, record_step=False,
                )
                if i_ok and isinstance(n_info, dict) and str(n_info.get('name', '')) in hazards:
                    return False
            return True

        no_gain_streak = 0
        fail_streak = 0
        total_fails = 0
        cover_deadline = time.monotonic() + 25.0
        max_digs = max(24, int(min_blocks) + 4)

        def _cover_stop():
            return (
                _ready()
                or dug >= max_digs
                or no_gain_streak >= 3
                or fail_streak >= 4
                or total_fails >= 8
                or time.monotonic() >= cover_deadline
            )

        async def _dig_cover_pos(bx, by, bz, block_name, *, adjacent=False):
            nonlocal no_gain_streak, fail_streak, total_fails
            inv_now = ctx.inventory()
            held_now = ctx.obs.get('held_item')
            # Wave-41 (W41-3): Prefer stone_pickaxe (or spare iron_pickaxe when >=2) over slow wooden_pickaxe!
            pick_order = (
                ('iron_pickaxe', 'stone_pickaxe', 'wooden_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe')
                if int(inv_now.get('iron_pickaxe', 0)) >= 2
                else ('stone_pickaxe', 'wooden_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe')
            )
            cur_pick = next(
                (p for p in pick_order if int(inv_now.get(p, 0)) > 0 or held_now == p),
                None,
            )
            if block_name in ('dirt', 'grass_block'):
                dig_tool = 'hand'
            else:
                if not cur_pick:
                    return False
                dig_tool = cur_pick
                if held_now != cur_pick:
                    await self._substep(ctx, 'equip', {'item': cur_pick, 'slot': 'hand'}, record_step=False)
            before_cov = _cover_block_count(ctx.inventory())
            pos_d = {'x': bx, 'y': by, 'z': bz}
            # Only use collect=False on immediately adjacent (dist<=2) blocks; distant blocks MUST use collect=True
            # so drops are actually picked up instead of abandoned 6-10 blocks away!
            use_col = not adjacent
            d_ok, d_res, _ = await self._substep(ctx, 'dig_block', {'position': pos_d, 'collect': use_col, 'tool': dig_tool})
            if not d_ok:
                d_code = d_res.get('code') if isinstance(d_res, dict) else None
                already_dug = isinstance(d_res, dict) and bool((d_res.get('details') or {}).get('dug'))
                if already_dug:
                    d_ok = True
                    await asyncio.sleep(0.2)
                elif adjacent and use_col and d_code in ('unsafe_route', 'path_not_found', 'timeout', 'route_blocked'):
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': pos_d, 'collect': False, 'tool': dig_tool})
                    if d_ok:
                        await asyncio.sleep(0.2)
                else:
                    fail_streak += 1
                    total_fails += 1
                    return False
            elif adjacent:
                await asyncio.sleep(0.15)
            await self._refresh_obs(ctx)
            if _cover_block_count(ctx.inventory()) > before_cov:
                no_gain_streak = 0
                fail_streak = 0
            elif d_ok:
                no_gain_streak += 1
                fail_streak = 0
            return d_ok

        dug = 0
        tried = set()
        stone_sources = ('stone', 'cobblestone', 'deepslate', 'cobbled_deepslate')

        # 0) Fast /get_section cover lookup (<5ms for 6-block radius instead of 100+ sequential /get_block calls!)
        section_cache = getattr(self, '_section_cache', None)
        if section_cache is not None:
            sec_targets = await section_cache.find_safe_cover_targets(
                px, py, pz, diggable,
                stone_only=(_stone_material_count(ctx.inventory()) < min_stone),
                radius=6,
                max_results=max(24, int(min_blocks) * 2),
            )
            if sec_targets is not None:
                for bx, by, bz, bname, is_adj in sec_targets:
                    if _cover_stop():
                        break
                    if self._nearest_hostile_dist(ctx) <= 5.0:
                        break
                    if (bx, by, bz) in tried:
                        continue
                    if _stone_material_count(ctx.inventory()) < min_stone and bname not in stone_sources:
                        continue
                    tried.add((bx, by, bz))
                    if await _dig_cover_pos(bx, by, bz, bname, adjacent=is_adj):
                        dug += 1
                if _cover_stop():
                    return _ready()

        # 1) Immediate safe wall + adjacent floor (dy=-1, never directly under feet!) + overhead rock.
        adj_offsets = []
        for dist in (1, 2):
            for dy in (0, 1, -1):
                for dx, dz in ((dist, 0), (-dist, 0), (0, dist), (0, -dist)):
                    adj_offsets.append((px + dx, py + dy, pz + dz, True))
        for dx, dz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            adj_offsets.append((px + dx, py - 1, pz + dz, True))
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            adj_offsets.append((px + dx, py + 2, pz + dz, True))
        for bx, by, bz, is_adj in adj_offsets:
            if _cover_stop():
                break
            if self._nearest_hostile_dist(ctx) <= 5.0:
                break
            if (bx, by, bz) in tried:
                continue
            tried.add((bx, by, bz))
            i_ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx, 'y': by, 'z': bz}}, record_step=False)
            bname = str(info.get('name', '')) if (i_ok and isinstance(info, dict)) else ''
            if bname not in diggable or (_stone_material_count(ctx.inventory()) < min_stone and bname not in stone_sources):
                continue
            if not await _is_safe_cover_target(bx, by, bz):
                continue
            if await _dig_cover_pos(bx, by, bz, bname, adjacent=is_adj):
                dug += 1

        # 2) If still short, scan nearby dry solid blocks within radius 10 (always collect=True for distant blocks!).
        if not _cover_stop() and self._nearest_hostile_dist(ctx) > 5.0:
            search_blocks = ('stone', 'deepslate', 'cobblestone', 'cobbled_deepslate', 'dirt', 'andesite', 'granite', 'diorite', 'tuff') if pick else ('dirt', 'grass_block')
            for blk in search_blocks:
                if _stone_material_count(ctx.inventory()) < min_stone and blk not in stone_sources:
                    continue
                if _cover_stop():
                    break
                f_ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': blk, 'radius': 10, 'limit': 24}, record_step=False)
                if not (f_ok and isinstance(found, list) and found):
                    continue
                for entry in found:
                    if _cover_stop():
                        break
                    pos = entry.get('position') if isinstance(entry, dict) else None
                    if not isinstance(pos, dict):
                        continue
                    bx, by, bz = int(pos['x']), int(pos['y']), int(pos['z'])
                    if (bx, by, bz) in tried or not (py - 1 <= by <= py + 3):
                        continue
                    tried.add((bx, by, bz))
                    if not await _is_safe_cover_target(bx, by, bz):
                        continue
                    if await _dig_cover_pos(bx, by, bz, blk, adjacent=False):
                        dug += 1

        return _ready()

    async def _ensure_crafting_table(self, ctx, *, force_local=False):
        if not force_local:
            cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
            cur_y = float(cur.get('y', 64))
            has_pocket = int(ctx.inventory().get('crafting_table', 0)) > 0
            # Wave-39B: When carrying a pocket crafting_table, NEVER trust a potentially walled-off table 5-12m away;
            # only reuse one immediately next to feet (<=2.8m, dy<=1.2), otherwise place our pocket table right here!
            max_horiz = 2.8 if has_pocket else 10.0
            max_dy_tbl = 1.2 if has_pocket else 2.5
            ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': 'crafting_table', 'radius': 12, 'limit': 4}, record_step=False)
            if ok and isinstance(found, list):
                for entry in found:
                    pos = entry.get('position') if isinstance(entry, dict) else None
                    if isinstance(pos, dict) and abs(float(pos.get('y', cur_y)) - cur_y) <= max_dy_tbl and _dist3d(cur, pos) <= max_horiz:
                        return True
        if int(ctx.inventory().get('crafting_table', 0)) <= 0:
            await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) < 4:
                # Try reclaiming an abandoned nearby crafting_table into our pocket before giving up!
                if not await self._reclaim_nearby_crafting_table(ctx, max_dist=14.0, max_dy=4.0):
                    return False
                await self._refresh_obs(ctx)
            if int(ctx.inventory().get('crafting_table', 0)) <= 0:
                if _count_matching(ctx.inventory(), PLANK_TYPES) < 4:
                    return False
                c_ok, _, _ = await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                if not c_ok:
                    return False
        p_ok, _ = await self._place_station_nearby(ctx, 'crafting_table')
        return p_ok

    async def _carve_alcove_and_place(self, ctx, item):
        """Carve a liquid-checked 1x2 side-wall alcove next to feet in a 1-wide tunnel and place crafting_table/furnace."""
        cur = ctx.obs.get('position') or {'x': 0, 'y': 16, 'z': 0}
        px = int(math.floor(float(cur['x'])))
        py = int(math.floor(float(cur.get('y', 16))))
        pz = int(math.floor(float(cur['z'])))
        air_blocks = {
            'air', 'cave_air', 'void_air', 'short_grass', 'tall_grass', 'fern', 'snow',
            'snow_layer', 'torch', 'wall_torch', 'glow_lichen', 'vine', 'cave_vines',
            'cave_vines_plant', 'leaf_litter', 'pink_petals', 'dead_bush', 'moss_carpet',
        }
        hazards = {'water', 'lava', 'flowing_water', 'flowing_lava'}
        unbreakable = hazards | {'bedrock', 'crafting_table', 'furnace', 'chest', 'barrel'}
        pick = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)

        # Try dist=1 and dist=2 cardinal offsets, plus +1/-1 stair-step elevations; build a floor shelf if floor is air (fixes world-08!).
        cand_offsets = (
            (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1),
            (2, 0, 0), (-2, 0, 0), (0, 0, 2), (0, 0, -2),
            (1, 1, 0), (-1, 1, 0), (0, 1, 1), (0, 1, -1),
            (1, -1, 0), (-1, -1, 0), (0, -1, 1), (0, -1, -1),
        )
        cover_item = _best_item(ctx.inventory(), COVER_BLOCK_ITEMS)
        soft_blocks = {'dirt', 'grass_block', 'sand', 'gravel', 'podzol', 'coarse_dirt', 'snow_block', 'clay', 'vine', 'azalea', 'flowering_azalea', 'moss_block', 'moss_carpet', 'bamboo', 'sweet_berry_bush'}
        def _is_hand_clearable(bname: str) -> bool:
            return bname in soft_blocks or bname.endswith('_leaves') or bname.endswith('_sapling')
        # Pass 1: already-empty air cells (e.g. open tunnel behind feet) so crafting_table/furnace places instantly
        # even when pickaxe just broke (pick is None)! Pass 2: carve solid walls only when pickaxe or soft blocks exist.
        for open_only in (True, False):
            for dx, dy, dz in cand_offsets:
                tx, ty, tz = px + dx, py + dy, pz + dz
                ok_lo, info_lo, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty, 'z': tz}}, record_step=False)
                ok_hi, info_hi, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty + 1, 'z': tz}}, record_step=False)
                if not (ok_lo and isinstance(info_lo, dict) and ok_hi and isinstance(info_hi, dict)):
                    continue
                lo_name = str(info_lo.get('name', ''))
                hi_name = str(info_hi.get('name', ''))
                if lo_name in unbreakable or hi_name in unbreakable:
                    continue
                to_dig = []
                if hi_name not in air_blocks:
                    to_dig.append((tx, ty + 1, tz, hi_name))
                if lo_name not in air_blocks:
                    to_dig.append((tx, ty, tz, lo_name))
                # Wave-38B (world-03 no_support in 1-wide staircase when pickaxe broke):
                # placing a 1x1 crafting_table/furnace into an already-open air cell only needs lo_name in air_blocks!
                if open_only:
                    if lo_name not in air_blocks:
                        continue
                    to_dig = []
                if (not open_only) and (not to_dig):
                    continue
                if to_dig and (not pick) and any(not _is_hand_clearable(bn) for _, _, _, bn in to_dig):
                    continue

                # Check floor directly underneath; if floor is air (e.g. 1-wide staircase step with 0 pickaxes),
                # build a shelf if possible OR attach crafting_table/furnace directly to ANY solid wall/ceiling face!
                place_ref = {'x': tx, 'y': ty - 1, 'z': tz}
                place_face = 'up'
                ok_fl, info_fl, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty - 1, 'z': tz}}, record_step=False)
                fl_name = str(info_fl.get('name', '')) if (ok_fl and isinstance(info_fl, dict)) else ''
                if fl_name in hazards:
                    continue
                need_alt_face = (not fl_name) or (fl_name in air_blocks)
                if need_alt_face and cover_item:
                    ok_fl2, info_fl2, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': tx, 'y': ty - 2, 'z': tz}}, record_step=False)
                    fl2_name = str(info_fl2.get('name', '')) if ok_fl2 and isinstance(info_fl2, dict) else ''
                    placed_shelf = False
                    if fl2_name and fl2_name not in air_blocks and fl2_name not in hazards:
                        sh_ok, _, _ = await self._substep(ctx, 'place_block', {
                            'item': cover_item, 'reference_position': {'x': tx, 'y': ty - 2, 'z': tz}, 'face': 'up',
                        }, record_step=False)
                        placed_shelf = bool(sh_ok)
                    if not placed_shelf and dy == 0 and abs(dx) + abs(dz) == 1:
                        face_map = {(1, 0): 'east', (-1, 0): 'west', (0, 1): 'south', (0, -1): 'north'}
                        sh_ok, _, _ = await self._substep(ctx, 'place_block', {
                            'item': cover_item, 'reference_position': {'x': px, 'y': py - 1, 'z': pz}, 'face': face_map[(dx, dz)],
                        }, record_step=False)
                        placed_shelf = bool(sh_ok)
                    if placed_shelf:
                        need_alt_face = False
                if need_alt_face:
                    # Wave-39B: crafting_table/furnace attach to ANY solid neighbor wall or ceiling face (0 pickaxes / 0 floor needed!)
                    alt_found = None
                    for rdx, rdy, rdz, rface in (
                        (1, 0, 0, 'west'), (-1, 0, 0, 'east'),
                        (0, 0, 1, 'north'), (0, 0, -1, 'south'),
                        (0, 1, 0, 'down'),
                    ):
                        rx, ry, rz = tx + rdx, ty + rdy, tz + rdz
                        if (rx, ry, rz) == (px, py, pz) or (rx, ry, rz) == (px, py + 1, pz):
                            continue
                        ok_r, info_r, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': rx, 'y': ry, 'z': rz}}, record_step=False)
                        rn = str(info_r.get('name', '')) if (ok_r and isinstance(info_r, dict)) else ''
                        if rn and rn not in air_blocks and rn not in hazards:
                            alt_found = ({'x': rx, 'y': ry, 'z': rz}, rface)
                            break
                    if alt_found is None:
                        continue
                    place_ref, place_face = alt_found

                # Liquid check on neighbors of any block we will dig.
                safe = True
                for bx, by, bz, _ in to_dig:
                    for nx, ny, nz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        i_ok, n_info, _ = await self._substep(
                            ctx, 'inspect_block', {'position': {'x': bx + nx, 'y': by + ny, 'z': bz + nz}}, record_step=False,
                        )
                        if i_ok and isinstance(n_info, dict) and str(n_info.get('name', '')) in hazards:
                            safe = False
                            break
                    if not safe:
                        break
                if not safe:
                    continue

                if to_dig and pick and ctx.obs.get('held_item') != pick:
                    await self._substep(ctx, 'equip', {'item': pick, 'slot': 'hand'}, record_step=False)
                dug_ok = True
                for bx, by, bz, _ in to_dig:
                    d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': bx, 'y': by, 'z': bz}, 'collect': False})
                    if not d_ok:
                        dug_ok = False
                        break
                if not dug_ok:
                    continue

                p_ok, _, _ = await self._substep(ctx, 'place_block', {
                    'item': item,
                    'reference_position': place_ref,
                    'face': place_face,
                })
                if not p_ok and place_face == 'up':
                    for rdx, rdy, rdz, rface in ((1, 0, 0, 'west'), (-1, 0, 0, 'east'), (0, 0, 1, 'north'), (0, 0, -1, 'south'), (0, 1, 0, 'down')):
                        rx, ry, rz = tx + rdx, ty + rdy, tz + rdz
                        if (rx, ry, rz) in ((px, py, pz), (px, py + 1, pz)):
                            continue
                        ok_r2, info_r2, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': rx, 'y': ry, 'z': rz}}, record_step=False)
                        rn2 = str(info_r2.get('name', '')) if (ok_r2 and isinstance(info_r2, dict)) else ''
                        if rn2 and rn2 not in air_blocks and rn2 not in hazards:
                            p_ok, _, _ = await self._substep(ctx, 'place_block', {
                                'item': item, 'reference_position': {'x': rx, 'y': ry, 'z': rz}, 'face': rface,
                            })
                            if p_ok:
                                break
                if p_ok:
                    await self._refresh_obs(ctx)
                    return True, {'position': {'x': tx, 'y': ty, 'z': tz}, 'alcove': True}
        return False, {'code': 'no_support', 'message': 'could not carve alcove or place station'}

    async def _place_station_nearby(self, ctx, item):
        p_ok, p_res, _ = await self._substep(ctx, 'place_nearby', {'item': item})
        if not p_ok and isinstance(p_res, dict) and p_res.get('code') in (
            'no_support', 'place_failed', 'unsafe_route',
            'path_not_found', 'timeout', 'stalled', 'route_blocked', 'out_of_reach', 'goal_not_reached',
        ):
            cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
            cur_y = float(cur.get('y', 64))
            # Underground in 1-wide tunnels, immediately carve a 1x2 side-wall alcove instead of futile pathing!
            if cur_y < 52.0:
                a_ok, a_res = await self._carve_alcove_and_place(ctx, item)
                if a_ok:
                    if item == 'crafting_table' and isinstance(a_res, dict):
                        self._record_placed_crafting_table(a_res.get('position') or a_res.get('pos'))
                    return True, a_res
            for dx, dz in ((2, 0), (0, 2), (-2, 0), (0, -2), (4, 0)):
                await self._substep(ctx, 'navigate_1321', {
                    'position': {'x': int(round(float(cur['x']) + dx)), 'z': int(round(float(cur['z']) + dz))},
                    'allow_partial': True, 'timeout': 3500,
                }, record_step=False)
                await self._refresh_obs(ctx)
                p_ok, p_res, _ = await self._substep(ctx, 'place_nearby', {'item': item})
                if p_ok:
                    break
            if not p_ok:
                a_ok, a_res = await self._carve_alcove_and_place(ctx, item)
                if a_ok:
                    if item == 'crafting_table' and isinstance(a_res, dict):
                        self._record_placed_crafting_table(a_res.get('position') or a_res.get('pos'))
                    return True, a_res
        if p_ok:
            if item == 'crafting_table':
                placed_pos = (p_res.get('position') or p_res.get('pos')) if isinstance(p_res, dict) else None
                if placed_pos is not None:
                    self._record_placed_crafting_table(placed_pos)
                else:
                    ok_fb, found_fb, _ = await self._substep(ctx, 'find_blocks', {'block': 'crafting_table', 'radius': 5, 'limit': 1}, record_step=False)
                    if ok_fb and isinstance(found_fb, list) and found_fb and isinstance(found_fb[0], dict):
                        self._record_placed_crafting_table(found_fb[0].get('position') or found_fb[0].get('pos'))
            await self._refresh_obs(ctx)
        return p_ok, p_res

    async def _safe_craft(self, ctx, item, count=1):
        # Wave-40 (P1-1): For any 3x3 recipe, ensure a crafting_table is placed/crafted upfront when we have table or wood,
        # eliminating the wasted need_crafting_table failure on Turn 1 across every world!
        if item not in BASIC_2X2_ITEMS:
            inv_sc = ctx.inventory()
            has_wood_for_tbl = (_count_matching(inv_sc, PLANK_TYPES) + _count_matching(inv_sc, WOOD_LOGS) * 4) >= 4
            if int(inv_sc.get('crafting_table', 0)) > 0 or has_wood_for_tbl:
                await self._ensure_crafting_table(ctx)
        ok, res, _ = await self._substep(ctx, 'craft', {'item': item, 'count': count})
        if ok:
            return True, res
        code = res.get('code') if isinstance(res, dict) else None
        table_errors = (
            'need_crafting_table', 'path_not_found', 'unsafe_route',
            'stalled', 'timeout', 'no_window', 'out_of_reach', 'goal_not_reached',
        )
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
        best_food = _best_item(ctx.inventory(), READY_FOODS)
        if not best_food and (food <= 6 or force_if_hungry):
            best_food = _best_item(ctx.inventory(), SAFE_EMERGENCY_RAW_MEATS + ('potato',))
        if not best_food:
            return False
        ok, _, _ = await self._substep(ctx, 'use_item', {'item': best_food})
        if ok:
            await self._refresh_obs(ctx)
        return ok

    async def _safe_auto_eat(self, ctx, *, in_combat=False):
        """Safe out-of-combat auto-eat guard: NEVER eats mid-combat or when nearest_hostile <= 6.0."""
        if in_combat or self._nearest_hostile_dist(ctx) <= 6.0:
            return False
        health = float(ctx.obs.get('health', 20))
        food = float(ctx.obs.get('food', 20))
        if not (food <= 14 or (health < 16 and food < 20)):
            return False
        inv = ctx.inventory()
        if not _best_item(inv, READY_FOODS) and (int(inv.get('hay_block', 0)) > 0 or int(inv.get('wheat', 0)) >= 3):
            await self._craft_bread_from_hay_and_wheat(ctx)
            inv = ctx.inventory()
        chosen = _best_item(inv, READY_FOODS)
        if not chosen and food <= 6:
            # Emergency starving fallback only; strictly excludes rotten_flesh and raw chicken.
            chosen = _best_item(inv, SAFE_EMERGENCY_RAW_MEATS)
        if not chosen:
            return False
        ok, _, _ = await self._substep(ctx, 'use_item', {'item': chosen})
        if ok:
            await self._refresh_obs(ctx)
        return ok

    async def _find_dry_bank_beside(self, ctx, target_pos):
        """Return a dry solid shoreline stand tile adjacent to liquid target_pos so navigate avoids deep water."""
        wx, wy, wz = int(target_pos['x']), int(target_pos['y']), int(target_pos['z'])
        cur = ctx.obs.get('position') or {'x': wx, 'y': wy, 'z': wz}
        section_cache = getattr(self, '_section_cache', None)
        if section_cache is not None:
            cached_bank = await section_cache.find_dry_bank_beside(wx, wy, wz, cur)
            if cached_bank is not None:
                return cached_bank
        non_solid = {'air', 'cave_air', 'void_air', 'water', 'flowing_water', 'lava', 'flowing_lava', 'short_grass', 'tall_grass', 'seagrass', 'tall_seagrass', 'kelp', 'kelp_plant', 'unknown'}
        air_like = {'air', 'cave_air', 'void_air', 'short_grass', 'snow'}
        banks = []
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
            for dy in (0, 1):
                fx, fy, fz = wx + dx, wy + dy, wz + dz
                ok_f, res_f, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': fx, 'y': fy, 'z': fz}}, record_step=False)
                fname = str((res_f or {}).get('name') or '').removeprefix('minecraft:') if (ok_f and isinstance(res_f, dict)) else ''
                if not fname or fname in non_solid:
                    continue
                ok_a, res_a, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': fx, 'y': fy + 1, 'z': fz}}, record_step=False)
                aname = str((res_a or {}).get('name') or '').removeprefix('minecraft:') if (ok_a and isinstance(res_a, dict)) else ''
                if aname not in air_like:
                    continue
                stand = {'x': fx, 'y': fy + 1, 'z': fz}
                banks.append((_dist3d(cur, stand), stand))
        if banks:
            banks.sort(key=lambda x: x[0])
            return banks[0][1]
        return None

    async def _approach_liquid_safely(self, ctx, target_pos, *, max_reach=2.85, approach_range=2.2):
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        tgt_y = float(target_pos.get('y', cur_y))
        if _dist3d(cur, target_pos) <= max_reach:
            return True
        # Underground & hillside staircase safety (fixes w01 Y=48->11.8 drop, Y=37 cave detour, AND w02 Y=61->49.9 staircase backtrack!):
        # Below sea level Y=63 (unless right beside sea-level water Y>=62 within 8m), never run long 2D XZ pathfinding through hills!
        start_dist = _dist3d(cur, target_pos)
        if cur_y < 56.0 and ((tgt_y - cur_y) > 1.5 or abs(cur_y - tgt_y) > 2.0 or start_dist > (8.0 if cur_y >= 48.0 else 6.0)):
            return False
        if cur_y < 63.0 and tgt_y < 62.0 and (abs(cur_y - tgt_y) > 2.5 or start_dist > 8.0):
            return False
        bank_pos = await self._find_dry_bank_beside(ctx, target_pos)
        nav_goal = bank_pos or {'x': int(target_pos['x']), 'y': int(target_pos['y']), 'z': int(target_pos['z'])}
        if start_dist > 7.0 or abs(cur_y - tgt_y) > 3.0:
            await self._stepwise_move(ctx, {'x': int(nav_goal['x']), 'z': int(nav_goal['z'])}, max_hop=10.0, arrival_dist=2.2)
            await self._refresh_obs(ctx)
            cur = ctx.obs.get('position') or cur
            if _dist3d(cur, target_pos) <= 2.95:
                return True
            # Wave-28B: If pathfinder walked >=3.5 blocks DOWN a staircase without closing in, abort instead of spiraling to Y=49!
            if float(cur.get('y', cur_y)) <= cur_y - 3.5 and _dist3d(cur, target_pos) >= start_dist - 1.5:
                return False
            # Never let partial navigate_1321 walk backward down a staircase toward buried underground water (<Y=60) when stepwise_move failed!
            if start_dist > 12.0 and _dist3d(cur, target_pos) >= start_dist - 1.5 and tgt_y <= float(cur.get('y', cur_y)) - 4.0 and tgt_y < 60.0:
                return False
        ok_al, res_al, _ = await self._substep(ctx, 'navigate_1321', {
            'position': {'x': int(nav_goal['x']), 'y': int(nav_goal['y']), 'z': int(nav_goal['z'])},
            'range': 1.6 if bank_pos else approach_range, 'allow_partial': True, 'timeout': 3500,
        }, record_step=False)
        await self._refresh_obs(ctx)
        cur2 = ctx.obs.get('position') or cur
        if _dist3d(cur2, target_pos) <= 4.5:
            return True
        # Wave-43 (W43-2C): When approaching water fails with 'Unsafe route: deep water' (w04 Y=54!), retry once with
        # allow_water=True (strictly guarded by oxygen>=14, not submerged, no hostile<=8m)
        _al_code = res_al.get('code') if isinstance(res_al, dict) else None
        _al_msg = str(res_al.get('message', '') if isinstance(res_al, dict) else '').lower()
        _oxy_al = ctx.obs.get('oxygen')
        if (
            not ok_al
            and _al_code == 'unsafe_route'
            and 'water' in _al_msg
            and not bool(ctx.obs.get('submerged'))
            and (_oxy_al is None or float(_oxy_al) >= 14.0)
            and self._nearest_hostile_dist(ctx) > 8.0
            and _dist3d(cur2, target_pos) <= 14.0
        ):
            await self._substep(ctx, 'navigate_1321', {
                'position': {'x': int(nav_goal['x']), 'y': int(nav_goal['y']), 'z': int(nav_goal['z'])},
                'range': 3.2, 'allow_partial': True, 'timeout': 4000, 'allow_water': True,
            }, record_step=False)
            await self._refresh_obs(ctx)
            cur2 = ctx.obs.get('position') or cur2
            if _dist3d(cur2, target_pos) <= 4.5:
                return True
        # Cliff/hill descent fallback (w01 at Y=76 overlooking Y=62 river): try all 4 directions so cliff-edge air doesn't block digging down into hillside!
        dy_drop = float(cur2.get('y', 64)) - float(target_pos.get('y', 64))
        if dy_drop >= 5.0 and _dist3d(cur2, target_pos) <= 36.0:
            dx_w = float(nav_goal['x']) - float(cur2.get('x', 0))
            dz_w = float(nav_goal['z']) - float(cur2.get('z', 0))
            h_dir = ('east' if dx_w > 0 else 'west') if abs(dx_w) >= abs(dz_w) else ('south' if dz_w > 0 else 'north')
            cardinals = ('north', 'east', 'south', 'west')
            h_idx = cardinals.index(h_dir)
            s_ok = False
            start_y = float(cur2.get('y', 64))
            for rot in range(4):
                try_d = cardinals[(h_idx + rot) % 4]
                ok_s, _, _ = await self._substep(ctx, 'dig_staircase', {'direction': try_d, 'steps': max(3, min(8, int(round(dy_drop))))}, record_step=False)
                await self._refresh_obs(ctx)
                now_y = float((ctx.obs.get('position') or cur2).get('y', start_y))
                if ok_s or (start_y - now_y) >= 3.0:
                    s_ok = True
                    break
            if s_ok:
                await self._stepwise_move(ctx, {'x': int(nav_goal['x']), 'z': int(nav_goal['z'])}, max_hop=10.0, arrival_dist=2.5)
                await self._refresh_obs(ctx)
                cur3 = ctx.obs.get('position') or cur2
                if _dist3d(cur3, target_pos) <= 4.5:
                    return True
                await self._substep(ctx, 'navigate_1321', {
                    'position': {'x': int(nav_goal['x']), 'y': int(nav_goal['y']), 'z': int(nav_goal['z'])},
                    'range': 1.8 if bank_pos else approach_range, 'allow_partial': True, 'timeout': 3500,
                }, record_step=False)
                await self._refresh_obs(ctx)
                cur3 = ctx.obs.get('position') or cur3
                return _dist3d(cur3, target_pos) <= 4.5
        return False

    async def _try_breach_1block_wall_to_water(self, ctx, target_pos):
        """If interact_with_item on water returned changed=False (walled off), safely dig 1 blocking stone block."""
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        px, py, pz = int(math.floor(float(cur.get('x', 0)))), int(math.floor(float(cur.get('y', 64)))), int(math.floor(float(cur.get('z', 0))))
        wx, wy, wz = int(target_pos['x']), int(target_pos['y']), int(target_pos['z'])
        # Trace 1-2 grid steps along line from player eye (px, py+1, pz) to water (wx, wy, wz)
        non_dig = {'air', 'cave_air', 'void_air', 'water', 'flowing_water', 'lava', 'flowing_lava', 'bedrock', 'barrier', 'obsidian'}
        checked = set()
        cand_keys = []
        dx_s = 1 if wx > px else (-1 if wx < px else 0)
        dz_s = 1 if wz > pz else (-1 if wz < pz else 0)
        # Check direct 1-block wall in front of water along dominant cardinal axis first (e.g. [-96, 51, -438] between -95 and -97)
        if abs(wx - px) >= abs(wz - pz) and dx_s != 0:
            cand_keys.append((wx - dx_s, wy, wz))
            cand_keys.append((px + dx_s, wy, pz))
        elif dz_s != 0:
            cand_keys.append((wx, wy, wz - dz_s))
            cand_keys.append((px, wy, pz + dz_s))
        for frac in (0.35, 0.5, 0.65):
            cand_keys.append((
                int(round(px + (wx - px) * frac)),
                int(round((py + 1) + (wy - (py + 1)) * frac)),
                int(round(pz + (wz - pz) * frac)),
            ))
        for key in cand_keys:
            mx, my, mz = key
            if key in checked or key in ((px, py, pz), (px, py + 1, pz), (wx, wy, wz)) or my < py:
                continue
            checked.add(key)
            ok_b, b_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': mx, 'y': my, 'z': mz}}, record_step=False)
            bname = str((b_res or {}).get('name') or '').removeprefix('minecraft:') if (ok_b and isinstance(b_res, dict)) else ''
            if not bname or bname in non_dig:
                continue
            # Never dig a block with lava directly above it
            ok_ab, ab_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': mx, 'y': my + 1, 'z': mz}}, record_step=False)
            ab_name = str((ab_res or {}).get('name') or '').removeprefix('minecraft:') if (ok_ab and isinstance(ab_res, dict)) else ''
            if ab_name in ('lava', 'flowing_lava'):
                continue
            has_dpick_b = any(int(ctx.inventory().get(p, 0)) > 0 or ctx.obs.get('held_item') == p for p in ('diamond_pickaxe', 'netherite_pickaxe'))
            breach_order = ('iron_pickaxe', 'stone_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe') if has_dpick_b else ('stone_pickaxe', 'iron_pickaxe')
            breach_pick = next((p for p in breach_order if int(ctx.inventory().get(p, 0)) > 0 or ctx.obs.get('held_item') == p), None)
            dig_args = {'position': {'x': mx, 'y': my, 'z': mz}, 'collect': False}
            if breach_pick:
                dig_args['tool'] = breach_pick
            d_ok, _, _ = await self._substep(ctx, 'dig_block', dig_args)
            if d_ok:
                self._last_water_breach_pos = (mx, my, mz)
                await self._refresh_obs(ctx)
                # If water is still >2.95 blocks away (session.js goNear(p, 3)!), clear the companion 1x2 tunnel block and step into the dry breach!
                cur_b = ctx.obs.get('position') or cur
                if _dist3d(cur_b, target_pos) > 2.95 and my in (py, py + 1):
                    ok_fl, fl_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': mx, 'y': py - 1, 'z': mz}}, record_step=False)
                    fl_name = str((fl_res or {}).get('name') or '').removeprefix('minecraft:') if (ok_fl and isinstance(fl_res, dict)) else ''
                    if fl_name and fl_name not in non_dig:
                        mate_y = py + 1 if my == py else py
                        ok_m, m_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': mx, 'y': mate_y, 'z': mz}}, record_step=False)
                        m_name = str((m_res or {}).get('name') or '').removeprefix('minecraft:') if (ok_m and isinstance(m_res, dict)) else ''
                        mate_clear = m_name in ('air', 'cave_air', 'void_air')
                        if not mate_clear and m_name and m_name not in non_dig:
                            ok_ma, ma_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': mx, 'y': mate_y + 1, 'z': mz}}, record_step=False)
                            ma_name = str((ma_res or {}).get('name') or '').removeprefix('minecraft:') if (ok_ma and isinstance(ma_res, dict)) else ''
                            if ma_name not in ('lava', 'flowing_lava'):
                                m_dig = {'position': {'x': mx, 'y': mate_y, 'z': mz}, 'collect': False}
                                if breach_pick:
                                    m_dig['tool'] = breach_pick
                                mate_clear, _, _ = await self._substep(ctx, 'dig_block', m_dig)
                        if mate_clear:
                            await self._substep(ctx, 'navigate_1321', {'position': {'x': mx, 'y': py, 'z': mz}, 'range': 0.5, 'timeout': 2500}, record_step=False)
                            await self._refresh_obs(ctx)
                return True
        return False

    async def _plug_water_breach_hole(self, ctx, hole_pos=None):
        """Plug a 1-block underground aquifer breach right after scooping water so water never floods our tunnel/staircase!"""
        hpos = hole_pos if hole_pos is not None else getattr(self, '_last_water_breach_pos', None)
        if hpos is None:
            return False
        self._last_water_breach_pos = None
        if isinstance(hpos, dict):
            hx, hy, hz = int(hpos['x']), int(hpos['y']), int(hpos['z'])
        else:
            hx, hy, hz = int(hpos[0]), int(hpos[1]), int(hpos[2])
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        px, py, pz = int(math.floor(float(cur.get('x', 0)))), int(math.floor(float(cur.get('y', 64)))), int(math.floor(float(cur.get('z', 0))))
        if (hx, hy, hz) in ((px, py, pz), (px, py + 1, pz)):
            return False
        plug_item = _best_item(ctx.inventory(), COVER_BLOCK_ITEMS)
        if not plug_item:
            return False
        non_solid = {'air', 'cave_air', 'void_air', 'water', 'flowing_water', 'lava', 'flowing_lava'}
        for face, (dx, dy, dz) in (('up', (0, -1, 0)), ('down', (0, 1, 0)), ('north', (0, 0, 1)), ('south', (0, 0, -1)), ('east', (-1, 0, 0)), ('west', (1, 0, 0))):
            rx, ry, rz = hx + dx, hy + dy, hz + dz
            ok_r, r_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': rx, 'y': ry, 'z': rz}}, record_step=False)
            rname = str((r_res or {}).get('name') or '').removeprefix('minecraft:') if (ok_r and isinstance(r_res, dict)) else ''
            if rname and rname not in non_solid:
                p_ok, _, _ = await self._substep(
                    ctx, 'place_block',
                    {'item': plug_item, 'reference_position': {'x': rx, 'y': ry, 'z': rz}, 'face': face},
                    record_step=False,
                )
                if p_ok:
                    await self._refresh_obs(ctx)
                    return True
        return False

    async def _try_scoop_lava_bucket(self, ctx, *, radius=16):
        """If carrying an empty bucket and no lava_bucket yet, safely scoop a nearby lava source and keep lava_bucket."""
        inv = ctx.inventory()
        if int(inv.get('bucket', 0)) <= 0 or int(inv.get('lava_bucket', 0)) > 0:
            return False
        h_dist_l = self._nearest_hostile_dist(ctx)
        hp_l = float(ctx.obs.get('health', 20))
        if h_dist_l <= 6.5 or hp_l < (10.0 if h_dist_l <= 12.0 else 4.0):
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': 'lava', 'radius': radius, 'limit': 12, 'properties': {'level': 0}}, record_step=False)
        if not (ok and isinstance(found, list)):
            return False
        candidates = []
        for entry in found:
            if not isinstance(entry, dict) or not isinstance(entry.get('position'), dict):
                continue
            props = entry.get('properties') or {}
            level = props.get('level')
            if level is not None and str(level) != '0':
                continue
            pos = entry['position']
            if abs(float(pos.get('y', cur_y)) - cur_y) > 4.0:
                continue
            key = ('lava', int(pos['x']), int(pos['y']), int(pos['z']))
            if key in self._unreachable_liquid_coords:
                continue
            candidates.append((_dist3d(cur, pos), pos))
        for _, pos in sorted(candidates, key=lambda x: x[0])[:4]:
            if self._nearest_hostile_dist(ctx) <= 6.5:
                break
            tpos = {'x': int(pos['x']), 'y': int(pos['y']), 'z': int(pos['z'])}
            if not await self._approach_liquid_safely(ctx, tpos):
                self._unreachable_liquid_coords.add(('lava', tpos['x'], tpos['y'], tpos['z']))
                continue
            i_ok, i_res, _ = await self._substep(ctx, 'interact_with_item', {
                'position': tpos,
                'item': 'bucket',
            })
            await self._refresh_obs(ctx)
            if int(ctx.inventory().get('lava_bucket', 0)) > 0:
                return True
            if not i_ok or (isinstance(i_res, dict) and i_res.get('changed') is False):
                self._unreachable_liquid_coords.add(('lava', tpos['x'], tpos['y'], tpos['z']))
        return int(ctx.inventory().get('lava_bucket', 0)) > 0

    async def _try_scoop_water_bucket(self, ctx, *, radius=16):
        """If carrying an empty bucket and no water_bucket yet, safely scoop a nearby water source."""
        inv = ctx.inventory()
        if int(inv.get('bucket', 0)) <= 0 or int(inv.get('water_bucket', 0)) > 0:
            return False
        await self._safe_auto_eat(ctx)
        h_dist_w = self._nearest_hostile_dist(ctx)
        if h_dist_w <= 6.5 or (h_dist_w <= 14.0 and float(ctx.obs.get('health', 20)) < 4.0):
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': 'water', 'radius': radius, 'limit': 40, 'properties': {'level': 0}}, record_step=False)
        if not (ok and isinstance(found, list)):
            return False
        failed_patches = getattr(self, '_failed_water_patch_counts', None)
        if not isinstance(failed_patches, dict):
            failed_patches = {}
            self._failed_water_patch_counts = failed_patches
        candidates = []
        for entry in found:
            if not isinstance(entry, dict) or not isinstance(entry.get('position'), dict):
                continue
            props = entry.get('properties') or {}
            level = props.get('level')
            if level is not None and str(level) != '0':
                continue
            pos = entry['position']
            wy_cand = float(pos.get('y', cur_y))
            max_water_dy = 28.0 if cur_y >= 58.0 else 4.5
            if abs(wy_cand - cur_y) > max_water_dy:
                continue
            # From surface/high altitude (Y>=62), ignore distant buried underground cave water (Y<60, >10m away)
            if cur_y >= 62.0 and wy_cand < 60.0 and _dist3d(cur, pos) > 10.0:
                continue
            key = ('water', int(pos['x']), int(pos['y']), int(pos['z']))
            if key in self._unreachable_liquid_coords:
                continue
            # Wave-45 (#5): Skip a walled-off 6x4x6 water pocket once >=3 cells in it already failed!
            pkey_w = (int(pos['x']) // 6, int(pos['y']) // 4, int(pos['z']) // 6)
            if failed_patches.get(pkey_w, 0) >= 3:
                continue
            candidates.append((_dist3d(cur, pos), pos))
        candidates.sort(key=lambda x: x[0])
        # Spread candidates across distinct 4x4 shoreline patches so 16 blocks in one cliffside pool don't exhaust retries!
        picked = []
        seen_patches = set()
        for dist_w, pos in candidates:
            patch = (int(pos['x']) // 4, int(pos['z']) // 4)
            if patch not in seen_patches:
                seen_patches.add(patch)
                picked.append((dist_w, pos))
            if len(picked) >= 6:
                break
        if len(picked) < 5:
            for item in candidates:
                if item not in picked:
                    picked.append(item)
                if len(picked) >= 5:
                    break
        for _, pos in picked:
            if self._nearest_hostile_dist(ctx) <= 6.5:
                break
            tpos = {'x': int(pos['x']), 'y': int(pos['y']), 'z': int(pos['z'])}
            pkey_cur = (tpos['x'] // 6, tpos['y'] // 4, tpos['z'] // 6)
            if failed_patches.get(pkey_cur, 0) >= 3:
                continue
            if not await self._approach_liquid_safely(ctx, tpos):
                self._unreachable_liquid_coords.add(('water', tpos['x'], tpos['y'], tpos['z']))
                failed_patches[pkey_cur] = failed_patches.get(pkey_cur, 0) + 1
                continue
            i_ok, i_res, _ = await self._substep(ctx, 'interact_with_item', {
                'position': tpos,
                'item': 'bucket',
            })
            await self._refresh_obs(ctx)
            if int(ctx.inventory().get('water_bucket', 0)) > 0:
                return True
            # Walled-off water (w04/w07/w08/w02): changed=False OR close unsafe_route means a 1-block wall blocked line-of-sight; breach 1 block safely and retry once!
            cur_i = ctx.obs.get('position') or cur
            is_close_unsafe = (not i_ok and isinstance(i_res, dict) and i_res.get('code') == 'unsafe_route' and _dist3d(cur_i, tpos) <= 4.5)
            if (isinstance(i_res, dict) and i_res.get('changed') is False) or is_close_unsafe:
                if await self._try_breach_1block_wall_to_water(ctx, tpos):
                    await self._substep(ctx, 'interact_with_item', {'position': tpos, 'item': 'bucket'})
                    await self._refresh_obs(ctx)
                    # Always plug the 1-block aquifer breach right back up so water never floods our staircase/tunnel (fixes Wave-20 w01 Y=37!)
                    await self._plug_water_breach_hole(ctx)
                    if int(ctx.inventory().get('water_bucket', 0)) > 0:
                        return True
            self._unreachable_liquid_coords.add(('water', tpos['x'], tpos['y'], tpos['z']))
            failed_patches[pkey_cur] = failed_patches.get(pkey_cur, 0) + 1
        return int(ctx.inventory().get('water_bucket', 0)) > 0

    def _hot_stuff_done(self, ctx):
        if self._hot_stuff_achieved or int(ctx.inventory().get('lava_bucket', 0)) > 0:
            self._hot_stuff_achieved = True
            return True
        for key in ('advancements', 'completed_advancements'):
            advs = ctx.obs.get(key) or ()
            if isinstance(advs, (list, tuple, set)):
                for a in advs:
                    name = a.get('id') if isinstance(a, dict) else str(a)
                    if 'story/lava_bucket' in str(name):
                        self._hot_stuff_achieved = True
                        return True
        return False

    async def _find_liquid_sources(self, ctx, block_name, *, radius=24, max_dy=5.0):
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': block_name, 'radius': radius, 'limit': 16}, record_step=False)
        if not (ok and isinstance(found, list)):
            return []
        candidates = []
        for entry in found:
            if not isinstance(entry, dict) or not isinstance(entry.get('position'), dict):
                continue
            props = entry.get('properties') or {}
            level = props.get('level')
            if level is not None and str(level) != '0':
                continue
            pos = entry['position']
            eff_dy = max(max_dy, 28.0) if (block_name == 'water' and cur_y >= 48.0) else max_dy
            if abs(float(pos.get('y', cur_y)) - cur_y) > eff_dy:
                continue
            key = (block_name, int(pos['x']), int(pos['y']), int(pos['z']))
            if key in self._unreachable_liquid_coords:
                continue
            candidates.append((_dist3d(cur, pos), {'x': int(pos['x']), 'y': int(pos['y']), 'z': int(pos['z'])}))
        candidates.sort(key=lambda item: item[0])
        return [pos for _, pos in candidates]

    async def _dig_1x1_safe_pit(self, ctx, *, avoid_pos=None, min_avoid_dist=3.0):
        """Wave-41 (W41-2): Dig a contained 1x1 solid pit STRICTLY at Manhattan distance D=1 from player.
        At D>=2, eye(+1.62) -> pit_bottom(-1.01) clips the intervening floor lip (y_edge < 0) and pours lava onto feet (w02 death!).
        At D=1, y_edge = +0.305 > 0, mathematically guaranteeing lava lands cleanly inside the sunken pit!"""
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        px, py, pz = int(math.floor(float(cur.get('x', 0)))), int(math.floor(float(cur.get('y', 64)))), int(math.floor(float(cur.get('z', 0))))
        solid_non_gravity = {
            'stone', 'cobblestone', 'deepslate', 'cobbled_deepslate', 'dirt', 'grass_block',
            'andesite', 'diorite', 'granite', 'tuff', 'netherrack', 'sandstone', 'terracotta',
        }
        liquids = {'water', 'flowing_water', 'lava', 'flowing_lava'}
        offsets = ((1, 0), (-1, 0), (0, 1), (0, -1))
        for dx, dz in offsets:
            cx, cy, cz = px + dx, py - 1, pz + dz
            if avoid_pos is not None:
                ax, ay, az = float(avoid_pos.get('x', 0)), float(avoid_pos.get('y', cy)), float(avoid_pos.get('z', 0))
                if math.hypot(cx - ax, cz - az) < min_avoid_dist and abs(cy - ay) <= 3.0:
                    continue
            ok_b, blk_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx, 'y': cy, 'z': cz}}, record_step=False)
            if ok_b and isinstance(blk_res, dict):
                bname = str(blk_res.get('name') or blk_res.get('block') or '')
                if bname and bname not in solid_non_gravity:
                    continue
            ok_up, up_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx, 'y': cy + 1, 'z': cz}}, record_step=False)
            if ok_up and isinstance(up_res, dict):
                uname = str(up_res.get('name') or up_res.get('block') or '')
                if uname and uname not in ('air', 'cave_air', 'void_air', 'short_grass', 'snow'):
                    continue
            # Ensure walls/bottom of the 1x1 pit do not leak into liquid or void
            unsafe = False
            for ndx, ndy, ndz in ((0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)):
                ok_n, n_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx + ndx, 'y': cy + ndy, 'z': cz + ndz}}, record_step=False)
                if ok_n and isinstance(n_res, dict):
                    nname = str(n_res.get('name') or n_res.get('block') or '')
                    if nname in liquids or nname in ('air', 'cave_air', 'void_air', 'unknown', ''):
                        unsafe = True
                        break
            if unsafe:
                continue
            inv_p = ctx.inventory()
            held_p = ctx.obs.get('held_item')
            pit_tool = 'hand' if bname in ('dirt', 'grass_block') else next(
                (p for p in ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'wooden_pickaxe') if int(inv_p.get(p, 0)) > 0 or held_p == p),
                None,
            )
            dig_arg = {'position': {'x': cx, 'y': cy, 'z': cz}, 'collect': False, **({'tool': pit_tool} if pit_tool else {})}
            d_ok, _, _ = await self._substep(ctx, 'dig_block', dig_arg)
            await self._refresh_obs(ctx)
            if d_ok:
                return {'x': cx, 'y': cy, 'z': cz}

        # Pass 2: Narrow 1x2 staircase / tunnel fallback (fixes eval-081afa1 w04 stuck at Y=50 holding lava_bucket!).
        # Carve a 1-block side wall niche at (px+dx, py, pz+dz), then dig a contained 1x1 pit at (px+dx, py-1, pz+dz).
        inv_p2 = ctx.inventory()
        held_p2 = ctx.obs.get('held_item')
        has_any_pick = next(
            (p for p in ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'wooden_pickaxe') if int(inv_p2.get(p, 0)) > 0 or held_p2 == p),
            None,
        )
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cx, cy, cz = px + dx, py - 1, pz + dz
            if avoid_pos is not None:
                ax, ay, az = float(avoid_pos.get('x', 0)), float(avoid_pos.get('y', cy)), float(avoid_pos.get('z', 0))
                if math.hypot(cx - ax, cz - az) < min_avoid_dist and abs(cy - ay) <= 3.0:
                    continue
            ok_w, w_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx, 'y': cy + 1, 'z': cz}}, record_step=False)
            wname = str((w_res or {}).get('name') or (w_res or {}).get('block') or '') if (ok_w and isinstance(w_res, dict)) else ''
            if wname not in solid_non_gravity and wname not in ('air', 'cave_air', 'void_air', 'short_grass', 'snow'):
                continue
            ok_b, b_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx, 'y': cy, 'z': cz}}, record_step=False)
            bname2 = str((b_res or {}).get('name') or (b_res or {}).get('block') or '') if (ok_b and isinstance(b_res, dict)) else ''
            if bname2 not in solid_non_gravity:
                continue
            if (wname in solid_non_gravity and wname not in ('dirt', 'grass_block')) or (bname2 not in ('dirt', 'grass_block')):
                if not has_any_pick:
                    continue
            # Check above niche is not falling gravel/sand/liquid, and all 5 pit walls/bottom are solid non-liquid!
            ok_top, top_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx, 'y': cy + 2, 'z': cz}}, record_step=False)
            tname = str((top_res or {}).get('name') or '') if (ok_top and isinstance(top_res, dict)) else ''
            if tname in liquids or tname in ('gravel', 'sand', 'red_sand'):
                continue
            unsafe2 = False
            for ndx, ndy, ndz in ((0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)):
                ok_n, n_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx + ndx, 'y': cy + ndy, 'z': cz + ndz}}, record_step=False)
                nname = str((n_res or {}).get('name') or '') if (ok_n and isinstance(n_res, dict)) else ''
                if nname in liquids or nname in ('air', 'cave_air', 'void_air', 'unknown', ''):
                    unsafe2 = True
                    break
            if not unsafe2 and wname in solid_non_gravity:
                for ndx, ndz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ok_nw, nw_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx + ndx, 'y': cy + 1, 'z': cz + ndz}}, record_step=False)
                    nwname = str((nw_res or {}).get('name') or '') if (ok_nw and isinstance(nw_res, dict)) else ''
                    if nwname in liquids:
                        unsafe2 = True
                        break
            if unsafe2:
                continue
            if wname in solid_non_gravity:
                w_tool = 'hand' if wname in ('dirt', 'grass_block') else has_any_pick
                w_ok, _, _ = await self._substep(
                    ctx, 'dig_block', {'position': {'x': cx, 'y': cy + 1, 'z': cz}, 'collect': False, **({'tool': w_tool} if w_tool else {})}
                )
                await self._refresh_obs(ctx)
                if not w_ok:
                    continue
            p_tool2 = 'hand' if bname2 in ('dirt', 'grass_block') else has_any_pick
            d_ok2, _, _ = await self._substep(
                ctx, 'dig_block', {'position': {'x': cx, 'y': cy, 'z': cz}, 'collect': False, **({'tool': p_tool2} if p_tool2 else {})}
            )
            await self._refresh_obs(ctx)
            if d_ok2:
                return {'x': cx, 'y': cy, 'z': cz}
        return None

    async def _try_melt_ice_for_water(self, ctx, *, radius=36):
        """In snowy/frozen biomes without liquid water, break normal ice over a solid block to create a water source and scoop it."""
        inv = ctx.inventory()
        if int(inv.get('bucket', 0)) <= 0 or int(inv.get('water_bucket', 0)) > 0:
            return False
        await self._safe_auto_eat(ctx)
        h_dist_w = self._nearest_hostile_dist(ctx)
        if h_dist_w <= 6.5 or (h_dist_w <= 14.0 and float(ctx.obs.get('health', 20)) < 4.0):
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': 'ice', 'radius': radius, 'limit': 12}, record_step=False)
        if not (ok and isinstance(found, list)):
            return False
        cands = []
        for entry in found:
            if not isinstance(entry, dict) or not isinstance(entry.get('position'), dict):
                continue
            pos = entry['position']
            if abs(float(pos.get('y', cur_y)) - cur_y) > 5.0:
                continue
            cands.append((_dist3d(cur, pos), {'x': int(pos['x']), 'y': int(pos['y']), 'z': int(pos['z'])}))
        for _, pos in sorted(cands, key=lambda x: x[0])[:3]:
            # Normal ice only turns into water when a solid block is directly underneath it
            ok_sub, sub_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': pos['x'], 'y': pos['y'] - 1, 'z': pos['z']}}, record_step=False)
            if ok_sub and isinstance(sub_res, dict):
                sname = str(sub_res.get('name') or sub_res.get('block') or '')
                if sname in ('air', 'cave_air', 'void_air', 'water', 'flowing_water', 'lava', 'flowing_lava'):
                    continue
            d_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': pos, 'collect': False})
            if not d_ok:
                continue
            i_ok, _, _ = await self._substep(ctx, 'interact_with_item', {'position': pos, 'item': 'bucket'})
            await self._refresh_obs(ctx)
            if i_ok and int(ctx.inventory().get('water_bucket', 0)) > 0:
                return True
        return int(ctx.inventory().get('water_bucket', 0)) > 0

    async def _safely_dump_lava(self, ctx, *, pool_pos=None, avoid_water_pos=None):
        """Wave-41 (W41-2): Safely empty lava_bucket into a solid-floored pool_pos or D=1 contained pit, with spill rollback!"""
        if int(ctx.inventory().get('lava_bucket', 0)) <= 0:
            return True
        cur_l = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        px_l, py_l, pz_l = int(math.floor(float(cur_l.get('x', 0)))), int(math.floor(float(cur_l.get('y', 64)))), int(math.floor(float(cur_l.get('z', 0))))
        if pool_pos is not None and isinstance(pool_pos, dict) and {'x', 'y', 'z'} <= set(pool_pos):
            lx, ly, lz = int(pool_pos['x']), int(pool_pos['y']), int(pool_pos['z'])
            # Only dump directly back into pool_pos if below feet (ly <= py_l - 1) and backed by solid floor (ly-1) within 2.5m
            if ly <= py_l - 1 and _dist3d(cur_l, pool_pos) <= 2.5:
                ok_ub, ub_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': lx, 'y': ly - 1, 'z': lz}}, record_step=False)
                ub_name = str((ub_res or {}).get('name') or '') if (ok_ub and isinstance(ub_res, dict)) else ''
                if ub_name and ub_name not in ('air', 'cave_air', 'void_air', 'lava', 'flowing_lava', 'water', 'flowing_water'):
                    p_ok, _, _ = await self._substep(ctx, 'interact_with_item', {'position': pool_pos, 'item': 'lava_bucket'})
                    await self._refresh_obs(ctx)
                    if p_ok and int(ctx.inventory().get('lava_bucket', 0)) <= 0:
                        return True
        pit = await self._dig_1x1_safe_pit(ctx, avoid_pos=avoid_water_pos, min_avoid_dist=3.0)
        if pit is None:
            return False
        p_ok, _, _ = await self._substep(ctx, 'interact_with_item', {'position': pit, 'item': 'lava_bucket'})
        await self._refresh_obs(ctx)
        dumped = bool(p_ok and int(ctx.inventory().get('lava_bucket', 0)) <= 0)
        if dumped and int(ctx.inventory().get('bucket', 0)) > 0:
            # Emergency spill check: if lava accidentally landed at foot level (y=py_l), immediately re-scoop it!
            for sx, sy, sz in ((pit['x'], py_l, pit['z']), (px_l, py_l, pz_l)):
                ok_sp, sp_res, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': sx, 'y': sy, 'z': sz}}, record_step=False)
                sp_name = str((sp_res or {}).get('name') or '') if (ok_sp and isinstance(sp_res, dict)) else ''
                if sp_name in ('lava', 'flowing_lava'):
                    await self._substep(ctx, 'interact_with_item', {'position': {'x': sx, 'y': sy, 'z': sz}, 'item': 'bucket'})
                    await self._refresh_obs(ctx)
                    if int(ctx.inventory().get('lava_bucket', 0)) > 0:
                        return False
        return dumped

    async def _recover_cached_water_pit(self, ctx):
        """If an earlier water-cache swap was interrupted, reclaim the cached water first."""
        if not self._cached_water_pit:
            return False
        if int(ctx.inventory().get('water_bucket', 0)) > 0:
            self._cached_water_pit = None
            return True
        if int(ctx.inventory().get('bucket', 0)) <= 0:
            return False
        pit = self._cached_water_pit
        await self._substep(ctx, 'interact_with_item', {'position': pit, 'item': 'bucket'})
        await self._refresh_obs(ctx)
        if int(ctx.inventory().get('water_bucket', 0)) <= 0:
            # If water landed on an adjacent block instead of exact pit coord, scan water source (level 0) within radius 6!
            ok_fw, found_fw, _ = await self._substep(ctx, 'find_blocks', {'block': 'water', 'radius': 6, 'limit': 10}, record_step=False)
            if ok_fw and isinstance(found_fw, list):
                for ent in found_fw:
                    wp = ent.get('position') if isinstance(ent, dict) else None
                    wlvl = (ent.get('properties') or {}).get('level') if isinstance(ent, dict) else None
                    if isinstance(wp, dict) and (wlvl is None or str(wlvl) == '0'):
                        await self._substep(ctx, 'interact_with_item', {'position': {'x': int(wp['x']), 'y': int(wp['y']), 'z': int(wp['z'])}, 'item': 'bucket'})
                        await self._refresh_obs(ctx)
                        if int(ctx.inventory().get('water_bucket', 0)) > 0:
                            break
        self._cached_water_pit = None
        return int(ctx.inventory().get('water_bucket', 0)) > 0

    async def _sync_bucket_state(self, ctx, *, radius_lava=16, radius_water=36, allow_ice_melt=True):
        """Unified pre-diamond-pickaxe & travel bucket state machine:
        - Empty bucket + nearby lava (Hot Stuff not done): scoop lava -> if water/ice nearby, dump lava back into pool & scoop water; else keep lava_bucket.
        - Holding lava_bucket + nearby water/ice: safely dump lava into 1x1 pit away from water -> scoop water_bucket.
        - Holding water_bucket + nearby lava (Hot Stuff not done): dig 1x1 water cache pit >=3 blocks from lava -> store water -> scoop lava -> dump lava back into pool -> reclaim water!
        - Empty bucket + nearby water/ice: scoop water_bucket.
        """
        res = {'hot_stuff': self._hot_stuff_done(ctx), 'water_ready': int(ctx.inventory().get('water_bucket', 0)) > 0}
        await self._safe_auto_eat(ctx)
        hp_b = float(ctx.obs.get('health', 20))
        h_dist_b = self._nearest_hostile_dist(ctx)
        if h_dist_b <= 6.5 or hp_b < 4.0:
            return res
        await self._recover_cached_water_pit(ctx)

        inv = ctx.inventory()
        empty_b = int(inv.get('bucket', 0))
        water_b = int(inv.get('water_bucket', 0))
        lava_b = int(inv.get('lava_bucket', 0))
        if empty_b <= 0 and water_b <= 0 and lava_b <= 0:
            return res

        hot_done = self._hot_stuff_done(ctx)
        cur_y_b = float((ctx.obs.get('position') or {}).get('y', 64))
        max_water_dy = 28.0 if cur_y_b >= 44.0 else 12.0
        can_scoop_lava_hp = (hp_b >= 10.0) or (hp_b >= 4.0 and h_dist_b > 12.0)
        lava_sources = await self._find_liquid_sources(ctx, 'lava', radius=radius_lava, max_dy=4.0) if (can_scoop_lava_hp and not hot_done and (empty_b > 0 or water_b > 0)) else []
        water_sources = await self._find_liquid_sources(ctx, 'water', radius=radius_water, max_dy=max_water_dy) if (empty_b > 0 or lava_b > 0) else []

        # Case 1: Empty bucket + nearby lava (Hot Stuff not yet achieved)
        if empty_b > 0 and not hot_done and lava_sources:
            scooped_lava_pos = None
            for cand_lava in lava_sources[:3]:
                if not await self._approach_liquid_safely(ctx, cand_lava):
                    self._unreachable_liquid_coords.add(('lava', cand_lava['x'], cand_lava['y'], cand_lava['z']))
                    continue
                s_ok, s_res, _ = await self._substep(ctx, 'interact_with_item', {'position': cand_lava, 'item': 'bucket'})
                await self._refresh_obs(ctx)
                if int(ctx.inventory().get('lava_bucket', 0)) > 0 or (s_ok and not (isinstance(s_res, dict) and s_res.get('changed') is False)):
                    scooped_lava_pos = cand_lava
                    break
                self._unreachable_liquid_coords.add(('lava', cand_lava['x'], cand_lava['y'], cand_lava['z']))
            if scooped_lava_pos is not None:
                lava_pos = scooped_lava_pos
                self._hot_stuff_achieved = True
                res['hot_stuff'] = True
                if int(ctx.inventory().get('water_bucket', 0)) <= 0 and int(ctx.inventory().get('lava_bucket', 0)) > 0:
                    if water_sources:
                        if await self._safely_dump_lava(ctx, pool_pos=lava_pos):
                            await self._try_scoop_water_bucket(ctx, radius=radius_water)
                    elif allow_ice_melt:
                        ice_ok, ice_found, _ = await self._substep(ctx, 'find_blocks', {'block': 'ice', 'radius': radius_water, 'limit': 4}, record_step=False)
                        if ice_ok and isinstance(ice_found, list) and ice_found:
                            if await self._safely_dump_lava(ctx, pool_pos=lava_pos):
                                await self._try_melt_ice_for_water(ctx, radius=radius_water)
                    # Wave-40 (P0-4A): Never leave our SOLE bucket occupied by lava_bucket deep underground!
                    # After unlocking [Hot Stuff], dump lava right back into the lava pool so the bucket stays empty for water.
                    if (
                        int(ctx.inventory().get('water_bucket', 0)) <= 0
                        and int(ctx.inventory().get('bucket', 0)) <= 0
                        and int(ctx.inventory().get('lava_bucket', 0)) > 0
                    ):
                        await self._safely_dump_lava(ctx, pool_pos=lava_pos)
            res['water_ready'] = int(ctx.inventory().get('water_bucket', 0)) > 0
            return res

        # Case 2: Carrying lava_bucket and no water_bucket -> if water/ice is found, safely dump lava and switch to water_bucket
        if lava_b > 0 and water_b <= 0 and empty_b <= 0:
            if water_sources:
                if await self._safely_dump_lava(ctx, avoid_water_pos=water_sources[0]):
                    await self._try_scoop_water_bucket(ctx, radius=radius_water)
            elif allow_ice_melt:
                ice_ok, ice_found, _ = await self._substep(ctx, 'find_blocks', {'block': 'ice', 'radius': radius_water, 'limit': 4}, record_step=False)
                if ice_ok and isinstance(ice_found, list) and ice_found:
                    ice_pos = ice_found[0].get('position') if isinstance(ice_found[0], dict) else None
                    if await self._safely_dump_lava(ctx, avoid_water_pos=ice_pos):
                        await self._try_melt_ice_for_water(ctx, radius=radius_water)
            res['water_ready'] = int(ctx.inventory().get('water_bucket', 0)) > 0
            return res

        # Case 3: Carrying water_bucket (no spare empty bucket) + nearby lava (Hot Stuff not done):
        # STRICT containment: dig a sealed 1x1 sunken pit >=3.0m away from lava FIRST (NEVER pour on flat ground!),
        # store water in the 1x1 pit so zero water can spill onto lava, then approach dry bank of lava -> scoop lava_bucket -> dump lava back -> reclaim water!
        if water_b > 0 and empty_b <= 0 and not hot_done and lava_sources:
            cur_c3 = ctx.obs.get('position') or {'x': 0, 'y': cur_y_b, 'z': 0}
            # Pick nearest reachable-height lava source (within 16m, |dy| <= 2.5)
            near_lavas = [
                cl for cl in lava_sources[:6]
                if abs(float(cl.get('y', cur_y_b)) - cur_y_b) <= 2.5 and _dist3d(cur_c3, cl) <= 16.0
            ]
            if near_lavas:
                primary_lava = near_lavas[0]
                pit = await self._dig_1x1_safe_pit(ctx, avoid_pos=primary_lava, min_avoid_dist=3.0)
                lava_origin_pos = {
                    'x': int(math.floor(float(cur_c3.get('x', 0)))),
                    'y': int(math.floor(float(cur_c3.get('y', cur_y_b)))),
                    'z': int(math.floor(float(cur_c3.get('z', 0)))),
                }
                if pit is None:
                    # If standing too close (<3m) to lava or on uneven block, step 3-4m away onto dry stone;
                    # if surrounded by solid rock (path_not_found), carve a 3-block horizontal side pocket AWAY from lava!
                    dx_a = float(cur_c3.get('x', 0)) - float(primary_lava.get('x', 0))
                    dz_a = float(cur_c3.get('z', 0)) - float(primary_lava.get('z', 0))
                    norm_a = math.hypot(dx_a, dz_a) or 1.0
                    away_pt = {
                        'x': int(round(float(cur_c3.get('x', 0)) + (dx_a / norm_a) * 3.5)),
                        'y': int(math.floor(float(cur_c3.get('y', cur_y_b)))),
                        'z': int(round(float(cur_c3.get('z', 0)) + (dz_a / norm_a) * 3.5)),
                    }
                    await self._substep(ctx, 'navigate_1321', {'position': away_pt, 'range': 1.5, 'allow_partial': True, 'timeout': 3000}, record_step=False)
                    await self._refresh_obs(ctx)
                    pit = await self._dig_1x1_safe_pit(ctx, avoid_pos=primary_lava, min_avoid_dist=3.0)
                    if pit is None:
                        inv_t3 = ctx.inventory()
                        dig_tool_3 = next(
                            (p for p in ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe') if int(inv_t3.get(p, 0)) > 0),
                            None,
                        )
                        if dig_tool_3 is not None:
                            # Order cardinal headings pointing AWAY from primary_lava first
                            dir_deltas = {'east': (1, 0), 'west': (-1, 0), 'south': (0, 1), 'north': (0, -1)}
                            away_dirs = sorted(
                                dir_deltas.keys(),
                                key=lambda d: -(dir_deltas[d][0] * dx_a + dir_deltas[d][1] * dz_a),
                            )
                            for adir in away_dirs[:3]:
                                adx, adz = dir_deltas[adir]
                                if (adx * dx_a + adz * dz_a) < -0.1:
                                    continue
                                t_ok3, _, _ = await self._substep(
                                    ctx, 'dig_tunnel',
                                    {'direction': adir, 'steps': 3, 'tool': dig_tool_3, 'protected': True},
                                    record_step=False,
                                )
                                await self._refresh_obs(ctx)
                                if t_ok3:
                                    pit = await self._dig_1x1_safe_pit(ctx, avoid_pos=primary_lava, min_avoid_dist=3.0)
                                    if pit is not None:
                                        break
                if pit is not None:
                    w_put, _, _ = await self._substep(ctx, 'interact_with_item', {'position': pit, 'item': 'water_bucket'})
                    await self._refresh_obs(ctx)
                    if w_put and int(ctx.inventory().get('bucket', 0)) > 0:
                        self._cached_water_pit = pit
                        if _dist3d(ctx.obs.get('position') or {}, lava_origin_pos) > 1.5:
                            await self._substep(ctx, 'navigate_1321', {
                                'position': lava_origin_pos, 'range': 1.2, 'allow_partial': True, 'timeout': 3500,
                            }, record_step=False)
                            await self._refresh_obs(ctx)
                        scooped_l = None
                        for cand_lava in near_lavas[:4]:
                            if self._nearest_hostile_dist(ctx) <= 6.5:
                                break
                            approached = await self._approach_liquid_safely(ctx, cand_lava)
                            if not approached:
                                bank_l = await self._find_dry_bank_beside(ctx, cand_lava)
                                nav_l = bank_l or cand_lava
                                await self._substep(ctx, 'navigate_1321', {
                                    'position': {'x': int(nav_l['x']), 'y': int(nav_l['y']), 'z': int(nav_l['z'])},
                                    'range': 1.6 if bank_l else 2.4, 'allow_partial': True, 'timeout': 3500,
                                }, record_step=False)
                                await self._refresh_obs(ctx)
                                cur_chk = ctx.obs.get('position') or cur_c3
                                approached = _dist3d(cur_chk, cand_lava) <= 4.5
                            if not approached:
                                self._unreachable_liquid_coords.add(('lava', cand_lava['x'], cand_lava['y'], cand_lava['z']))
                                continue
                            l_ok, l_res, _ = await self._substep(ctx, 'interact_with_item', {'position': cand_lava, 'item': 'bucket'})
                            await self._refresh_obs(ctx)
                            if int(ctx.inventory().get('lava_bucket', 0)) > 0 or (l_ok and not (isinstance(l_res, dict) and l_res.get('changed') is False)):
                                scooped_l = cand_lava
                                self._hot_stuff_achieved = True
                                res['hot_stuff'] = True
                                await self._safely_dump_lava(ctx, pool_pos=cand_lava)
                                break
                            self._unreachable_liquid_coords.add(('lava', cand_lava['x'], cand_lava['y'], cand_lava['z']))
                        # Walk back toward cached water pit if we moved away, then reclaim water_bucket
                        if isinstance(self._cached_water_pit, dict):
                            cur_ret = ctx.obs.get('position') or {}
                            if _dist3d(cur_ret, self._cached_water_pit) > 3.8:
                                await self._substep(ctx, 'navigate_1321', {
                                    'position': {'x': int(self._cached_water_pit['x']), 'y': int(self._cached_water_pit['y']) + 1, 'z': int(self._cached_water_pit['z'])},
                                    'range': 2.0, 'allow_partial': True, 'timeout': 4000,
                                }, record_step=False)
                                await self._refresh_obs(ctx)
                        await self._recover_cached_water_pit(ctx)
            res['water_ready'] = int(ctx.inventory().get('water_bucket', 0)) > 0
            return res

        # Case 4: Empty bucket + no water_bucket -> fill from water or ice
        if int(ctx.inventory().get('bucket', 0)) > 0 and int(ctx.inventory().get('water_bucket', 0)) <= 0:
            if water_sources:
                await self._try_scoop_water_bucket(ctx, radius=radius_water)
            elif allow_ice_melt:
                await self._try_melt_ice_for_water(ctx, radius=radius_water)
        res['water_ready'] = int(ctx.inventory().get('water_bucket', 0)) > 0
        return res

    async def _try_grab_one_gravel(self, ctx, *, radius=14):
        """Opportunistically pocket 1 nearby dry gravel block while on surface/stone layer for later flint_and_steel."""
        inv = ctx.inventory()
        if int(inv.get('gravel', 0)) > 0 or int(inv.get('flint', 0)) > 0 or int(inv.get('flint_and_steel', 0)) > 0:
            return False
        if self._nearest_hostile_dist(ctx) <= 6.5 or float(ctx.obs.get('health', 20)) < 12.0:
            return False
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': 'gravel', 'radius': radius, 'limit': 8}, record_step=False)
        if not (ok and isinstance(found, list)):
            return False
        cands = []
        for entry in found:
            pos = entry.get('position') if isinstance(entry, dict) else None
            if not isinstance(pos, dict):
                continue
            if abs(float(pos.get('y', cur_y)) - cur_y) > 4.0:
                continue
            cands.append((_dist3d(cur, pos), pos))
        for dist, pos in sorted(cands, key=lambda x: x[0])[:2]:
            if dist > 12.0 or self._nearest_hostile_dist(ctx) <= 6.5:
                break
            d_ok, _, _ = await self._substep(ctx, 'dig_block', {
                'position': {'x': int(pos['x']), 'y': int(pos['y']), 'z': int(pos['z'])},
                'collect': True,
            })
            await self._refresh_obs(ctx)
            inv2 = ctx.inventory()
            if d_ok and (int(inv2.get('gravel', 0)) > 0 or int(inv2.get('flint', 0)) > 0):
                return True
        return False

    async def _scan_surface_food_target(self, ctx, *, skip_positions=None, skip_entity_ids=None):
        """Find nearest eligible surface food target: hay_block, food animal, sweet_berry_bush, or dropped food."""
        skip_positions = skip_positions or set()
        skip_entity_ids = skip_entity_ids or set()
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))

        # 1) Hay blocks (highest value: 1 hay_block -> 9 wheat -> 3 bread!)
        ok_h, found_h, _ = await self._substep(ctx, 'find_blocks', {'block': 'hay_block', 'radius': 24, 'limit': 8}, record_step=False)
        if ok_h and isinstance(found_h, list):
            hays = []
            for entry in found_h:
                pos = entry.get('position') if isinstance(entry, dict) else None
                if not isinstance(pos, dict):
                    continue
                key = (int(pos['x']), int(pos['y']), int(pos['z']))
                if key in skip_positions or abs(key[1] - cur_y) > 10:
                    continue
                hays.append((_dist3d(cur, pos), key, pos))
            if hays:
                _, key, pos = min(hays, key=lambda x: x[0])
                return {'kind': 'hay_block', 'key': key, 'position': pos}

        # 2) Observed surface food animals (cow, sheep, pig, chicken)
        animals = []
        for e in _iter_entities(ctx.obs.get('nearby_entities')):
            if e.get('name') not in HUNT_MEAT or e.get('type') != 'animal' or e.get('id') is None:
                continue
            eid = int(e['id'])
            if eid in skip_entity_ids:
                continue
            ep = e.get('position') or e.get('pos')
            d = _dist3d(cur, ep)
            if d <= 24.0 and (ep is None or abs(float(ep.get('y', cur_y)) - cur_y) <= 10.0):
                animals.append((d, e))
        if animals:
            _, ent = min(animals, key=lambda x: x[0])
            return {'kind': 'animal', 'entity': ent}

        # 3) Sweet berry bushes (harvest via interact without damaging bush)
        ok_b, found_b, _ = await self._substep(ctx, 'find_blocks', {'block': 'sweet_berry_bush', 'radius': 24, 'limit': 8}, record_step=False)
        if ok_b and isinstance(found_b, list):
            bushes = []
            for entry in found_b:
                pos = entry.get('position') if isinstance(entry, dict) else None
                if not isinstance(pos, dict):
                    continue
                props = entry.get('properties') or {}
                age = props.get('age')
                if age is not None and int(age) < 2:
                    continue
                key = (int(pos['x']), int(pos['y']), int(pos['z']))
                if key in skip_positions or abs(key[1] - cur_y) > 8:
                    continue
                bushes.append((_dist3d(cur, pos), key, pos))
            if bushes:
                _, key, pos = min(bushes, key=lambda x: x[0])
                return {'kind': 'sweet_berry_bush', 'key': key, 'position': pos}

        # 4) Dropped food items (apples from leaves, dropped meats/bread/berries)
        drops = []
        for e in _iter_entities(ctx.obs.get('nearby_entities')):
            if e.get('type') not in ('item', 'object', 'drop') or e.get('id') is None:
                continue
            eid = int(e['id'])
            if eid in skip_entity_ids:
                continue
            item_name = str(e.get('item') or e.get('item_name') or e.get('name') or '').removeprefix('minecraft:')
            if item_name not in SURFACE_FOOD_DROPS:
                continue
            d = _dist3d(cur, e.get('position') or e.get('pos'))
            if d <= 16.0:
                drops.append((d, eid, item_name))
        if drops:
            _, eid, item_name = min(drops, key=lambda x: x[0])
            return {'kind': 'drop', 'entity_id': eid, 'item': item_name}

        return None

    async def _collect_surface_food_target(self, ctx, target, *, skip_positions, skip_entity_ids):
        """Collect one food target to completion (never aborted mid-collection by patrol countdown)."""
        kind = target['kind']
        if kind == 'hay_block':
            pos = target['position']
            key = target['key']
            d_ok, _, _ = await self._substep(ctx, 'dig_block', {
                'position': {'x': int(pos['x']), 'y': int(pos['y']), 'z': int(pos['z'])},
                'collect': True,
            })
            await self._refresh_obs(ctx)
            if d_ok:
                if int(ctx.inventory().get('hay_block', 0)) <= 0:
                    await self._pickup_valuable_drops(ctx, max_dist=5.0, targets=frozenset(('hay_block',)))
                await self._craft_bread_from_hay_and_wheat(ctx)
            else:
                skip_positions.add(key)
            return d_ok

        if kind == 'animal':
            ent = target['entity']
            eid = int(ent['id'])
            await self._equip_best_weapon(ctx)
            before_inv = dict(ctx.inventory())
            # Bounded 12s timeout per single animal prevents hanging on cliff/water animals.
            a_ok, _, _ = await self._substep(ctx, 'attack_entity', {'entity_id': eid, 'timeout': 12000})
            deadline = time.monotonic() + 1.0
            meat_names = HUNT_MEAT.get(ent.get('name'), RAW_MEATS)
            gained_meat = False
            while True:
                await self._refresh_obs(ctx)
                delta = _inv_delta(before_inv, ctx.inventory())
                if any(item in delta for item in meat_names):
                    gained_meat = True
                    break
                if not a_ok or time.monotonic() >= deadline:
                    if a_ok:
                        await self._pickup_valuable_drops(ctx, max_dist=5.5, targets=frozenset(meat_names))
                        delta = _inv_delta(before_inv, ctx.inventory())
                        gained_meat = any(item in delta for item in meat_names)
                    break
                await asyncio.sleep(0.1)
            skip_entity_ids.add(eid)
            return gained_meat

        if kind == 'sweet_berry_bush':
            pos = target['position']
            key = target['key']
            before_berries = int(ctx.inventory().get('sweet_berries', 0))
            i_ok, _, _ = await self._substep(ctx, 'interact', {
                'position': {'x': int(pos['x']), 'y': int(pos['y']), 'z': int(pos['z'])},
            })
            await self._refresh_obs(ctx)
            if int(ctx.inventory().get('sweet_berries', 0)) <= before_berries:
                await self._pickup_valuable_drops(ctx, max_dist=4.5, targets=frozenset(('sweet_berries',)))
            skip_positions.add(key)
            return i_ok or int(ctx.inventory().get('sweet_berries', 0)) > before_berries

        if kind == 'drop':
            eid = int(target['entity_id'])
            ok, _, _ = await self._substep(ctx, 'navigate_1321', {'entity_id': eid, 'range': 0.5, 'timeout': 3000}, record_step=False)
            await self._refresh_obs(ctx)
            skip_entity_ids.add(eid)
            if ok and (int(ctx.inventory().get('hay_block', 0)) > 0 or int(ctx.inventory().get('wheat', 0)) >= 3):
                await self._craft_bread_from_hay_and_wheat(ctx)
            return ok

        return False

    async def _run_surface_food_patrol(
        self, ctx, *, budget_sec=None, target_food=None,
        allow_nonzero_food=False, ignore_cooldown=False, waypoints=None,
    ):
        """One-shot surface-only food patrol (default: zero-food patrol after wood gathering).
        Rules:
        - NEVER runs underground (requires y >= 56.0).
        - By default triggers ONLY when total_food_portions == 0 and not on cooldown.
        - NEVER exits mid-collection while harvesting/hunting an active target.
        - Exits immediately when total_food_portions >= target_food (default 8).
        - Exits when no more food targets remain nearby AND countdown has expired.
        """
        budget = float(self.food_patrol_budget_sec if budget_sec is None else budget_sec)
        target_cnt = int(self.food_patrol_target if target_food is None else target_food)
        pos = ctx.obs.get('position') or {}
        if float(pos.get('y', 0.0)) < SURFACE_FOOD_PATROL_MIN_Y:
            return {'triggered': False, 'reason': 'underground'}
        tod = ctx.obs.get('time_of_day')
        if (ctx.obs.get('is_day') is False) or (isinstance(tod, (int, float)) and 12500 <= float(tod) <= 23500):
            return {'triggered': False, 'reason': 'night_time'}
        if not allow_nonzero_food and _total_food_portions(ctx.inventory()) > 0:
            return {'triggered': False, 'reason': 'already_has_food'}
        now = time.monotonic()
        if not ignore_cooldown and now < self._food_patrol_cooldown_until:
            return {'triggered': False, 'reason': 'cooldown'}
        if self._nearest_hostile_dist(ctx) <= 8.0:
            return {'triggered': False, 'reason': 'hostile_nearby'}

        start_pos = dict(pos)
        deadline = now + budget
        hard_deadline = deadline + 45.0
        if waypoints is None:
            waypoints = (
                (16, 0), (0, 16), (-16, 0), (0, -16),
                (24, 24), (-24, 24), (-24, -24), (24, -24),
            )
        wp_idx = 0
        skip_positions = set()
        skip_entity_ids = set()
        collected_targets = 0
        exit_reason = 'expired_no_targets'

        try:
            while collected_targets < 12 and time.monotonic() < hard_deadline:
                cur_pos = ctx.obs.get('position') or start_pos
                if float(cur_pos.get('y', 0.0)) < SURFACE_FOOD_PATROL_MIN_Y:
                    exit_reason = 'left_surface'
                    break
                if self._nearest_hostile_dist(ctx) <= 6.5:
                    exit_reason = 'hostile_nearby'
                    break
                if int(ctx.inventory().get('hay_block', 0)) > 0 or int(ctx.inventory().get('wheat', 0)) >= 3:
                    await self._craft_bread_from_hay_and_wheat(ctx)
                if _total_food_portions(ctx.inventory()) >= target_cnt:
                    exit_reason = 'target_reached'
                    break

                target = await self._scan_surface_food_target(
                    ctx, skip_positions=skip_positions, skip_entity_ids=skip_entity_ids,
                )
                if target is not None:
                    # Active collection runs to completion even if countdown expires during collection.
                    await self._collect_surface_food_target(
                        ctx, target, skip_positions=skip_positions, skip_entity_ids=skip_entity_ids,
                    )
                    collected_targets += 1
                    if _total_food_portions(ctx.inventory()) >= target_cnt:
                        exit_reason = 'target_reached'
                        break
                    continue

                # No visible food target nearby: exit early in barren biomes (0 targets after 3 hops & >=20s) or when countdown ends.
                if time.monotonic() >= deadline:
                    exit_reason = 'expired_no_targets'
                    break
                if collected_targets == 0 and wp_idx >= 3 and (time.monotonic() - now) >= min(20.0, budget):
                    exit_reason = 'expired_no_targets'
                    break
                if wp_idx < len(waypoints):
                    dx, dz = waypoints[wp_idx]
                    wp_idx += 1
                    wp = {'x': int(round(float(start_pos['x']) + dx)), 'z': int(round(float(start_pos['z']) + dz))}
                    await self._substep(ctx, 'navigate_1321', {'position': wp, 'allow_partial': True, 'timeout': 6000}, record_step=False)
                    await self._refresh_obs(ctx)
                else:
                    # Finished all short-range patrol waypoints with no targets found; wait not needed.
                    if time.monotonic() >= deadline:
                        exit_reason = 'expired_no_targets'
                        break
                    wp_idx = 0
                    break
        finally:
            self._food_patrol_cooldown_until = time.monotonic() + self.food_patrol_cooldown_sec

        return {
            'triggered': True,
            'reason': exit_reason,
            'food_portions': _total_food_portions(ctx.inventory()),
            'targets_processed': collected_targets,
        }

    async def _set_shield_posture(self, active: bool) -> bool:
        """Toggle official v1.3 /posture shield cleanly; fails silently on mocks/older servers."""
        if self.game is None or not hasattr(self.game, '_post'):
            return False
        try:
            body = {'shield': True} if active else {}
            await self.game._post('/posture', **body)
            return True
        except Exception:
            return False

    async def _raise_shield_facing(self, ctx, target_entity=None, hold_sec: float = 1.4) -> bool:
        """Aim at threat via official /look + raise offhand shield via /posture {'shield': True}.
        Never uses /use_item for shield because mc-agent-api findItem() omits offhand slot 45 (throws missing_item!).
        Always releases shield via /posture {} in finally."""
        if not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'shield'):
            return False
        if self.game is None or not hasattr(self.game, '_post'):
            return False
        if isinstance(target_entity, dict):
            try:
                if target_entity.get('id') is not None:
                    await self.game._post('/look', entity_id=int(target_entity['id']))
                else:
                    ep = target_entity.get('position') or target_entity.get('pos')
                    if isinstance(ep, dict) and all(k in ep for k in ('x', 'y', 'z')):
                        await self.game._post('/look', x=float(ep['x']), y=float(ep['y']) + 1.0, z=float(ep['z']))
            except Exception:
                pass
        raised = False
        try:
            res = await self.game._post('/posture', shield=True)
            raised = True
            if isinstance(res, dict) and res.get('blocking') is False:
                return False
            await asyncio.sleep(max(0.1, float(hold_sec)))
            return True
        except Exception:
            return False
        finally:
            if raised:
                await self._set_shield_posture(False)

    async def _run_escape_and_heal(self, ctx, args):
        safe_dist = int(args.get('min_safe_distance', 12))
        shield_raised = False
        try:
            c_dist, c_ent = self._find_close_creeper(ctx, max_dist=4.8, max_dy=2.5)
            if c_ent is not None:
                await self._creeper_blast_shield_reflex(ctx, c_ent, dist=c_dist)
            pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
            hostiles = [e for e in _iter_entities(ctx.obs.get('nearby_entities'))
                        if e.get('type') == 'hostile' and _dist3d(pos, e.get('position') or e.get('pos')) <= 20.0]
            await self._equip_best_weapon(ctx)
            has_shield = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'shield')
            if has_shield and int(ctx.inventory().get('shield', 0)) > 0 and _slot_item_name(ctx.obs.get('offhand_item')) != 'shield':
                await self._substep(ctx, 'equip', {'item': 'shield', 'slot': 'off-hand'})
            nearest = min((_dist3d(pos, h.get('position') or h.get('pos')) for h in hostiles), default=float('inf'))
            ranged_hostiles = sorted(
                [
                    h for h in hostiles
                    if str(h.get('name', '')).lower() in ('skeleton', 'stray', 'bogged', 'pillager', 'witch', 'blaze', 'ghast')
                    and _dist3d(pos, h.get('position') or h.get('pos')) <= 16.0
                ],
                key=lambda h: _dist3d(pos, h.get('position') or h.get('pos')),
            )
            ranged_close = bool(ranged_hostiles)
            cur_ey = float(pos.get('y', 64))
            in_water = bool(ctx.obs.get('in_water') or ctx.obs.get('submerged'))

            # Shield-first reflex against ranged attackers via official /look + /posture {'shield': True}!
            # Works cleanly with offhand slot 45 (never hits /use_item missing_item bug) and prevents taking free arrows.
            if has_shield and ranged_hostiles and (in_water or cur_ey < 56.0 or float(ctx.obs.get('health', 20)) <= 14.0):
                await self._raise_shield_facing(ctx, ranged_hostiles[0], hold_sec=1.4)

            ate = False
            if nearest > 6.0:
                ate = await self._eat_if_needed(ctx, max_health=16, force_if_hungry=True)
            weapon = _has_any(ctx.inventory(), ctx.obs.get('held_item'), MELEE_WEAPONS)
            close_non_creeper = [
                h for h in hostiles
                if str(h.get('name', '')).lower() not in ('creeper', 'skeleton', 'stray', 'bogged')
                and _dist3d(pos, h.get('position') or h.get('pos')) <= 3.2 and h.get('id') is not None
            ]
            if weapon and close_non_creeper and float(ctx.obs.get('health', 20)) >= 10.0:
                await self._substep(ctx, 'attack_1321', {
                    'entity_id': int(close_non_creeper[0]['id']), 'max_hits': 2, 'chase': False, 'feedback': True, 'timeout': 1500,
                })
                await self._refresh_obs(ctx)
                pos = ctx.obs.get('position') or pos

            # Ensure persistent /posture shield is lowered BEFORE sprinting so movement isn't slowed!
            if ctx.obs.get('blocking'):
                await self._set_shield_posture(False)

            ux, uz = _repulsion_direction(pos, hostiles)
            cur_ey = float(pos.get('y', 64))
            in_water = bool(ctx.obs.get('in_water') or ctx.obs.get('submerged'))
            nav_extra = {'allow_partial': True, 'stop_on': ['death']}
            if in_water:
                nav_extra['allow_water'] = True

            # Try primary repulsion heading first, then rotated side/diagonal headings if blocked!
            angles = (0.0, 0.7854, -0.7854, 1.5708, -1.5708, 2.3562, -2.3562)
            retreated = False
            barricaded = False
            aborted_dead = False
            start_x, start_z = float(pos['x']), float(pos['z'])

            if cur_ey < 56.0:
                # Wave-40 (P0-4D): Underground/cavern escape MUST stay on bounded same-Y local hops (never 2D cliff drop).
                # Cap total failed hops when in water / under ranged fire so we NEVER burn 16s eating arrows before shielding/barricading!
                ug_dist = min(6, max(4, safe_dist // 2))
                max_ug_tries = 3 if (in_water or ranged_close) else 5
                ug_timeout = 2200 if (in_water or ranged_close) else 3500
                ug_tries = 0
                for dist_try in (ug_dist, max(3, ug_dist // 2)):
                    for ang in angles:
                        if ug_tries >= max_ug_tries:
                            break
                        ug_tries += 1
                        ca, sa = math.cos(ang), math.sin(ang)
                        rx, rz = ux * ca - uz * sa, ux * sa + uz * ca
                        escape_pos = {
                            'x': int(round(start_x + rx * dist_try)),
                            'y': int(math.floor(cur_ey)),
                            'z': int(round(start_z + rz * dist_try)),
                        }
                        ok_mv, _, err_mv = await self._substep(
                            ctx, 'navigate_1321',
                            {'position': escape_pos, 'timeout': ug_timeout, **nav_extra},
                        )
                        if ok_mv:
                            retreated = True
                            break
                        if isinstance(err_mv, dict) and err_mv.get('code') in ('dead', 'not_ready'):
                            aborted_dead = True
                            break
                    if retreated or aborted_dead or ug_tries >= max_ug_tries:
                        break
                # Dead-end cave / water-trap fallback: aim offhand shield via /look + /posture FIRST, then place 2-block barricade!
                if not retreated and not aborted_dead and hostiles:
                    nearest_h = ranged_hostiles[0] if ranged_hostiles else min(hostiles, key=lambda h: _dist3d(pos, h.get('position') or h.get('pos')))
                    if has_shield and (ranged_close or nearest <= 8.0):
                        await self._raise_shield_facing(ctx, nearest_h, hold_sec=1.4)
                    barricaded = await self._place_creeper_blast_shield(ctx, nearest_h)
            else:
                for idx_ang, ang in enumerate((0.0, 0.7854, -0.7854, 1.5708, -1.5708)):
                    ca, sa = math.cos(ang), math.sin(ang)
                    rx, rz = ux * ca - uz * sa, ux * sa + uz * ca
                    escape_pos = {
                        'x': int(round(start_x + rx * safe_dist)),
                        'z': int(round(start_z + rz * safe_dist)),
                    }
                    ok_mv, _, _ = await self._substep(
                        ctx, 'navigate_1321',
                        {'position': escape_pos, 'timeout': 7000 if idx_ang == 0 else 5000, **nav_extra},
                    )
                    if ok_mv:
                        retreated = True
                        break
                if not retreated:
                    escape_pos = {'x': int(round(start_x + ux * safe_dist)), 'z': int(round(start_z + uz * safe_dist))}
                    retreated = await self._stepwise_move(ctx, escape_pos, max_hop=10.0, arrival_dist=2.0, stop_on=['death'])

            await self._refresh_obs(ctx)
            # Briefly raise shield only if still under ranged fire and eating/stationary, then always reset in finally.
            if not ate and self._nearest_hostile_dist(ctx) > 6.0:
                ate = await self._eat_if_needed(ctx, max_health=18, force_if_hungry=True)
            pos_after = ctx.obs.get('position') or pos
            moved_dist = math.hypot(float(pos_after.get('x', start_x)) - start_x, float(pos_after.get('z', start_z)) - start_z)
            nearest_after = min(
                (_dist3d(pos_after, e.get('position') or e.get('pos')) for e in _iter_entities(ctx.obs.get('nearby_entities')) if e.get('type') == 'hostile'),
                default=None,
            )
            actually_escaped = bool(
                retreated or barricaded or moved_dist >= 2.0
                or (nearest_after is not None and nearest_after > nearest + 2.0)
            )
            return True, {
                'retreated': actually_escaped,
                'barricaded': barricaded,
                'moved_dist': round(moved_dist, 2),
                'ate': ate,
                'health': ctx.obs.get('health'),
                'food': ctx.obs.get('food'),
                'nearest_hostile_dist': round(nearest_after, 2) if nearest_after is not None else None,
            }
        finally:
            if shield_raised:
                await self._set_shield_posture(False)


    async def _climb_out_of_pit_with_blocks(self, ctx, target_y: float = 64.0, max_steps: int = 10) -> int:
        """Wave-42 (W42-3B): Escape a shallow pit/riverbed/cave (Y<63) even with 0 pickaxes using carried dirt/cobble!
        Builds a safe 1-block-per-step staircase (clearing only air or hand-diggable soft blocks overhead) up to target_y."""
        passable = {'air', 'cave_air', 'void_air', 'water', 'flowing_water', 'short_grass', 'tall_grass', 'fern', 'seagrass', 'tall_seagrass', 'dead_bush', 'snow'}
        soft_dig = {'dirt', 'grass_block', 'sand', 'gravel', 'clay', 'mud', 'snow_block', 'oak_leaves', 'birch_leaves', 'spruce_leaves', 'dark_oak_leaves', 'acacia_leaves', 'jungle_leaves', 'mangrove_leaves', 'cherry_leaves'}
        scaffold_order = ('dirt', 'cobblestone', 'cobbled_deepslate', 'gravel', 'sand', 'stone', 'deepslate', 'netherrack')
        cardinals = (('north', 0, -1, 'north'), ('east', 1, 0, 'east'), ('south', 0, 1, 'south'), ('west', -1, 0, 'west'))
        climbed = 0
        for _ in range(max_steps):
            cur = ctx.obs.get('position') or {}
            if 'y' not in cur or float(cur.get('y', 64)) >= target_y:
                break
            if self._nearest_hostile_dist(ctx) <= 7.0 or bool(ctx.obs.get('submerged')):
                break
            inv = ctx.inventory()
            scaf = next((m for m in scaffold_order if int(inv.get(m, 0)) > 0), None)
            if not scaf:
                break
            fx, fy, fz = int(math.floor(float(cur['x']))), int(math.floor(float(cur['y']))), int(math.floor(float(cur['z'])))
            ok_ov, res_ov, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': fx, 'y': fy + 2, 'z': fz}}, record_step=False)
            ov_name = str((res_ov or {}).get('name', '')) if (ok_ov and isinstance(res_ov, dict)) else ''
            if ov_name not in passable and ov_name not in soft_dig:
                break
            if ov_name in soft_dig:
                d_ov, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': fx, 'y': fy + 2, 'z': fz}, 'collect': False}, record_step=False)
                if not d_ov:
                    break
            stepped = False
            for _, dx, dz, side_face in cardinals:
                nx, ny, nz = fx + dx, fy + 1, fz + dz
                ok_h, r_h, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': nx, 'y': ny + 1, 'z': nz}}, record_step=False)
                ok_f, r_f, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': nx, 'y': ny, 'z': nz}}, record_step=False)
                ok_b, r_b, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': nx, 'y': fy, 'z': nz}}, record_step=False)
                nh = str((r_h or {}).get('name', '')) if (ok_h and isinstance(r_h, dict)) else ''
                nf = str((r_f or {}).get('name', '')) if (ok_f and isinstance(r_f, dict)) else ''
                nb = str((r_b or {}).get('name', '')) if (ok_b and isinstance(r_b, dict)) else ''
                if nh not in passable and nh not in soft_dig:
                    continue
                if nf not in passable and nf not in soft_dig:
                    continue
                if nh in soft_dig:
                    await self._substep(ctx, 'dig_block', {'position': {'x': nx, 'y': ny + 1, 'z': nz}, 'collect': False}, record_step=False)
                if nf in soft_dig:
                    await self._substep(ctx, 'dig_block', {'position': {'x': nx, 'y': ny, 'z': nz}, 'collect': False}, record_step=False)
                if nb in passable:
                    ok_u, r_u, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': nx, 'y': fy - 1, 'z': nz}}, record_step=False)
                    nu = str((r_u or {}).get('name', '')) if (ok_u and isinstance(r_u, dict)) else ''
                    if nu and nu not in passable:
                        p_ok, _, _ = await self._substep(ctx, 'place_block', {
                            'item': scaf, 'reference_position': {'x': nx, 'y': fy - 1, 'z': nz}, 'face': 'up',
                        }, record_step=False)
                    else:
                        # Bridge (nx, fy-1, nz) from solid floor (fx, fy-1, fz) first, then stack (nx, fy, nz) on top!
                        p_br, _, _ = await self._substep(ctx, 'place_block', {
                            'item': scaf, 'reference_position': {'x': fx, 'y': fy - 1, 'z': fz}, 'face': side_face,
                        }, record_step=False)
                        if not p_br:
                            continue
                        p_ok, _, _ = await self._substep(ctx, 'place_block', {
                            'item': scaf, 'reference_position': {'x': nx, 'y': fy - 1, 'z': nz}, 'face': 'up',
                        }, record_step=False)
                    if not p_ok:
                        continue
                m_ok, _, _ = await self._substep(ctx, 'navigate_1321', {
                    'position': {'x': nx, 'y': ny, 'z': nz}, 'range': 0.8, 'timeout': 4000, 'allow_partial': False,
                }, record_step=False)
                await self._refresh_obs(ctx)
                after = ctx.obs.get('position') or cur
                if m_ok and float(after.get('y', fy)) >= fy + 0.8:
                    climbed += 1
                    stepped = True
                    break
            if not stepped:
                break
        return climbed

    async def _run_gather_wood_and_tools(self, ctx, args):
        if self._is_trapped_zero_pickaxe_underground(ctx):
            await self._emergency_zero_pickaxe_underground_escape(ctx, allow_respawn=False)
        req_logs = int(args.get('target_logs', 11))
        # Wave-39C: Stock full progression wood upfront (>=11 logs / 44 plank-equiv: wooden+stone+iron+diamond sticks,
        # pocket+backup crafting_table, shield, and emergency no-coal smelting fuel) unless a small unit test explicitly requests <4.
        target_logs = max(11, req_logs) if req_logs >= 4 else max(1, req_logs)
        target_wood_equiv = max(44, target_logs * 4) if req_logs >= 4 else max(4, target_logs * 4)

        def _wood_equiv(inv_w):
            return (
                _count_matching(inv_w, WOOD_LOGS) * 4
                + _count_matching(inv_w, PLANK_TYPES)
                + (int(inv_w.get('stick', 0)) // 2)
                + int(inv_w.get('crafting_table', 0)) * 4
            )
        await self._escape_water_to_dry_ground(ctx)
        if self._is_dangerous_surface_night(ctx):
            has_any_pick_sn = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
            if self._nearest_hostile_dist(ctx) <= (7.5 if has_any_pick_sn else 16.0):
                await self._run_escape_and_heal(ctx, {'min_safe_distance': 16})
                await self._refresh_obs(ctx)
            if self._is_dangerous_surface_night(ctx) and self._nearest_hostile_dist(ctx) <= (7.5 if has_any_pick_sn else 12.0):
                return False, {'reason': 'night_hostile_danger', 'nearest_hostile_dist': round(self._nearest_hostile_dist(ctx), 2)}
        inv_wood0 = ctx.inventory()
        pre_logs = _count_matching(inv_wood0, WOOD_LOGS)
        pre_planks = _count_matching(inv_wood0, PLANK_TYPES)
        pre_sticks = int(inv_wood0.get('stick', 0))
        pre_tables = int(inv_wood0.get('crafting_table', 0))
        existing_logs = pre_logs
        cur_y_wood = float((ctx.obs.get('position') or {}).get('y', 64))
        skip_underground_wood = False
        if cur_y_wood < 48.0 and existing_logs < target_logs and pre_planks < 12:
            # Never blindly wander 24 blocks in 4 directions inside dark caves looking for surface trees (world-02!).
            has_local_logs = False
            for log_type in ('oak_log', 'birch_log', 'spruce_log', 'dark_oak_log', 'acacia_log', 'jungle_log'):
                f_ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': log_type, 'radius': 20, 'limit': 2}, record_step=False)
                if f_ok and isinstance(found, list) and found:
                    has_local_logs = True
                    break
            if not has_local_logs:
                skip_underground_wood = True
                # Wave-36B: 1 leftover plank cannot craft sticks (needs 2) or crafting_table (needs 4)!
                if existing_logs == 0 and (pre_planks < 2 or (pre_tables <= 0 and pre_planks < 4)):
                    return False, {'reason': 'underground_no_trees', 'y': cur_y_wood}
        wood_loop_start = time.monotonic()
        if not skip_underground_wood and _wood_equiv(ctx.inventory()) < target_wood_equiv:
            nearby = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
            candidates = [b for b in WOOD_LOGS if b in nearby] + [b for b in WOOD_LOGS if b not in nearby]
            extra_wood = [b for b in ALL_WOOD_BLOCKS if b not in WOOD_LOGS]
            tried_trunks = set()
            explorer = self._surface_explorer
            max_explore_steps = 12
            explored = 0
            water_blocked_log_types = set()
            water_blocked_patches = set()
            while _wood_equiv(ctx.inventory()) < target_wood_equiv and explored <= max_explore_steps and (time.monotonic() - wood_loop_start) < 180.0:
                if self._is_dangerous_surface_night(ctx):
                    # At night on surface, if we already have >=3 logs (enough for table + wooden_pickaxe to mine underground), stop chopping and craft now!
                    if _count_matching(ctx.inventory(), WOOD_LOGS) * 4 + _count_matching(ctx.inventory(), PLANK_TYPES) >= 12:
                        break
                    await self._run_escape_and_heal(ctx, {'min_safe_distance': 16})
                    await self._refresh_obs(ctx)
                    if self._is_dangerous_surface_night(ctx) and self._nearest_hostile_dist(ctx) <= 12.0:
                        break
                gathered_round = False
                need = max(1, (target_wood_equiv - _wood_equiv(ctx.inventory()) + 3) // 4)
                unsafe_water_collects = 0
                for log_type in candidates:
                    if log_type in water_blocked_log_types:
                        continue
                    ok, c_res, _ = await self._substep(ctx, 'collect_blocks', {'block': log_type, 'count': need, 'radius': 48})
                    await self._refresh_obs(ctx)
                    if ok or _count_matching(ctx.inventory(), WOOD_LOGS) > existing_logs:
                        existing_logs = _count_matching(ctx.inventory(), WOOD_LOGS)
                        water_blocked_log_types.discard(log_type)
                        gathered_round = True
                        break
                    c_code = c_res.get('code') if isinstance(c_res, dict) else None
                    c_msg = str(c_res.get('message', '') if isinstance(c_res, dict) else '').lower()
                    if c_code == 'unsafe_route' and 'water' in c_msg:
                        water_blocked_log_types.add(log_type)
                        unsafe_water_collects += 1
                        if unsafe_water_collects >= 2:
                            break
                if _wood_equiv(ctx.inventory()) >= target_wood_equiv:
                    break
                # Walk to distinct tree trunks (or village/mineshaft wood/planks) visible within 80 blocks.
                if not gathered_round:
                    scan_types = list(candidates) + [b for b in extra_wood if b in nearby] + [b for b in VILLAGE_PLANK_BLOCKS if b in nearby]
                    for log_type in scan_types:
                        if _wood_equiv(ctx.inventory()) >= target_wood_equiv:
                            break
                        f_ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': log_type, 'radius': 64, 'limit': 40}, record_step=False)
                        if not (f_ok and isinstance(found, list) and found):
                            continue
                        cur_p = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                        trunks = []
                        seen_cols = set()
                        for entry in found:
                            tp = entry.get('position') if isinstance(entry, dict) else None
                            if not isinstance(tp, dict):
                                continue
                            col = (log_type, int(tp['x']), int(tp['z']))
                            patch_k = (int(tp['x']) // 8, int(tp['z']) // 8)
                            if col in seen_cols or col in tried_trunks or patch_k in water_blocked_patches:
                                continue
                            seen_cols.add(col)
                            trunks.append((_dist3d(cur_p, tp), col, tp))
                        trunks.sort(key=lambda item: item[0])
                        for _, col, tp in trunks[:4]:
                            tried_trunks.add(col)
                            explorer.lock_toward(cur_p.get('x', 0), cur_p.get('z', 0), tp['x'], tp['z'])
                            err_before_tr = len(ctx.errors)
                            await self._stepwise_move(ctx, {'x': int(tp['x']), 'z': int(tp['z'])}, max_hop=18.0, arrival_dist=6.0)
                            await self._refresh_obs(ctx)
                            # Wave-39E: If a visible tree trunk across a river/channel was blocked by deep water during safe daytime,
                            # use allow_water to swim across to it (with oxygen guard)!
                            cur_tr2 = ctx.obs.get('position') or cur_p
                            tr_water_err = any(
                                isinstance(e, dict) and ('water' in str(e.get('message', '')).lower() or e.get('code') == 'unsafe_route')
                                for e in ctx.errors[err_before_tr:]
                            )
                            _oxy_tr = ctx.obs.get('oxygen')
                            _oxy_tr_ok = (_oxy_tr is None or float(_oxy_tr) >= 14.0) and not bool(ctx.obs.get('submerged'))
                            if (
                                _dist3d(cur_tr2, tp) > 8.0
                                and (tr_water_err or 'water' in nearby or 'flowing_water' in nearby)
                                and not self._is_dangerous_surface_night(ctx)
                                and float(ctx.obs.get('health', 20)) >= 14.0
                                and _oxy_tr_ok
                            ):
                                await self._substep(ctx, 'navigate_1321', {
                                    'position': {'x': int(tp['x']), 'z': int(tp['z'])},
                                    'allow_partial': True, 'timeout': 8000, 'allow_water': True,
                                }, record_step=False)
                                await self._refresh_obs(ctx)
                                _oxy_tr2 = ctx.obs.get('oxygen')
                                if bool(ctx.obs.get('submerged')) or (_oxy_tr2 is not None and float(_oxy_tr2) < 15.0):
                                    await self._escape_water_to_dry_ground(ctx)
                                    await self._refresh_obs(ctx)
                            need_now = max(1, target_logs - _count_matching(ctx.inventory(), WOOD_LOGS))
                            c_ok, c_tr_res, _ = await self._substep(ctx, 'collect_blocks', {'block': log_type, 'count': need_now, 'radius': 24})
                            await self._refresh_obs(ctx)
                            if not c_ok and _count_matching(ctx.inventory(), WOOD_LOGS) <= existing_logs:
                                # Coastal trees often trigger collect_blocks unsafe_route even when standing right next to trunk (world-05): dig trunk directly!
                                cur_t = ctx.obs.get('position') or cur_p
                                if _dist3d(cur_t, tp) <= 4.5:
                                    await self._substep(ctx, 'dig_block', {'position': {'x': int(tp['x']), 'y': int(tp['y']), 'z': int(tp['z'])}, 'collect': True})
                                    await self._refresh_obs(ctx)
                                elif isinstance(c_tr_res, dict) and c_tr_res.get('code') == 'unsafe_route' and 'water' in str(c_tr_res.get('message', '')).lower():
                                    water_blocked_patches.add((int(tp['x']) // 8, int(tp['z']) // 8))
                            if c_ok or _count_matching(ctx.inventory(), WOOD_LOGS) > existing_logs or _wood_equiv(ctx.inventory()) >= target_wood_equiv:
                                existing_logs = _count_matching(ctx.inventory(), WOOD_LOGS)
                                gathered_round = True
                                break
                        if gathered_round:
                            break
                if _wood_equiv(ctx.inventory()) >= target_wood_equiv:
                    break
                # In deserts/badlands with 0 logs, opportunistically grab village planks (radius 64) or dead_bush for sticks.
                if not gathered_round and explored in (0, 4, 8):
                    for pb in VILLAGE_PLANK_BLOCKS:
                        f_ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': pb, 'radius': 64, 'limit': 6}, record_step=False)
                        if f_ok and isinstance(found, list) and found:
                            tp = found[0].get('position') if isinstance(found[0], dict) else None
                            if isinstance(tp, dict):
                                await self._stepwise_move(ctx, {'x': int(tp['x']), 'z': int(tp['z'])}, max_hop=18.0, arrival_dist=5.0)
                                await self._substep(ctx, 'collect_blocks', {'block': pb, 'count': 12, 'radius': 16})
                                await self._refresh_obs(ctx)
                                if _count_matching(ctx.inventory(), PLANK_TYPES) >= 12:
                                    gathered_round = True
                                    break
                    if not gathered_round and int(ctx.inventory().get('stick', 0)) < 4 and 'dead_bush' in nearby:
                        await self._substep(ctx, 'collect_blocks', {'block': 'dead_bush', 'count': 4, 'radius': 16}, record_step=False)
                        await self._refresh_obs(ctx)
                if _wood_equiv(ctx.inventory()) >= target_wood_equiv:
                    break
                if not gathered_round and explored < max_explore_steps:
                    explored += 1
                    cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                    sx, sy, sz = float(cur.get('x', 0)), float(cur.get('y', 64)), float(cur.get('z', 0))
                    # Beacon steering: lock heading toward visible forest leaves within 64 blocks
                    beacon_hit = False
                    for leaf in FOREST_BEACON_BLOCKS:
                        l_ok, l_found, _ = await self._substep(ctx, 'find_blocks', {'block': leaf, 'radius': 64, 'limit': 6}, record_step=False)
                        if l_ok and isinstance(l_found, list) and l_found:
                            lp = l_found[0].get('position') if isinstance(l_found[0], dict) else None
                            if isinstance(lp, dict):
                                explorer.lock_toward(sx, sz, lp['x'], lp['z'])
                                beacon_hit = True
                                break
                    wp = explorer.propose_waypoint(sx, sz, step=18)
                    err_before_wp = len(ctx.errors)
                    _oxy_wp = ctx.obs.get('oxygen')
                    _oxy_wp_ok = (_oxy_wp is None or float(_oxy_wp) >= 14.0) and not bool(ctx.obs.get('submerged'))
                    if wp.get('force_swim_out'):
                        can_swim_day = (not self._is_dangerous_surface_night(ctx)) and float(ctx.obs.get('health', 20)) >= 14.0 and _oxy_wp_ok
                        await self._substep(ctx, 'navigate_1321', {
                            'position': {'x': wp['x'], 'z': wp['z']},
                            'allow_partial': True, 'timeout': 8000, 'allow_water': can_swim_day,
                        }, record_step=False)
                        await self._refresh_obs(ctx)
                        _oxy_wp2 = ctx.obs.get('oxygen')
                        if bool(ctx.obs.get('submerged')) or (_oxy_wp2 is not None and float(_oxy_wp2) < 15.0):
                            await self._escape_water_to_dry_ground(ctx)
                    else:
                        await self._stepwise_move(ctx, {'x': wp['x'], 'z': wp['z']}, max_hop=14.0)
                    await self._refresh_obs(ctx)
                    end_p = ctx.obs.get('position') or cur
                    ex, ey, ez = float(end_p.get('x', sx)), float(end_p.get('y', sy)), float(end_p.get('z', sz))
                    in_w = bool(ctx.obs.get('in_water') or ctx.obs.get('submerged'))
                    wb_now = any(
                        isinstance(e, dict) and ('water' in str(e.get('message', '')).lower() or e.get('code') == 'unsafe_route')
                        for e in ctx.errors[err_before_wp:]
                    )
                    water_near = ('water' in nearby) or ('flowing_water' in nearby)
                    moved_ok = explorer.record_move(sx, sz, ex, ez, wp, in_water=in_w, water_blocked=wb_now)
                    if not moved_ok:
                        trap = explorer.classify_trap(ey, in_water=in_w, water_nearby=water_near)
                        if trap == 'high_peak_descend':
                            # Barren mountain peak (e.g. world-07 Y=119): step toward lowest reachable grass/dirt/leaves or carve 1x2 downward staircase!
                            descended = False
                            best_low = None
                            for blk_t in (*FOREST_BEACON_BLOCKS[:4], *LOWLAND_TERRAIN_BLOCKS):
                                ok_l, found_l, _ = await self._substep(ctx, 'find_blocks', {'block': blk_t, 'radius': 64, 'limit': 12}, record_step=False)
                                if ok_l and isinstance(found_l, list):
                                    for e_l in found_l:
                                        pos_l = e_l.get('position') if isinstance(e_l, dict) else None
                                        if isinstance(pos_l, dict) and float(pos_l.get('y', ey)) < ey - 2.0:
                                            if best_low is None or float(pos_l['y']) < float(best_low['y']):
                                                best_low = pos_l
                            if best_low is not None:
                                explorer.lock_toward(ex, ez, best_low['x'], best_low['z'])
                                await self._stepwise_move(ctx, {'x': int(best_low['x']), 'z': int(best_low['z'])}, max_hop=8.0)
                                await self._refresh_obs(ctx)
                                np_p = ctx.obs.get('position') or end_p
                                if math.hypot(float(np_p.get('x', ex)) - ex, float(np_p.get('z', ez)) - ez) >= 3.0 or float(np_p.get('y', ey)) <= ey - 2.0:
                                    descended = True
                            if not descended:
                                # Wave-37C (world-03 Y=124 peak unsupported_floor + mountain water spring):
                                # Try all 4 cardinal staircases AND daytime allow_water escape toward lowland!
                                card_order = [explorer.current_cardinal()] + [c for c in ('north', 'east', 'south', 'west') if c != explorer.current_cardinal()]
                                for cd_hp in card_order:
                                    ok_sc, _, _ = await self._substep(ctx, 'dig_staircase', {'direction': cd_hp, 'steps': 6}, record_step=False)
                                    await self._refresh_obs(ctx)
                                    np_sc = ctx.obs.get('position') or end_p
                                    if ok_sc or float(np_sc.get('y', ey)) <= ey - 2.0 or math.hypot(float(np_sc.get('x', ex)) - ex, float(np_sc.get('z', ez)) - ez) >= 2.5:
                                        descended = True
                                        break
                                if not descended and (not self._is_dangerous_surface_night(ctx)) and float(ctx.obs.get('health', 20)) >= 14.0:
                                    hp_tgt = {'x': int(best_low['x']), 'z': int(best_low['z'])} if best_low is not None else explorer.propose_waypoint(ex, ez, step=22)
                                    await self._substep(ctx, 'navigate_1321', {
                                        'position': {'x': hp_tgt['x'], 'z': hp_tgt['z']},
                                        'allow_partial': True, 'timeout': 8000, 'allow_water': True,
                                    }, record_step=False)
                                    await self._refresh_obs(ctx)
                        elif trap == 'basin_climb_out' or ey < 63.0:
                            # Wave-36C + Wave-42 (W42-3B): Escape shallow basin/pit/riverbed (e.g. w02 Y=55 with 87 dirt & 0 pickaxe)!
                            has_pick_bc = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
                            can_swim_bc = (not self._is_dangerous_surface_night(ctx)) and float(ctx.obs.get('health', 20)) >= 14.0
                            escaped_bc = False
                            if not has_pick_bc and can_swim_bc and ('water' in nearby or 'flowing_water' in nearby):
                                swim_wp = explorer.propose_waypoint(ex, ez, step=24)
                                await self._substep(ctx, 'navigate_1321', {
                                    'position': {'x': swim_wp['x'], 'z': swim_wp['z']},
                                    'allow_partial': True, 'timeout': 9000, 'allow_water': True,
                                }, record_step=False)
                                await self._refresh_obs(ctx)
                                p_bc = ctx.obs.get('position') or end_p
                                escaped_bc = (float(p_bc.get('y', ey)) >= 63.0 or math.hypot(float(p_bc.get('x', ex)) - ex, float(p_bc.get('z', ez)) - ez) >= 4.0)
                            if not escaped_bc and has_pick_bc:
                                from .nether_portal import CARDINAL_HEADINGS, NetherPortalBuilder
                                cl_bc = NetherPortalBuilder(self, ctx)
                                for h_bc in (explorer.current_cardinal(), *[h for h in CARDINAL_HEADINGS if h != explorer.current_cardinal()]):
                                    up_bc = await cl_bc._ascend_staircase_steps(h_bc, steps=max(6, min(12, int(66.0 - ey))))
                                    await self._refresh_obs(ctx)
                                    if up_bc >= 2:
                                        escaped_bc = True
                                        break
                            if not escaped_bc and float((ctx.obs.get('position') or end_p).get('y', ey)) < 63.0:
                                await self._climb_out_of_pit_with_blocks(ctx, target_y=64.0, max_steps=min(12, max(4, int(66.0 - ey))))
                                await self._refresh_obs(ctx)
                        elif trap == 'island_swim':
                            # Tiny island surrounded by water: commit to daytime swimming across water along locked heading (with oxygen guard)!
                            _oxy_is = ctx.obs.get('oxygen')
                            _oxy_is_ok = (_oxy_is is None or float(_oxy_is) >= 14.0) and not bool(ctx.obs.get('submerged'))
                            can_swim_is = (not self._is_dangerous_surface_night(ctx)) and float(ctx.obs.get('health', 20)) >= 14.0 and _oxy_is_ok
                            swim_wp = explorer.propose_waypoint(ex, ez, step=24)
                            await self._substep(ctx, 'navigate_1321', {
                                'position': {'x': swim_wp['x'], 'z': swim_wp['z']},
                                'allow_partial': True, 'timeout': 9000, 'allow_water': can_swim_is,
                            }, record_step=False)
                            await self._refresh_obs(ctx)
                            _oxy_is2 = ctx.obs.get('oxygen')
                            if bool(ctx.obs.get('submerged')) or (_oxy_is2 is not None and float(_oxy_is2) < 15.0):
                                await self._escape_water_to_dry_ground(ctx)
                                await self._refresh_obs(ctx)
                    elif not wp.get('force_swim_out') and in_w:
                        await self._escape_water_to_dry_ground(ctx)
                    if moved_ok:
                        water_blocked_log_types.clear()
                    nearby = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
                    candidates = [b for b in WOOD_LOGS if b in nearby] + [b for b in candidates if b not in nearby]
                else:
                    explored += 1
        await self._ensure_planks(ctx, 18)
        # Hard plank reservation (fixes world-05 stick=10 planks=0 deadlock!):
        # Always reserve planks needed for crafting_table (4) + wooden_pickaxe (3) BEFORE crafting sticks!
        need_table_planks = 0 if int(ctx.inventory().get('crafting_table', 0)) > 0 else 4
        need_pick_planks = 0 if _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES) else 3
        reserve_planks = need_table_planks + need_pick_planks
        planks_now = _count_matching(ctx.inventory(), PLANK_TYPES)
        sticks_now = int(ctx.inventory().get('stick', 0))
        if sticks_now < 12 and planks_now >= reserve_planks + 6:
            await self._safe_craft(ctx, 'stick', 12)
        elif sticks_now < 8 and planks_now >= reserve_planks + 4:
            await self._safe_craft(ctx, 'stick', 8)
        elif sticks_now < 2 and planks_now >= reserve_planks + 2:
            await self._safe_craft(ctx, 'stick', 4)
        elif sticks_now < 4 and need_pick_planks == 0 and planks_now >= need_table_planks + 2:
            await self._safe_craft(ctx, 'stick', 4)
        had_pick_entry = bool(_has_any(inv_wood0, ctx.obs.get('held_item'), PICKAXES))
        crafted = []
        for item_name in ('wooden_pickaxe', 'wooden_sword', 'wooden_axe'):
            if item_name != 'wooden_pickaxe' and not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
                continue
            if int(ctx.inventory().get(item_name, 0)) <= 0:
                if int(ctx.inventory().get('stick', 0)) < 2 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                    await self._safe_craft(ctx, 'stick', 4)
                c_ok, _ = await self._safe_craft(ctx, item_name, 1)
                if c_ok:
                    crafted.append(item_name)
                    await self._refresh_obs(ctx)
        await self._reclaim_nearby_crafting_table(ctx)
        await self._equip_best_weapon(ctx)

        # Trigger bounded one-shot surface food patrol ONLY after wood gathering, on surface, with zero food.
        food_patrol = None
        if float((ctx.obs.get('position') or {}).get('y', 0.0)) >= SURFACE_FOOD_PATROL_MIN_Y and _total_food_portions(ctx.inventory()) == 0:
            food_patrol = await self._run_surface_food_patrol(ctx)
        await self._safe_auto_eat(ctx)

        # Wave-34A (world-04 spruce leaves trap): if still lacking ANY pickaxe while holding planks+sticks,
        # clear adjacent leaves around feet/head and retry crafting wooden_pickaxe before exiting!
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES) and _count_matching(ctx.inventory(), PLANK_TYPES) >= 3 and int(ctx.inventory().get('stick', 0)) >= 2:
            cur_lf = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
            lx, ly, lz = int(math.floor(float(cur_lf.get('x', 0)))), int(math.floor(float(cur_lf.get('y', 64)))), int(math.floor(float(cur_lf.get('z', 0))))
            for ddx, ddy, ddz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (1, 1, 0), (-1, 1, 0), (0, 1, 1), (0, 1, -1)):
                lpos = {'x': lx + ddx, 'y': ly + ddy, 'z': lz + ddz}
                i_ok, linfo, _ = await self._substep(ctx, 'inspect_block', {'position': lpos}, record_step=False)
                if i_ok and isinstance(linfo, dict) and str(linfo.get('name', '')).endswith('_leaves'):
                    await self._substep(ctx, 'dig_block', {'position': lpos, 'collect': False, 'tool': 'hand'}, record_step=False)
            await self._refresh_obs(ctx)
            c_ok2, _ = await self._safe_craft(ctx, 'wooden_pickaxe', 1)
            if c_ok2:
                crafted.append('wooden_pickaxe')
                await self._refresh_obs(ctx)
                await self._reclaim_nearby_crafting_table(ctx)

        inv_wood_end = ctx.inventory()
        logs_end = _count_matching(inv_wood_end, WOOD_LOGS)
        planks_end = _count_matching(inv_wood_end, PLANK_TYPES)
        sticks_end = int(inv_wood_end.get('stick', 0))
        tables_end = int(inv_wood_end.get('crafting_table', 0))
        gained_wood = (logs_end > pre_logs) or (planks_end > pre_planks) or (sticks_end > pre_sticks) or (tables_end > pre_tables)
        has_pick_end = bool(_has_any(inv_wood_end, ctx.obs.get('held_item'), PICKAXES))
        # Wave-39C: NEVER report succeeded when entering with 0 pickaxes and exiting with 0 pickaxes
        # (fixes world-03 returning ok=True 3x with planks=18, crafting_table=1, pickaxes=0!).
        if (not had_pick_entry) and (not has_pick_end):
            ok = False
            fail_r = (
                'underground_no_trees' if skip_underground_wood
                else ('cannot_place_crafting_table' if (tables_end > 0 and planks_end >= 3 and sticks_end >= 2) else 'cannot_craft_wooden_pickaxe')
            )
            return False, {'reason': fail_r, 'y': cur_y_wood, 'crafted_tools': crafted}
        ok = bool(crafted or gained_wood or logs_end > 0 or planks_end >= 4)
        if not ok and skip_underground_wood:
            return False, {'reason': 'underground_no_trees', 'y': cur_y_wood}
        return ok, {'crafted_tools': crafted, **({'food_patrol': food_patrol} if food_patrol else {})}

    async def _quarry_cell_has_hazard(
        self, ctx, x: int, y: int, z: int, *, check_sides: bool = True, check_falling_above: bool = False
    ) -> bool:
        """Inspect adjacent blocks before digging a quarry cell so we never breach rivers/lakes or collapse sand/gravel onto ourselves."""
        hazards = {'water', 'lava', 'flowing_water', 'flowing_lava'}
        falling = {'sand', 'red_sand', 'gravel'}
        checks = ((0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)) if check_sides else ((0, 1, 0),)
        for dx, dy, dz in checks:
            ok, info, _ = await self._substep(
                ctx, 'inspect_block', {'position': {'x': x + dx, 'y': y + dy, 'z': z + dz}}, record_step=False
            )
            if ok and isinstance(info, dict):
                nm = str(info.get('name', ''))
                if nm in hazards or (info.get('properties') or {}).get('waterlogged') in (True, 'true'):
                    return True
                if check_falling_above and dy == 1 and nm in falling:
                    return True
        return False

    async def _quarry_for_stone(self, ctx, target_cobble, *, deadline=None):
        if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
            return False
        if deadline is not None and time.monotonic() >= deadline:
            return False
        soft_quarry = {'dirt', 'grass_block', 'sand', 'red_sand', 'gravel', 'podzol', 'coarse_dirt', 'clay', 'mycelium', 'mud', 'snow_block', 'farmland', 'rooted_dirt'}

        async def _ensure_quarry_pick_for(bname_q):
            """Wave-40 (P0-3): Use hand on soft dirt/soil, auto-upgrade to stone_pickaxe once cobble>=3,
            and NEVER bare-hand dig stone for 7.6s when pickaxe breaks!"""
            if bname_q in soft_quarry:
                return 'hand'
            # Upgrade wooden_pickaxe -> stone_pickaxe immediately once we have >=3 cobble!
            if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]) and int(ctx.inventory().get('cobblestone', 0)) >= 3:
                inv_q = ctx.inventory()
                if int(inv_q.get('stick', 0)) < 2 and (_count_matching(inv_q, PLANK_TYPES) + _count_matching(inv_q, WOOD_LOGS) * 4) >= 2:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 2:
                    c_up, _ = await self._safe_craft(ctx, 'stone_pickaxe', 1)
                    if c_up:
                        await self._refresh_obs(ctx)
                        await self._reclaim_nearby_crafting_table(ctx)
            cur_p = _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
            if cur_p:
                return cur_p
            # Pickaxe broke mid-quarry! Try emergency local craft before aborting (never bare-hand stone!).
            inv_q2 = ctx.inventory()
            wood_p = _count_matching(inv_q2, PLANK_TYPES) + _count_matching(inv_q2, WOOD_LOGS) * 4
            if int(inv_q2.get('cobblestone', 0)) >= 3 and (int(inv_q2.get('stick', 0)) >= 2 or wood_p >= 2):
                if int(inv_q2.get('stick', 0)) < 2:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 2:
                    await self._safe_craft(ctx, 'stone_pickaxe', 1)
                    await self._refresh_obs(ctx)
                    await self._reclaim_nearby_crafting_table(ctx)
            elif wood_p >= 3 and (int(inv_q2.get('stick', 0)) >= 2 or wood_p >= 5):
                await self._ensure_planks(ctx, 5)
                if int(ctx.inventory().get('stick', 0)) < 2 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                    await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 2:
                    await self._safe_craft(ctx, 'wooden_pickaxe', 1)
                    await self._refresh_obs(ctx)
                    await self._reclaim_nearby_crafting_table(ctx)
            return _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES)
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        bx, by, bz = int(math.floor(float(cur['x']))), int(math.floor(float(cur.get('y', 64)))), int(math.floor(float(cur['z'])))
        skip_air = {'air', 'cave_air', 'void_air', 'short_grass', 'tall_grass', 'fern', 'snow'}
        hazard = {'water', 'lava', 'flowing_water', 'flowing_lava'}
        chosen = None
        chosen_check_sides = True
        for min_steps, check_sides in ((4, True), (2, True), (2, False)):
            for dx, dz in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                safe = True
                for step in range(1, min_steps + 1):
                    p = {'x': bx + dx * step, 'y': by - 1, 'z': bz + dz * step}
                    ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': p}, record_step=False)
                    if not ok or not isinstance(info, dict):
                        safe = False
                        break
                    name = str(info.get('name', ''))
                    if name in hazard or (min_steps == 4 and name in skip_air):
                        safe = False
                        break
                    if name in skip_air:
                        # On uneven island slope, verify solid non-hazard ground 1 block lower.
                        ok2, info2, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx + dx * step, 'y': by - 2, 'z': bz + dz * step}}, record_step=False)
                        n2 = str(info2.get('name', '')) if (ok2 and isinstance(info2, dict)) else ''
                        if not n2 or n2 in hazard or n2 in skip_air:
                            safe = False
                            break
                    if check_sides and step <= 2:
                        for sx, sz in ((dz, -dx), (-dz, dx)):
                            ok_s, info_s, _ = await self._substep(
                                ctx, 'inspect_block', {'position': {'x': bx + dx * step + sx, 'y': by - 1, 'z': bz + dz * step + sz}}, record_step=False
                            )
                            if ok_s and isinstance(info_s, dict) and str(info_s.get('name', '')) in hazard:
                                safe = False
                                break
                        if not safe:
                            break
                if safe:
                    chosen = (dx, dz)
                    chosen_check_sides = check_sides
                    break
            if chosen is not None:
                break
        if chosen is None:
            return False
        dx, dz = chosen
        exposed_stone = False
        stone_steps_deep = 0
        tunnel_floor = by - 1
        last_step = 0
        # Strict 1-block-per-step staircase down to at most 6 blocks deep (on 1-wide watery island, stay at surface layer step<=2).
        max_quarry_steps = 7 if chosen_check_sides else 3
        for step in range(1, max_quarry_steps):
            if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble or (deadline is not None and time.monotonic() >= deadline):
                break
            ceiling_y = min(by + 1, by - step + 3)
            floor_y = (by - step) if chosen_check_sides else (by - min(step, 2))
            step_failed = False
            for y in range(ceiling_y, floor_y - 1, -1):
                if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble or (deadline is not None and time.monotonic() >= deadline):
                    break
                dp = {'x': bx + dx * step, 'y': y, 'z': bz + dz * step}
                i_ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': dp}, record_step=False)
                if not i_ok or not isinstance(info, dict):
                    step_failed = True
                    break
                bname = str(info.get('name', ''))
                if bname in hazard:
                    step_failed = True
                    break
                if bname in skip_air:
                    continue
                need_side_check = chosen_check_sides or (y < by - 2)
                if await self._quarry_cell_has_hazard(
                    ctx, dp['x'], dp['y'], dp['z'],
                    check_sides=need_side_check,
                    check_falling_above=(y == ceiling_y),
                ):
                    step_failed = True
                    break
                if bname in ('stone', 'cobblestone'):
                    exposed_stone = True
                q_tool = await _ensure_quarry_pick_for(bname)
                if not q_tool:
                    return exposed_stone
                use_collect = by > 64
                d_ok, d_err, _ = await self._substep(ctx, 'dig_block', {'position': dp, 'collect': use_collect, 'tool': q_tool})
                if not d_ok and isinstance(d_err, dict):
                    if (d_err.get('details') or {}).get('dug'):
                        # Block already broken; only pickup hit unsafe_route -> step-in below collects drop cleanly.
                        d_ok = True
                        await asyncio.sleep(0.2)
                    elif use_collect and d_err.get('code') in ('unsafe_route', 'path_not_found'):
                        d_ok, d_err2, _ = await self._substep(ctx, 'dig_block', {'position': dp, 'collect': False, 'tool': q_tool})
                        if d_ok or (isinstance(d_err2, dict) and (d_err2.get('details') or {}).get('dug')):
                            d_ok = True
                            await asyncio.sleep(0.25)
                await self._refresh_obs(ctx)
                if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
                    await self._escape_water_to_dry_ground(ctx)
                    return exposed_stone
                if not d_ok:
                    step_failed = True
                    break
            if step_failed:
                break
            last_step = step
            tunnel_floor = floor_y
            # Step onto the freshly carved stair landing so subsequent blocks stay within direct reach & drops are collected.
            await self._substep(ctx, 'navigate_1321', {
                'position': {'x': bx + dx * step, 'y': floor_y + 1, 'z': bz + dz * step},
                'allow_partial': True, 'timeout': 2500,
            }, record_step=False)
            await self._refresh_obs(ctx)
            if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
                await self._escape_water_to_dry_ground(ctx)
                return exposed_stone
            if exposed_stone:
                stone_steps_deep += 1
                if stone_steps_deep >= 3:
                    break
        # Once inside the stone layer, mine horizontally forward instead of eroding the staircase behind us.
        if exposed_stone and last_step >= 1 and int(ctx.inventory().get('cobblestone', 0)) < target_cobble:
            for s in range(last_step + 1, last_step + 9):
                if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble or (deadline is not None and time.monotonic() >= deadline):
                    break
                for y in (tunnel_floor + 2, tunnel_floor + 1, tunnel_floor):
                    if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble or (deadline is not None and time.monotonic() >= deadline):
                        break
                    tp = {'x': bx + dx * s, 'y': y, 'z': bz + dz * s}
                    i_ok, info, _ = await self._substep(ctx, 'inspect_block', {'position': tp}, record_step=False)
                    if not i_ok or not isinstance(info, dict):
                        break
                    bname = str(info.get('name', ''))
                    if bname in hazard:
                        return exposed_stone
                    if bname in skip_air:
                        continue
                    if await self._quarry_cell_has_hazard(ctx, tp['x'], tp['y'], tp['z'], check_falling_above=(y == tunnel_floor + 2)):
                        return exposed_stone
                    q_tool2 = await _ensure_quarry_pick_for(bname)
                    if not q_tool2:
                        return exposed_stone
                    use_collect2 = by > 64
                    d_ok, d_err, _ = await self._substep(ctx, 'dig_block', {'position': tp, 'collect': use_collect2, 'tool': q_tool2})
                    if not d_ok and isinstance(d_err, dict):
                        if (d_err.get('details') or {}).get('dug'):
                            d_ok = True
                            await asyncio.sleep(0.2)
                        elif use_collect2 and d_err.get('code') in ('unsafe_route', 'path_not_found'):
                            d_ok, d_err2, _ = await self._substep(ctx, 'dig_block', {'position': tp, 'collect': False, 'tool': q_tool2})
                            if d_ok or (isinstance(d_err2, dict) and (d_err2.get('details') or {}).get('dug')):
                                d_ok = True
                                await asyncio.sleep(0.25)
                    await self._refresh_obs(ctx)
                    if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
                        await self._escape_water_to_dry_ground(ctx)
                        return exposed_stone
                    if not d_ok:
                        break
                # Step into the newly mined horizontal cell so dropped cobblestone is collected and next column stays in reach!
                await self._substep(ctx, 'navigate_1321', {
                    'position': {'x': bx + dx * s, 'y': tunnel_floor, 'z': bz + dz * s},
                    'allow_partial': True, 'timeout': 2000,
                }, record_step=False)
                await self._refresh_obs(ctx)
        if exposed_stone and int(ctx.inventory().get('cobblestone', 0)) < target_cobble:
            await self._pickup_valuable_drops(ctx, max_dist=5.5, targets=frozenset(('cobblestone', 'coal')))
            await self._refresh_obs(ctx)
        # Walk back up to surface only if we do not have a portable crafting table in inventory.
        if last_step >= 1 and int(ctx.inventory().get('crafting_table', 0)) <= 0:
            await self._stepwise_move(ctx, {'x': bx, 'y': by, 'z': bz}, max_hop=12.0, arrival_dist=2.0)
            await self._refresh_obs(ctx)
        return exposed_stone

    async def _run_stone_age(self, ctx, args):
        stone_start = time.monotonic()
        STONE_AGE_WALL_CAP = 210.0
        stone_deadline = stone_start + STONE_AGE_WALL_CAP
        target_cobble = int(args.get('target_cobblestone', 16))
        await self._escape_water_to_dry_ground(ctx)
        if self._is_dangerous_surface_night(ctx):
            await self._run_escape_and_heal(ctx, {'min_safe_distance': 16})
            await self._refresh_obs(ctx)
            if self._is_dangerous_surface_night(ctx) and self._nearest_hostile_dist(ctx) <= 12.0:
                return False, {'reason': 'night_hostile_danger', 'nearest_hostile_dist': round(self._nearest_hostile_dist(ctx), 2)}
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
            # Wave-39D: Fast local wooden_pickaxe craft ONLY if we already have enough wood for wooden_pickaxe AND sticks
            # for stone_pickaxe; NEVER silently burn 150s running full gather_wood inside stone_age!
            inv_s0 = ctx.inventory()
            wood_p0 = _count_matching(inv_s0, PLANK_TYPES) + _count_matching(inv_s0, WOOD_LOGS) * 4
            stk_s0 = int(inv_s0.get('stick', 0))
            need_tbl_p = 0 if int(inv_s0.get('crafting_table', 0)) > 0 else 4
            need_stk_p = 0 if stk_s0 >= 4 else 2
            if wood_p0 >= (3 + need_tbl_p + need_stk_p):
                await self._ensure_planks(ctx, 3 + need_tbl_p + need_stk_p)
                if int(ctx.inventory().get('stick', 0)) < 4 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 5:
                    await self._safe_craft(ctx, 'stick', 4)
                elif int(ctx.inventory().get('stick', 0)) < 2 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                    await self._safe_craft(ctx, 'stick', 4)
                await self._safe_craft(ctx, 'wooden_pickaxe', 1)
                await self._refresh_obs(ctx)
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
            return False, {'reason': 'missing_wooden_pickaxe'}
        # First check for reachable DRY surface stone/cobblestone (skip riverbed/underwater stone to avoid unsafe_route!).
        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        cur_y = float(cur.get('y', 64))
        for block_name in ('stone', 'cobblestone'):
            need = target_cobble - int(ctx.inventory().get('cobblestone', 0))
            if need <= 0:
                break
            f_ok, found, _ = await self._substep(ctx, 'find_blocks', {'block': block_name, 'radius': 32, 'limit': 40}, record_step=False)
            if f_ok and isinstance(found, list) and found:
                surface = [c for c in found if isinstance(c.get('position'), dict) and cur_y - 6.0 <= float(c['position'].get('y', 0)) <= cur_y + 12.0]
                seen_cols = set()
                unsafe_hits = 0
                for cand in surface:
                    if (time.monotonic() - stone_start) >= STONE_AGE_WALL_CAP:
                        break
                    if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble or len(seen_cols) >= 4 or unsafe_hits >= 2:
                        break
                    cp = cand['position']
                    col = (int(cp['x']), int(cp['z']))
                    if col in seen_cols:
                        continue
                    if not await self._is_dry_surface_block(ctx, cp):
                        continue
                    seen_cols.add(col)
                    d_ok, d_err, _ = await self._substep(ctx, 'dig_block', {'position': cp, 'collect': True})
                    await self._refresh_obs(ctx)
                    if d_ok:
                        rem = target_cobble - int(ctx.inventory().get('cobblestone', 0))
                        if rem > 0:
                            await self._substep(ctx, 'collect_blocks', {'block': block_name, 'count': max(1, min(rem, 16)), 'radius': 10})
                            await self._refresh_obs(ctx)
                        break
                    if isinstance(d_err, dict) and d_err.get('code') == 'unsafe_route':
                        unsafe_hits += 1
        # If no dry surface stone exists nearby, dig a safe shallow dry surface quarry; if coastal water blocked it, move inland & retry!
        if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and time.monotonic() < stone_deadline:
            await self._quarry_for_stone(ctx, target_cobble, deadline=stone_deadline)
            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and time.monotonic() < stone_deadline:
                base_p = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                base_y = float(base_p.get('y', 64))
                # If standing on tree canopy leaves/logs after wood gathering (w04 cliff/spruce ledge!), break leaf beneath feet or step onto solid ground!
                bx0, by0, bz0 = int(math.floor(float(base_p.get('x', 0)))), int(math.floor(base_y)), int(math.floor(float(base_p.get('z', 0))))
                ok_u, inf_u, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': bx0, 'y': by0 - 1, 'z': bz0}}, record_step=False)
                u_name = str(inf_u.get('name', '')) if (ok_u and isinstance(inf_u, dict)) else ''
                if 'leaves' in u_name:
                    await self._substep(ctx, 'dig_block', {'position': {'x': bx0, 'y': by0 - 1, 'z': bz0}, 'collect': False}, record_step=False)
                    await self._refresh_obs(ctx)
                    await self._quarry_for_stone(ctx, target_cobble, deadline=stone_deadline)
            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and time.monotonic() < stone_deadline:
                base_p = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                base_y = float(base_p.get('y', 64))
                # On flat sea-level swamps/shores (Y<=64), seek elevated dry ground (Y>=65); on cliffs/ridges (Y>64.5, w04!), seek nearby solid ground off the cliff edge!
                if base_y <= 64.5:
                    ok_g, gblocks, _ = await self._substep(ctx, 'find_blocks', {'block': 'grass_block', 'radius': 36, 'limit': 40}, record_step=False)
                    if ok_g and isinstance(gblocks, list):
                        elev = [
                            b['position'] for b in gblocks
                            if isinstance(b, dict) and isinstance(b.get('position'), dict)
                            and float(b['position'].get('y', 0)) >= max(65.0, base_y + 1.5)
                        ]
                        elev.sort(key=lambda p: (-float(p['y']), _dist3d(base_p, p)))
                        for ep in elev[:4]:
                            if time.monotonic() >= stone_deadline:
                                break
                            if not await self._is_dry_surface_block(ctx, ep):
                                continue
                            await self._substep(ctx, 'navigate_1321', {
                                'position': {'x': int(ep['x']), 'y': int(ep['y']) + 1, 'z': int(ep['z'])},
                                'allow_partial': True, 'timeout': 5000,
                            }, record_step=False)
                            await self._refresh_obs(ctx)
                            now_p = ctx.obs.get('position') or base_p
                            if float(now_p.get('y', base_y)) >= 65.0 or _dist3d(base_p, now_p) >= 4.0:
                                await self._quarry_for_stone(ctx, target_cobble, deadline=stone_deadline)
                                if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                                    break
            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and time.monotonic() < stone_deadline:
                base_p = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                inland_tries = 0
                for ox, oz in ((14, 0), (0, 14), (-14, 0), (0, -14), (16, 16), (-16, 16), (-16, -16), (16, -16)):
                    if time.monotonic() >= stone_deadline:
                        break
                    if inland_tries >= 4:
                        break
                    await self._escape_water_to_dry_ground(ctx)
                    await self._substep(ctx, 'navigate_1321', {
                        'position': {'x': int(round(float(base_p['x']) + ox)), 'z': int(round(float(base_p['z']) + oz))},
                        'allow_partial': True, 'timeout': 4500,
                    }, record_step=False)
                    await self._refresh_obs(ctx)
                    if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
                        await self._escape_water_to_dry_ground(ctx)
                        continue
                    now_p = ctx.obs.get('position') or base_p
                    if math.hypot(float(now_p.get('x', 0)) - float(base_p.get('x', 0)), float(now_p.get('z', 0)) - float(base_p.get('z', 0))) >= 4.0:
                        inland_tries += 1
                        await self._quarry_for_stone(ctx, target_cobble, deadline=stone_deadline)
                        if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                            break
            # World-01 coastal fix + night underground mining: carve safe 1x2 downward staircase into dry stone!
            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and time.monotonic() < stone_deadline and not (ctx.obs.get('in_water') or ctx.obs.get('submerged')) and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
                for heading_st in ('north', 'east', 'south', 'west'):
                    if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble or time.monotonic() >= stone_deadline:
                        break
                    ok_st, _, _ = await self._substep(ctx, 'dig_staircase', {'direction': heading_st, 'steps': 8}, record_step=False)
                    await self._refresh_obs(ctx)
                    if ok_st or int(ctx.inventory().get('cobblestone', 0)) >= 8:
                        break
            # Cliff/ridge solid-ground relocation + safe vertical stone pit fallback (fixes w04 steps=1 unsupported_floor:air!)
            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and time.monotonic() < stone_deadline and not (ctx.obs.get('in_water') or ctx.obs.get('submerged')) and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
                bp2 = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                by2 = float(bp2.get('y', 64))
                for g_blk in ('grass_block', 'dirt', 'stone', 'podzol'):
                    if time.monotonic() >= stone_deadline:
                        break
                    ok_gb, gb_list, _ = await self._substep(ctx, 'find_blocks', {'block': g_blk, 'radius': 28, 'limit': 32}, record_step=False)
                    if not (ok_gb and isinstance(gb_list, list) and gb_list):
                        continue
                    cands_g = [
                        b['position'] for b in gb_list
                        if isinstance(b, dict) and isinstance(b.get('position'), dict)
                        and 3.0 <= _dist3d(bp2, b['position']) <= 24.0
                        and abs(float(b['position'].get('y', by2)) - by2) <= 10.0
                    ]
                    cands_g.sort(key=lambda p: _dist3d(bp2, p))
                    moved_st = False
                    for gp in cands_g[:4]:
                        if time.monotonic() >= stone_deadline:
                            break
                        if not await self._is_dry_surface_block(ctx, gp):
                            continue
                        await self._substep(ctx, 'navigate_1321', {
                            'position': {'x': int(gp['x']), 'y': int(gp['y']) + 1, 'z': int(gp['z'])},
                            'allow_partial': True, 'timeout': 4000,
                        }, record_step=False)
                        await self._refresh_obs(ctx)
                        now_g = ctx.obs.get('position') or bp2
                        if _dist3d(bp2, now_g) >= 2.5:
                            moved_st = True
                            await self._quarry_for_stone(ctx, target_cobble, deadline=stone_deadline)
                            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and time.monotonic() < stone_deadline:
                                for h_st in ('north', 'east', 'south', 'west'):
                                    if time.monotonic() >= stone_deadline:
                                        break
                                    ok_s2, _, _ = await self._substep(ctx, 'dig_staircase', {'direction': h_st, 'steps': 8}, record_step=False)
                                    await self._refresh_obs(ctx)
                                    if ok_s2 or int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                                        break
                            break
                    if moved_st or int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                        break
            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble and time.monotonic() < stone_deadline and not (ctx.obs.get('in_water') or ctx.obs.get('submerged')) and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
                # Controlled 2x1 shallow vertical shaft directly into solid cliff/ridge beneath feet (safe: verifies solid non-liquid below before every cut!)
                bp3 = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                sx, sy, sz = int(math.floor(float(bp3.get('x', 0)))), int(math.floor(float(bp3.get('y', 64)))), int(math.floor(float(bp3.get('z', 0))))
                if sy >= 65:
                    hz_st = {'water', 'lava', 'flowing_water', 'flowing_lava', 'air', 'cave_air', 'void_air'}
                    for depth in range(1, 7):
                        if int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                            break
                        ty = sy - depth
                        ok_b1, inf_b1, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': sx, 'y': ty - 1, 'z': sz}}, record_step=False)
                        nb1 = str(inf_b1.get('name', '')) if (ok_b1 and isinstance(inf_b1, dict)) else ''
                        if not nb1 or nb1 in hz_st:
                            break
                        d_ok_v, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': sx, 'y': ty, 'z': sz}, 'collect': True})
                        await self._refresh_obs(ctx)
                        if not d_ok_v:
                            break
                    # Once 3-6 blocks inside solid rock, dig_staircase/tunnel works cleanly
                    if int(ctx.inventory().get('cobblestone', 0)) < target_cobble:
                        for h_st2 in ('north', 'east', 'south', 'west'):
                            ok_t2, _, _ = await self._substep(ctx, 'dig_tunnel', {'direction': h_st2, 'steps': 4}, record_step=False)
                            await self._refresh_obs(ctx)
                            if ok_t2 and int(ctx.inventory().get('cobblestone', 0)) >= target_cobble:
                                break
            if int(ctx.inventory().get('cobblestone', 0)) < target_cobble:
                rem = target_cobble - int(ctx.inventory().get('cobblestone', 0))
                await self._substep(ctx, 'collect_blocks', {'block': 'stone', 'count': max(1, min(rem, 16)), 'radius': 20})
                await self._refresh_obs(ctx)
        crafted = []
        if int(ctx.inventory().get('stick', 0)) < 6:
            await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                await self._safe_craft(ctx, 'stick', 4)
        for item_name, min_cobble in (('stone_pickaxe', 3), ('stone_sword', 2), ('furnace', 8), ('stone_axe', 3)):
            if int(ctx.inventory().get(item_name, 0)) <= 0 and int(ctx.inventory().get('cobblestone', 0)) >= min_cobble:
                c_ok, _ = await self._safe_craft(ctx, item_name, 1)
                if c_ok:
                    crafted.append(item_name)
                    await self._refresh_obs(ctx)
        await self._drop_junk_if_full(ctx, min_empty_slots=4, max_drops=3)
        if int(ctx.inventory().get('coal', 0)) + int(ctx.inventory().get('charcoal', 0)) < COAL_TARGET_SURFACE and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
            await self._collect_dry_ore(
                ctx, ('coal_ore', 'deepslate_coal_ore'), 14,
                lambda: max(0, COAL_TARGET_SURFACE - int(ctx.inventory().get('coal', 0)) - int(ctx.inventory().get('charcoal', 0))),
                surface=True,
            )
        await self._mine_reach_coal_opportunistic(ctx, max_dist=5.0, max_blocks=4)
        await self._reclaim_nearby_crafting_table(ctx)
        if float((ctx.obs.get('position') or {}).get('y', 64)) >= 44.0 and int(ctx.inventory().get('crafting_table', 0)) <= 0:
            if _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4 >= 4:
                await self._ensure_planks(ctx, 4)
                if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                    await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                    await self._refresh_obs(ctx)
        await self._equip_best_weapon(ctx)
        await self._safe_auto_eat(ctx)
        return (_has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]) is not None or int(ctx.inventory().get('cobblestone', 0)) >= 3 or bool(crafted)), {'crafted': crafted}

    async def _run_hunt_food(self, ctx, args):
        # First convert any hay_block or wheat already carried into bread.
        bread_made = await self._craft_bread_from_hay_and_wheat(ctx)
        if bread_made > 0:
            return True, {'source': 'hay_to_bread', 'bread_crafted': bread_made}

        # Check observed animals first for full compatibility with existing hunt_food expectations.
        animals = (e for e in _iter_entities(ctx.obs.get('nearby_entities'))
                   if e.get('name') in HUNT_MEAT and e.get('type') == 'animal')
        target = min(animals, key=lambda e: _dist3d(ctx.obs.get('position'), e.get('position')), default=None)
        if target is not None:
            attacked, _, _ = await self._substep(ctx, 'attack_entity', {'entity_id': target['id'], 'timeout': 12000})
            deadline = time.monotonic() + 1.0
            while True:
                await self._refresh_obs(ctx)
                gained = _inv_delta(ctx.initial_inv, ctx.inventory())
                meat = {item: gained[item] for item in HUNT_MEAT[target['name']] if item in gained}
                if not meat and attacked and time.monotonic() >= deadline:
                    await self._pickup_valuable_drops(ctx, max_dist=5.0, targets=frozenset(HUNT_MEAT[target['name']]))
                    gained = _inv_delta(ctx.initial_inv, ctx.inventory())
                    meat = {item: gained[item] for item in HUNT_MEAT[target['name']] if item in gained}
                    return bool(meat), {'animal': target['name'], 'entity_id': target['id'], 'meat_gained': meat}
                if meat or not attacked:
                    return bool(meat), {'animal': target['name'], 'entity_id': target['id'], 'meat_gained': meat}
                await asyncio.sleep(0.1)

        # Fallback: forage nearby hay_block, sweet_berry_bush, or dropped food items.
        alt = await self._scan_surface_food_target(ctx)
        if alt is not None:
            ok = await self._collect_surface_food_target(ctx, alt, skip_positions=set(), skip_entity_ids=set())
            if ok:
                return True, {'source': alt['kind'], 'food_portions': _total_food_portions(ctx.inventory())}

        # Bounded outward patrol beyond the local 24-block scan radius before giving up.
        before_portions = _total_food_portions(ctx.inventory())
        outward_waypoints = (
            (28, 0), (0, 28), (-28, 0), (0, -28),
            (36, 36), (-36, 36), (-36, -36), (36, -36),
        )
        patrol = await self._run_surface_food_patrol(
            ctx,
            budget_sec=60.0,
            target_food=max(before_portions + 4, self.food_patrol_target),
            allow_nonzero_food=True,
            ignore_cooldown=True,
            waypoints=outward_waypoints,
        )
        if _total_food_portions(ctx.inventory()) > before_portions:
            return True, {
                'source': 'surface_food_patrol',
                'food_portions': _total_food_portions(ctx.inventory()),
                'patrol': patrol,
            }

        return False, {'reason': 'no_food_animal_in_observation', 'patrol': patrol}

    async def _cook_raw_meat_in_furnace(self, ctx, furnace_pos):
        """Reuse an existing furnace to cook carried raw meats whenever spare fuel is available."""
        cooked_total = 0
        if not furnace_pos:
            return 0
        for _ in range(3):
            if cooked_total >= 16 or self._nearest_hostile_dist(ctx) <= 6.5:
                break
            inv = ctx.inventory()
            raw_meat = _best_item(inv, RAW_MEATS)
            if not raw_meat:
                break
            raw_cnt = int(inv.get(raw_meat, 0))
            coal_total = int(inv.get('coal', 0)) + int(inv.get('charcoal', 0))
            planks_total = _count_matching(inv, PLANK_TYPES)
            ready_total = _count_matching(inv, READY_FOODS)
            fuel = None
            fuel_cnt = 1
            batch = min(8, raw_cnt, 16 - cooked_total)
            # Only cook when spare fuel exists (preserve 1 coal for torches unless zero ready food and >=4 raw meat).
            if coal_total >= 2 or (coal_total >= 1 and ready_total == 0 and raw_cnt >= 4):
                fuel = 'coal' if int(inv.get('coal', 0)) > 0 else 'charcoal'
                fuel_cnt = 1
            elif int(inv.get('lava_bucket', 0)) > 0 and raw_cnt >= 4:
                fuel = 'lava_bucket'
                fuel_cnt = 1
            elif planks_total >= (10 if int(inv.get('crafting_table', 0)) <= 0 else 8):
                fuel = _best_item(inv, PLANK_TYPES)
                keep = 6 if int(inv.get('crafting_table', 0)) <= 0 else 4
                spare = min(int(inv.get(fuel, 0)), max(1, planks_total - keep))
                max_items_from_planks = (spare * 3) // 2
                batch = min(batch, max(1, max_items_from_planks))
                fuel_cnt = max(1, min(spare, (batch * 2 + 2) // 3))
            if not fuel or batch <= 0:
                break
            s_ok, s_res, _ = await self._substep(ctx, 'smelt', {
                'item': raw_meat, 'fuel': fuel, 'count': batch,
                'furnace_position': furnace_pos, 'fuel_count': fuel_cnt,
            })
            if not s_ok:
                s_code = s_res.get('code') if isinstance(s_res, dict) else None
                if s_code == 'furnace_unavailable':
                    await asyncio.sleep(1.0)
                    s_ok, _, _ = await self._substep(ctx, 'smelt', {
                        'item': raw_meat, 'fuel': fuel, 'count': batch,
                        'furnace_position': furnace_pos, 'fuel_count': fuel_cnt,
                    })
                if not s_ok:
                    break
            cooked_total += batch
            if fuel == 'lava_bucket':
                await self._substep(ctx, 'transfer_container_item', {
                    'position': furnace_pos, 'direction': 'withdraw', 'item': 'bucket', 'count': 1, 'section': 'fuel',
                }, record_step=False)
            await self._refresh_obs(ctx)
        return cooked_total

    async def _run_smelt_iron_gear(self, ctx, args):
        smelt_skill_start = time.monotonic()
        SMELT_SKILL_WALL_CAP = 300.0
        target_ingots = int(args.get('target_ingots', 8))
        keep_ingots = max(0, int(args.get('keep_ingots', 0)))
        # Wave-24D: Once diamond_pickaxe is owned, automatically reserve iron for flint_and_steel (+ bucket if missing)
        # so optional shield/iron_sword crafting never consumes the last ingot needed to light the Nether portal!
        if _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'):
            if not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'flint_and_steel'):
                keep_ingots = max(keep_ingots, 1)
            if not any(_has_equipped_or_inv(ctx.obs, ctx.inventory(), b) for b in ('bucket', 'water_bucket', 'lava_bucket')):
                keep_ingots = max(keep_ingots, 3 if _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'flint_and_steel') else 4)
        def _spendable_iron():
            return max(0, int(ctx.inventory().get('iron_ingot', 0)) - keep_ingots)
        await self._escape_water_to_dry_ground(ctx)
        raw_iron = int(ctx.inventory().get('raw_iron', 0))
        ingots = int(ctx.inventory().get('iron_ingot', 0))
        iron_pick_count = _count_item_owned(ctx.obs, ctx.inventory(), 'iron_pickaxe')
        has_iron_pick = iron_pick_count > 0 or _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')

        # Ensure stone+ pickaxe whenever we still need to mine iron (including when caller wants >=3 ingots for bucket/shield/backup iron_pickaxe!).
        has_any_bucket_top = any(_has_equipped_or_inv(ctx.obs, ctx.inventory(), b) for b in ('bucket', 'lava_bucket', 'water_bucket'))
        need_more_iron = (
            (raw_iron == 0 and ingots == 0)
            or (not has_iron_pick and raw_iron + ingots < 3)
            or (not has_any_bucket_top and target_ingots >= 3 and (raw_iron + ingots) < 3)
            or (ingots == 0 and raw_iron < min(3, target_ingots) and iron_pick_count < 2 and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'))
        )
        if need_more_iron and not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
            if _stone_material_count(ctx.inventory()) >= 3:
                if int(ctx.inventory().get('stick', 0)) < 2:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 2:
                    await self._safe_craft(ctx, 'stone_pickaxe', 1)
                    await self._refresh_obs(ctx)
                    await self._reclaim_nearby_crafting_table(ctx)
            if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
                cur_y0 = float((ctx.obs.get('position') or {}).get('y', 64))
                if cur_y0 >= 48.0:
                    await self._run_stone_age(ctx, {'target_cobblestone': 16})
                    await self._refresh_obs(ctx)

        # Ensure solid cover blocks (including stone/cobble) BEFORE checking backup stone_pickaxe:
        # On surface (Y>=48), cap pre-descent cover reserve to 10 blocks so bots get underground BEFORE Night #1!
        # Underground (Y<48), maintain the full COVER_BLOCK_RESERVE (24).
        if need_more_iron and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
            cur_cov_y = float((ctx.obs.get('position') or {}).get('y', 64))
            cover_goal = 10 if cur_cov_y >= 48.0 else COVER_BLOCK_RESERVE
            want_stone = 3 if (not has_iron_pick and _count_item_owned(ctx.obs, ctx.inventory(), 'stone_pickaxe') < 2) else 0
            if _cover_block_count(ctx.inventory()) < cover_goal or _stone_material_count(ctx.inventory()) < want_stone:
                await self._ensure_cover_blocks(ctx, min_blocks=cover_goal, min_stone=want_stone)
        # v8 high-win-rate habit: carry 2x stone_pickaxe before descending so pick #1 never breaks halfway down!
        # Wave-32B: Reserve 2 sticks for diamond_pickaxe when holding >=3 diamonds without diamond_pickaxe (fixes 9301_iron w03!).
        _inv_sp0 = ctx.inventory()
        _se_sp0 = int(_inv_sp0.get('stick', 0)) + (_count_matching(_inv_sp0, PLANK_TYPES) // 2) * 4 + _count_matching(_inv_sp0, WOOD_LOGS) * 8
        _need_dp_res = (
            int(_inv_sp0.get('diamond', 0)) >= 3
            and not _has_equipped_or_inv(ctx.obs, _inv_sp0, 'diamond_pickaxe')
            and _count_item_owned(ctx.obs, _inv_sp0, 'stone_pickaxe') >= 1
        )
        if (
            need_more_iron
            and not has_iron_pick
            and _count_item_owned(ctx.obs, ctx.inventory(), 'stone_pickaxe') < 2
            and _stone_material_count(ctx.inventory()) >= 3
            and (not _need_dp_res or _se_sp0 >= 4)
        ):
            if int(ctx.inventory().get('stick', 0)) < 2:
                await self._ensure_planks(ctx, 2)
                if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                    await self._safe_craft(ctx, 'stick', 4)
            if int(ctx.inventory().get('stick', 0)) >= 2:
                c_ok, _ = await self._safe_craft(ctx, 'stone_pickaxe', 1)
                if c_ok:
                    await self._refresh_obs(ctx)
                    await self._reclaim_nearby_crafting_table(ctx)

        # Before going deep underground, ensure pocket crafting_table + spare wood reserve (fixes world-07!).
        cur_pos0 = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        if need_more_iron and float(cur_pos0.get('y', 64)) >= 44.0:
            wood_budget = _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4
            if int(ctx.inventory().get('crafting_table', 0)) <= 0:
                await self._reclaim_nearby_crafting_table(ctx)
            for _ in range(3):
                wood_budget = _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4
                if wood_budget >= 36:
                    break
                if not await self._harvest_nearby_log(ctx):
                    break
            await self._ensure_planks(ctx, 16)
            if int(ctx.inventory().get('crafting_table', 0)) <= 0 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                await self._refresh_obs(ctx)
            # Strict single portable crafting_table invariant: NEVER waste 4 planks crafting a 2nd spare table!
            if int(ctx.inventory().get('stick', 0)) < 8 and _count_matching(ctx.inventory(), PLANK_TYPES) >= 10:
                await self._safe_craft(ctx, 'stick', 8)
                await self._refresh_obs(ctx)

        # Opportunistically mine exposed dry surface/mountain/cave iron before descending (v8 fast-path!).
        if need_more_iron and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
            await self._collect_dry_ore(
                ctx, ('iron_ore', 'deepslate_iron_ore'), 14,
                lambda: max(0, max(6, target_ingots) - int(ctx.inventory().get('raw_iron', 0)) - int(ctx.inventory().get('iron_ingot', 0))),
                surface=float((ctx.obs.get('position') or {}).get('y', 64)) >= 52.0,
            )
            raw_iron = int(ctx.inventory().get('raw_iron', 0))
            ingots = int(ctx.inventory().get('iron_ingot', 0))
            has_any_bucket_top = any(_has_equipped_or_inv(ctx.obs, ctx.inventory(), b) for b in ('bucket', 'lava_bucket', 'water_bucket'))
            need_more_iron = (
                (raw_iron == 0 and ingots == 0)
                or (not has_iron_pick and raw_iron + ingots < 3)
                or (not has_any_bucket_top and target_ingots >= 3 and (raw_iron + ingots) < 3)
                or (ingots == 0 and raw_iron < min(3, target_ingots) and iron_pick_count < 2 and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'))
            )

        # If still needing iron and holding stone+ pickaxe, ensure cover blocks then mine iron via anti-backtrack fishbone mine_iron!
        if need_more_iron and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
            # Reproduces world-03/04: if invoked below iron peak (Y<10, including Y=-1 iron desert!), ascend to Y>=14 FIRST!
            cur_deep_y = float((ctx.obs.get('position') or {}).get('y', 64))
            if cur_deep_y < 10.0 and (raw_iron + ingots) < 3:
                from .nether_portal import CARDINAL_HEADINGS, NetherPortalBuilder
                climber = NetherPortalBuilder(self, ctx)
                h_idx = 0
                for _ in range(16):
                    cy_now = float((ctx.obs.get('position') or {}).get('y', 64))
                    if cy_now >= 14.0:
                        break
                    climbed = await climber._ascend_staircase_steps(CARDINAL_HEADINGS[h_idx % 4], steps=8)
                    if climbed < 3:
                        h_idx += 1
                    await self._refresh_obs(ctx)
            cur_cov_y2 = float((ctx.obs.get('position') or {}).get('y', 64))
            cover_goal2 = 10 if cur_cov_y2 >= 48.0 else COVER_BLOCK_RESERVE
            if _cover_block_count(ctx.inventory()) < cover_goal2:
                await self._ensure_cover_blocks(ctx, min_blocks=cover_goal2)
            reloc_vecs = ((8, 0), (0, 8), (-8, 0), (0, -8), (14, 14), (-14, 14), (-14, -14), (14, -14), (24, 0), (0, 24), (-24, 0), (0, -24))
            blocked_landings = []
            # Aim for 9-12 raw iron when caller requests >=9 (funds 2x iron_pickaxe + bucket/shield so Y=-54 & Nether Portal never run dry!).
            # Respect smaller target_ingots (e.g. 3 or 6) without forcing extra passes.
            has_any_bucket_init = any(_has_equipped_or_inv(ctx.obs, ctx.inventory(), b) for b in ('bucket', 'lava_bucket', 'water_bucket'))
            if not has_iron_pick:
                iron_goal = max(9, min(target_ingots, 12)) if target_ingots >= 8 else (max(6, target_ingots) if target_ingots >= 6 else max(3, target_ingots))
            else:
                iron_goal = max(3, min(target_ingots, 9))
            mine_loop_start = time.monotonic()
            _mine_attempt = 0
            pick_refills = 0
            cover_refills = 0
            while _mine_attempt < 5:
                _elapsed_sm = time.monotonic() - smelt_skill_start
                if _elapsed_sm >= (SMELT_SKILL_WALL_CAP - 60.0) or (_elapsed_sm >= 180.0 and (raw_iron + ingots) >= 3):
                    break
                # Wave-40 (P0-5): Ensure >=2 stone_pickaxe BEFORE entering mine_iron when holding cobble+wood,
                # eliminating 140s mid-cut need_pickaxe aborts (world-03/04) while honoring Wave-32B diamond_pickaxe stick reserve!
                _inv_pre = ctx.inventory()
                _se_pre = int(_inv_pre.get('stick', 0)) + (_count_matching(_inv_pre, PLANK_TYPES) // 2) * 4 + _count_matching(_inv_pre, WOOD_LOGS) * 8
                _need_dp_pre = (
                    int(_inv_pre.get('diamond', 0)) >= 3
                    and not _has_equipped_or_inv(ctx.obs, _inv_pre, 'diamond_pickaxe')
                    and _count_item_owned(ctx.obs, _inv_pre, 'stone_pickaxe') >= 1
                )
                if (
                    not has_iron_pick
                    and _count_item_owned(ctx.obs, _inv_pre, 'stone_pickaxe') < 2
                    and _stone_material_count(_inv_pre) >= 3
                    and (not _need_dp_pre or _se_pre >= 4)
                ):
                    if int(ctx.inventory().get('stick', 0)) < 2 and (_count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4) >= 2:
                        await self._ensure_planks(ctx, 2)
                        if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                            await self._safe_craft(ctx, 'stick', 4)
                    if int(ctx.inventory().get('stick', 0)) >= 2:
                        c_pre, _ = await self._safe_craft(ctx, 'stone_pickaxe', 1)
                        if c_pre:
                            await self._refresh_obs(ctx)
                            await self._reclaim_nearby_crafting_table(ctx)
                if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
                    await self._escape_water_to_dry_ground(ctx)
                    if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
                        break
                cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                cur_y = int(math.floor(float(cur.get('y', 64))))
                need_raw = max(iron_goal, target_ingots - ingots - raw_iron)
                alt_y_plan = (16, 16, 28, 8, 36)
                plan_y = alt_y_plan[_mine_attempt % len(alt_y_plan)]
                _rem_sm = max(30.0, (SMELT_SKILL_WALL_CAP - 55.0) - (time.monotonic() - smelt_skill_start))
                _dyn_steps = max(24, min(128, int(_rem_sm * 0.75)))
                m_ok, m_res, _ = await self._substep(ctx, 'mine_iron', {
                    'target_y': min(plan_y, cur_y),
                    'count': min(24, need_raw),
                    'max_steps': _dyn_steps,
                    '_avoid_cells': [list(c) for c in sorted(self._visited_iron_cells, key=lambda c: abs(c[0] - float(cur.get('x', 0))) + abs(c[1] - float(cur.get('y', 16))) + abs(c[2] - float(cur.get('z', 0))))[:250]],
                })
                await self._refresh_obs(ctx)
                if not self._is_under_table_reclaim_threat(ctx):
                    await self._pickup_valuable_drops(ctx, max_dist=16.0, targets=frozenset(('raw_iron', 'iron_ingot', 'coal', 'crafting_table')))
                    await self._mine_reach_coal_opportunistic(ctx, max_dist=5.0, max_blocks=4)
                if isinstance(m_res, dict):
                    mining_info = m_res.get('mining') if 'mining' in m_res else m_res
                    if isinstance(mining_info, dict):
                        for pt in mining_info.get('visited_cells') or ():
                            if isinstance(pt, (list, tuple)) and len(pt) == 3:
                                self._visited_iron_cells.add((int(pt[0]), int(pt[1]), int(pt[2])))
                await self._refresh_obs(ctx)
                raw_iron = int(ctx.inventory().get('raw_iron', 0))
                ingots = int(ctx.inventory().get('iron_ingot', 0))
                if raw_iron + ingots >= iron_goal:
                    break
                mine_elapsed = time.monotonic() - mine_loop_start
                # Soft wall-clock budget guard: if we already spent >=3m and have >=3 iron, smelt immediately instead of timing out!
                if (mine_elapsed >= 180.0 and raw_iron + ingots >= 3) or mine_elapsed >= 270.0:
                    break
                if m_ok and raw_iron + ingots >= 3:
                    # Keep digging for a 2nd/3rd backup iron pickaxe (9 ingots on attempts 0-1, 6 ingots on attempt 2) when safe & healthy.
                    min_continue = min(iron_goal, 9)
                    if (
                        not has_iron_pick
                        and raw_iron + ingots < min_continue
                        and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4])
                        and self._nearest_hostile_dist(ctx) > 8.0
                        and not (ctx.obs.get('in_water') or ctx.obs.get('submerged'))
                        and _mine_attempt < 3
                    ):
                        _mine_attempt += 1
                        continue
                    break
                code = m_res.get('code') if isinstance(m_res, dict) else None
                # If deep underground (Y<-20, scarce deepslate iron) and step_budget/need_pickaxe yielded nothing, avoid burning 6m digging deepslate.
                if cur_y < -20 and code in ('step_budget', 'need_pickaxe') and _mine_attempt >= 1 and (raw_iron + ingots) < 3:
                    break
                # If stone_pickaxe broke with >=6 iron (enough for 2x iron_pickaxe) OR >=3 iron when we cannot craft another stone_pickaxe, smelt immediately!
                can_craft_stone_pick = _stone_material_count(ctx.inventory()) >= 3 and (
                    int(ctx.inventory().get('stick', 0)) >= 2
                    or _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4 >= 2
                )
                if code == 'need_pickaxe' and not has_iron_pick and (
                    (raw_iron + ingots) >= min(iron_goal, 6)
                    or ((raw_iron + ingots) >= 3 and not can_craft_stone_pick)
                ):
                    break
                # If our stone_pickaxe broke mid-descent, craft 1-2 fresh ones from mined cobblestone/deepslate without burning mining attempts!
                if code == 'need_pickaxe':
                    c_ok = False
                    if _stone_material_count(ctx.inventory()) >= 3:
                        want_cnt = 2 if _stone_material_count(ctx.inventory()) >= 6 else 1
                        need_sticks = want_cnt * 2
                        if int(ctx.inventory().get('stick', 0)) < need_sticks:
                            await self._ensure_planks(ctx, 2)
                            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                                await self._safe_craft(ctx, 'stick', 4)
                        if int(ctx.inventory().get('stick', 0)) >= 2:
                            craft_n = 2 if (_stone_material_count(ctx.inventory()) >= 6 and int(ctx.inventory().get('stick', 0)) >= 4) else 1
                            c_ok, _ = await self._safe_craft(ctx, 'stone_pickaxe', craft_n)
                            if not c_ok and craft_n > 1:
                                c_ok, _ = await self._safe_craft(ctx, 'stone_pickaxe', 1)
                            await self._refresh_obs(ctx)
                            await self._reclaim_nearby_crafting_table(ctx)
                    if c_ok and pick_refills < 2:
                        pick_refills += 1
                        continue
                    # Critical escape: never fall through into relocation with 0 stone+ pickaxes! Break to smelt if raw_iron>=3 or exit cleanly.
                    if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES[:4]):
                        break
                # If blocked because we ran out of cover/building blocks (world-08), replenish solid blocks and retry without burning attempts!
                if _has_no_building_blocks_reason(m_res) or (code in ('route_blocked', 'no_building_blocks') and _cover_block_count(ctx.inventory()) < 8):
                    before_cov = _cover_block_count(ctx.inventory())
                    await self._ensure_cover_blocks(ctx, min_blocks=COVER_BLOCK_RESERVE)
                    if _cover_block_count(ctx.inventory()) > before_cov and cover_refills < 2:
                        cover_refills += 1
                        continue
                # On blocked/unsafe/place_failed landing, relocate away from ALL previously blocked landings until we have >=6 iron (2 pickaxes)!
                reloc_min_iron = min(iron_goal, 6)
                if code == 'step_budget' and cur_y >= -20 and raw_iron + ingots < 3:
                    if len(self._visited_iron_cells) > 250:
                        self._visited_iron_cells = set(sorted(self._visited_iron_cells)[-120:])
                    if await self._step_into_solid_rock_fallback(ctx, max_steps=7):
                        _mine_attempt += 1
                        continue
                if code in ('route_blocked', 'unsafe_route', 'place_failed', 'liquid_at_cut', 'blocked_cut', 'unsupported_floor', 'unsupported_landing', 'open_passage') and raw_iron + ingots < reloc_min_iron:
                    await self._escape_water_to_dry_ground(ctx)
                    blocked_landings.append((float(cur.get('x', 0)), float(cur.get('z', 0))))
                    moved = False
                    # Surface/mountain relocation (w01 riverbank unsafe_route + w07 Y=135 mountain peak route_blocked!):
                    if code in ('unsafe_route', 'route_blocked', 'liquid_at_cut', 'unsupported_landing') and cur_y >= 48:
                        dry_blocks = ('stone', 'grass_block', 'dirt', 'snow_block', 'gravel') if cur_y >= 85 else ('grass_block', 'stone', 'dirt')
                        for dry_blk in dry_blocks:
                            f_ok, dry_cands, _ = await self._substep(ctx, 'find_blocks', {'block': dry_blk, 'radius': 32, 'limit': 24}, record_step=False)
                            if not (f_ok and isinstance(dry_cands, list)):
                                continue
                            # On high narrow peaks (Y>=85 like w07 Y=135), prefer LOWER solid ground off the ridge!
                            if cur_y >= 85:
                                dry_cands = sorted(
                                    dry_cands,
                                    key=lambda dc: (float((dc.get('position') or {}).get('y', cur_y)) if isinstance(dc, dict) else cur_y),
                                )
                            for dc in dry_cands:
                                dp = dc.get('position') if isinstance(dc, dict) else None
                                if not isinstance(dp, dict) or float(dp.get('y', 0)) < 63.0:
                                    continue
                                dx0, dz0 = float(dp['x']), float(dp['z'])
                                if any(math.hypot(dx0 - bx0, dz0 - bz0) < 10.0 for bx0, bz0 in blocked_landings):
                                    continue
                                await self._substep(ctx, 'navigate_1321', {
                                    'position': {'x': int(dp['x']), 'y': int(dp['y']) + 1, 'z': int(dp['z'])},
                                    'allow_partial': True, 'timeout': 5000,
                                }, record_step=False)
                                await self._refresh_obs(ctx)
                                if not (ctx.obs.get('in_water') or ctx.obs.get('submerged')):
                                    now_p0 = ctx.obs.get('position') or cur
                                    if all(math.hypot(float(now_p0.get('x', 0)) - bx0, float(now_p0.get('z', 0)) - bz0) >= 10.0 for bx0, bz0 in blocked_landings):
                                        moved = True
                                        break
                            if moved:
                                break
                    # Underground (Y<48): never waste 8x5s=40s pathfinding through solid stone walls! Try at most 2 quick cave hops then tunnel directly.
                    max_hops = 6 if cur_y >= 48 else 2
                    hop_timeout = 4000 if cur_y >= 48 else 2000
                    for r_idx in range(max_hops):
                        ox, oz = reloc_vecs[(_mine_attempt * 3 + r_idx) % len(reloc_vecs)]
                        await self._substep(ctx, 'navigate_1321', {
                            'position': {'x': int(round(float(cur['x']) + ox)), 'z': int(round(float(cur['z']) + oz))},
                            'allow_partial': True, 'timeout': hop_timeout,
                        }, record_step=False)
                        await self._refresh_obs(ctx)
                        if ctx.obs.get('in_water') or ctx.obs.get('submerged'):
                            await self._escape_water_to_dry_ground(ctx)
                            continue
                        now_p = ctx.obs.get('position') or cur
                        nx, nz = float(now_p.get('x', 0)), float(now_p.get('z', 0))
                        if all(math.hypot(nx - bx0, nz - bz0) >= 10.0 for bx0, bz0 in blocked_landings):
                            moved = True
                            break
                    if moved:
                        _mine_attempt += 1
                        continue
                    # If horizontal navigation failed or ping-ponged on a cliff/water pocket, tunnel deeper into solid dry rock!
                    if await self._step_into_solid_rock_fallback(ctx, max_steps=7):
                        _mine_attempt += 1
                        continue
                    # Wave-35D (R3 world-01 Y=17 aquifer route_blocked): prune stale local visited cells and climb 3-5 blocks
                    # underground (strictly capped at Y<=42 during night!) to escape over flooded/blocked pockets!
                    if cur_y < 48.0:
                        cx_i, cy_i, cz_i = float(cur.get('x', 0)), cur_y, float(cur.get('z', 0))
                        self._visited_iron_cells = {
                            pt for pt in self._visited_iron_cells
                            if abs(pt[0] - cx_i) > 6 or abs(pt[1] - cy_i) > 4 or abs(pt[2] - cz_i) > 6
                        }
                        ceil_i = 42.0 if self._is_dangerous_surface_night(ctx) else 56.0
                        if cy_i < ceil_i - 1.5:
                            from .nether_portal import CARDINAL_HEADINGS, NetherPortalBuilder
                            climber_i = NetherPortalBuilder(self, ctx)
                            max_up_i = max(2, min(5, int(ceil_i - cy_i)))
                            climbed_any = False
                            for h_off in range(4):
                                h_dir = CARDINAL_HEADINGS[(_mine_attempt + h_off) % 4]
                                cl_i = await climber_i._ascend_staircase_steps(h_dir, steps=max_up_i)
                                await self._refresh_obs(ctx)
                                if cl_i >= 2:
                                    climbed_any = True
                                    break
                            if climbed_any:
                                _mine_attempt += 1
                                continue
                break

        if not (raw_iron or ingots):
            return False, {'reason': 'need_raw_iron_or_ingots'}

        smelted = 0
        meat_cooked = 0
        furnace_pos = None
        await self._drop_junk_if_full(ctx, min_empty_slots=4, max_drops=3)
        if int(ctx.inventory().get('coal', 0)) + int(ctx.inventory().get('charcoal', 0)) < COAL_TARGET_UNDERGROUND and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
            await self._collect_dry_ore(
                ctx, ('coal_ore', 'deepslate_coal_ore'), 10,
                lambda: max(0, COAL_TARGET_UNDERGROUND - int(ctx.inventory().get('coal', 0)) - int(ctx.inventory().get('charcoal', 0))),
            )

        # Smelt all carried raw_iron up to max(target_ingots, ingots + raw_iron) so extra raw iron is turned into progressive gear.
        # Wave-32A: Define _pick_fuel and _ensure_local_furnace unconditionally outside `if raw_iron > 0` so post-craft bucket top-up
        # smelting never raises UnboundLocalError when entering skill_smelt_iron_gear with raw_iron==0 (fixes 9302_iron world-04!).
        def _pick_fuel(need_raw):
            inv_cur = ctx.inventory()
            for cf in ('coal', 'charcoal'):
                cnt = int(inv_cur.get(cf, 0))
                if cnt > 0:
                    # Official mc-agent-api smelt schema strictly enforces count in [1, 8]; outer while loop smelts multi-batch totals cleanly!
                    b = min(8, need_raw, cnt * 8)
                    return cf, b, max(1, (b + 7) // 8)
            if int(inv_cur.get('lava_bucket', 0)) > 0:
                return 'lava_bucket', min(8, need_raw), 1
            has_dpick_f = _has_any(inv_cur, ctx.obs.get('held_item'), DIAMOND_PICKAXES)
            stick_keep = 4 if not has_dpick_f else 2
            need_stick_planks = 2 if (not has_dpick_f and int(inv_cur.get('stick', 0)) < 4) else 0
            reserve_planks = (8 if int(inv_cur.get('crafting_table', 0)) <= 0 else 4) + need_stick_planks
            wood_equiv = _count_matching(inv_cur, PLANK_TYPES) + _count_matching(inv_cur, WOOD_LOGS) * 4
            surplus_planks = max(0, wood_equiv - reserve_planks)
            if surplus_planks > 0:
                for pf in PLANK_TYPES:
                    cnt = int(inv_cur.get(pf, 0))
                    if cnt > 0:
                        avail_planks = min(cnt, surplus_planks)
                        # 1 plank smelts 1.5 items -> exact fuel_cnt = ceil(b * 2 / 3), strictly capped at count <= 8!
                        b = min(8, need_raw, max(1, (avail_planks * 3) // 2))
                        f_cnt = max(1, min(avail_planks, (b * 2 + 2) // 3))
                        if b > 0:
                            return pf, b, f_cnt
                surplus_logs = surplus_planks // 4
                if surplus_logs > 0:
                    for lf in WOOD_LOGS:
                        cnt = int(inv_cur.get(lf, 0))
                        if cnt > 0:
                            avail_logs = min(cnt, surplus_logs)
                            b = min(8, need_raw, max(1, (avail_logs * 3) // 2))
                            f_cnt = max(1, min(avail_logs, (b * 2 + 2) // 3))
                            if b > 0:
                                return lf, b, f_cnt
            has_stone_pick = _has_any(inv_cur, ctx.obs.get('held_item'), PICKAXES[:4])
            for wt in ('wooden_hoe', 'wooden_shovel', 'wooden_axe', 'wooden_sword', 'wooden_pickaxe'):
                if int(inv_cur.get(wt, 0)) > 0 and (wt != 'wooden_pickaxe' or has_stone_pick):
                    return wt, 1, 1
            # Wave-39D: Fixed inverted condition 鈥?preserve 6 sticks BEFORE diamond_pickaxe (2x iron_pickaxe + diamond_pickaxe)!
            surplus_sticks = max(0, int(inv_cur.get('stick', 0)) - stick_keep)
            if surplus_sticks >= 2:
                b = min(4, need_raw, surplus_sticks // 2)
                return 'stick', b, b * 2
            for wf in ('white_wool', 'brown_wool', 'gray_wool', 'light_gray_wool', 'black_wool', 'pink_wool'):
                cnt = int(inv_cur.get(wf, 0))
                if cnt >= 2:
                    b = min(4, need_raw, cnt // 2)
                    return wf, b, b * 2
            return None, 0, 0

        async def _ensure_local_furnace(allow_existing=True):
            if allow_existing:
                ok_f, found_f, _ = await self._substep(ctx, 'find_blocks', {'block': 'furnace', 'radius': 12, 'limit': 6}, record_step=False)
                if ok_f and isinstance(found_f, list):
                    cpos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                    cy = float(cpos.get('y', 64))
                    for ent in found_f:
                        fp = ent.get('position') if isinstance(ent, dict) else None
                        if isinstance(fp, dict) and abs(float(fp.get('y', cy)) - cy) <= 2.5 and _dist3d(cpos, fp) <= 6.5:
                            return fp
            if int(ctx.inventory().get('furnace', 0)) <= 0:
                if _stone_material_count(ctx.inventory()) < 8:
                    await self._mine_local_stone_for_furnace(ctx, target=8)
                if _stone_material_count(ctx.inventory()) >= 8:
                    await self._safe_craft(ctx, 'furnace', 1)
                    await self._refresh_obs(ctx)
                    # Wave-33: Reclaim placed crafting_table IMMEDIATELY so subsequent deep fuel climbs never abandon our only table (fixes world-01)!
                    if int(ctx.inventory().get('crafting_table', 0)) <= 0:
                        await self._reclaim_nearby_crafting_table(ctx, max_dist=10.0, max_dy=4.0)
                        await self._refresh_obs(ctx)
            if int(ctx.inventory().get('furnace', 0)) > 0:
                p_ok, placed = await self._place_station_nearby(ctx, 'furnace')
                if p_ok and isinstance(placed, dict) and isinstance(placed.get('position'), dict):
                    return placed.get('position')
                ok_f2, found_f2, _ = await self._substep(ctx, 'find_blocks', {'block': 'furnace', 'radius': 6, 'limit': 1}, record_step=False)
                if ok_f2 and isinstance(found_f2, list) and found_f2:
                    return found_f2[0].get('position')
            return None

        smelt_goal = max(target_ingots, ingots + raw_iron)
        if raw_iron > 0 and ingots < smelt_goal:
            fuel, batch, fuel_cnt = _pick_fuel(min(raw_iron, smelt_goal - ingots))
            if not fuel:
                await self._substep(ctx, 'collect_blocks', {'block': 'coal_ore', 'count': 4, 'radius': 40})
                await self._refresh_obs(ctx)
                if float((ctx.obs.get('position') or {}).get('y', 64)) >= 44.0:
                    await self._harvest_nearby_log(ctx)
                await self._ensure_planks(ctx, 4)
                fuel, batch, fuel_cnt = _pick_fuel(min(raw_iron, smelt_goal - ingots))
            await self._escape_water_to_dry_ground(ctx)
            furnace_pos = await _ensure_local_furnace(allow_existing=True)
            tried_fresh_furnace = False
            refilled_fuel = False
            if (
                furnace_pos is None
                and int(ctx.inventory().get('raw_iron', 0)) >= 3
                and int(ctx.inventory().get('crafting_table', 0)) <= 0
                and _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4 < 4
                and (not self._is_dangerous_surface_night(ctx) or self._is_trapped_zero_pickaxe_underground(ctx))
                and self._nearest_hostile_dist(ctx) > 8.0
                and float((ctx.obs.get('position') or {}).get('y', 64)) < 62.0
            ):
                # Wave-33+: If trapped underground with raw_iron>=3 but crafting_table=0 & wood=0, climb to surface!
                # If pickaxe broke (0 pickaxes + 0 wood), run 3-tier zero-pickaxe escape instead of horizontal hand-punching!
                if self._is_trapped_zero_pickaxe_underground(ctx):
                    await self._emergency_zero_pickaxe_underground_escape(ctx, allow_respawn=False)
                else:
                    from .nether_portal import CARDINAL_HEADINGS, NetherPortalBuilder
                    climber_ct = NetherPortalBuilder(self, ctx)
                    hc_idx = 0
                    zero_climb_streak = 0
                    for _ in range(20):
                        if self._is_dangerous_surface_night(ctx) or float((ctx.obs.get('position') or {}).get('y', 64)) >= 62.0:
                            break
                        if self._is_trapped_zero_pickaxe_underground(ctx):
                            await self._emergency_zero_pickaxe_underground_escape(ctx, allow_respawn=False)
                            break
                        cl_ct = await climber_ct._ascend_staircase_steps(CARDINAL_HEADINGS[hc_idx % 4], steps=8)
                        await self._refresh_obs(ctx)
                        if cl_ct >= 3:
                            zero_climb_streak = 0
                        elif cl_ct > 0:
                            zero_climb_streak = 0
                            hc_idx += 1
                        else:
                            hc_idx += 1
                            zero_climb_streak += 1
                            if zero_climb_streak >= 4:
                                sidestepped = False
                                for s_off in range(4):
                                    s_dir = CARDINAL_HEADINGS[(hc_idx + s_off) % 4]
                                    p_b = ctx.obs.get('position') or {}
                                    ok_s, _, _ = await self._substep(
                                        ctx, 'dig_tunnel',
                                        climber_ct._with_dig_tool({'direction': s_dir, 'steps': 4}, tunnel=True, protected=True),
                                        record_step=False,
                                    )
                                    await self._refresh_obs(ctx)
                                    p_a = ctx.obs.get('position') or p_b
                                    if ok_s or (_dist3d(p_b, p_a) if ('x' in p_b and 'x' in p_a) else 0.0) >= 1.5:
                                        sidestepped = True
                                        zero_climb_streak = 0
                                        break
                                if not sidestepped:
                                    break
                if float((ctx.obs.get('position') or {}).get('y', 64)) >= 48.0 and not self._is_dangerous_surface_night(ctx):
                    for _ in range(2):
                        if _count_matching(ctx.inventory(), WOOD_LOGS) >= 2:
                            break
                        if not await self._harvest_nearby_log(ctx):
                            break
                    await self._ensure_planks(ctx, 4)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                        await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                        await self._refresh_obs(ctx)
                    furnace_pos = await _ensure_local_furnace(allow_existing=True)
                    fuel, batch, fuel_cnt = _pick_fuel(min(int(ctx.inventory().get('raw_iron', 0)), smelt_goal - int(ctx.inventory().get('iron_ingot', 0))))
            if furnace_pos and (not fuel or batch <= 0) and int(ctx.inventory().get('raw_iron', 0)) >= 3:
                # Enter smelt loop so deep fuel recovery (lava_bucket / coal climb) can run!
                fuel, batch = 'pending_refill', 1
            if furnace_pos and fuel and batch > 0:
                while int(ctx.inventory().get('raw_iron', 0)) > 0 and int(ctx.inventory().get('iron_ingot', 0)) < smelt_goal:
                    need_now = min(int(ctx.inventory().get('raw_iron', 0)), smelt_goal - int(ctx.inventory().get('iron_ingot', 0)))
                    fuel, batch, fuel_cnt = _pick_fuel(need_now)
                    if (not fuel or batch <= 0) and not refilled_fuel and int(ctx.inventory().get('raw_iron', 0)) >= 3 and self._nearest_hostile_dist(ctx) > 8.0:
                        refilled_fuel = True
                        await self._ensure_planks(ctx, 4)
                        fuel, batch, fuel_cnt = _pick_fuel(need_now)
                        # Step A: If holding empty bucket near lava, scoop lava_bucket (100 smelts + Hot Stuff +15!)
                        if (not fuel or batch <= 0) and int(ctx.inventory().get('bucket', 0)) > 0 and int(ctx.inventory().get('lava_bucket', 0)) <= 0:
                            if await self._try_scoop_lava_bucket(ctx, radius=16):
                                self._hot_stuff_achieved = True
                                await self._refresh_obs(ctx)
                                fuel, batch, fuel_cnt = _pick_fuel(need_now)
                        # Step B: Local coal_ore scan
                        if not fuel or batch <= 0:
                            await self._collect_dry_ore(
                                ctx, ('coal_ore', 'deepslate_coal_ore'), 14,
                                lambda: max(0, 4 - int(ctx.inventory().get('coal', 0)) - int(ctx.inventory().get('charcoal', 0))),
                            )
                            await self._refresh_obs(ctx)
                            fuel, batch, fuel_cnt = _pick_fuel(need_now)
                        # Step C (world-04 & world-08 fix): Climb toward coal-rich altitudes (Y>=2 -> Y>=28 -> Y>=52/surface logs) until fuel is found!
                        if (not fuel or batch <= 0) and not _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
                            inv_fp = ctx.inventory()
                            if _stone_material_count(inv_fp) >= 3 and (int(inv_fp.get('stick', 0)) >= 2 or _count_matching(inv_fp, PLANK_TYPES) + _count_matching(inv_fp, WOOD_LOGS) * 4 >= 2):
                                if int(inv_fp.get('stick', 0)) < 2:
                                    await self._ensure_planks(ctx, 2)
                                    await self._safe_craft(ctx, 'stick', 4)
                                await self._safe_craft(ctx, 'stone_pickaxe', 1)
                                await self._refresh_obs(ctx)
                        if (not fuel or batch <= 0) and float((ctx.obs.get('position') or {}).get('y', 64)) < 62.0 and _has_any(ctx.inventory(), ctx.obs.get('held_item'), PICKAXES):
                            from .nether_portal import CARDINAL_HEADINGS, NetherPortalBuilder
                            climber_f = NetherPortalBuilder(self, ctx)
                            hf_idx = 0
                            start_yf = float((ctx.obs.get('position') or {}).get('y', 64))
                            night_ceil_f = 42.0 if self._is_dangerous_surface_night(ctx) else 62.0
                            raw_targets = [2.0, 28.0, 62.0] if start_yf < 0.0 else [min(64.0, max(36.0, start_yf + 18.0)), 64.0]
                            stage_targets = sorted({min(t, night_ceil_f) for t in raw_targets if min(t, night_ceil_f) > start_yf + 1.0})
                            for stage_y in stage_targets:
                                for _ in range(10):
                                    if float((ctx.obs.get('position') or {}).get('y', 64)) >= stage_y:
                                        break
                                    climbed_f = await climber_f._ascend_staircase_steps(CARDINAL_HEADINGS[hf_idx % 4], steps=8)
                                    if climbed_f < 3:
                                        hf_idx += 1
                                    await self._refresh_obs(ctx)
                                await self._collect_dry_ore(
                                    ctx, ('coal_ore', 'deepslate_coal_ore'), 20,
                                    lambda: max(0, 4 - int(ctx.inventory().get('coal', 0)) - int(ctx.inventory().get('charcoal', 0))),
                                )
                                await self._refresh_obs(ctx)
                                fuel, batch, fuel_cnt = _pick_fuel(need_now)
                                if (not fuel or batch <= 0) and float((ctx.obs.get('position') or {}).get('y', 64)) >= 48.0:
                                    await self._harvest_nearby_log(ctx)
                                    await self._ensure_planks(ctx, 8)
                                    await self._refresh_obs(ctx)
                                    fuel, batch, fuel_cnt = _pick_fuel(need_now)
                                if fuel and batch > 0:
                                    break
                            if fuel and batch > 0:
                                fresh_f = await _ensure_local_furnace(allow_existing=False)
                                if fresh_f:
                                    furnace_pos = fresh_f
                    if not fuel or batch <= 0:
                        break
                    s_ok, s_res, _ = await self._substep(ctx, 'smelt', {
                        'item': 'raw_iron', 'fuel': fuel, 'count': batch,
                        'furnace_position': furnace_pos, 'fuel_count': fuel_cnt,
                    })
                    if not s_ok:
                        s_code = s_res.get('code') if isinstance(s_res, dict) else None
                        if not tried_fresh_furnace and s_code in ('path_not_found', 'no_window', 'unsafe_route', 'timeout', 'route_blocked', 'furnace_unavailable'):
                            tried_fresh_furnace = True
                            fresh_fp = await _ensure_local_furnace(allow_existing=False)
                            if fresh_fp:
                                furnace_pos = fresh_fp
                                continue
                        break
                    smelted += batch
                    if fuel == 'lava_bucket':
                        await self._substep(ctx, 'transfer_container_item', {
                            'position': furnace_pos, 'direction': 'withdraw', 'item': 'bucket', 'count': 1, 'section': 'fuel',
                        }, record_step=False)
                    await self._refresh_obs(ctx)

        # Reuse the same underground furnace to cook carried raw meats whenever spare fuel is available.
        if furnace_pos is None and _best_item(ctx.inventory(), RAW_MEATS):
            ok_f2, found_f2, _ = await self._substep(ctx, 'find_blocks', {'block': 'furnace', 'radius': 12, 'limit': 1}, record_step=False)
            if ok_f2 and isinstance(found_f2, list) and found_f2:
                furnace_pos = found_f2[0]['position']
        if furnace_pos and _best_item(ctx.inventory(), RAW_MEATS):
            meat_cooked = await self._cook_raw_meat_in_furnace(ctx, furnace_pos)

        crafted = []
        equipped = []
        lava_scooped = False
        if int(ctx.inventory().get('stick', 0)) < 4:
            await self._ensure_planks(ctx, 6 if int(ctx.inventory().get('crafting_table', 0)) <= 0 else 4)
            # Keep 4 planks reserved for a backup crafting_table if we currently hold 0 tables and already have >=2 sticks!
            min_p_for_stick = 6 if (int(ctx.inventory().get('crafting_table', 0)) <= 0 and int(ctx.inventory().get('stick', 0)) >= 2) else 2
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= min_p_for_stick:
                await self._safe_craft(ctx, 'stick', 4)

        # Finalized progressive iron spending order (v13.6):
        # 1) 1st iron_pickaxe (3 iron + 2 sticks) 鈥?HARD IRON_PICKAXE-FIRST LOCK
        if _count_item_owned(ctx.obs, ctx.inventory(), 'iron_pickaxe') < 1 and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'):
            if int(ctx.inventory().get('iron_ingot', 0)) >= 3:
                if int(ctx.inventory().get('stick', 0)) < 2:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 2:
                    c_ok, _ = await self._safe_craft(ctx, 'iron_pickaxe', 1)
                    if c_ok:
                        crafted.append('iron_pickaxe')
                        await self._refresh_obs(ctx)

        has_iron_pick_now = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'iron_pickaxe') or _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
        # Last-chance recovery (world-03): if we have >=3 iron_ingot & >=2 sticks but crafting failed (e.g. table left behind), walk to nearest table within 24 blocks and retry!
        if not has_iron_pick_now and int(ctx.inventory().get('iron_ingot', 0)) >= 3 and int(ctx.inventory().get('stick', 0)) >= 2:
            f_ok, found_tbl, _ = await self._substep(ctx, 'find_blocks', {'block': 'crafting_table', 'radius': 24, 'limit': 4}, record_step=False)
            if f_ok and isinstance(found_tbl, list):
                for entry in found_tbl:
                    tp = entry.get('position') if isinstance(entry, dict) else None
                    if not isinstance(tp, dict):
                        continue
                    await self._stepwise_move(ctx, {'x': int(tp['x']), 'z': int(tp['z'])}, max_hop=10.0, arrival_dist=2.5)
                    await self._refresh_obs(ctx)
                    c_ok, _ = await self._safe_craft(ctx, 'iron_pickaxe', 1)
                    if c_ok:
                        crafted.append('iron_pickaxe')
                        await self._refresh_obs(ctx)
                        break
            has_iron_pick_now = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'iron_pickaxe') or _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')

        def _stick_equiv_iron():
            inv_si = ctx.inventory()
            return int(inv_si.get('stick', 0)) + (_count_matching(inv_si, PLANK_TYPES) // 2) * 4 + _count_matching(inv_si, WOOD_LOGS) * 8

        # 2) Craft 2nd backup iron_pickaxe BEFORE bucket; once diamond_boots is already owned, strictly reserve >=2 sticks for diamond_pickaxe!
        need_dpick_stick_res_2 = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots')
        if (
            has_iron_pick_now
            and _count_item_owned(ctx.obs, ctx.inventory(), 'iron_pickaxe') < 2
            and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
            and int(ctx.inventory().get('iron_ingot', 0)) >= 3
            and (not need_dpick_stick_res_2 or _stick_equiv_iron() >= 4)
        ):
            if int(ctx.inventory().get('stick', 0)) < (4 if need_dpick_stick_res_2 else 2):
                await self._ensure_planks(ctx, 2)
                if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                    await self._safe_craft(ctx, 'stick', 4)
                    await self._refresh_obs(ctx)
            if int(ctx.inventory().get('stick', 0)) >= 2 and (not need_dpick_stick_res_2 or _stick_equiv_iron() >= 4):
                c_ok, _ = await self._safe_craft(ctx, 'iron_pickaxe', 1)
                if c_ok:
                    crafted.append('iron_pickaxe')
                    await self._refresh_obs(ctx)

        # 2.4) Fast iron_pickaxe bucket top-up (fixes world-01/04/07 exiting with 2x iron_pickaxe & 0 bucket when stone_pickaxe broke at 6 iron!):
        # While still in the iron-rich layer (Y>=-8) with a brand-new iron_pickaxe, grab the remaining 1..3 iron & smelt it right here!
        has_any_bucket = any(_has_equipped_or_inv(ctx.obs, ctx.inventory(), b) for b in ('bucket', 'lava_bucket', 'water_bucket'))
        if (
            has_iron_pick_now
            and not has_any_bucket
            and target_ingots >= 6
            and (time.monotonic() - smelt_skill_start) < (SMELT_SKILL_WALL_CAP - 60.0)
            and int(ctx.inventory().get('iron_ingot', 0)) < 3
            and float((ctx.obs.get('position') or {}).get('y', 64)) >= -8.0
            and float(ctx.obs.get('health', 20)) >= 14.0
            and self._nearest_hostile_dist(ctx) > 8.0
            and not (ctx.obs.get('in_water') or ctx.obs.get('submerged'))
        ):
            need_b = max(1, 3 - int(ctx.inventory().get('iron_ingot', 0)) - int(ctx.inventory().get('raw_iron', 0)))
            if need_b > 0:
                if int(ctx.inventory().get('crafting_table', 0)) <= 0:
                    await self._reclaim_nearby_crafting_table(ctx, max_dist=12.0, max_dy=4.0)
                cur_bt = ctx.obs.get('position') or {'x': 0, 'y': 16, 'z': 0}
                await self._substep(ctx, 'mine_iron', {
                    'target_y': min(16, int(math.floor(float(cur_bt.get('y', 16))))),
                    'count': need_b,
                    'max_steps': 40,
                    '_avoid_cells': [list(c) for c in sorted(self._visited_iron_cells, key=lambda c: abs(c[0] - float(cur_bt.get('x', 0))) + abs(c[1] - float(cur_bt.get('y', 16))) + abs(c[2] - float(cur_bt.get('z', 0))))[:250]],
                })
                await self._refresh_obs(ctx)
            need_smelt_b = max(0, 3 - int(ctx.inventory().get('iron_ingot', 0)))
            if need_smelt_b > 0 and int(ctx.inventory().get('raw_iron', 0)) >= need_smelt_b:
                fpos_b = await _ensure_local_furnace(allow_existing=True)
                fuel_b, batch_b, _ = _pick_fuel(need_smelt_b)
                if fpos_b and fuel_b and batch_b > 0:
                    s_ok_b, _, _ = await self._substep(ctx, 'smelt', {
                        'furnace_position': fpos_b, 'item': 'raw_iron', 'fuel': fuel_b, 'count': min(need_smelt_b, batch_b),
                    })
                    if s_ok_b:
                        smelted = True
                    await self._refresh_obs(ctx)

        # 2.5) bucket (3 iron) immediately after 2x iron_pickaxe (funded by iron_goal>=9!)
        has_any_bucket = any(_has_equipped_or_inv(ctx.obs, ctx.inventory(), b) for b in ('bucket', 'lava_bucket', 'water_bucket'))
        if has_iron_pick_now and not has_any_bucket and int(ctx.inventory().get('iron_ingot', 0)) >= 3:
            c_ok, _ = await self._safe_craft(ctx, 'bucket', 1)
            if c_ok:
                crafted.append('bucket')
                await self._refresh_obs(ctx)

        # Reclaim placed crafting_table BEFORE wandering 14-40 blocks away for lava/water/gravel (fixes eval-v13.3 world-01/04!)
        if int(ctx.inventory().get('crafting_table', 0)) <= 0:
            await self._reclaim_nearby_crafting_table(ctx, max_dist=12.0, max_dy=4.0)
        _rw_sm = 56 if float((ctx.obs.get('position') or {}).get('y', 64)) >= 40.0 else 48
        b_res = await self._sync_bucket_state(ctx, radius_lava=16, radius_water=_rw_sm, allow_ice_melt=True)
        lava_scooped = bool(b_res.get('hot_stuff'))
        await self._try_grab_one_gravel(ctx, radius=24)
        # Early flint_and_steel prep while still at Y >= 0 (gravel is abundant here, unlike Y=-54 deepslate!)
        if (
            has_iron_pick_now
            and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'flint_and_steel')
            and int(ctx.inventory().get('iron_ingot', 0)) >= 1
            and self._nearest_hostile_dist(ctx) > 7.0
            and float(ctx.obs.get('health', 20)) >= 12.0
        ):
            inv_fl = ctx.inventory()
            if int(inv_fl.get('flint', 0)) <= 0 and int(inv_fl.get('gravel', 0)) > 0:
                cur_fl = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                fx_fl, fy_fl, fz_fl = int(math.floor(float(cur_fl.get('x', 0)))), int(math.floor(float(cur_fl.get('y', 64)))), int(math.floor(float(cur_fl.get('z', 0))))
                spot = None
                for dx_g, dz_g in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    c_fl = {'x': fx_fl + dx_g, 'y': fy_fl, 'z': fz_fl + dz_g}
                    b_fl = {'x': fx_fl + dx_g, 'y': fy_fl - 1, 'z': fz_fl + dz_g}
                    ok_c, res_c, _ = await self._substep(ctx, 'inspect_block', {'position': c_fl}, record_step=False)
                    ok_b, res_b, _ = await self._substep(ctx, 'inspect_block', {'position': b_fl}, record_step=False)
                    if ok_c and ok_b and str((res_c or {}).get('name', '')) in ('air', 'cave_air', 'void_air') and str((res_b or {}).get('name', '')) not in ('air', 'cave_air', 'void_air', 'water', 'lava'):
                        spot = (c_fl, b_fl)
                        break
                if spot is not None:
                    c_fl, b_fl = spot
                    for _ in range(6):
                        if int(ctx.inventory().get('flint', 0)) > 0 or int(ctx.inventory().get('gravel', 0)) <= 0:
                            break
                        if self._nearest_hostile_dist(ctx) <= 6.5:
                            break
                        p_ok_g, _, _ = await self._substep(ctx, 'place_block', {'item': 'gravel', 'reference_position': b_fl, 'face': 'up'}, record_step=False)
                        if not p_ok_g:
                            break
                        await self._substep(ctx, 'dig_block', {'position': c_fl, 'collect': True}, record_step=False)
                        await self._refresh_obs(ctx)
            if int(ctx.inventory().get('flint', 0)) >= 1 and int(ctx.inventory().get('iron_ingot', 0)) >= 1:
                c_ok_f, _ = await self._safe_craft(ctx, 'flint_and_steel', 1)
                if c_ok_f:
                    crafted.append('flint_and_steel')
                    await self._refresh_obs(ctx)
        # Ensure spare coal reserve before descending below Y=0 so deep iron refills never run out of fuel (fixes world-04!)
        if (
            has_iron_pick_now
            and float((ctx.obs.get('position') or {}).get('y', 64)) >= 0.0
            and int(ctx.inventory().get('coal', 0)) + int(ctx.inventory().get('charcoal', 0)) < 4
            and self._nearest_hostile_dist(ctx) > 8.0
        ):
            await self._collect_dry_ore(
                ctx, ('coal_ore', 'deepslate_coal_ore'), 14,
                lambda: max(0, 4 - int(ctx.inventory().get('coal', 0)) - int(ctx.inventory().get('charcoal', 0))),
            )
            await self._refresh_obs(ctx)

        # 3) shield (1 iron + 6 planks) -> equip off-hand
        # Wave-25B: Underground (Y < 48), never spend our last 6 planks on a shield if that leaves <4 planks & <8 sticks
        # for Y=-54 stone_pickaxe mining + diamond_pickaxe!
        cur_y_sh = float((ctx.obs.get('position') or {}).get('y', 64))
        inv_sh = ctx.inventory()
        wood_planks_equiv = _count_matching(inv_sh, PLANK_TYPES) + _count_matching(inv_sh, WOOD_LOGS) * 4
        shield_wood_ok = (cur_y_sh >= 48.0) or (wood_planks_equiv >= 10) or (int(inv_sh.get('stick', 0)) >= 8)
        if has_iron_pick_now and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'shield') and _spendable_iron() >= 1 and shield_wood_ok:
            await self._ensure_planks(ctx, 6)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 6:
                c_ok, _ = await self._safe_craft(ctx, 'shield', 1)
                if c_ok:
                    crafted.append('shield')
                    await self._refresh_obs(ctx)
        if int(ctx.inventory().get('shield', 0)) > 0 and _slot_item_name(ctx.obs.get('offhand_item')) != 'shield':
            e_ok, _, _ = await self._substep(ctx, 'equip', {'item': 'shield', 'slot': 'off-hand'})
            if e_ok:
                equipped.append('shield')
                await self._refresh_obs(ctx)

        # 4) First iron armor piece (immediately triggers story/obtain_armor +5 pts without waiting for 24 iron!)
        has_diamond_boots = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots')
        has_any_iron_armor = any(_has_equipped_or_inv(ctx.obs, ctx.inventory(), p) for p, _, _ in IRON_ARMOR_PLAN)
        if has_iron_pick_now and not has_any_iron_armor:
            for piece, need_iron, slot in IRON_ARMOR_PLAN:
                if piece == 'iron_boots' and has_diamond_boots:
                    continue
                if _spendable_iron() >= need_iron:
                    c_ok, _ = await self._safe_craft(ctx, piece, 1)
                    if c_ok:
                        crafted.append(piece)
                        await self._refresh_obs(ctx)
                        if int(ctx.inventory().get(piece, 0)) > 0:
                            e_ok, _, _ = await self._substep(ctx, 'equip', {'item': piece, 'slot': slot})
                            if e_ok:
                                equipped.append(piece)
                                await self._refresh_obs(ctx)
                        break

        # 4.5) Craft 3rd backup iron_pickaxe (750 total durability) ONLY if >=4 stick-equivalents remain so >=2 sticks stay reserved for diamond_pickaxe!
        if (
            has_iron_pick_now
            and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
            and _count_item_owned(ctx.obs, ctx.inventory(), 'iron_pickaxe') < 3
            and int(ctx.inventory().get('iron_ingot', 0)) >= 3
            and _stick_equiv_iron() >= 4
        ):
            if int(ctx.inventory().get('stick', 0)) < 4:
                await self._ensure_planks(ctx, 2)
                if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                    await self._safe_craft(ctx, 'stick', 4)
                    await self._refresh_obs(ctx)
            if int(ctx.inventory().get('stick', 0)) >= 2 and _stick_equiv_iron() >= 4:
                c_ok, _ = await self._safe_craft(ctx, 'iron_pickaxe', 1)
                if c_ok:
                    crafted.append('iron_pickaxe')
                    await self._refresh_obs(ctx)

        # 4.7) Craft 2nd iron bucket (3 iron) to unlock AltoClef Per-Block Bucket-Cast Portal (zero diamond pickaxe!)
        inv_b2 = ctx.inventory()
        total_buckets_now = int(inv_b2.get('bucket', 0)) + int(inv_b2.get('water_bucket', 0)) + int(inv_b2.get('lava_bucket', 0))
        if has_iron_pick_now and total_buckets_now < 2 and _spendable_iron() >= 3:
            c_ok_b2, _ = await self._safe_craft(ctx, 'bucket', 1)
            if c_ok_b2:
                crafted.append('bucket')
                await self._refresh_obs(ctx)
                if int(ctx.inventory().get('water_bucket', 0)) <= 0:
                    await self._sync_bucket_state(ctx, radius_lava=16, radius_water=48, allow_ice_melt=True)

        # 5) Remaining progressive iron armor pieces + iron_sword (2 iron)
        for piece, need_iron, slot in IRON_ARMOR_PLAN:
            if piece == 'iron_boots' and has_diamond_boots:
                continue
            if has_iron_pick_now and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), piece) and _spendable_iron() >= need_iron:
                c_ok, _ = await self._safe_craft(ctx, piece, 1)
                if c_ok:
                    crafted.append(piece)
                    await self._refresh_obs(ctx)
            if int(ctx.inventory().get(piece, 0)) > 0:
                e_ok, _, _ = await self._substep(ctx, 'equip', {'item': piece, 'slot': slot})
                if e_ok:
                    equipped.append(piece)
                    await self._refresh_obs(ctx)

        if has_iron_pick_now and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'iron_sword') and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_sword'):
            if _spendable_iron() >= 2:
                if int(ctx.inventory().get('stick', 0)) < 1:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 1:
                    c_ok, _ = await self._safe_craft(ctx, 'iron_sword', 1)
                    if c_ok:
                        crafted.append('iron_sword')
                        await self._refresh_obs(ctx)

        total_buckets = sum(int(ctx.inventory().get(b, 0)) for b in ('bucket', 'lava_bucket', 'water_bucket'))
        if has_iron_pick_now and total_buckets < 2 and _spendable_iron() >= 3:
            c_ok, _ = await self._safe_craft(ctx, 'bucket', 1)
            if c_ok:
                crafted.append('bucket')
                await self._refresh_obs(ctx)
                if int(ctx.inventory().get('water_bucket', 0)) <= 0:
                    rw_sm = 48 if float((ctx.obs.get('position') or {}).get('y', 64)) >= 58.0 else 10
                    await self._try_scoop_water_bucket(ctx, radius=rw_sm)

        if (
            int(ctx.inventory().get('bucket', 0)) > 0
            and int(ctx.inventory().get('water_bucket', 0)) <= 0
            and float((ctx.obs.get('position') or {}).get('y', 64)) >= 58.0
            and not self._is_dangerous_surface_night(ctx)
        ):
            await self._try_scoop_water_bucket(ctx, radius=48)
            await self._refresh_obs(ctx)
        await self._maintain_and_place_torch(ctx, min_spacing=9)
        # Keep >= 8 sticks reserved before descending to Y=-54 (while preserving >=4 planks if crafting_table==0)
        # so stone_pickaxe + torches + diamond_pickaxe never starve for sticks (fixes seed20269303 need_sticks_for_diamond_pickaxe!).
        need_ct_planks = 4 if int(ctx.inventory().get('crafting_table', 0)) <= 0 else 0
        for _ in range(2):
            if int(ctx.inventory().get('stick', 0)) >= 8:
                break
            if _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4 < need_ct_planks + 2:
                break
            await self._ensure_planks(ctx, need_ct_planks + 2)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= need_ct_planks + 2:
                await self._safe_craft(ctx, 'stick', 4)
                await self._refresh_obs(ctx)
            else:
                break
        await self._reclaim_nearby_crafting_table(ctx, max_dist=20.0, max_dy=5.0)
        if int(ctx.inventory().get('crafting_table', 0)) <= 0:
            await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                await self._refresh_obs(ctx)
        await self._equip_best_weapon(ctx)
        await self._safe_auto_eat(ctx)
        # Never lie and report succeeded if we still lack iron_pickaxe (world-03 >=3 ingots, or world-06 only 1-2 ingots!).
        if not has_iron_pick_now and int(ctx.inventory().get('iron_ingot', 0)) >= 3:
            return False, {
                'reason': 'failed_to_craft_iron_pickaxe',
                'smelted': smelted,
                'iron_ingot': int(ctx.inventory().get('iron_ingot', 0)),
                'meat_cooked': meat_cooked,
                'crafted': crafted,
                'equipped': equipped,
                'lava_scooped': lava_scooped,
            }
        if not has_iron_pick and not has_iron_pick_now and not crafted:
            raw_now = int(ctx.inventory().get('raw_iron', 0))
            ing_now = int(ctx.inventory().get('iron_ingot', 0))
            has_table_or_wood = (
                int(ctx.inventory().get('crafting_table', 0)) > 0
                or int(ctx.inventory().get('furnace', 0)) > 0
                or _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4 >= 4
            )
            if (raw_now + ing_now) >= 3 and not has_table_or_wood:
                fail_reason = 'need_wood_for_crafting_table_and_fuel'
            else:
                fail_reason = 'need_fuel_to_smelt_iron' if (raw_now + ing_now) >= 3 else 'need_more_iron_for_pickaxe'
            return False, {
                'reason': fail_reason,
                'smelted': smelted,
                'raw_iron': raw_now,
                'iron_ingot': ing_now,
                'meat_cooked': meat_cooked,
                'crafted': crafted,
                'equipped': equipped,
                'lava_scooped': lava_scooped,
            }
        ok_final = smelted > 0 or bool(crafted) or lava_scooped or int(ctx.inventory().get('iron_ingot', 0)) >= 3
        ret_payload = {
            'smelted': smelted,
            'meat_cooked': meat_cooked,
            'crafted': crafted,
            'equipped': equipped,
            'lava_scooped': lava_scooped,
        }
        if not ok_final:
            inv_fin = ctx.inventory()
            has_station_or_wood = (
                int(inv_fin.get('crafting_table', 0)) > 0
                or int(inv_fin.get('furnace', 0)) > 0
                or _count_matching(inv_fin, PLANK_TYPES) + _count_matching(inv_fin, WOOD_LOGS) * 4 >= 4
            )
            if not has_station_or_wood:
                ret_payload['reason'] = 'need_wood_for_crafting_table_and_fuel'
        return ok_final, ret_payload

    async def _craft_surplus_diamond_gear(self, ctx):
        """Optional post-boots bridge: spend ONLY surplus diamonds already in inventory
        in priority order: diamond_pickaxe (3) -> diamond_sword (2) -> remaining diamond armor.
        Never delays or fails diamond_boots completion."""
        crafted_extra = []
        if not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots'):
            return crafted_extra
        if int(ctx.inventory().get('diamond', 0)) < 2:
            return crafted_extra

        # Ensure crafting table is available before attempting surplus crafts
        if int(ctx.inventory().get('crafting_table', 0)) <= 0 and 'crafting_table' not in set((ctx.obs.get('nearby_blocks') or {}).get('names') or []):
            await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                await self._refresh_obs(ctx)

        async def _ensure_sticks(needed: int) -> bool:
            if int(ctx.inventory().get('stick', 0)) >= needed:
                return True
            await self._ensure_planks(ctx, 2)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                await self._safe_craft(ctx, 'stick', 4)
                await self._refresh_obs(ctx)
            return int(ctx.inventory().get('stick', 0)) >= needed

        # 1) diamond_pickaxe (3 diamonds + 2 sticks)
        if int(ctx.inventory().get('diamond', 0)) >= 3 and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'):
            if await _ensure_sticks(2):
                ok, _ = await self._safe_craft(ctx, 'diamond_pickaxe', 1)
                await self._refresh_obs(ctx)
                if ok or _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'):
                    crafted_extra.append('diamond_pickaxe')

        # Wave-35B (FB world-02): NEVER burn surplus diamonds or our last stick on diamond_sword / extra armor before diamond_pickaxe!
        if not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'):
            return crafted_extra

        # 2) diamond_sword (2 diamonds + 1 stick)
        if int(ctx.inventory().get('diamond', 0)) >= 2 and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_sword'):
            if await _ensure_sticks(1):
                ok, _ = await self._safe_craft(ctx, 'diamond_sword', 1)
                await self._refresh_obs(ctx)
                if ok or _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_sword'):
                    crafted_extra.append('diamond_sword')

        # 3) Remaining diamond armor (chestplate 8 -> leggings 7 -> helmet 5)
        for piece, cost, slot in (
            ('diamond_chestplate', 8, 'torso'),
            ('diamond_leggings', 7, 'legs'),
            ('diamond_helmet', 5, 'head'),
        ):
            if int(ctx.inventory().get('diamond', 0)) >= cost and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), piece):
                ok, _ = await self._safe_craft(ctx, piece, 1)
                await self._refresh_obs(ctx)
                if ok or _has_equipped_or_inv(ctx.obs, ctx.inventory(), piece):
                    crafted_extra.append(piece)
                    if int(ctx.inventory().get(piece, 0)) > 0:
                        await self._substep(ctx, 'equip', {'item': piece, 'slot': slot}, record_step=False)
                        await self._refresh_obs(ctx)
        return crafted_extra

    async def _craft_and_equip_diamond_boots(self, ctx):
        """Immediately craft diamond_boots (4 diamonds) at a local crafting table and equip to feet.
        If surplus diamonds remain afterward, optionally bridge into diamond_pickaxe -> diamond_sword -> diamond armor."""
        if _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots'):
            if int(ctx.inventory().get('diamond_boots', 0)) > 0:
                await self._substep(ctx, 'equip', {'item': 'diamond_boots', 'slot': 'feet'})
                await self._refresh_obs(ctx)
            if int(ctx.inventory().get('diamond', 0)) >= 2:
                await self._craft_surplus_diamond_gear(ctx)
                await self._reclaim_nearby_crafting_table(ctx)
            return True
        if int(ctx.inventory().get('diamond', 0)) < 4:
            return False
        if int(ctx.inventory().get('crafting_table', 0)) <= 0 and 'crafting_table' not in set((ctx.obs.get('nearby_blocks') or {}).get('names') or []):
            await self._reclaim_nearby_crafting_table(ctx)
            if int(ctx.inventory().get('crafting_table', 0)) <= 0:
                await self._ensure_planks(ctx, 4)
                if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                    await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                    await self._refresh_obs(ctx)
        c_ok, _ = await self._safe_craft(ctx, 'diamond_boots', 1)
        await self._refresh_obs(ctx)
        if not c_ok and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots'):
            return False
        if int(ctx.inventory().get('diamond_boots', 0)) > 0:
            await self._substep(ctx, 'equip', {'item': 'diamond_boots', 'slot': 'feet'})
            await self._refresh_obs(ctx)
        if int(ctx.inventory().get('diamond', 0)) >= 2:
            await self._craft_surplus_diamond_gear(ctx)
        await self._reclaim_nearby_crafting_table(ctx)
        return _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots')

    async def _run_mine_diamond_boots(self, ctx, args):
        target_y = int(args.get('target_y', -54))
        max_segments = int(args.get('max_segments', 36))
        already_has_boots = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots')
        already_has_dpick = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
        if 'craft_diamond_pickaxe' in args:
            want_pick = bool(args.get('craft_diamond_pickaxe', False))
        else:
            # Keep immediate 4-diamond exit on first descent; if re-invoked after wearing boots, continue to diamond_pickaxe!
            want_pick = bool(already_has_boots and not already_has_dpick)

        def _goal_met():
            has_boots = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots')
            has_dpick = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
            return has_boots and (has_dpick or not want_pick)

        # Wave-39A/D: Before descending from surface/shallow (Y>=40), opportunistically fill empty bucket with water
        # and ensure >=2 sticks for diamond_pickaxe so Y=-54 never hits need_water_bucket or need_sticks_for_diamond_pickaxe!
        _cur_y_dm0 = float((ctx.obs.get('position') or {}).get('y', 64))
        if _cur_y_dm0 >= 40.0 and self._nearest_hostile_dist(ctx) > 8.0 and float(ctx.obs.get('health', 20)) >= 12.0:
            _inv_dm0 = ctx.inventory()
            if int(_inv_dm0.get('bucket', 0)) > 0 and int(_inv_dm0.get('water_bucket', 0)) <= 0:
                await self._sync_bucket_state(ctx, radius_lava=12, radius_water=56, allow_ice_melt=True)
                await self._refresh_obs(ctx)
            _inv_dm1 = ctx.inventory()
            if (
                not _has_equipped_or_inv(ctx.obs, _inv_dm1, 'diamond_pickaxe')
                and int(_inv_dm1.get('stick', 0)) < 2
                and _count_matching(_inv_dm1, PLANK_TYPES) + _count_matching(_inv_dm1, WOOD_LOGS) * 4 < 2
                and not self._is_dangerous_surface_night(ctx)
            ):
                if await self._harvest_nearby_log(ctx):
                    await self._ensure_planks(ctx, 4)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                    await self._refresh_obs(ctx)

        # 1) Already done or already holding enough diamonds -> craft & equip immediately!
        if _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots'):
            await self._craft_and_equip_diamond_boots(ctx)
            if _goal_met():
                has_dp_now = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
                note_ao = (
                    'diamond_boots already equipped; call skill_mine_diamond_boots(craft_diamond_pickaxe=true) to get diamond_pickaxe.'
                    if not has_dp_now else 'diamond_boots and diamond_pickaxe already equipped; call skill_build_nether_portal next.'
                )
                return True, {'diamond_boots': True, 'diamond_pickaxe': has_dp_now, 'already_owned': True, 'note': note_ao}
            if want_pick and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe') and int(ctx.inventory().get('diamond', 0)) >= 3:
                inv_chk = ctx.inventory()
                if int(inv_chk.get('stick', 0)) < 2 and (_count_matching(inv_chk, PLANK_TYPES) + _count_matching(inv_chk, WOOD_LOGS) * 4) < 2:
                    # 1) Check nearby mineshaft oak/dark_oak planks within 24 blocks (2 planks -> 4 sticks!)
                    for ms_blk in ('oak_planks', 'dark_oak_planks'):
                        if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                            break
                        ok_mp, found_mp, _ = await self._substep(ctx, 'find_blocks', {'block': ms_blk, 'radius': 24, 'limit': 4}, record_step=False)
                        if ok_mp and isinstance(found_mp, list):
                            for mp_ent in found_mp[:3]:
                                mp_pos = mp_ent.get('position') if isinstance(mp_ent, dict) else None
                                if isinstance(mp_pos, dict):
                                    await self._substep(ctx, 'dig_block', {'position': {k: int(mp_pos[k]) for k in ('x', 'y', 'z')}, 'collect': True}, record_step=False)
                                    await self._refresh_obs(ctx)
                                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                                        break
                    # 2) Strictly daytime-only surface 1-log rescue (NEVER climb onto surface at night!)
                    def _is_daylight_for_sticks() -> bool:
                        ti = ctx.obs.get('time') if isinstance(ctx.obs.get('time'), dict) else {}
                        is_d = ti.get('isDay')
                        if is_d is None:
                            is_d = ti.get('is_day')
                        if is_d is None:
                            is_d = ctx.obs.get('is_day')
                        if is_d is not True:
                            return False
                        tod = ti.get('timeOfDay')
                        if tod is None:
                            tod = ti.get('time_of_day')
                        if tod is None:
                            tod = ctx.obs.get('time_of_day')
                        if tod is not None and int(tod) >= 11000:
                            return False
                        return not self._is_dangerous_surface_night(ctx)

                    if (
                        int(ctx.inventory().get('stick', 0)) < 2
                        and (_count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4) < 2
                        and _is_daylight_for_sticks()
                        and float(ctx.obs.get('health', 20)) >= 10.0
                    ):
                        from .nether_portal import NetherPortalBuilder
                        climber_st = NetherPortalBuilder(self, ctx)
                        st_dirs = ('north', 'east', 'south', 'west')
                        tun_rot = 0
                        for _ in range(18):
                            if not _is_daylight_for_sticks() or float(ctx.obs.get('health', 20)) < 10.0:
                                break
                            cy_now = float((ctx.obs.get('position') or {}).get('y', -54))
                            if cy_now >= 62.0:
                                break
                            step_cl = 0
                            for sd in st_dirs:
                                step_cl = await climber_st._ascend_staircase_steps(sd, steps=8)
                                if step_cl > 0:
                                    break
                            await self._refresh_obs(ctx)
                            if step_cl == 0:
                                # Overhead gravel/water/cavern blocked all 4 ascent headings (w03 Y=-42!): punch horizontal tunnel to clear it!
                                moved_h = False
                                for h_off in range(4):
                                    td = st_dirs[(tun_rot + h_off) % 4]
                                    ok_h, _, _ = await self._substep(ctx, 'dig_tunnel', {'direction': td, 'steps': 4, 'protected': True}, record_step=False)
                                    await self._refresh_obs(ctx)
                                    if ok_h:
                                        moved_h = True
                                        tun_rot = (tun_rot + h_off + 1) % 4
                                        break
                                if not moved_h:
                                    break
                        if float((ctx.obs.get('position') or {}).get('y', -54)) >= 52.0 and _is_daylight_for_sticks():
                            for _ in range(2):
                                if (_count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4) >= 8:
                                    break
                                if not await self._harvest_nearby_log(ctx):
                                    break
                            if int(ctx.inventory().get('stick', 0)) < 2 and (_count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4) < 2:
                                await self._run_gather_wood_and_tools(ctx, {'target_logs': 4})
                                await self._refresh_obs(ctx)
                    if int(ctx.inventory().get('stick', 0)) >= 2 or (_count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4) >= 2:
                        await self._craft_and_equip_diamond_boots(ctx)
                        if _goal_met():
                            return True, {'diamond_boots': True, 'diamond_pickaxe': True, 'diamonds': int(ctx.inventory().get('diamond', 0)), 'segments': 0}
                    inv_chk = ctx.inventory()
                    if int(inv_chk.get('stick', 0)) < 2 and (_count_matching(inv_chk, PLANK_TYPES) + _count_matching(inv_chk, WOOD_LOGS) * 4) < 2:
                        return False, {
                            'diamond_boots': True, 'diamond_pickaxe': False,
                            'diamonds': int(inv_chk.get('diamond', 0)),
                            'reason': 'need_sticks_for_diamond_pickaxe',
                            'hint': 'Already have >=3 diamonds for diamond_pickaxe but 0 sticks/planks/logs; gather surface wood or craft sticks first.',
                        }
        elif int(ctx.inventory().get('diamond', 0)) >= 4:
            done = await self._craft_and_equip_diamond_boots(ctx)
            if done and _goal_met():
                return True, {'diamond_boots': True, 'diamond_pickaxe': _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'), 'diamonds': int(ctx.inventory().get('diamond', 0)), 'segments': 0}
            if not done and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots'):
                inv_d4 = ctx.inventory()
                if int(inv_d4.get('crafting_table', 0)) <= 0 and (_count_matching(inv_d4, PLANK_TYPES) + _count_matching(inv_d4, WOOD_LOGS) * 4) < 4:
                    # Try walking to any crafting_table within 48 blocks before reporting need_crafting_table
                    ok_ct, found_ct, _ = await self._substep(ctx, 'find_blocks', {'block': 'crafting_table', 'radius': 48, 'limit': 4}, record_step=False)
                    if ok_ct and isinstance(found_ct, list) and found_ct:
                        ctp = found_ct[0].get('position') if isinstance(found_ct[0], dict) else None
                        if isinstance(ctp, dict):
                            await self._stepwise_move(ctx, {'x': int(ctp['x']), 'z': int(ctp['z'])}, max_hop=10.0, arrival_dist=2.5)
                            await self._refresh_obs(ctx)
                            done = await self._craft_and_equip_diamond_boots(ctx)
                            if done and _goal_met():
                                return True, {'diamond_boots': True, 'diamond_pickaxe': _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'), 'diamonds': int(ctx.inventory().get('diamond', 0)), 'segments': 0}
                    # Also check nearby mineshaft oak/dark_oak planks within 24 blocks (4 planks = instant crafting_table!)
                    if not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots'):
                        for ms_blk in ('oak_planks', 'dark_oak_planks'):
                            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                                break
                            ok_mp, found_mp, _ = await self._substep(ctx, 'find_blocks', {'block': ms_blk, 'radius': 24, 'limit': 6}, record_step=False)
                            if ok_mp and isinstance(found_mp, list):
                                for mp_ent in found_mp[:4]:
                                    mp_pos = mp_ent.get('position') if isinstance(mp_ent, dict) else None
                                    if isinstance(mp_pos, dict):
                                        await self._substep(ctx, 'dig_block', {'position': {k: int(mp_pos[k]) for k in ('x', 'y', 'z')}, 'collect': True}, record_step=False)
                                        await self._refresh_obs(ctx)
                                        if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                                            break
                        if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                            done = await self._craft_and_equip_diamond_boots(ctx)
                            if done and _goal_met():
                                return True, {'diamond_boots': True, 'diamond_pickaxe': _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'), 'diamonds': int(ctx.inventory().get('diamond', 0)), 'segments': 0}
                    # Daytime-only self-rescue (NEVER surface at night!): require explicit isDay=True and early/mid daylight (<11000 ticks)!
                    def _is_confirmed_daylight() -> bool:
                        ti = ctx.obs.get('time') if isinstance(ctx.obs.get('time'), dict) else {}
                        is_d = ti.get('isDay')
                        if is_d is None:
                            is_d = ti.get('is_day')
                        if is_d is None:
                            is_d = ctx.obs.get('is_day')
                        if is_d is not True:
                            return False
                        tod = ti.get('timeOfDay')
                        if tod is None:
                            tod = ti.get('time_of_day')
                        if tod is None:
                            tod = ctx.obs.get('time_of_day')
                        if tod is not None and int(tod) >= 11000:
                            return False
                        return not self._is_dangerous_surface_night(ctx)

                    await self._safe_auto_eat(ctx)
                    # Wave-43 (W43-1B): Respect Wave-5 daylight-only climb contract, while fixing world-01's hp=10.7 (<12.0)
                    # 36-minute deadlock by auto-eating first and allowing safe daylight climb at hp>=8.0 with no hostiles!
                    if (
                        not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots')
                        and _is_confirmed_daylight()
                        and float(ctx.obs.get('health', 20)) >= 8.0
                        and self._nearest_hostile_dist(ctx) > 10.0
                    ):
                        from .nether_portal import NetherPortalBuilder
                        climber_ct = NetherPortalBuilder(self, ctx)
                        ct_dirs = ('north', 'east', 'south', 'west')
                        for c_round in range(14):
                            if not _is_confirmed_daylight() or float(ctx.obs.get('health', 20)) < 8.0 or self._nearest_hostile_dist(ctx) <= 8.0:
                                break
                            cy_now = float((ctx.obs.get('position') or {}).get('y', -54))
                            if cy_now >= 62.0:
                                break
                            step_climbed = 0
                            for cd in ct_dirs:
                                step_climbed = await climber_ct._ascend_staircase_steps(cd, steps=6)
                                if step_climbed > 0:
                                    break
                            await self._refresh_obs(ctx)
                            if step_climbed == 0:
                                break
                        if float((ctx.obs.get('position') or {}).get('y', -54)) >= 52.0 and not self._is_dangerous_surface_night(ctx):
                            for _ in range(2):
                                if (_count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4) >= 8:
                                    break
                                if not await self._harvest_nearby_log(ctx):
                                    break
                            if int(ctx.inventory().get('crafting_table', 0)) <= 0 and (_count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4) < 4:
                                await self._run_gather_wood_and_tools(ctx, {'target_logs': 4})
                                await self._refresh_obs(ctx)
                            await self._ensure_planks(ctx, 4)
                            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                                done = await self._craft_and_equip_diamond_boots(ctx)
                                if done and _goal_met():
                                    return True, {'diamond_boots': True, 'diamond_pickaxe': _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'), 'diamonds': int(ctx.inventory().get('diamond', 0)), 'segments': 0}
                    if not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots'):
                        return False, {
                            'diamond_boots': False, 'diamond_pickaxe': _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'),
                            'diamonds': int(ctx.inventory().get('diamond', 0)),
                            'reason': 'need_crafting_table',
                            'hint': 'Already have >=4 diamonds for diamond_boots but 0 crafting_table and <4 planks/logs; recover crafting_table or surface wood first.',
                        }

        # 2) Strictly require iron_pickaxe (or better); if holding raw_iron >= 3 on-site, smelt & craft a fresh iron_pickaxe!
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), DIAMOND_PICKAXES):
            if int(ctx.inventory().get('iron_ingot', 0)) < 3 and int(ctx.inventory().get('raw_iron', 0)) >= 3:
                await self._run_smelt_iron_gear(ctx, {'target_ingots': 3})
                await self._refresh_obs(ctx)
            if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), DIAMOND_PICKAXES) and int(ctx.inventory().get('iron_ingot', 0)) >= 3:
                if int(ctx.inventory().get('stick', 0)) < 2:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                await self._safe_craft(ctx, 'iron_pickaxe', 1)
                await self._refresh_obs(ctx)
                await self._reclaim_nearby_crafting_table(ctx)
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), DIAMOND_PICKAXES):
            cur_y_ip = float((ctx.obs.get('position') or {}).get('y', 64))
            inv_ip = ctx.inventory()
            has_deep_refill_kit = (
                cur_y_ip < 0.0
                and int(inv_ip.get('crafting_table', 0)) > 0
                and (
                    int(inv_ip.get('raw_iron', 0)) >= 3
                    or _has_any(inv_ip, ctx.obs.get('held_item'), PICKAXES[:4])
                )
            )
            if has_deep_refill_kit:
                # Reproduces world-03/04/05 post-pickaxe_exhausted deadlock: ascend & smelt 6 iron -> 2x iron_pickaxe seamlessly!
                await self._run_smelt_iron_gear(ctx, {'target_ingots': 6})
                await self._refresh_obs(ctx)
        if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), DIAMOND_PICKAXES):
            return False, {'reason': 'need_iron_pickaxe', 'hint': 'Live inventory has NO iron_pickaxe (check inventory, not advancements). Rebuild wood -> stone -> iron_pickaxe first.'}
        # Guarantee a pocket crafting_table before descending deep so Y=-54 pickaxe refills never fail with need_crafting_table!
        if int(ctx.inventory().get('crafting_table', 0)) <= 0:
            await self._reclaim_nearby_crafting_table(ctx, max_dist=20.0, max_dy=5.0)
            if int(ctx.inventory().get('crafting_table', 0)) <= 0:
                if _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4 < 4 and float((ctx.obs.get('position') or {}).get('y', 64)) >= 52.0:
                    await self._harvest_nearby_log(ctx)
                await self._ensure_planks(ctx, 4)
                if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                    await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                    await self._refresh_obs(ctx)

        # 3) Ensure shield and owned iron armor are equipped before deep descent.
        if int(ctx.inventory().get('shield', 0)) > 0 and _slot_item_name(ctx.obs.get('offhand_item')) != 'shield':
            await self._substep(ctx, 'equip', {'item': 'shield', 'slot': 'off-hand'}, record_step=False)
        # Pre-descent crafting_table check: never descend to Y=-54 without a table or >=4 planks!
        if int(ctx.inventory().get('crafting_table', 0)) <= 0 and (_count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4) < 4:
            await self._reclaim_nearby_crafting_table(ctx, max_dist=40.0, max_dy=12.0)
            if (
                int(ctx.inventory().get('crafting_table', 0)) <= 0
                and float((ctx.obs.get('position') or {}).get('y', 64)) >= 44.0
                and not self._is_dangerous_surface_night(ctx)
            ):
                if await self._harvest_nearby_log(ctx):
                    await self._ensure_planks(ctx, 4)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                        await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                        await self._refresh_obs(ctx)
        for piece, _, slot in IRON_ARMOR_PLAN:
            if int(ctx.inventory().get(piece, 0)) > 0:
                await self._substep(ctx, 'equip', {'item': piece, 'slot': slot}, record_step=False)
        await self._refresh_obs(ctx)

        headings = ('north', 'east', 'south', 'west')
        h_start = int(getattr(self, '_diamond_heading_idx', 0)) % len(headings)
        cur_dir = headings[h_start]
        segments_done = 0
        consecutive_blocked = 0
        lava_scooped = False
        stop_reason = 'max_segments'
        initial_diamonds = int(ctx.inventory().get('diamond', 0))
        start_pos_skill = dict(ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0})
        start_y_skill = float(start_pos_skill.get('y', 64))
        diamond_skill_start = time.monotonic()
        DIAMOND_SKILL_WALL_CAP = 420.0
        stagnant_cell_key = None
        stagnant_cell_streak = 0
        recent_seg_positions = []
        stagnant_windows = 0
        deep_dry_streak = 0

        # Wave-33: Ensure crafting_table>=1 (whenever we have >=4 planks/logs) and >=8 cover blocks BEFORE descending!
        if int(ctx.inventory().get('crafting_table', 0)) <= 0 and _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4 >= 4:
            await self._ensure_planks(ctx, 4)
            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1})
                await self._refresh_obs(ctx)
        if _cover_block_count(ctx.inventory()) < 16 and self._nearest_hostile_dist(ctx) > 6.0 and float(ctx.obs.get('health', 20)) >= 10.0:
            await self._ensure_cover_blocks(ctx, min_blocks=20)
            await self._refresh_obs(ctx)

        # Opportunistically fill empty bucket with water on surface (Y>=44) BEFORE diving down to Y=-54!
        if (
            start_y_skill >= 44.0
            and int(ctx.inventory().get('bucket', 0)) > 0
            and int(ctx.inventory().get('water_bucket', 0)) <= 0
            and self._nearest_hostile_dist(ctx) > 7.0
            and float(ctx.obs.get('health', 20)) >= 12.0
        ):
            await self._try_scoop_water_bucket(ctx, radius=32)
            await self._refresh_obs(ctx)

        async def _walled_off_close_hostile_vecs():
            """Wave-40 (P1-3): Return list of (vx, vz) vectors to close hostiles if ALL close hostiles are
            strictly behind a 2-block-tall solid wall (never creepers <=4.0m); return None if ANY hostile is exposed!"""
            cur_w = ctx.obs.get('position') or {}
            if not isinstance(cur_w, dict) or 'x' not in cur_w:
                return None
            px_w, py_w, pz_w = float(cur_w['x']), float(cur_w.get('y', 0)), float(cur_w['z'])
            fx_w, fy_w, fz_w = int(math.floor(px_w)), int(math.floor(py_w)), int(math.floor(pz_w))
            close_h = []
            for ent in _iter_entities(ctx.obs.get('nearby_entities')):
                if ent.get('type') != 'hostile':
                    continue
                ep = ent.get('position') or ent.get('pos')
                if not isinstance(ep, dict) or 'x' not in ep:
                    return None
                d3 = _dist3d(cur_w, ep)
                dy_h = abs(float(ep.get('y', py_w)) - py_w)
                if d3 <= 6.0 and (dy_h <= 3.5 or d3 <= 3.5):
                    ename = str(ent.get('name') or '').lower()
                    if 'creeper' in ename and d3 <= 4.5:
                        return None
                    close_h.append((float(ep['x']) - px_w, float(ep['z']) - pz_w, ep))
            if not close_h:
                return None
            open_wall = {'', 'air', 'cave_air', 'void_air', 'water', 'flowing_water', 'lava', 'flowing_lava', 'torch', 'wall_torch', 'short_grass', 'tall_grass', 'cobweb'}
            vecs = []
            for vx, vz, ep in close_h:
                hx_w, hz_w = int(math.floor(float(ep['x']))), int(math.floor(float(ep['z'])))
                # Check intermediate grid cells between bot and hostile: MUST have solid rock at BOTH feet (y) and head (y+1)!
                steps_w = max(1, int(math.ceil(math.hypot(vx, vz))))
                checked = set()
                walled = False
                for st in range(1, steps_w + 1):
                    frac = st / (steps_w + 1.0)
                    cx_w = int(math.floor(px_w + vx * frac))
                    cz_w = int(math.floor(pz_w + vz * frac))
                    if (cx_w, cz_w) == (fx_w, fz_w) or (cx_w, cz_w) == (hx_w, hz_w) or (cx_w, cz_w) in checked:
                        continue
                    checked.add((cx_w, cz_w))
                    ok0, i0, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx_w, 'y': fy_w, 'z': cz_w}}, record_step=False)
                    ok1, i1, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx_w, 'y': fy_w + 1, 'z': cz_w}}, record_step=False)
                    n0 = str((i0 or {}).get('name', '')) if (ok0 and isinstance(i0, dict)) else ''
                    n1 = str((i1 or {}).get('name', '')) if (ok1 and isinstance(i1, dict)) else ''
                    if n0 not in open_wall and n1 not in open_wall:
                        walled = True
                        break
                if not walled:
                    # Also check the immediate 1-block neighbor face toward the hostile (for dist ~1.5-2.2 behind a 1-thick wall!)
                    sdx = 1 if vx > 0.35 else (-1 if vx < -0.35 else 0)
                    sdz = 1 if vz > 0.35 else (-1 if vz < -0.35 else 0)
                    face_cands = []
                    if abs(vx) >= abs(vz) and sdx != 0:
                        face_cands.append((fx_w + sdx, fz_w))
                        if sdz != 0:
                            face_cands.append((fx_w, fz_w + sdz))
                    elif sdz != 0:
                        face_cands.append((fx_w, fz_w + sdz))
                        if sdx != 0:
                            face_cands.append((fx_w + sdx, fz_w))
                    for cx_w, cz_w in face_cands:
                        if (cx_w, cz_w) == (hx_w, hz_w) or (cx_w, cz_w) in checked:
                            continue
                        ok0, i0, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx_w, 'y': fy_w, 'z': cz_w}}, record_step=False)
                        ok1, i1, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': cx_w, 'y': fy_w + 1, 'z': cz_w}}, record_step=False)
                        n0 = str((i0 or {}).get('name', '')) if (ok0 and isinstance(i0, dict)) else ''
                        n1 = str((i1 or {}).get('name', '')) if (ok1 and isinstance(i1, dict)) else ''
                        if n0 not in open_wall and n1 not in open_wall:
                            walled = True
                            break
                if not walled:
                    return None
                vecs.append((vx, vz))
            return vecs

        allow_low_hp = bool(getattr(self, '_allow_low_hp_once', False))
        self._allow_low_hp_once = False
        for seg in range(max_segments):
            if seg > 0 and (time.monotonic() - diamond_skill_start) >= DIAMOND_SKILL_WALL_CAP:
                stop_reason = 'wall_budget'
                break
            hp_now = float(ctx.obs.get('health', 20))
            if hp_now < 10.0:
                await self._try_heal_if_low_hp(ctx)
                hp_now = float(ctx.obs.get('health', 20))
            food_now = float(ctx.obs.get('food', 20))
            can_regen = (food_now >= 18.0) or self._has_edible_food(ctx.inventory())
            same_lvl_dist = self._nearest_same_level_hostile_dist(ctx, max_dy=3.5)
            imm_hostile_dist = self._nearest_immediate_hostile_dist(ctx, max_dy=3.5)
            any_hostile_dist = self._nearest_hostile_dist(ctx)
            walled_hostile_vecs = None
            low_hp_block = (hp_now < 8.0) and can_regen and (not allow_low_hp)
            if low_hp_block:
                self._record_hostile_zones(ctx)
                stop_reason = 'hostile_or_low_health'
                break
            hostile_close = imm_hostile_dist <= 4.0 or (same_lvl_dist <= 6.0 and imm_hostile_dist <= 6.0) or any_hostile_dist <= (3.0 if hp_now >= 12.0 else 4.0)
            if hostile_close:
                if hp_now >= 14.0:
                    walled_hostile_vecs = await _walled_off_close_hostile_vecs()
                if not walled_hostile_vecs:
                    self._record_hostile_zones(ctx)
                    stop_reason = 'hostile_or_low_health'
                    break
            await self._safe_auto_eat(ctx)
            await self._drop_junk_if_full(ctx, min_empty_slots=5, max_drops=4)
            await self._maintain_and_place_torch(ctx, min_spacing=9)
            if any(int(ctx.inventory().get(b, 0)) > 0 for b in ('bucket', 'water_bucket', 'lava_bucket')):
                cur_y_seg = float((ctx.obs.get('position') or {}).get('y', 64))
                nb_names = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
                periodic_deep_lava = (cur_y_seg <= -40.0 and seg % 3 == 0 and not self._hot_stuff_done(ctx))
                periodic_aquifer_water = (
                    int(ctx.inventory().get('bucket', 0)) > 0
                    and int(ctx.inventory().get('water_bucket', 0)) <= 0
                    and cur_y_seg > -45.0
                    and seg % 2 == 0
                    and float(ctx.obs.get('health', 20)) >= 14.0
                    and self._nearest_hostile_dist(ctx) > 8.0
                )
                want_sync = (
                    (int(ctx.inventory().get('bucket', 0)) > 0 and (cur_y_seg > 0.0 or 'lava' in nb_names or 'water' in nb_names or periodic_deep_lava or periodic_aquifer_water))
                    or (int(ctx.inventory().get('lava_bucket', 0)) > 0 and int(ctx.inventory().get('water_bucket', 0)) <= 0 and ('water' in nb_names or cur_y_seg > 0.0))
                    or (int(ctx.inventory().get('water_bucket', 0)) > 0 and not self._hot_stuff_done(ctx) and ('lava' in nb_names or periodic_deep_lava))
                )
                if want_sync:
                    _rw_seg = 12 if (cur_y_seg <= 0.0 and periodic_aquifer_water and 'water' not in nb_names) else 20
                    b_sync = await self._sync_bucket_state(ctx, radius_lava=12, radius_water=_rw_seg, allow_ice_melt=(cur_y_seg >= 40.0))
                    if b_sync.get('hot_stuff'):
                        lava_scooped = True
            # Wave-41 (W41-3): Track last solid-rock anchor & proactively top up cover blocks BEFORE hitting cov=0 in a cave!
            _cur_anc = ctx.obs.get('position') or {}
            if isinstance(_cur_anc, dict) and 'x' in _cur_anc and _cover_block_count(ctx.inventory()) >= 16:
                self._last_solid_anchor = {
                    'x': int(math.floor(float(_cur_anc['x']))),
                    'y': int(math.floor(float(_cur_anc.get('y', 0)))),
                    'z': int(math.floor(float(_cur_anc['z']))),
                }
            elif _cover_block_count(ctx.inventory()) < 12 and self._nearest_hostile_dist(ctx) > 6.5 and float(ctx.obs.get('health', 20)) >= 12.0:
                await self._ensure_cover_blocks(ctx, min_blocks=20)
                await self._refresh_obs(ctx)
            if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), DIAMOND_PICKAXES):
                if int(ctx.inventory().get('iron_ingot', 0)) < 3 and int(ctx.inventory().get('raw_iron', 0)) >= 3:
                    await self._run_smelt_iron_gear(ctx, {'target_ingots': 3})
                    await self._refresh_obs(ctx)
                if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), DIAMOND_PICKAXES) and int(ctx.inventory().get('iron_ingot', 0)) >= 3:
                    if int(ctx.inventory().get('stick', 0)) < 2:
                        await self._ensure_planks(ctx, 2)
                        if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                            await self._safe_craft(ctx, 'stick', 4)
                    if int(ctx.inventory().get('stick', 0)) >= 2:
                        await self._safe_craft(ctx, 'iron_pickaxe', 1)
                        await self._refresh_obs(ctx)
                        await self._reclaim_nearby_crafting_table(ctx)
            # Proactive on-site iron refill: if down to last iron_pickaxe (and no diamond_pickaxe),
            # mine adjacent exposed iron_ore / deepslate_iron_ore so we can smelt a fresh pickaxe underground!
            if (
                not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
                and _count_item_owned(ctx.obs, ctx.inventory(), 'iron_pickaxe') <= 1
                and int(ctx.inventory().get('iron_ingot', 0)) + int(ctx.inventory().get('raw_iron', 0)) < 3
                and same_lvl_dist > 7.0
            ):
                await self._collect_dry_ore(
                    ctx,
                    ('deepslate_iron_ore', 'iron_ore'),
                    8,
                    lambda: max(0, 3 - int(ctx.inventory().get('iron_ingot', 0)) - int(ctx.inventory().get('raw_iron', 0))),
                )
                await self._refresh_obs(ctx)
            if (
                not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
                and _count_item_owned(ctx.obs, ctx.inventory(), 'iron_pickaxe') <= 1
                and int(ctx.inventory().get('iron_ingot', 0)) < 3
                and int(ctx.inventory().get('raw_iron', 0)) >= 3
            ):
                await self._run_smelt_iron_gear(ctx, {'target_ingots': 3})
                await self._refresh_obs(ctx)
            if not _has_any(ctx.inventory(), ctx.obs.get('held_item'), DIAMOND_PICKAXES):
                stop_reason = 'pickaxe_exhausted'
                break
            # With /dig {"tool": "stone_pickaxe"}, deepslate tunneling consumes ONLY stone_pickaxe while iron_pickaxe stays
            # 100% reserved for diamond_ore! Keep 2x stone_pickaxe when wood/sticks are plentiful, else 1.
            can_craft_table = (
                int(ctx.inventory().get('crafting_table', 0)) > 0
                or _count_matching(ctx.inventory(), PLANK_TYPES) + _count_matching(ctx.inventory(), WOOD_LOGS) * 4 >= 4
            )
            # Reserve sticks strictly for diamond_pickaxe (fixes eval-081afa1 w01 need_sticks_for_diamond_pickaxe with 3 diamonds!):
            # Never burn our last 2..4 sticks on extra stone_pickaxe when diamond_pickaxe is still needed!
            need_dpick_now = want_pick and not _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
            # diamond_pickaxe requires exactly 2 sticks; reserving 2 sticks (instead of 4) still guarantees diamond_pickaxe
            # while allowing stone_pickaxe crafting at 4-5 sticks so iron_pickaxe is never burned on deepslate (world-02!).
            reserve_sticks = 2
            def _cur_stick_equiv():
                inv_se = ctx.inventory()
                return (
                    int(inv_se.get('stick', 0))
                    + (_count_matching(inv_se, PLANK_TYPES) // 2) * 4
                    + _count_matching(inv_se, WOOD_LOGS) * 8
                )
            se0 = _cur_stick_equiv()
            want_stone_picks = 2 if se0 >= reserve_sticks + 8 else (1 if se0 >= reserve_sticks + 2 else 0)
            for _ in range(2):
                if _count_item_owned(ctx.obs, ctx.inventory(), 'stone_pickaxe') >= want_stone_picks:
                    break
                if _cur_stick_equiv() < reserve_sticks + 2:
                    break
                if _stone_material_count(ctx.inventory()) < 3 or not can_craft_table:
                    break
                if int(ctx.inventory().get('stick', 0)) < 2:
                    await self._ensure_planks(ctx, 2)
                    if _count_matching(ctx.inventory(), PLANK_TYPES) >= 2:
                        await self._safe_craft(ctx, 'stick', 4)
                if int(ctx.inventory().get('stick', 0)) >= 2 and _cur_stick_equiv() >= reserve_sticks + 2:
                    c_sp, _ = await self._safe_craft(ctx, 'stone_pickaxe', 1)
                    await self._refresh_obs(ctx)
                    await self._reclaim_nearby_crafting_table(ctx)
                    if not c_sp:
                        break
                else:
                    break

            if _cover_block_count(ctx.inventory()) < 16:
                await self._ensure_cover_blocks(ctx, min_blocks=COVER_BLOCK_RESERVE)
            seg_max_steps = 12
            # Wave-31B: If same-level hostile (e.g. skeleton@9.3 + creeper@10.2) is within 12.5m,
            # NEVER launch a 12-step mine_diamonds_step straight toward it! Steer away into solid rock (max_steps=4) or stop safely.
            cur_m = ctx.obs.get('position') or {'x': 0, 'y': -54, 'z': 0}
            active_zones = self._active_hostile_zones(cur_m)
            if same_lvl_dist <= 12.5 or walled_hostile_vecs or active_zones:
                from .nether_portal import CARDINAL_HEADINGS, HEADING_DELTA, NetherPortalBuilder, AIR_BLOCKS, NON_SOLID_BLOCKS
                nb_d = NetherPortalBuilder(self, ctx)
                if walled_hostile_vecs:
                    # Wave-40 (P1-3): NEVER dig through the wall toward a walled-off close hostile!
                    fxm, fym, fzm = math.floor(float(cur_m.get('x', 0))), math.floor(float(cur_m.get('y', -54))), math.floor(float(cur_m.get('z', 0)))
                    cand_m = [
                        d for d in CARDINAL_HEADINGS
                        if all(HEADING_DELTA[d][0] * vx_w + HEADING_DELTA[d][1] * vz_w <= 0.1 for vx_w, vz_w in walled_hostile_vecs)
                    ]
                    cand_m.sort(key=lambda d: max(HEADING_DELTA[d][0] * vx_w + HEADING_DELTA[d][1] * vz_w for vx_w, vz_w in walled_hostile_vecs))
                    open_m = AIR_BLOCKS | NON_SOLID_BLOCKS | {'unknown'}
                    solid_dir_m = None
                    for dm_try in cand_m:
                        ddx_m, ddz_m = HEADING_DELTA[dm_try]
                        if (await nb_d._inspect((fxm + ddx_m, fym, fzm + ddz_m))) not in open_m and (await nb_d._inspect((fxm + ddx_m, fym + 1, fzm + ddz_m))) not in open_m:
                            solid_dir_m = dm_try
                            break
                    if solid_dir_m is None:
                        self._record_hostile_zones(ctx)
                        stop_reason = 'hostile_or_low_health'
                        break
                    cur_dir = solid_dir_m
                    seg_max_steps = 4
                else:
                    best_dir, is_solid = await self._choose_safe_heading_away_from_hazards(
                        ctx, list(CARDINAL_HEADINGS), inspect_fn=nb_d._inspect
                    )
                    if is_solid and best_dir is not None:
                        cur_dir = best_dir
                        seg_max_steps = 4
                    elif best_dir is not None and ((same_lvl_dist > 7.5 and hp_now >= 14.0) or not active_zones or allow_low_hp):
                        cur_dir = best_dir
                        seg_max_steps = 4
                    else:
                        self._record_hostile_zones(ctx)
                        stop_reason = 'hostile_or_low_health'
                        break
            ok, res, _ = await self._substep(ctx, 'mine_diamonds_step', {
                'target_y': target_y,
                'target_diamonds': 3 if (_has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots') and want_pick) else 4,
                'max_steps': seg_max_steps,
                'direction': cur_dir,
                'segment': seg,
                '_avoid_cells': [list(c) for c in sorted(self._visited_diamond_cells, key=lambda c: abs(c[0] - float((ctx.obs.get('position') or {}).get('x', 0))) + abs(c[1] - float((ctx.obs.get('position') or {}).get('y', -54))) + abs(c[2] - float((ctx.obs.get('position') or {}).get('z', 0))))[:400]],
            })
            if isinstance(res, dict):
                minfo = res.get('mining') if 'mining' in res else res
                if isinstance(minfo, dict):
                    for pt in minfo.get('visited_cells') or ():
                        if isinstance(pt, (list, tuple)) and len(pt) == 3:
                            self._visited_diamond_cells.add((int(pt[0]), int(pt[1]), int(pt[2])))
            segments_done += 1
            await self._refresh_obs(ctx)

            has_boots_now = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots')
            if (not has_boots_now and int(ctx.inventory().get('diamond', 0)) >= 4) or (has_boots_now and want_pick and int(ctx.inventory().get('diamond', 0)) >= 3):
                crafted = await self._craft_and_equip_diamond_boots(ctx)
                if crafted and _goal_met():
                    return True, {
                        'diamond_boots': True,
                        'diamond_pickaxe': _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'),
                        'diamonds': int(ctx.inventory().get('diamond', 0)),
                        'segments': segments_done,
                        'lava_scooped': lava_scooped,
                        'position': ctx.obs.get('position'),
                    }

            if ok and isinstance(res, dict):
                consecutive_blocked = 0
                if res.get('direction') in headings:
                    cur_dir = res['direction']
                p_after = ctx.obs.get('position') or {}
                if isinstance(p_after, dict) and 'x' in p_after and 'z' in p_after:
                    py_after = float(p_after.get('y', 64))
                    recent_seg_positions.append((float(p_after['x']), py_after, float(p_after['z'])))
                    if py_after <= -56.0 and int(res.get('diamonds_mined', 0) or 0) == 0:
                        deep_dry_streak += 1
                        if deep_dry_streak >= 2:
                            # Wave-25B: Escaping Y=-58 bedrock/lava soup back up to clean Y=-54 strip-mining layer!
                            from .nether_portal import NetherPortalBuilder
                            climber_bd = NetherPortalBuilder(self, ctx)
                            for bd_off in range(4):
                                bd_dir = headings[(headings.index(cur_dir) + bd_off) % len(headings)]
                                cl_bd = await climber_bd._ascend_staircase_steps(bd_dir, steps=3)
                                await self._refresh_obs(ctx)
                                if cl_bd >= 2:
                                    cur_dir = bd_dir
                                    self._diamond_heading_idx = headings.index(bd_dir)
                                    deep_dry_streak = 0
                                    recent_seg_positions.clear()
                                    break
                    else:
                        deep_dry_streak = 0
                    if py_after <= target_y + 2 and len(recent_seg_positions) >= 3:
                        win = recent_seg_positions[-3:]
                        span_x = max(p[0] for p in win) - min(p[0] for p in win)
                        span_z = max(p[2] for p in win) - min(p[2] for p in win)
                        if span_x <= 6.0 and span_z <= 6.0 and int(ctx.inventory().get('diamond', 0)) <= initial_diamonds:
                            stagnant_windows += 1
                            next_h_idx = (headings.index(cur_dir) + 1) % len(headings)
                            cur_dir = headings[next_h_idx]
                            self._diamond_heading_idx = next_h_idx
                            # Wave-24C: Break out of ping-pong / dead-end chambers via fresh rock tunneling (up to 8 blocks)
                            # or stepping UP 2 blocks to an untouched diamond layer (Y=-52..-48) instead of repeating 4-block loops!
                            from .nether_portal import NetherPortalBuilder
                            climber_d = NetherPortalBuilder(self, ctx)
                            if py_after <= -55.0:
                                climbed_d = await climber_d._ascend_staircase_steps(cur_dir, steps=3)
                                await self._refresh_obs(ctx)
                                if climbed_d >= 2:
                                    stagnant_windows = 0
                                    recent_seg_positions.clear()
                                    continue
                            p_esc0 = dict(ctx.obs.get('position') or p_after)
                            broke_out = False
                            for esc_off in range(4):
                                try_dir = headings[(next_h_idx + esc_off) % len(headings)]
                                dug_fresh = 0
                                for _ in range(2):
                                    t_ok, t_res, _ = await self._substep(
                                        ctx, 'dig_tunnel',
                                        climber_d._with_dig_tool({'direction': try_dir, 'steps': 4}, tunnel=True, protected=True),
                                        record_step=False,
                                    )
                                    await self._refresh_obs(ctx)
                                    if not t_ok:
                                        break
                                    if isinstance(t_res, dict):
                                        dug_fresh += int(t_res.get('blocks_dug', 0) or 0)
                                p_esc1 = ctx.obs.get('position') or p_esc0
                                moved_esc = math.hypot(
                                    float(p_esc1.get('x', 0)) - float(p_esc0.get('x', 0)),
                                    float(p_esc1.get('z', 0)) - float(p_esc0.get('z', 0)),
                                )
                                if moved_esc >= 5.5 and dug_fresh >= 6:
                                    cur_dir = try_dir
                                    self._diamond_heading_idx = headings.index(try_dir)
                                    broke_out = True
                                    break
                            if not broke_out and py_after <= -50.0:
                                # Surrounded by old tunnels/lava at Y=-54: ascend 2 blocks to fresh untouched diamond layer!
                                for asc_off in range(4):
                                    asc_dir = headings[(next_h_idx + asc_off) % len(headings)]
                                    climbed_u = await climber_d._ascend_staircase_steps(asc_dir, steps=2)
                                    await self._refresh_obs(ctx)
                                    if climbed_u >= 2:
                                        new_y_u = float((ctx.obs.get('position') or {}).get('y', py_after))
                                        target_y = max(-54, min(-48, int(math.floor(new_y_u))))
                                        cur_dir = asc_dir
                                        self._diamond_heading_idx = headings.index(asc_dir)
                                        broke_out = True
                                        break
                            if broke_out:
                                stagnant_windows = 0
                                recent_seg_positions.clear()
                                continue
                            if stagnant_windows >= 2:
                                self._diamond_heading_idx = (next_h_idx + 1) % len(headings)
                                stop_reason = 'stagnant_mining'
                                break
                        else:
                            stagnant_windows = 0
            else:
                code = res.get('code') if isinstance(res, dict) else None
                if code == 'nothing_to_dig':
                    continue
                if _has_no_building_blocks_reason(res) or (code in ('route_blocked', 'stagnant_descent', 'no_building_blocks', 'unsafe_route', 'unsupported_floor', 'open_passage') and _cover_block_count(ctx.inventory()) < 6):
                    before_cov = _cover_block_count(ctx.inventory())
                    await self._ensure_cover_blocks(ctx, min_blocks=COVER_BLOCK_RESERVE)
                    if _cover_block_count(ctx.inventory()) > before_cov:
                        continue
                if code in (
                    'route_blocked', 'stagnant_descent', 'unsafe_route', 'place_failed',
                    'path_not_found', 'timeout', 'liquid_at_cut', 'blocked_cut',
                    'unsupported_floor', 'unsupported_landing', 'open_passage',
                ):
                    consecutive_blocked += 1
                    cur_dir = headings[(headings.index(cur_dir) + 1) % len(headings)]
                    if consecutive_blocked < 6:
                        cur = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
                        if float(cur.get('y', 64)) >= 48.0:
                            # On uneven surface/coastline, step 6 blocks inland to find a clean staircase start.
                            step_offs = ((6, 0), (0, 6), (-6, 0), (0, -6))
                            ox, oz = step_offs[(consecutive_blocked - 1) % 4]
                            await self._substep(ctx, 'navigate_1321', {
                                'position': {'x': int(round(float(cur['x']) + ox)), 'z': int(round(float(cur['z']) + oz))},
                                'allow_partial': True, 'timeout': 5000,
                            }, record_step=False)
                            await self._refresh_obs(ctx)
                        elif code in ('route_blocked', 'stagnant_descent', 'liquid_at_cut', 'blocked_cut', 'unsupported_floor', 'open_passage'):
                            # Opportunistic Hot Stuff (+15 pts): lava is literally 1-2 blocks in front of the cut face!
                            if (
                                code == 'liquid_at_cut'
                                and not self._hot_stuff_done(ctx)
                                and any(int(ctx.inventory().get(b, 0)) > 0 for b in ('bucket', 'water_bucket'))
                            ):
                                b_cut = await self._sync_bucket_state(ctx, radius_lava=6, radius_water=16, allow_ice_melt=False)
                                if b_cut.get('hot_stuff'):
                                    lava_scooped = True
                            # If trapped at/below Y=-55 global lava sea (world-02 open_passage + liquid_at_cut:lava!), climb 4 blocks FIRST!
                            cur_y_rec = float(cur.get('y', 0))
                            any_tunnel_moved = False
                            if cur_y_rec <= -55.0:
                                from .nether_portal import NetherPortalBuilder
                                climber_lv = NetherPortalBuilder(self, ctx)
                                for h_off in range(len(headings)):
                                    try_dir = headings[(headings.index(cur_dir) + h_off) % len(headings)]
                                    climbed_lv = await climber_lv._ascend_staircase_steps(try_dir, steps=4)
                                    await self._refresh_obs(ctx)
                                    if climbed_lv >= 2:
                                        cur_dir = try_dir
                                        any_tunnel_moved = True
                                        consecutive_blocked = max(0, consecutive_blocked - 1)
                                        break
                            # Wave-40 (P0-1): Replenish cover blocks AT MOST ONCE per blocked segment BEFORE testing 4 headings
                            # (fixes world-03 calling _ensure_cover_blocks 4x per segment = 520 unsafe_route digs for 39 minutes!).
                            if not any_tunnel_moved:
                                if _cover_block_count(ctx.inventory()) < 4:
                                    await self._ensure_cover_blocks(ctx, min_blocks=12)
                                    await self._refresh_obs(ctx)
                                cover_refill_tried = (_cover_block_count(ctx.inventory()) < 4)
                                for h_off in range(len(headings)):
                                    try_dir = headings[(headings.index(cur_dir) + h_off) % len(headings)]
                                    moved_any = False
                                    for _ in range(2):
                                        ok_tun, res_tun, _ = await self._substep(ctx, 'dig_tunnel', {'direction': try_dir, 'steps': 4, 'protected': True}, record_step=False)
                                        if not ok_tun and _has_no_building_blocks_reason(res_tun) and not cover_refill_tried:
                                            cover_refill_tried = True
                                            await self._ensure_cover_blocks(ctx, min_blocks=12)
                                            await self._refresh_obs(ctx)
                                            if _cover_block_count(ctx.inventory()) >= 4:
                                                ok_tun, res_tun, _ = await self._substep(ctx, 'dig_tunnel', {'direction': try_dir, 'steps': 4, 'protected': True}, record_step=False)
                                        if not ok_tun:
                                            break
                                        moved_any = True
                                        any_tunnel_moved = True
                                    if moved_any:
                                        cur_dir = try_dir
                                        break
                                    if cover_refill_tried and _cover_block_count(ctx.inventory()) < 4 and _has_no_building_blocks_reason(res_tun):
                                        break
                                await self._refresh_obs(ctx)
                            # Flooded aquifer / boxed-in pocket recovery (world-01 Y=30): climb 4-5 blocks UNDERGROUND (cap Y<=42, NEVER surface at night!) to bypass over the aquifer ceiling!
                            if not any_tunnel_moved and cur_y_rec < 38.0:
                                from .nether_portal import NetherPortalBuilder
                                climber_aq = NetherPortalBuilder(self, ctx)
                                max_up = max(1, min(5, int(42.0 - cur_y_rec)))
                                for h_off in range(len(headings)):
                                    try_dir = headings[(headings.index(cur_dir) + h_off) % len(headings)]
                                    climbed_aq = await climber_aq._ascend_staircase_steps(try_dir, steps=max_up)
                                    await self._refresh_obs(ctx)
                                    if climbed_aq >= 2:
                                        await self._substep(ctx, 'dig_tunnel', {'direction': try_dir, 'steps': 4, 'protected': True}, record_step=False)
                                        await self._refresh_obs(ctx)
                                        cur_dir = try_dir
                                        any_tunnel_moved = True
                                        break
                            # Cave-ledge recovery (world-06): if ALL dig_tunnel/climb headings failed (unsupported_floor/open_passage),
                            # walk along the cave floor onto a nearby solid stone/deepslate wall & clear stale local visited cells!
                            if not any_tunnel_moved:
                                cur2 = ctx.obs.get('position') or cur
                                cx0, cy0, cz0 = float(cur2.get('x', 0)), float(cur2.get('y', 14)), float(cur2.get('z', 0))
                                # Prune stale visited cells within 6 blocks so the bot is never permanently boxed in.
                                self._visited_diamond_cells = {
                                    pt for pt in self._visited_diamond_cells
                                    if abs(pt[0] - cx0) > 6 or abs(pt[1] - cy0) > 4 or abs(pt[2] - cz0) > 6
                                }
                                relocated_cave = False
                                for wall_blk in ('deepslate', 'stone', 'tuff', 'granite', 'diorite', 'andesite'):
                                    f_ok, found_w, _ = await self._substep(ctx, 'find_blocks', {'block': wall_blk, 'radius': 14, 'limit': 24}, record_step=False)
                                    if not (f_ok and isinstance(found_w, list) and found_w):
                                        continue
                                    cands = []
                                    seen_cols = set()
                                    for ent in found_w:
                                        bp = ent.get('position') if isinstance(ent, dict) else None
                                        if not isinstance(bp, dict):
                                            continue
                                        bx1, by1, bz1 = int(bp['x']), int(bp['y']), int(bp['z'])
                                        if abs(by1 - cy0) > 3:
                                            continue
                                        hdist = math.hypot(bx1 - cx0, bz1 - cz0)
                                        if not (3.5 <= hdist <= 12.0) or (bx1, bz1) in seen_cols:
                                            continue
                                        seen_cols.add((bx1, bz1))
                                        cands.append((hdist, bx1, by1, bz1))
                                    cands.sort(key=lambda t: t[0])
                                    for _, bx1, by1, bz1 in cands[:3]:
                                        await self._substep(ctx, 'navigate_1321', {
                                            'position': {'x': bx1, 'y': by1 + 1, 'z': bz1},
                                            'allow_partial': True, 'timeout': 3500,
                                        }, record_step=False)
                                        await self._refresh_obs(ctx)
                                        p_now = ctx.obs.get('position') or cur2
                                        if math.hypot(float(p_now.get('x', cx0)) - cx0, float(p_now.get('z', cz0)) - cz0) >= 2.5:
                                            relocated_cave = True
                                            break
                                    if relocated_cave:
                                        break
                                # Wave-41 (W41-3): If still stuck (e.g. cov=0 on cavern bridge tip in w01/w03!), try:
                                # (A) Carve 2-3 blocks directly into ANY solid rock wall (0 building blocks required, yields +4..6 cobble!)
                                # (B) Backtrack along our own tunnel to _last_solid_anchor so we leave the bridge tip!
                                if not relocated_cave:
                                    fx_r, fy_r, fz_r = int(math.floor(cx0)), int(math.floor(cy0)), int(math.floor(cz0))
                                    solid_rock_r = {'stone', 'deepslate', 'cobblestone', 'cobbled_deepslate', 'tuff', 'andesite', 'diorite', 'granite', 'dirt'}
                                    haz_r = {'water', 'flowing_water', 'lava', 'flowing_lava'}
                                    inv_r = ctx.inventory()
                                    pick_r = next((p for p in ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'wooden_pickaxe') if int(inv_r.get(p, 0)) > 0), None)
                                    if pick_r:
                                        for dname_r, (dx_r, dz_r) in (('north', (0, -1)), ('east', (1, 0)), ('south', (0, 1)), ('west', (-1, 0))):
                                            ok_f0, r_f0, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': fx_r + dx_r, 'y': fy_r, 'z': fz_r + dz_r}}, record_step=False)
                                            ok_f1, r_f1, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': fx_r + dx_r, 'y': fy_r + 1, 'z': fz_r + dz_r}}, record_step=False)
                                            ok_fl, r_fl, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': fx_r + dx_r, 'y': fy_r - 1, 'z': fz_r + dz_r}}, record_step=False)
                                            n_f0 = str((r_f0 or {}).get('name', '')) if (ok_f0 and isinstance(r_f0, dict)) else ''
                                            n_f1 = str((r_f1 or {}).get('name', '')) if (ok_f1 and isinstance(r_f1, dict)) else ''
                                            n_fl = str((r_fl or {}).get('name', '')) if (ok_fl and isinstance(r_fl, dict)) else ''
                                            if n_f0 in solid_rock_r and n_f1 in solid_rock_r and n_fl in solid_rock_r:
                                                # Check 2 steps ahead isn't liquid
                                                ok_a2, r_a2, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': fx_r + 2 * dx_r, 'y': fy_r, 'z': fz_r + 2 * dz_r}}, record_step=False)
                                                if ok_a2 and isinstance(r_a2, dict) and str(r_a2.get('name', '')) in haz_r:
                                                    continue
                                                d0_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': fx_r + dx_r, 'y': fy_r + 1, 'z': fz_r + dz_r}, 'collect': True, 'tool': pick_r}, record_step=False)
                                                d1_ok, _, _ = await self._substep(ctx, 'dig_block', {'position': {'x': fx_r + dx_r, 'y': fy_r, 'z': fz_r + dz_r}, 'collect': True, 'tool': pick_r}, record_step=False)
                                                if d0_ok and d1_ok:
                                                    await self._substep(ctx, 'navigate_1321', {'position': {'x': fx_r + dx_r, 'y': fy_r, 'z': fz_r + dz_r}, 'range': 0.8, 'allow_partial': True, 'timeout': 3000}, record_step=False)
                                                    await self._refresh_obs(ctx)
                                                    cur_dir = dname_r
                                                    self._diamond_heading_idx = headings.index(dname_r)
                                                    relocated_cave = True
                                                    break
                                # Wave-43 (W43-3): Narrow cavern ledge/pillar escape (fixes w03 Y=8 with cobble=149 hitting
                                # unsupported_floor in all 4 directions!): safely bridge 2-5 blocks across open air onto nearest solid wall!
                                if (
                                    not relocated_cave
                                    and _cover_block_count(ctx.inventory()) >= 24
                                    and self._nearest_hostile_dist(ctx) > 12.0
                                    and float(ctx.obs.get('health', 20)) >= 14.0
                                ):
                                    br_order = ('cobblestone', 'cobbled_deepslate', 'dirt', 'stone', 'deepslate', 'tuff', 'andesite', 'diorite', 'granite')
                                    br_dir_map = (('north', 0, -1), ('east', 1, 0), ('south', 0, 1), ('west', -1, 0))
                                    air_set_br = {'air', 'cave_air', 'void_air'}
                                    pref_dirs = list(br_dir_map)
                                    ok_bw, bw_found, _ = await self._substep(ctx, 'find_blocks', {'block': 'stone' if cy0 >= 0 else 'deepslate', 'radius': 10, 'limit': 24}, record_step=False)
                                    if ok_bw and isinstance(bw_found, list):
                                        wall_pts = [
                                            e['position'] for e in bw_found
                                            if isinstance(e, dict) and isinstance(e.get('position'), dict)
                                            and abs(float(e['position'].get('y', cy0)) - cy0) <= 1.5
                                            and 2.5 <= math.hypot(float(e['position']['x']) - cx0, float(e['position']['z']) - cz0) <= 10.0
                                        ]
                                        if wall_pts:
                                            wall_pts.sort(key=lambda wp: math.hypot(float(wp['x']) - cx0, float(wp['z']) - cz0))
                                            wdx = float(wall_pts[0]['x']) - cx0
                                            wdz = float(wall_pts[0]['z']) - cz0
                                            best_dn = ('east' if wdx > 0 else 'west') if abs(wdx) >= abs(wdz) else ('south' if wdz > 0 else 'north')
                                            pref_dirs.sort(key=lambda t: 0 if t[0] == best_dn else 1)
                                    for dname_br, bdx, bdz in pref_dirs:
                                        bridged_steps = 0
                                        hit_solid_floor = False
                                        for _bs in range(5):
                                            if self._nearest_hostile_dist(ctx) <= 12.0:
                                                break
                                            p_br = ctx.obs.get('position') or cur2
                                            bx_c, by_c, bz_c = int(math.floor(float(p_br['x']))), int(math.floor(float(p_br['y']))), int(math.floor(float(p_br['z'])))
                                            nx_b, nz_b = bx_c + bdx, bz_c + bdz
                                            ok_b0, r_b0, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': nx_b, 'y': by_c, 'z': nz_b}}, record_step=False)
                                            ok_b1, r_b1, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': nx_b, 'y': by_c + 1, 'z': nz_b}}, record_step=False)
                                            ok_bf, r_bf, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': nx_b, 'y': by_c - 1, 'z': nz_b}}, record_step=False)
                                            nb0 = str((r_b0 or {}).get('name', '')) if (ok_b0 and isinstance(r_b0, dict)) else ''
                                            nb1 = str((r_b1 or {}).get('name', '')) if (ok_b1 and isinstance(r_b1, dict)) else ''
                                            nbf = str((r_bf or {}).get('name', '')) if (ok_bf and isinstance(r_bf, dict)) else ''
                                            if nb0 not in air_set_br or nb1 not in air_set_br:
                                                if nbf not in air_set_br and nbf not in ('water', 'flowing_water', 'lava', 'flowing_lava'):
                                                    hit_solid_floor = True
                                                break
                                            if nbf in air_set_br:
                                                inv_br = ctx.inventory()
                                                blk_br = next((m for m in br_order if int(inv_br.get(m, 0)) > 0), None)
                                                if not blk_br:
                                                    break
                                                p_ok_br, _, _ = await self._substep(ctx, 'place_block', {
                                                    'item': blk_br, 'reference_position': {'x': bx_c, 'y': by_c - 1, 'z': bz_c}, 'face': dname_br,
                                                }, record_step=False)
                                                if not p_ok_br:
                                                    break
                                            else:
                                                if nbf in ('water', 'flowing_water', 'lava', 'flowing_lava'):
                                                    break
                                                hit_solid_floor = True
                                            m_ok_br, _, _ = await self._substep(ctx, 'navigate_1321', {
                                                'position': {'x': nx_b, 'y': by_c, 'z': nz_b}, 'range': 0.6, 'allow_partial': False, 'timeout': 3000,
                                            }, record_step=False)
                                            await self._refresh_obs(ctx)
                                            if not m_ok_br:
                                                break
                                            bridged_steps += 1
                                            if hit_solid_floor:
                                                break
                                        if bridged_steps >= 1 and (hit_solid_floor or bridged_steps >= 2):
                                            cur_dir = dname_br
                                            self._diamond_heading_idx = headings.index(dname_br)
                                            relocated_cave = True
                                            break
                                if not relocated_cave:
                                    anc = getattr(self, '_last_solid_anchor', None)
                                    if isinstance(anc, dict) and {'x', 'y', 'z'} <= set(anc):
                                        d_anc = _dist3d(cur2, anc)
                                        if 2.5 <= d_anc <= 28.0:
                                            await self._substep(ctx, 'navigate_1321', {'position': anc, 'range': 1.5, 'allow_partial': True, 'timeout': 5000}, record_step=False)
                                            await self._refresh_obs(ctx)
                                            p_anc = ctx.obs.get('position') or cur2
                                            if _dist3d(p_anc, cur2) >= 2.0:
                                                self._diamond_heading_idx = (headings.index(cur_dir) + 1) % len(headings)
                                                cur_dir = headings[self._diamond_heading_idx]
                                                relocated_cave = True
                                if not relocated_cave:
                                    cur_st_k = (int(math.floor(cx0)) // 3, int(math.floor(cy0)) // 3, int(math.floor(cz0)) // 3)
                                    if cur_st_k == stagnant_cell_key:
                                        stagnant_cell_streak += 1
                                    else:
                                        stagnant_cell_key = cur_st_k
                                        stagnant_cell_streak = 1
                                    if stagnant_cell_streak >= 2:
                                        # Cross-call deadlock breaker: if repeated across >=2 skill calls at the same spot,
                                        # force upward escape (up to 8 blocks) & rotate heading so we NEVER loop 25x in one spot!
                                        prev_k = getattr(self, '_diamond_stagnant_last_key', None)
                                        prev_n = int(getattr(self, '_diamond_stagnant_skill_streak', 0))
                                        if prev_k == cur_st_k:
                                            prev_n += 1
                                        else:
                                            prev_n = 1
                                        self._diamond_stagnant_last_key = cur_st_k
                                        self._diamond_stagnant_skill_streak = prev_n
                                        if prev_n >= 2 and cy0 < 40.0:
                                            from .nether_portal import NetherPortalBuilder
                                            climber_esc = NetherPortalBuilder(self, ctx)
                                            for h_esc_i in range(4):
                                                d_esc = headings[(headings.index(cur_dir) + h_esc_i + prev_n) % len(headings)]
                                                up_n = await climber_esc._ascend_staircase_steps(d_esc, steps=8)
                                                await self._refresh_obs(ctx)
                                                if up_n >= 3:
                                                    self._diamond_heading_idx = (headings.index(d_esc) + 1) % len(headings)
                                                    cur_dir = headings[self._diamond_heading_idx]
                                                    self._diamond_stagnant_skill_streak = 0
                                                    relocated_cave = True
                                                    break
                                        if not relocated_cave:
                                            stop_reason = code or 'stagnant_descent'
                                            break
                                else:
                                    stagnant_cell_streak = 0
                                    self._diamond_stagnant_skill_streak = 0
                        continue
                    stop_reason = code
                    break
                if code == 'need_pickaxe':
                    stop_reason = 'pickaxe_exhausted'
                    break
                stop_reason = code or 'mining_stopped'
                break

        has_boots_now = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots')
        if (not has_boots_now and int(ctx.inventory().get('diamond', 0)) >= 4) or (has_boots_now and want_pick and int(ctx.inventory().get('diamond', 0)) >= 3):
            crafted = await self._craft_and_equip_diamond_boots(ctx)
            return (crafted and _goal_met()), {
                'diamond_boots': crafted,
                'diamond_pickaxe': _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe'),
                'diamonds': int(ctx.inventory().get('diamond', 0)),
                'segments': segments_done,
                'lava_scooped': lava_scooped,
                'position': ctx.obs.get('position'),
            }

        cur_y = float((ctx.obs.get('position') or {}).get('y', 64))
        diamonds_now = int(ctx.inventory().get('diamond', 0))
        has_dpick_now = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
        if stop_reason == 'pickaxe_exhausted' and not _goal_met():
            # Only report success if the requested goal (boots-only) was achieved; when diamond_pickaxe was requested
            # and NOT crafted (w06 bug), report honest ok=False so Thinking immediately refills iron_pickaxe!
            if has_boots_now and not already_has_boots and not want_pick:
                return True, {
                    'diamond_boots': True,
                    'diamond_pickaxe': has_dpick_now,
                    'diamonds': diamonds_now,
                    'segments': segments_done,
                    'lava_scooped': lava_scooped,
                    'reason': stop_reason,
                    'position': ctx.obs.get('position'),
                }
            # Last-chance craft check before reporting pickaxe_exhausted (fixes w08 breaking last iron_pickaxe on 3rd diamond AFTER boots!)
            if (want_pick and not has_dpick_now and diamonds_now >= 3) or (not has_boots_now and diamonds_now >= 4):
                await self._craft_and_equip_diamond_boots(ctx)
                await self._refresh_obs(ctx)
                has_boots_now = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_boots')
                has_dpick_now = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'diamond_pickaxe')
                diamonds_now = int(ctx.inventory().get('diamond', 0))
                if _goal_met():
                    return True, {
                        'diamond_boots': has_boots_now,
                        'diamond_pickaxe': has_dpick_now,
                        'diamonds': diamonds_now,
                        'segments': segments_done,
                        'lava_scooped': lava_scooped,
                        'reason': 'crafted_on_final_pickaxe',
                        'position': ctx.obs.get('position'),
                    }
            return False, {
                'diamond_boots': has_boots_now,
                'diamond_pickaxe': has_dpick_now,
                'diamonds': diamonds_now,
                'segments': segments_done,
                'lava_scooped': lava_scooped,
                'reason': 'pickaxe_exhausted',
                'hint': 'All iron pickaxes broke underground before goal completion; call skill_smelt_iron_gear to craft fresh iron_pickaxe(s) before continuing diamond mining.',
                'position': ctx.obs.get('position'),
            }
        cur_pos_end = ctx.obs.get('position') or start_pos_skill
        descended_far = (start_y_skill - cur_y) >= 8.0
        net_horiz = math.hypot(
            float(cur_pos_end.get('x', 0)) - float(start_pos_skill.get('x', 0)),
            float(cur_pos_end.get('z', 0)) - float(start_pos_skill.get('z', 0)),
        )
        hard_stop = stop_reason in (
            'pickaxe_exhausted', 'hostile_or_low_health', 'unsafe_route',
            'place_failed', 'route_blocked', 'stagnant_descent', 'stagnant_mining', 'mining_stopped',
        )
        made_progress = (
            diamonds_now > initial_diamonds
            or lava_scooped
            or (has_boots_now and not already_has_boots and not want_pick)
            or (not hard_stop and (descended_far or (cur_y <= target_y + 2 and net_horiz >= 12.0)))
        )
        if _goal_met():
            return True, {
                'diamond_boots': has_boots_now,
                'diamond_pickaxe': has_dpick_now,
                'diamonds': diamonds_now,
                'segments': segments_done,
                'lava_scooped': lava_scooped,
                'reason': stop_reason,
                'position': ctx.obs.get('position'),
            }
        return made_progress, {
            'diamond_boots': has_boots_now,
            'diamond_pickaxe': has_dpick_now,
            'diamonds': diamonds_now,
            'segments': segments_done,
            'lava_scooped': lava_scooped,
            'reason': stop_reason if made_progress else (stop_reason if hard_stop else 'no_diamond_progress'),
            'position': ctx.obs.get('position'),
        }

    async def _run_safe_camp(self, ctx, args):
        pos = ctx.obs.get('position') or {'x': 0, 'y': 64, 'z': 0}
        hostiles = sorted(
            [e for e in _iter_entities(ctx.obs.get('nearby_entities')) if e.get('type') == 'hostile'],
            key=lambda e: _dist3d(pos, e.get('position') or e.get('pos')),
        )
        weapon = await self._equip_best_weapon(ctx)
        if hostiles and _dist3d(pos, hostiles[0].get('position')) <= 8.0:
            h_name = str(hostiles[0].get('name') or '')
            has_shield = _has_equipped_or_inv(ctx.obs, ctx.inventory(), 'shield')
            strong_melee = _has_any(ctx.inventory(), ctx.obs.get('held_item'), ('netherite_sword', 'diamond_sword', 'iron_sword', 'stone_sword'))
            ranged_or_explosive = h_name in ('creeper', 'skeleton', 'stray', 'witch') and not has_shield
            if (
                ranged_or_explosive
                or not weapon
                or len(hostiles) >= 2
                or float(ctx.obs.get('health', 20)) < 12
                or (self._is_dangerous_surface_night(ctx) and not strong_melee)
            ):
                await self._run_escape_and_heal(ctx, {'min_safe_distance': 16})
            elif _dist3d(pos, hostiles[0].get('position')) <= 6.0:
                await self._substep(ctx, 'attack_entity', {'entity_id': hostiles[0]['id']})
                await self._refresh_obs(ctx)
        nearby_names = set((ctx.obs.get('nearby_blocks') or {}).get('names') or [])
        for station in ('crafting_table', 'furnace'):
            if station not in nearby_names and int(ctx.inventory().get(station, 0)) > 0:
                await self._place_station_nearby(ctx, station)
                await self._refresh_obs(ctx)
        await self._craft_bread_from_hay_and_wheat(ctx)
        await self._drop_junk_if_full(ctx, min_empty_slots=4, max_drops=3)
        await self._maintain_and_place_torch(ctx, min_spacing=9)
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
        await self._safe_auto_eat(ctx)
        await self._reclaim_nearby_crafting_table(ctx)
        cur_sc_y = float((ctx.obs.get('position') or {}).get('y', 64))
        already_safe_ug = bool(cur_sc_y <= 44.0 and self._nearest_hostile_dist(ctx) > 12.0)
        return True, {
            'health': ctx.obs.get('health'),
            'food': ctx.obs.get('food'),
            **({'already_safe_underground': True, 'y': round(cur_sc_y, 1)} if already_safe_ug else {}),
        }

    async def _run_build_nether_portal(self, ctx, args):
        from .nether_portal import run_build_nether_portal
        return await run_build_nether_portal(self, ctx, args or {})

    async def _run_watch_blocks(self, ctx, args):
        raw = args.get('blocks') or []
        names = []
        for item in raw:
            if isinstance(item, str):
                cleaned = item.strip().lower()
                if cleaned.startswith('minecraft:'):
                    cleaned = cleaned[len('minecraft:'):]
                if cleaned and cleaned not in names:
                    names.append(cleaned)
        mode = args.get('mode', 'replace')
        current = list(getattr(self.game, 'watched_blocks', []) or [])
        if mode == 'replace':
            updated = names[:8]
        elif mode == 'add':
            updated = list(current)
            for n in names:
                if n not in updated and len(updated) < 8:
                    updated.append(n)
        elif mode == 'remove':
            drop = set(names)
            updated = [n for n in current if n not in drop]
        else:
            updated = names[:8]
        self.game.watched_blocks = updated
        obs = await self._refresh_obs(ctx)
        return True, {'watch_list': list(updated), 'watched_blocks': obs.get('watched_blocks') or {}}

    async def _execute_skill(self, call, skill_name, args):
        started = stamped()
        t0 = time.monotonic()
        ctx = _SkillContext(call, {}, {})
        try:
            obs = await self._refresh_obs(ctx)
            ctx.initial_inv = dict(obs.get('inventory') or {})
            start_pos_ex = dict(obs.get('position') or {})
            start_hp_ex = float(obs.get('health', 20))
            start_dim_ex = obs.get('dimension')
            # Default low-HP recovery at skill entry (auto-eat + brief regen if food>=18 and safe).
            if skill_name not in ('skill_escape_and_heal', 'watch_blocks'):
                if start_hp_ex < 10.0:
                    await self._try_heal_if_low_hp(ctx)
                else:
                    await self._safe_auto_eat(ctx)
            if skill_name in ('skill_escape_and_heal', 'skill_safe_camp'):
                self._record_hostile_zones(ctx)
            # Wave-39B: Pocket crafting_table entry recovery 鈥?if previous skill was interrupted mid-craft, reclaim table into pocket!
            if self.game is not None and skill_name not in ('skill_escape_and_heal', 'watch_blocks'):
                if (int(ctx.inventory().get('crafting_table', 0)) <= 0 or self._has_tracked_table_nearby(ctx, max_dist=12.0, max_dy=4.0)) and not self._is_under_table_reclaim_threat(ctx):
                    await self._reclaim_nearby_crafting_table(ctx, max_dist=12.0, max_dy=4.0)
            handlers = {
                'skill_escape_and_heal': self._run_escape_and_heal,
                'skill_gather_wood_and_tools': self._run_gather_wood_and_tools,
                'skill_stone_age': self._run_stone_age,
                'skill_hunt_food': self._run_hunt_food,
                'skill_smelt_iron_gear': self._run_smelt_iron_gear,
                'skill_safe_camp': self._run_safe_camp,
                'skill_mine_diamond_boots': self._run_mine_diamond_boots,
                'skill_build_nether_portal': self._run_build_nether_portal,
                'watch_blocks': self._run_watch_blocks,
            }
            ok, details = await handlers[skill_name](ctx, args)
            # Wave-39B: Pocket crafting_table exit invariant 鈥?NEVER leave a crafting skill without trying to reclaim
            # (or 2x2 hand-craft a fresh pocket table if planks>=4) so inventory carries >=1 crafting_table everywhere!
            if self.game is not None and skill_name in (
                'skill_gather_wood_and_tools', 'skill_stone_age', 'skill_smelt_iron_gear',
                'skill_mine_diamond_boots', 'skill_safe_camp', 'skill_build_nether_portal',
            ):
                if (int(ctx.inventory().get('crafting_table', 0)) <= 0 or self._has_tracked_table_nearby(ctx, max_dist=16.0, max_dy=5.0)) and not self._is_under_table_reclaim_threat(ctx):
                    await self._reclaim_nearby_crafting_table(ctx, max_dist=16.0, max_dy=5.0)
                    await self._refresh_obs(ctx)
                    if int(ctx.inventory().get('crafting_table', 0)) <= 0 and not self._has_tracked_table_nearby(ctx, max_dist=16.0, max_dy=5.0):
                        inv_ex = ctx.inventory()
                        if _count_matching(inv_ex, PLANK_TYPES) + _count_matching(inv_ex, WOOD_LOGS) * 4 >= 4:
                            await self._ensure_planks(ctx, 4)
                            if _count_matching(ctx.inventory(), PLANK_TYPES) >= 4:
                                await self._substep(ctx, 'craft', {'item': 'crafting_table', 'count': 1}, record_step=False)
            final_obs = ctx.obs if skill_name in ('skill_hunt_food', 'watch_blocks') else await self._refresh_obs(ctx)
            # Wave-33: Never hand control back to LLM Thinking while submerged/drowning (fixes world-02 Y=38/Y=53 drownings)!
            if skill_name not in ('skill_hunt_food', 'watch_blocks'):
                _oxy_ex = final_obs.get('oxygen')
                if bool(final_obs.get('in_water') or final_obs.get('submerged')) or (_oxy_ex is not None and float(_oxy_ex) < 16.0):
                    await self._escape_water_to_dry_ground(ctx)
                    final_obs = await self._refresh_obs(ctx)
            # General deadlock detection & 2-level forced unstick (strictly excludes intentional overnight waiting and active healing).
            unstick_info = None
            if skill_name != 'watch_blocks':
                gained_ex = _inv_delta(ctx.initial_inv, final_obs.get('inventory'))
                end_pos_ex = final_obs.get('position') or start_pos_ex
                net_move_ex = _dist3d(start_pos_ex, end_pos_ex) if ('x' in start_pos_ex and 'x' in end_pos_ex) else 0.0
                healed_ex = float(final_obs.get('health', start_hp_ex)) > start_hp_ex + 0.2
                dim_changed_ex = final_obs.get('dimension') != start_dim_ex
                exempt_ex = (
                    self._is_intentional_night_wait(final_obs, skill_name)
                    or healed_ex
                    or dim_changed_ex
                    or bool(gained_ex)
                )
                stall_hist = getattr(self, '_stall_history', None)
                if not isinstance(stall_hist, list):
                    stall_hist = []
                    self._stall_history = stall_hist
                if exempt_ex or (ok and (net_move_ex >= 4.0 or len(ctx.steps) > 0)):
                    stall_hist.clear()
                    self._soft_unstick_strikes = 0
                else:
                    self._stall_history.append({
                        'skill': skill_name, 'ok': bool(ok), 'steps': len(ctx.steps), 'move': net_move_ex,
                    })
                    self._stall_history = self._stall_history[-4:]
                    if (
                        len(self._stall_history) >= 4
                        and all(h['move'] < 4.0 and (not h['ok'] or h['steps'] == 0) for h in self._stall_history)
                    ):
                        self._soft_unstick_strikes = int(getattr(self, '_soft_unstick_strikes', 0)) + 1
                        self._allow_low_hp_once = True
                        hard_unstick = self._soft_unstick_strikes >= 2
                        unstick_info = await self._force_unstick_relocate(ctx, hard=hard_unstick)
                        final_obs = await self._refresh_obs(ctx)
                        self._stall_history.clear()
                        if hard_unstick:
                            self._soft_unstick_strikes = 0
            compact_steps = ctx.steps[-6:] if len(ctx.steps) > 6 else ctx.steps
            compact_errors = []
            seen_err = set()
            for e in reversed(ctx.errors):
                if not isinstance(e, dict):
                    continue
                sig = (e.get('tool'), e.get('code'))
                if sig in seen_err:
                    continue
                seen_err.add(sig)
                compact_errors.append({
                    'tool': e.get('tool'),
                    'code': e.get('code'),
                    'message': str(e.get('message') or '')[:120],
                })
                if len(compact_errors) >= 4:
                    break
            compact_errors.reverse()
            summary = {
                'skill': skill_name,
                'ok': bool(ok),
                'step_count': len(ctx.steps),
                'steps': compact_steps,
                'gained': _inv_delta(ctx.initial_inv, final_obs.get('inventory')),
                'final_inventory': final_obs.get('inventory') or {},
                'health': final_obs.get('health'),
                'food': final_obs.get('food'),
                **({'errors': compact_errors} if compact_errors else {}),
                **({'unstick': unstick_info} if unstick_info else {}),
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
            # Wave-35C (FB world-04 drowning + R3 world-01 gravel suffocation):
            # When hurt cancels a skill, clear any suffocating block at head (feet+1) and rescue submerged water
            # BEFORE returning to Thinking so the bot never sits idle underwater or buried in gravel!
            err_cause = ((raw_err.get('details') or {}).get('cause') if isinstance(raw_err, dict) else None) or ''
            err_msg = str((raw_err or {}).get('message') or '')
            if skill_name not in ('skill_hunt_food', 'watch_blocks') and (err_cause == 'hurt' or 'stopped because of hurt' in err_msg):
                try:
                    obs_c = await self._refresh_obs(ctx)
                    pos_c = (obs_c or {}).get('position') or {}
                    if isinstance(pos_c, dict) and 'x' in pos_c and 'y' in pos_c and 'z' in pos_c:
                        non_suff = {'', 'air', 'cave_air', 'void_air', 'water', 'flowing_water', 'lava', 'flowing_lava', 'torch', 'wall_torch', 'short_grass', 'tall_grass', 'fern', 'snow', 'vine', 'bedrock'}
                        soft_suff = {'gravel', 'sand', 'red_sand', 'dirt', 'grass_block', 'clay', 'snow_block'}
                        # Wave-40 (P0-2): Pass ignore_suffocation_hurt=True so 0.5s suffocation ticks NEVER cancel the rescue dig_block
                        # (fixes world-01 gravel suffocation death!), and loop up to 3 times for stacked falling gravel/sand!
                        for _ in range(3):
                            pos_c = (obs_c or {}).get('position') or pos_c
                            hx, hy, hz = int(math.floor(float(pos_c['x']))), int(math.floor(float(pos_c['y']))) + 1, int(math.floor(float(pos_c['z'])))
                            i_ok, hinfo, _ = await self._substep(ctx, 'inspect_block', {'position': {'x': hx, 'y': hy, 'z': hz}}, record_step=False)
                            hname = str((hinfo or {}).get('name', '')) if (i_ok and isinstance(hinfo, dict)) else ''
                            if hname in non_suff:
                                break
                            dig_args = {
                                'position': {'x': hx, 'y': hy, 'z': hz},
                                'collect': False,
                                'ignore_suffocation_hurt': True,
                            }
                            if hname in soft_suff:
                                shovel = _has_any(ctx.inventory(), ctx.obs.get('held_item'), ('diamond_shovel', 'iron_shovel', 'stone_shovel', 'wooden_shovel'))
                                dig_args['tool'] = shovel or 'hand'
                            d_s_ok, _, _ = await self._substep(ctx, 'dig_block', dig_args, record_step=False)
                            obs_c = await self._refresh_obs(ctx)
                            if not d_s_ok:
                                break
                    oxy_c = (obs_c or {}).get('oxygen')
                    if bool((obs_c or {}).get('in_water') or (obs_c or {}).get('submerged')) or (oxy_c is not None and float(oxy_c) < 16.0):
                        await self._escape_water_to_dry_ground(ctx)
                        await self._refresh_obs(ctx)
                except Exception:
                    pass
            partial = {
                'skill': skill_name, 'cancelled': True, 'step_count': len(ctx.steps), 'steps': ctx.steps[-6:],
                'gained': _inv_delta(ctx.initial_inv, ctx.inventory()),
            }
            return {'call_id': call['id'], 'tool': skill_name, 'started_at': started, 'status': 'cancelled',
                    'data': {'result': partial},
                    'error': raw_err or {'code': 'interrupted', 'message': f'{skill_name} interrupted'},
                    'elapsed_ms': round((time.monotonic() - t0) * 1000)}
