"""Hybrid v11 survival-to-diamond-boots curriculum course (all composite skills enabled)."""
import asyncio
from functools import partial
import time
from pathlib import Path

from curriculum import BLIND_SEEDS, Course
from curriculum.armor import holdings
from curriculum.reward import score_objective
from harness.hybrid_skills import READY_FOODS

GOAL = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, lava_bucket, shield, iron armor), descend safely to Y=-54, '
    'mine 4 diamonds, and craft and equip diamond_boots.'
)

IRON_ARMOR_ITEMS = ('iron_helmet', 'iron_chestplate', 'iron_leggings', 'iron_boots')

# Four balanced scenarios per stage batch (all non-blind seeds; fresh + mid + post-iron starts).
SCENARIOS = (
    (
        'post_iron_deep_mine',
        dict(
            iron_pickaxe=2, shield=1, bucket=1, iron_chestplate=1,
            crafting_table=1, torch=24, cooked_beef=10, cobblestone=32, oak_planks=8,
        ),
        720_000,
    ),
    (
        'raw_iron_to_diamond',
        dict(
            stone_pickaxe=1, raw_iron=14, coal=8, furnace=1,
            crafting_table=1, oak_log=8, beef=6, cobblestone=16,
        ),
        840_000,
    ),
    (
        'stone_to_diamond',
        dict(
            stone_pickaxe=1, stone_sword=1, furnace=1,
            crafting_table=1, oak_log=6, bread=4, cobblestone=16,
        ),
        900_000,
    ),
    (
        'fresh_survival_full',
        {},
        960_000,
    ),
)


def _slot_name(item):
    if isinstance(item, dict):
        return item.get('name')
    return item if isinstance(item, str) else None


def objective(inventory):
    counts = holdings(inventory)
    armor_slots = inventory.get('equipment') or inventory.get('armor') or {}
    feet_name = _slot_name(armor_slots.get('feet'))
    offhand_name = _slot_name(inventory.get('offhand') or inventory.get('offhand_item'))

    has_wood_pick = any(counts.get(p, 0) > 0 for p in ('wooden_pickaxe', 'stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe'))
    has_stone_pick = any(counts.get(p, 0) > 0 for p in ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe'))
    iron_pick_count = counts.get('iron_pickaxe', 0) + counts.get('diamond_pickaxe', 0) + counts.get('netherite_pickaxe', 0)
    has_iron_pick = iron_pick_count > 0
    has_two_iron_picks = iron_pick_count >= 2
    has_lava_bucket = counts.get('lava_bucket', 0) > 0
    has_shield = counts.get('shield', 0) > 0 or offhand_name == 'shield'
    iron_armor_count = sum(1 for piece in IRON_ARMOR_ITEMS if counts.get(piece, 0) > 0)
    ready_food = sum(counts.get(item, 0) for item in READY_FOODS)
    diamonds = counts.get('diamond', 0)
    has_diamond_boots = counts.get('diamond_boots', 0) > 0 or feet_name == 'diamond_boots'
    equipped_diamond_boots = feet_name == 'diamond_boots'
    has_diamond_pick = counts.get('diamond_pickaxe', 0) > 0
    has_diamond_sword = counts.get('diamond_sword', 0) > 0
    extra_diamond_armor = sum(
        1 for piece, slot in (('diamond_helmet', 'head'), ('diamond_chestplate', 'torso'), ('diamond_leggings', 'legs'))
        if counts.get(piece, 0) > 0 or _slot_name(armor_slots.get(slot)) == piece
    )
    diamond_progress = min(4, diamonds + (4 if has_diamond_boots else 0))

    return dict(
        has_wood_pick=bool(has_wood_pick),
        has_stone_pick=bool(has_stone_pick),
        has_iron_pick=bool(has_iron_pick),
        has_two_iron_picks=bool(has_two_iron_picks),
        has_lava_bucket=bool(has_lava_bucket),
        has_shield=bool(has_shield),
        iron_armor_count=int(iron_armor_count),
        ready_food=int(min(8, ready_food)),
        diamond_progress=int(diamond_progress),
        has_diamond_boots=bool(has_diamond_boots),
        equipped_diamond_boots=bool(equipped_diamond_boots),
        has_diamond_pick=bool(has_diamond_pick),
        has_diamond_sword=bool(has_diamond_sword),
        extra_diamond_armor=int(extra_diamond_armor),
        complete=bool(has_diamond_boots),
    )


def plan(checkpoint_manifest, stage_name):
    number, role = stage_name.split('-')
    stage = int(number)
    seed_base = 20267000 + stage * 10
    worlds = []
    for slot, (kind, starter, timeout_ms) in enumerate(SCENARIOS):
        seed = seed_base + slot
        assert seed not in BLIND_SEEDS, f'Blind seed leak: {seed}'
        world = dict(
            tag=f'{role}-db{slot + 1:02d}',
            batch=0,
            slot=slot,
            port=25920 + slot,
            difficulty='normal',
            seed=seed,
            username=f'DiaV11_{stage}_{slot}',
            start='fresh',
            ckpt_kind=kind,
            run_timeout_ms=timeout_ms,
        )
        if starter:
            world['starter_inventory'] = dict(starter)
        worlds.append(world)
    return worlds


def apply(world, episodes, role, cutoff=None):
    seen_wood_pick = False
    seen_stone_pick = False
    seen_iron_pick = False
    seen_two_iron_picks = False
    seen_lava = False
    seen_shield = False
    best_armor = 0
    best_food = 0
    best_diamonds = 0
    seen_boots = False
    seen_equipped = False
    seen_dia_pick = False
    seen_dia_sword = False
    best_extra_dia_armor = 0

    def gain(data):
        nonlocal seen_wood_pick, seen_stone_pick, seen_iron_pick, seen_two_iron_picks
        nonlocal seen_lava, seen_shield
        nonlocal best_armor, best_food, best_diamonds, seen_boots, seen_equipped
        nonlocal seen_dia_pick, seen_dia_sword, best_extra_dia_armor

        reward = 0.0
        details = {}

        if data.get('has_wood_pick') and not seen_wood_pick:
            seen_wood_pick = True
            reward += 0.10
            details['wooden_pickaxe'] = True
        if data.get('has_stone_pick') and not seen_stone_pick:
            seen_stone_pick = True
            reward += 0.20
            details['stone_pickaxe'] = True
        if data.get('has_iron_pick') and not seen_iron_pick:
            seen_iron_pick = True
            reward += 0.50
            details['iron_pickaxe'] = True
        if data.get('has_two_iron_picks') and not seen_two_iron_picks:
            seen_two_iron_picks = True
            reward += 0.25
            details['two_iron_pickaxes'] = True
        if data.get('has_lava_bucket') and not seen_lava:
            seen_lava = True
            reward += 0.25
            details['lava_bucket'] = True
        if data.get('has_shield') and not seen_shield:
            seen_shield = True
            reward += 0.15
            details['shield'] = True

        armor_now = int(data.get('iron_armor_count', 0))
        if armor_now > best_armor:
            if best_armor == 0:
                reward += 0.15 + 0.05 * max(0, armor_now - 1)
            else:
                reward += 0.05 * (armor_now - best_armor)
            details['armor_gain'] = armor_now - best_armor
            best_armor = armor_now

        food_now = int(data.get('ready_food', 0))
        if food_now > best_food:
            reward += 0.10 * (food_now - best_food) / 8.0
            details['food_gain'] = food_now - best_food
            best_food = food_now

        dia_now = int(data.get('diamond_progress', 0))
        if dia_now > best_diamonds:
            reward += 0.30 * (dia_now - best_diamonds)
            details['diamond_gain'] = dia_now - best_diamonds
            best_diamonds = dia_now

        if data.get('has_diamond_boots') and not seen_boots:
            seen_boots = True
            reward += 1.50
            details['diamond_boots'] = True

        if data.get('equipped_diamond_boots') and not seen_equipped:
            seen_equipped = True
            reward += 0.30
            details['equipped_diamond_boots'] = True

        # Optional post-boots surplus gear bridge (small bonus only; boots remains primary goal)
        if data.get('has_diamond_boots'):
            if data.get('has_diamond_pick') and not seen_dia_pick:
                seen_dia_pick = True
                reward += 0.15
                details['diamond_pickaxe'] = True
            if data.get('has_diamond_sword') and not seen_dia_sword:
                seen_dia_sword = True
                reward += 0.10
                details['diamond_sword'] = True
            extra_da = int(data.get('extra_diamond_armor', 0))
            if extra_da > best_extra_dia_armor:
                reward += 0.10 * (extra_da - best_extra_dia_armor)
                details['extra_diamond_armor_gain'] = extra_da - best_extra_dia_armor
                best_extra_dia_armor = extra_da

        return reward, details

    score_objective(world, episodes, role, cutoff, 'diamond_boots', gain)


def objective_for(world, pois):
    async def observe(game, turn):
        inventory = await game.rpc('inventory')
        starter = world.get('starter_inventory') if turn is None else None
        if starter:
            deadline = time.monotonic() + 5
            while any(holdings(inventory).get(item, 0) < count for item, count in starter.items()):
                if time.monotonic() >= deadline:
                    raise RuntimeError('Diamond-boots start inventory was not delivered')
                await asyncio.sleep(0.1)
                inventory = await game.rpc('inventory')
        return objective(inventory)

    return observe


def extra_learning_config():
    return {
        'optimizer': {
            'learning_rate': 1.0e-5,
            'clip_range': 0.15,
            'kl_beta': 0.04,
            'epochs_per_group': 2,
            'max_grad_norm': 1.0,
            'completion_chunk_tokens': 1024,
        },
    }


def create_course(checkpoint_manifest):
    return Course(
        goal=GOAL,
        plan=partial(plan, checkpoint_manifest),
        reward=apply,
        objective=objective_for,
        prompt=Path(__file__).with_name('prompt.txt'),
        excluded_task_tools=(),
        metric='diamond_boots',
        extra_learning_config=extra_learning_config,
    )
