"""Hybrid v13 survival-to-nether-portal curriculum course."""
import asyncio
from functools import partial
import time
from pathlib import Path

from curriculum import BLIND_SEEDS, Course
from curriculum.armor import holdings
from curriculum.reward import score_objective
from harness.hybrid_skills import READY_FOODS

GOAL = (
    'Survive in this natural world, progress through diamond_boots and diamond_pickaxe, '
    'obtain water_bucket, lava_bucket (Hot Stuff), flint_and_steel, and >= 10 obsidian from '
    'an underground lava pool using atomic tools and watch_blocks, then build, light, and enter a Nether Portal.'
)

SCENARIOS = (
    (
        'diamond_pick_to_portal',
        dict(
            diamond_boots=1, diamond_pickaxe=1, iron_pickaxe=1, shield=1,
            water_bucket=1, bucket=1, iron_ingot=4,
            crafting_table=1, torch=24, cooked_beef=10, cobblestone=32, oak_planks=8,
        ),
        780_000,
    ),
    (
        'diamond_boots_to_portal',
        dict(
            diamond_boots=1, iron_pickaxe=2, shield=1,
            water_bucket=1, bucket=1, iron_ingot=4,
            crafting_table=1, torch=24, cooked_beef=10, cobblestone=32, oak_planks=8,
        ),
        840_000,
    ),
    (
        'post_iron_to_portal',
        dict(
            iron_pickaxe=2, shield=1, water_bucket=1, bucket=1, iron_chestplate=1,
            crafting_table=1, torch=24, cooked_beef=10, cobblestone=32, oak_planks=8,
        ),
        900_000,
    ),
    (
        'fresh_survival_to_portal',
        {},
        960_000,
    ),
)


def _slot_name(item):
    if isinstance(item, dict):
        return item.get('name')
    return item if isinstance(item, str) else None


def objective(inventory, *, location=None, progress=None):
    counts = holdings(inventory)
    armor_slots = inventory.get('equipment') or inventory.get('armor') or {}
    feet_name = _slot_name(armor_slots.get('feet'))

    has_wood_pick = any(counts.get(p, 0) > 0 for p in ('wooden_pickaxe', 'stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe'))
    has_stone_pick = any(counts.get(p, 0) > 0 for p in ('stone_pickaxe', 'iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe'))
    has_iron_pick = any(counts.get(p, 0) > 0 for p in ('iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe'))
    has_water_bucket = counts.get('water_bucket', 0) > 0
    has_lava_bucket = counts.get('lava_bucket', 0) > 0
    has_diamond_boots = counts.get('diamond_boots', 0) > 0 or feet_name == 'diamond_boots'
    has_diamond_pick = counts.get('diamond_pickaxe', 0) > 0
    has_flint = counts.get('flint', 0) > 0
    has_flint_and_steel = counts.get('flint_and_steel', 0) > 0
    obsidian_count = min(10, int(counts.get('obsidian', 0)))
    ready_food = min(8, sum(int(counts.get(item, 0)) for item in READY_FOODS))

    advs = set()
    completed_milestones = set()
    if isinstance(progress, dict):
        completed_milestones = set(progress.get('completed') or [])
        actual = progress.get('actual_progress') or {}
        if isinstance(actual, dict):
            advs = set(actual.get('completed_advancements') or [])

    dim = str((location or {}).get('dimension') or '').lower()
    in_nether = 'nether' in dim or 'minecraft:story/enter_the_nether' in advs or 'enter_nether' in completed_milestones
    hot_stuff = has_lava_bucket or 'minecraft:story/lava_bucket' in advs
    formed_obsidian = obsidian_count > 0 or 'minecraft:story/form_obsidian' in advs

    return dict(
        has_wood_pick=bool(has_wood_pick),
        has_stone_pick=bool(has_stone_pick),
        has_iron_pick=bool(has_iron_pick),
        has_water_bucket=bool(has_water_bucket),
        has_lava_bucket=bool(hot_stuff),
        has_diamond_boots=bool(has_diamond_boots),
        has_diamond_pick=bool(has_diamond_pick),
        has_flint=bool(has_flint or has_flint_and_steel),
        has_flint_and_steel=bool(has_flint_and_steel),
        formed_obsidian=bool(formed_obsidian),
        obsidian_count=int(obsidian_count),
        ready_food=int(ready_food),
        enter_nether=bool(in_nether),
        complete=bool(in_nether),
    )


def plan(checkpoint_manifest, stage_name):
    number, role = stage_name.split('-')
    stage = int(number)
    seed_base = 20268000 + stage * 10
    worlds = []
    for slot, (kind, starter, timeout_ms) in enumerate(SCENARIOS):
        seed = seed_base + slot
        assert seed not in BLIND_SEEDS, f'Blind seed leak: {seed}'
        world = dict(
            tag=f'{role}-np{slot + 1:02d}',
            batch=0,
            slot=slot,
            port=25940 + slot,
            difficulty='normal',
            seed=seed,
            username=f'NethV13_{stage}_{slot}',
            start='fresh',
            ckpt_kind=kind,
            run_timeout_ms=timeout_ms,
        )
        if starter:
            world['starter_inventory'] = dict(starter)
        worlds.append(world)
    return worlds


def apply(world, episodes, role, cutoff=None):
    seen_wood = False
    seen_stone = False
    seen_iron = False
    seen_water = False
    seen_boots = False
    seen_dpick = False
    seen_lava = False
    seen_flint = False
    seen_fas = False
    best_obs = 0
    seen_nether = False

    def gain(data):
        nonlocal seen_wood, seen_stone, seen_iron, seen_water
        nonlocal seen_boots, seen_dpick, seen_lava, seen_flint, seen_fas
        nonlocal best_obs, seen_nether

        reward = 0.0
        details = {}

        if data.get('has_wood_pick') and not seen_wood:
            seen_wood = True
            reward += 0.05
            details['wooden_pickaxe'] = True
        if data.get('has_stone_pick') and not seen_stone:
            seen_stone = True
            reward += 0.10
            details['stone_pickaxe'] = True
        if data.get('has_iron_pick') and not seen_iron:
            seen_iron = True
            reward += 0.25
            details['iron_pickaxe'] = True
        if data.get('has_water_bucket') and not seen_water:
            seen_water = True
            reward += 0.15
            details['water_bucket'] = True
        if data.get('has_diamond_boots') and not seen_boots:
            seen_boots = True
            reward += 0.50
            details['diamond_boots'] = True
        if data.get('has_diamond_pick') and not seen_dpick:
            seen_dpick = True
            reward += 0.80
            details['diamond_pickaxe'] = True
        if data.get('has_lava_bucket') and not seen_lava:
            seen_lava = True
            reward += 0.40
            details['hot_stuff_lava_bucket'] = True
        if data.get('has_flint') and not seen_flint:
            seen_flint = True
            reward += 0.25
            details['flint'] = True
        if data.get('has_flint_and_steel') and not seen_fas:
            seen_fas = True
            reward += 0.35
            details['flint_and_steel'] = True

        obs_now = int(data.get('obsidian_count', 0))
        if obs_now > best_obs:
            reward += 0.15 * (obs_now - best_obs)
            details['obsidian_gain'] = obs_now - best_obs
            best_obs = obs_now

        if data.get('enter_nether') and not seen_nether:
            seen_nether = True
            reward += 2.50
            details['enter_nether'] = True

        return reward, details

    score_objective(world, episodes, role, cutoff, 'nether_portal', gain)


def objective_for(world, pois):
    async def observe(game, turn):
        inventory = await game.rpc('inventory')
        starter = world.get('starter_inventory') if turn is None else None
        if starter:
            deadline = time.monotonic() + 5
            while any(holdings(inventory).get(item, 0) < count for item, count in starter.items()):
                if time.monotonic() >= deadline:
                    raise RuntimeError('Nether-portal start inventory was not delivered')
                await asyncio.sleep(0.1)
                inventory = await game.rpc('inventory')
        location = await game.rpc('location')
        progress = await game.rpc('progress')
        return objective(inventory, location=location, progress=progress)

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
        extra_tools=(('task', ('watch_blocks',)), ('task', ('skill_build_nether_portal',))),
        metric='enter_nether',
        extra_learning_config=extra_learning_config,
    )
