"""Practice hunting, cooking raw meat, and maintaining healthy hunger levels."""
import asyncio
import json
from functools import partial
from pathlib import Path
import time

from curriculum import BLIND_SEEDS, Course
from harness.game_tools import inventory_counts
from curriculum.reward import score_objective

RAW_MEATS = ('beef', 'porkchop', 'mutton', 'chicken', 'rabbit', 'cod', 'salmon')
READY_FOODS = (
    'cooked_beef', 'cooked_porkchop', 'cooked_mutton', 'cooked_chicken',
    'cooked_rabbit', 'cooked_cod', 'cooked_salmon', 'bread', 'baked_potato',
    'golden_carrot', 'golden_apple',
)
TARGET_READY_FOOD = 6
TARGET_HUNGER = 16
GOAL = (
    'Secure at least 6 cooked or ready-to-eat food items (such as steak, cooked porkchop, '
    'cooked mutton, cooked chicken, or bread) in your inventory while keeping hunger at 16 or above.'
)

EARLY_SCENARIOS = (
    ('cook_raw_beef', dict(beef=8, coal=2, furnace=1, stone_sword=1), ()),
    ('cook_raw_porkchop', dict(porkchop=8, coal=2, furnace=1, stone_sword=1), ()),
    ('craft_bread_and_eat', dict(wheat=18, crafting_table=1, cooked_beef=2), (
        'effect give {user} minecraft:hunger 10 2 true',
    )),
    ('hunt_and_cook_cows', dict(stone_sword=1, furnace=1, coal=3, bread=2), (
        'summon minecraft:cow ~3 ~ ~',
        'summon minecraft:cow ~-3 ~ ~',
        'summon minecraft:pig ~ ~ ~3',
    )),
)

ADVANCED_SCENARIOS = (
    ('cook_mixed_meat', dict(beef=4, mutton=4, cobblestone=8, oak_log=4, crafting_table=1), ()),
    ('hunt_and_smelt_from_scratch', dict(stone_sword=1, stone_pickaxe=1, oak_log=6, coal=4, crafting_table=1), (
        'summon minecraft:cow ~4 ~ ~',
        'summon minecraft:sheep ~-4 ~ ~',
        'summon minecraft:pig ~ ~ ~4',
    )),
    ('survival_forage_normal', dict(stone_sword=1, stone_pickaxe=1, oak_log=4, coal=4, crafting_table=1), ()),
    ('survival_forage_fresh', dict(wooden_sword=1, wooden_pickaxe=1, oak_log=4, crafting_table=1), ()),
)


def objective(inventory, status=None):
    counts = inventory_counts(inventory)
    raw_count = sum(counts.get(item, 0) for item in RAW_MEATS)
    ready_count = sum(counts.get(item, 0) for item in READY_FOODS)
    food_level = int(round(float((status or {}).get('food', 20))))
    complete = ready_count >= TARGET_READY_FOOD and food_level >= TARGET_HUNGER
    return dict(
        raw_meat=raw_count,
        ready_food=ready_count,
        food_level=food_level,
        complete=complete,
    )


def plan(checkpoint_manifest, stage_name):
    number, role = stage_name.split('-')
    stage = int(number)
    checkpoints = []
    if checkpoint_manifest is not None and Path(checkpoint_manifest).is_file():
        data = json.loads(Path(checkpoint_manifest).read_text())
        checkpoints = [entry for entry in data.get('checkpoints', ()) if entry.get('valid', True)]

    scenarios = EARLY_SCENARIOS if stage < 24 else ADVANCED_SCENARIOS
    seed_base = 20265000 + stage * 10
    worlds = []
    for slot, (kind, starter, setup_templates) in enumerate(scenarios):
        seed = seed_base + slot
        assert seed not in BLIND_SEEDS, f'Blind seed leak: {seed}'
        username = f'Food_{stage}_{slot}'
        setup_commands = [cmd.format(user=username) for cmd in setup_templates]
        world = dict(
            tag=f'{role}-fd{slot + 1:02d}',
            batch=0,
            slot=slot,
            port=25920 + slot,
            difficulty='normal' if stage >= 24 and slot >= 2 else 'peaceful',
            seed=seed,
            username=username,
            start='fresh',
            ckpt_kind=kind,
            starter_inventory=dict(starter),
            setup_commands=setup_commands,
            run_timeout_ms=600_000 if slot >= 2 else 420_000,
        )
        if stage >= 24 and slot >= 2 and checkpoints:
            restore_slot = slot - 2
            if restore_slot < len(checkpoints):
                checkpoint = checkpoints[((stage - 24) * 2 + restore_slot) % len(checkpoints)]
                cseed = int(checkpoint['seed'])
                assert cseed not in BLIND_SEEDS, f'Blind seed leak: {cseed}'
                source = Path(checkpoint_manifest).parent / checkpoint.get('source', f"{checkpoint['tag']}/world")
                world.pop('starter_inventory', None)
                world.pop('setup_commands', None)
                world.update(
                    start='restore',
                    seed=cseed,
                    username=checkpoint['username'],
                    ckpt_kind=checkpoint.get('kind', kind),
                    source=str(source),
                    source_ckpt=checkpoint['tag'],
                    difficulty=checkpoint.get('difficulty', 'normal'),
                )
        worlds.append(world)
    return worlds


def apply(world, episodes, role, cutoff=None):
    best_raw = 0
    best_ready = 0
    best_hunger = 20
    completed = False

    def gain(data):
        nonlocal best_raw, best_ready, best_hunger, completed
        raw_now = int(data.get('raw_meat', 0))
        ready_now = int(data.get('ready_food', 0))
        hunger_now = int(data.get('food_level', 20))
        raw_gain = max(0, min(TARGET_READY_FOOD, raw_now) - best_raw)
        ready_gain = max(0, min(TARGET_READY_FOOD, ready_now) - best_ready)
        hunger_gain = max(0, min(TARGET_HUNGER, hunger_now) - best_hunger) if best_hunger < TARGET_HUNGER else 0
        new_complete = bool(data.get('complete')) and not completed
        best_raw = max(best_raw, min(TARGET_READY_FOOD, raw_now))
        best_ready = max(best_ready, min(TARGET_READY_FOOD, ready_now))
        best_hunger = hunger_now if not completed and hunger_now < best_hunger else max(best_hunger, min(TARGET_HUNGER, hunger_now))
        completed |= bool(data.get('complete'))
        reward = (
            0.15 * (raw_gain / TARGET_READY_FOOD)
            + 0.65 * (ready_gain / TARGET_READY_FOOD)
            + 0.20 * (hunger_gain / TARGET_HUNGER)
            + float(new_complete)
        )
        return reward, dict(
            raw_gain=raw_gain,
            ready_gain=ready_gain,
            hunger_gain=hunger_gain,
            food_supply=new_complete,
        )

    score_objective(world, episodes, role, cutoff, 'food', gain)


def objective_for(world, pois):
    async def observe(game, turn):
        inventory = await game.rpc('inventory')
        status = await game._request('GET', '/status')
        starter = world.get('starter_inventory') if turn is None else None
        if starter:
            deadline = time.monotonic() + 5
            while any(inventory_counts(inventory).get(item, 0) < count for item, count in starter.items()):
                if time.monotonic() >= deadline:
                    raise RuntimeError('Food start inventory was not delivered')
                await asyncio.sleep(0.1)
                inventory = await game.rpc('inventory')
        return objective(inventory, status)

    return observe


def create_course(checkpoint_manifest):
    return Course(
        goal=GOAL,
        plan=partial(plan, checkpoint_manifest),
        reward=apply,
        objective=objective_for,
        prompt=Path(__file__).with_name('prompt.txt'),
        excluded_task_tools=('skill_smelt_iron_gear', 'mine_iron', 'descend_to_y'),
        metric='food_supply',
    )
