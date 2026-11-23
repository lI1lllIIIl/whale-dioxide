"""Shared full-set objectives, starting worlds and replay rewards."""
from functools import partial
import asyncio
import json
import time
from pathlib import Path

from harness.game_tools import inventory_counts
from . import Course
from .reward import score_objective

RECIPES = {'helmet': 5, 'chestplate': 8, 'leggings': 7, 'boots': 4}
SET_COST = sum(RECIPES.values())
MATERIALS = {'iron': ('iron_ingot', 'raw_iron'), 'diamond': ('diamond',)}


def holdings(inventory):
    counts = inventory_counts(inventory)
    # Some backends include worn items in items, and some report them only in armor.
    slots = {item['slot'] for item in inventory['items']}
    for item in (*inventory['armor'].values(), inventory.get('offhand')):
        if item and item['slot'] not in slots:
            slots.add(item['slot'])
            counts[item['name']] = counts.get(item['name'], 0) + item['count']
    return counts


def objective(material, inventory):
    counts = holdings(inventory)
    pieces = [piece for piece in RECIPES if counts.get(f'{material}_{piece}', 0) > 0]
    materials = sum(counts.get(item, 0) for item in MATERIALS[material])
    return dict(pieces=pieces, material_progress=min(SET_COST, materials + sum(RECIPES[piece] for piece in pieces)),
                complete=len(pieces) == len(RECIPES))


def plan(material, advanced, checkpoint_manifest, stage_name):
    number, role = stage_name.split('-')
    stage = int(number)
    checkpoints = []
    if checkpoint_manifest.is_file():
        data = json.loads(checkpoint_manifest.read_text())
        checkpoints = [entry for entry in data['checkpoints'] if entry.get('valid', True)]

    if stage < 24:
        refined = MATERIALS[material][0]
        scenarios = [(f'missing_{piece}', {
            **{f'{material}_{owned}': 1 for owned in RECIPES if owned != piece},
            refined: count, 'crafting_table': 1,
        }) for piece, count in RECIPES.items()]
    else:
        scenarios = advanced
    seed_base = (20263000 if material == 'iron' else 20264000) + stage * 10
    worlds = []
    for slot, (kind, starter) in enumerate(scenarios):
        world = dict(tag=f'{role}-a{slot + 1:02d}', batch=0, slot=slot, port=25920 + slot,
                     difficulty='normal' if stage >= 24 and slot >= 2 else 'peaceful',
                     seed=seed_base + slot, username=f'Armor_{stage}_{slot}', start='fresh',
                     ckpt_kind=kind, starter_inventory=starter, run_timeout_ms=720_000 if slot >= 2 else 480_000)
        # Preserve the isolated crafting/processing exercises. Saved worlds
        # replace only the acquisition exercises in later rounds.
        if stage >= 24 and slot >= 2 and checkpoints:
            restore_slot = slot - 2
            if restore_slot < len(checkpoints):
                checkpoint = checkpoints[((stage - 24) * 2 + restore_slot) % len(checkpoints)]
                source = checkpoint_manifest.parent / checkpoint.get('source', f"{checkpoint['tag']}/world")
                world.pop('starter_inventory')
                world.update(start='restore', seed=int(checkpoint['seed']), username=checkpoint['username'],
                             ckpt_kind=checkpoint.get('kind', kind), source=str(source),
                             source_ckpt=checkpoint['tag'], difficulty=checkpoint.get('difficulty', 'normal'))
        worlds.append(world)
    return worlds


def apply(world, episodes, role, cutoff=None):
    seen_pieces = set()
    best_materials = 0
    completed = False

    def gain(data):
        nonlocal best_materials, completed
        pieces, materials = set(data['pieces']), data['material_progress']
        new_pieces = pieces - seen_pieces
        material_gain = max(0, materials - best_materials)
        new_full_set = data['complete'] and not completed
        seen_pieces.update(pieces)
        best_materials = max(materials, best_materials)
        completed |= data['complete']
        reward = 0.25 * len(new_pieces) + 0.5 * material_gain / SET_COST + float(new_full_set)
        return reward, dict(pieces=sorted(new_pieces), material_gain=material_gain, full_set=new_full_set)

    score_objective(world, episodes, role, cutoff, 'armor', gain)


def objective_for(material, world, pois):
    async def observe(game, turn):
        inventory = await game.rpc('inventory')
        starter = world.get('starter_inventory') if turn is None else None
        if starter:
            deadline = time.monotonic() + 5
            while any(holdings(inventory).get(item, 0) < count for item, count in starter.items()):
                if time.monotonic() >= deadline:
                    raise RuntimeError('Armor start inventory was not delivered')
                await asyncio.sleep(.1)
                inventory = await game.rpc('inventory')
        return objective(material, inventory)

    return observe


def armor_course(material, advanced, checkpoint_manifest, prompt):
    return Course(
        goal=f'Obtain a complete {material} armor set: helmet, chestplate, leggings and boots. '
             'Hold all four at the same time. Pieces in your inventory or equipped count.',
        plan=partial(plan, material, advanced, checkpoint_manifest),
        reward=apply,
        objective=partial(objective_for, material),
        prompt=prompt,
        excluded_task_tools=('skill_smelt_iron_gear', 'mine_iron', 'skill_mine_diamonds'),
    )
