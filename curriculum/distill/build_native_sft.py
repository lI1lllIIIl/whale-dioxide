"""Distill teacher rollouts + native-only datasets into a pure-native Task SFT dataset (0 skill_* tools).

Sources (strictly excluding blind evaluation seeds 20261120..20261127):
  1. Native-only examples from `datasets/task_v2_20261120/{train,valid}.jsonl`,
     re-prompted with `configs/harness/prompts/native-v1/task.txt`.
  2. Unfolded real substep trajectories from non-blind-seed teacher worlds
     (`find_blocks`, `collect_blocks`, `craft`, `place_nearby`, `dig_staircase`,
      `dig_tunnel`, `dig_block`, `smelt`, `equip`, `query_recipe`, and `switch_mode`),
     with grounded coordinates, live inventory tracking, phase-accurate subgoals,
     and rolling multi-turn history.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

from curriculum import BLIND_SEEDS
from harness.game_skills import GAME_SKILL_TOOLS
from harness.game_tools import TOOLS as GAME_TOOLS
from harness.runner import Mode, switch_tool

ROOT = Path('/workspace/aimc')

LOG_TYPES = ('oak_log', 'spruce_log', 'birch_log', 'jungle_log', 'acacia_log', 'dark_oak_log', 'mangrove_log', 'cherry_log')
PLANK_TYPES = ('oak_planks', 'spruce_planks', 'birch_planks', 'jungle_planks', 'acacia_planks', 'dark_oak_planks', 'mangrove_planks', 'cherry_planks')
CRAFT_ITEMS_OF_INTEREST = frozenset((
    *PLANK_TYPES, 'crafting_table', 'stick',
    'wooden_pickaxe', 'wooden_sword', 'wooden_axe',
    'stone_pickaxe', 'stone_sword', 'stone_axe', 'furnace',
    'iron_pickaxe', 'iron_sword', 'shield', 'torch',
    'iron_helmet', 'iron_chestplate', 'iron_leggings', 'iron_boots',
))
ORE_BLOCKS = frozenset(('iron_ore', 'deepslate_iron_ore', 'coal_ore', 'deepslate_coal_ore', 'diamond_ore', 'deepslate_diamond_ore'))
FINDABLE_TARGETS = frozenset((*LOG_TYPES, *ORE_BLOCKS, 'stone', 'furnace', 'crafting_table'))
FUEL_ORDER = ('coal', 'charcoal', *PLANK_TYPES, *LOG_TYPES)


def build_native_tools_bundle(out_path: Path) -> set[str]:
    native_cfg = json.loads((ROOT / 'configs/harness/native-dual.json').read_text())
    wanted = list(native_cfg['modes']['task']['tools'])
    by_name = {t['name']: t for t in [*GAME_TOOLS, *GAME_SKILL_TOOLS]}
    task_tools = [by_name[n] for n in wanted if n in by_name]
    task_tools.append(switch_tool(Mode.TASK))
    bundle = {
        'task_tools': task_tools,
        'game_tools': list(GAME_TOOLS),
        'hybrid_tools': [],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + '\n')
    return {t['name'] for t in task_tools}


def _clean_obs_for_sft(obs: dict) -> dict:
    """Keep compact real observation fields matching harness Task prompt structure."""
    keep = {}
    for k in (
        'pos', 'position', 'dimension', 'health', 'food', 'is_day', 'time_of_day',
        'in_water', 'on_ground', 'held_item', 'offhand_item', 'inventory',
        'nearby_blocks', 'nearby_entities', 'biome',
    ):
        if k in obs and obs[k] is not None:
            v = obs[k]
            if k == 'nearby_entities' and isinstance(v, list):
                v = v[:8]
            keep[k] = v
    if 'position' not in keep and isinstance(obs.get('pos'), list) and len(obs['pos']) == 3:
        keep['position'] = {'x': round(float(obs['pos'][0]), 1), 'y': round(float(obs['pos'][1]), 1), 'z': round(float(obs['pos'][2]), 1)}
    return {'kind': 'observation', 'state': keep}


def _phase_contract(phase: str) -> str:
    contracts = {
        'wood': {
            'overall_goal': 'Survive in this natural world and progress through wood, stone, and iron tools.',
            'subgoal': 'Locate and collect wood logs, craft planks, crafting_table, sticks, and wooden_pickaxe.',
            'dimension': 'overworld',
            'success_conditions': [{'kind': 'item', 'item': 'wooden_pickaxe', 'count': 1}],
            'budget': {'max_decisions': 24, 'max_seconds': 180},
        },
        'stone': {
            'overall_goal': 'Survive in this natural world and progress through wood, stone, and iron tools.',
            'subgoal': 'Mine cobblestone with wooden_pickaxe and craft stone_pickaxe, stone_sword, and furnace.',
            'dimension': 'overworld',
            'success_conditions': [
                {'kind': 'item', 'item': 'stone_pickaxe', 'count': 1},
                {'kind': 'item', 'item': 'furnace', 'count': 1},
            ],
            'budget': {'max_decisions': 24, 'max_seconds': 180},
        },
        'mine_iron': {
            'overall_goal': 'Survive in this natural world and progress through wood, stone, and iron tools.',
            'subgoal': 'Descend safely toward Y=16 via dig_staircase/dig_tunnel, locate and mine coal_ore and iron_ore.',
            'dimension': 'overworld',
            'success_conditions': [{'kind': 'item', 'item': 'raw_iron', 'count': 3}],
            'budget': {'max_decisions': 28, 'max_seconds': 240},
        },
        'smelt_iron': {
            'overall_goal': 'Survive in this natural world and progress through wood, stone, and iron tools.',
            'subgoal': 'Place furnace and crafting_table, smelt raw_iron into iron_ingot, and craft iron_pickaxe.',
            'dimension': 'overworld',
            'success_conditions': [{'kind': 'item', 'item': 'iron_pickaxe', 'count': 1}],
            'budget': {'max_decisions': 24, 'max_seconds': 200},
        },
    }
    return json.dumps(contracts.get(phase, contracts['stone']), separators=(',', ':'))


def _infer_phase(tool: str, args: dict, obs: dict) -> str:
    inv = obs.get('inventory') if isinstance(obs.get('inventory'), dict) else {}
    has_wood_pick = int(inv.get('wooden_pickaxe', 0)) > 0
    has_stone_pick = int(inv.get('stone_pickaxe', 0)) > 0
    has_raw_iron = int(inv.get('raw_iron', 0)) > 0
    has_iron_ingot = int(inv.get('iron_ingot', 0)) > 0
    if tool == 'smelt':
        return 'smelt_iron'
    if tool == 'craft':
        it = str(args.get('item', ''))
        if it in ('iron_pickaxe', 'iron_sword', 'shield', 'iron_helmet', 'iron_chestplate', 'iron_leggings', 'iron_boots'):
            return 'smelt_iron'
        if it in ('stone_pickaxe', 'stone_sword', 'stone_axe', 'furnace'):
            return 'stone'
        if it in (*PLANK_TYPES, 'crafting_table', 'stick', 'wooden_pickaxe', 'wooden_sword', 'wooden_axe') and not has_stone_pick:
            return 'wood'
    if tool in ('dig_staircase', 'dig_tunnel', 'dig_block'):
        return 'mine_iron'
    if tool in ('collect_blocks', 'find_blocks'):
        blk = str(args.get('block', ''))
        if blk in LOG_TYPES:
            return 'wood'
        if blk == 'stone':
            return 'stone'
        if blk in ORE_BLOCKS:
            return 'mine_iron'
        if blk == 'furnace':
            return 'smelt_iron'
    if tool == 'place_nearby':
        it = str(args.get('item', ''))
        if it == 'furnace' or has_raw_iron or has_iron_ingot:
            return 'smelt_iron'
        return 'stone' if has_wood_pick else 'wood'
    if has_iron_ingot or has_raw_iron:
        return 'smelt_iron'
    if has_stone_pick:
        return 'mine_iron'
    if has_wood_pick:
        return 'stone'
    return 'wood'


def _make_sample(
    system_prompt: str,
    contract_payload: str,
    obs: dict,
    tool_name: str,
    tool_args: dict,
    reason: str,
    meta: dict,
    history_turns: list[tuple[str, dict, str, dict]] | None = None,
) -> dict:
    user_entry = json.dumps({'kind': 'mode_entry', 'from': 'thinking', 'to': 'task', 'payload': contract_payload}, ensure_ascii=False, separators=(',', ':'))
    msgs: list[dict] = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_entry},
    ]
    for h_idx, (h_fn, h_args, h_reason, h_res) in enumerate(history_turns or []):
        h_cid = f'call_hist_{abs(hash((h_fn, json.dumps(h_args, sort_keys=True), meta.get("world", ""), meta.get("seq", 0), h_idx))) % 10**10}'
        msgs.append({'role': 'user', 'content': '{"kind":"observation","superseded_by_current_state":true}'})
        msgs.append({
            'role': 'assistant',
            'content': h_reason,
            'tool_calls': [{'id': h_cid, 'type': 'function', 'function': {'name': h_fn, 'arguments': h_args}}],
        })
        msgs.append({
            'role': 'tool',
            'tool_call_id': h_cid,
            'content': json.dumps({'tool': h_fn, 'status': 'succeeded', 'data': h_res}, ensure_ascii=False, separators=(',', ':')),
        })
    user_obs = json.dumps(_clean_obs_for_sft(obs), ensure_ascii=False, separators=(',', ':'))
    msgs.append({'role': 'user', 'content': user_obs})
    msgs.append({
        'role': 'assistant',
        'content': reason,
        'tool_calls': [{
            'id': f'call_native_{abs(hash((tool_name, json.dumps(tool_args, sort_keys=True), meta.get("world", ""), meta.get("seq", 0)))) % 10**10}',
            'type': 'function',
            'function': {'name': tool_name, 'arguments': tool_args},
        }],
    })
    return {'messages': msgs, 'meta': meta}


def _heading_from_delta(dx: float, dz: float) -> str:
    if abs(dx) >= abs(dz):
        return 'east' if dx >= 0 else 'west'
    return 'south' if dz >= 0 else 'north'


def _has_craft_prereqs(item: str, count: int, inv: dict) -> bool:
    """Reject stale-inventory craft pairs where obs does not even hold basic inputs."""
    planks = sum(int(inv.get(p, 0)) for p in PLANK_TYPES)
    logs = sum(int(inv.get(l, 0)) for l in LOG_TYPES)
    sticks = int(inv.get('stick', 0))
    cobble = int(inv.get('cobblestone', 0)) + int(inv.get('cobbled_deepslate', 0))
    iron = int(inv.get('iron_ingot', 0))
    coal = int(inv.get('coal', 0)) + int(inv.get('charcoal', 0))
    if item in PLANK_TYPES:
        log_name = item.replace('_planks', '_log')
        return int(inv.get(log_name, 0)) >= 1 or logs >= 1
    if item == 'crafting_table':
        return planks >= 4
    if item == 'stick':
        return planks >= 2
    if item == 'wooden_pickaxe':
        return planks >= 3 and sticks >= 2
    if item == 'wooden_sword':
        return planks >= 2 and sticks >= 1
    if item == 'wooden_axe':
        return planks >= 3 and sticks >= 2
    if item == 'stone_pickaxe':
        return cobble >= 3 and sticks >= 2
    if item == 'stone_sword':
        return cobble >= 2 and sticks >= 1
    if item == 'stone_axe':
        return cobble >= 3 and sticks >= 2
    if item == 'furnace':
        return cobble >= 8
    if item == 'iron_pickaxe':
        return iron >= 3 and sticks >= 2
    if item == 'iron_sword':
        return iron >= 2 and sticks >= 1
    if item == 'torch':
        return coal >= 1 and sticks >= 1
    if item == 'shield':
        return iron >= 1 and planks >= 6
    return True


def unfold_teacher_worlds(v8_root: Path, system_prompt: str, allowed_tools: set[str]) -> list[dict]:
    samples: list[dict] = []
    worlds = sorted(
        p for p in v8_root.rglob('events.jsonl')
        if 'learning-prefix' not in p.parts
    )
    for ev_path in worlds:
        wdir = ev_path.parent
        stage_dir = wdir.parent
        wjson = stage_dir / 'worlds.json'
        if wjson.is_file():
            wmap = {w['tag']: w for w in json.loads(wjson.read_text())}
            wspec = wmap.get(wdir.name) or {}
            if wspec.get('seed') is not None and int(wspec['seed']) in BLIND_SEEDS:
                continue

        last_obs = None
        last_furnace_pos = None
        last_furnace_turn = None
        last_inspected_ore = None
        last_stair_y = None
        last_stair_pos = None
        recent_phase_turns: dict[str, list[tuple[str, dict, str, dict]]] = {}
        seq = 0

        def push_turn(phase: str, fn: str, fargs: dict, freason: str, fres: dict) -> None:
            buf = recent_phase_turns.setdefault(phase, [])
            buf.append((fn, fargs, freason, fres))
            if len(buf) > 2:
                del buf[:-2]

        for line in ev_path.read_text().splitlines():
            e = json.loads(line)
            et = e.get('type')
            d = e.get('data') or {}
            if et != 'game_tool_result':
                continue
            tool = d.get('tool', '')
            status = d.get('status')
            res = (d.get('data') or {}).get('result')
            if status != 'succeeded' or res is None:
                continue

            if tool == 'observe' and isinstance(res, dict):
                last_obs = dict(res)
                pos = res.get('pos')
                if isinstance(pos, list) and len(pos) == 3:
                    cx, cy, cz = float(pos[0]), float(pos[1]), float(pos[2])
                    if last_stair_y is None:
                        last_stair_y = (cx, cy, cz, dict(res))
                    else:
                        sx, sy, sz, s_obs = last_stair_y
                        dy = cy - sy
                        dx, dz = cx - sx, cz - sz
                        if dy <= -3.0 and 16.0 < sy <= 66.0 and 'dig_staircase' in allowed_tools:
                            steps_n = max(3, min(6, int(round(-dy))))
                            heading = _heading_from_delta(dx, dz)
                            fargs = {'direction': heading, 'steps': steps_n}
                            freason = f'Descending safely toward iron mining level Y=16 via a {steps_n}-step {heading} staircase.'
                            phase = 'mine_iron'
                            seq += 1
                            samples.append(_make_sample(
                                system_prompt, _phase_contract(phase), s_obs,
                                'dig_staircase', fargs, freason,
                                {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'dig_staircase'},
                                history_turns=list(recent_phase_turns.get(phase, [])),
                            ))
                            push_turn(phase, 'dig_staircase', fargs, freason, {'steps_dug': steps_n, 'direction': heading, 'y': int(round(cy))})
                            last_stair_y = (cx, cy, cz, dict(res))
                        elif dy > 2.0:
                            last_stair_y = (cx, cy, cz, dict(res))
                    if cy <= 22.0:
                        if last_stair_pos is None:
                            last_stair_pos = (cx, cy, cz, dict(res))
                        else:
                            tx, ty, tz, t_obs = last_stair_pos
                            dx, dz = cx - tx, cz - tz
                            if abs(cy - ty) <= 1.0 and math.hypot(dx, dz) >= 3.5 and 'dig_tunnel' in allowed_tools:
                                heading = _heading_from_delta(dx, dz)
                                fargs = {'direction': heading, 'steps': 4}
                                freason = f'Branch mining horizontally {heading} at Y={int(round(ty))} to expose iron ore.'
                                phase = 'mine_iron'
                                seq += 1
                                samples.append(_make_sample(
                                    system_prompt, _phase_contract(phase), t_obs,
                                    'dig_tunnel', fargs, freason,
                                    {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'dig_tunnel'},
                                    history_turns=list(recent_phase_turns.get(phase, [])),
                                ))
                                push_turn(phase, 'dig_tunnel', fargs, freason, {'steps_dug': 4, 'direction': heading})
                                last_stair_pos = (cx, cy, cz, dict(res))
                            elif abs(cy - ty) > 2.0:
                                last_stair_pos = (cx, cy, cz, dict(res))
                continue

            if tool == 'inspect_block' and isinstance(res, dict):
                bname = str(res.get('name', ''))
                if bname in ORE_BLOCKS and isinstance(res.get('pos'), list) and len(res['pos']) == 3:
                    last_inspected_ore = (bname, [int(v) for v in res['pos']])
                continue

            if last_obs is None:
                continue

            if tool == 'find_blocks' and isinstance(res, list) and res and 'find_blocks' in allowed_tools:
                first_b = res[0]
                if isinstance(first_b, dict):
                    bname = str(first_b.get('name', '')).removeprefix('minecraft:')
                    if bname == 'furnace' and isinstance(first_b.get('position'), dict):
                        fpos = {k: int(first_b['position'][k]) for k in ('x', 'y', 'z')}
                        last_furnace_pos = fpos
                        last_furnace_turn = (
                            'find_blocks',
                            {'block': 'furnace', 'radius': 24, 'limit': 5},
                            'Locating the nearby furnace coordinates before smelting.',
                            {'blocks': [{'name': 'furnace', 'position': fpos}]},
                        )
                    if bname in FINDABLE_TARGETS:
                        fargs = {'block': bname, 'radius': 32 if bname != 'furnace' else 24, 'limit': 10}
                        phase = _infer_phase('find_blocks', fargs, last_obs)
                        freason = f'Searching nearby chunks for {bname} coordinates.'
                        seq += 1
                        samples.append(_make_sample(
                            system_prompt, _phase_contract(phase), last_obs,
                            'find_blocks', fargs, freason,
                            {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'find_blocks'},
                            history_turns=list(recent_phase_turns.get(phase, [])),
                        ))
                        compact_found = [
                            {'name': b.get('name'), 'position': b.get('position')}
                            for b in res[:3] if isinstance(b, dict) and isinstance(b.get('position'), dict)
                        ]
                        push_turn(phase, 'find_blocks', fargs, freason, {'blocks': compact_found})

            elif tool == 'collect_blocks' and isinstance(res, dict) and 'collect_blocks' in allowed_tools:
                blk = str(res.get('block', '')).removeprefix('minecraft:')
                dug = int(res.get('blocks_dug', 0) or sum((res.get('gained') or {}).values()))
                if blk and dug >= 1:
                    cnt = max(1, min(16, dug))
                    fargs = {'block': blk, 'count': cnt, 'radius': 32}
                    phase = _infer_phase('collect_blocks', fargs, last_obs)
                    freason = f'Collecting {cnt} {blk} using native collect_blocks to gather required materials.'
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, _phase_contract(phase), last_obs,
                        'collect_blocks', fargs, freason,
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'collect_blocks'},
                        history_turns=list(recent_phase_turns.get(phase, [])),
                    ))
                    push_turn(phase, 'collect_blocks', fargs, freason, {'block': blk, 'blocks_dug': dug, 'gained': res.get('gained') or {}})
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}

            elif tool == 'craft' and isinstance(res, dict) and 'craft' in allowed_tools:
                item = str(res.get('crafted') or res.get('item') or '').removeprefix('minecraft:')
                gained = int(res.get('gained') or res.get('produced') or 1)
                inv_now = last_obs.get('inventory') if isinstance(last_obs.get('inventory'), dict) else {}
                if item in CRAFT_ITEMS_OF_INTEREST and gained >= 1 and _has_craft_prereqs(item, gained, inv_now):
                    cnt = max(1, min(64, gained))
                    fargs = {'item': item, 'count': cnt}
                    phase = _infer_phase('craft', fargs, last_obs)
                    freason = f'Crafting {cnt} {item} from current inventory materials.'
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, _phase_contract(phase), last_obs,
                        'craft', fargs, freason,
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'craft'},
                        history_turns=list(recent_phase_turns.get(phase, [])),
                    ))
                    push_turn(phase, 'craft', fargs, freason, {'crafted': item, 'gained': cnt})
                    if item in ('wooden_pickaxe', 'stone_pickaxe', 'furnace', 'iron_pickaxe') and 'switch_mode' in allowed_tools:
                        post_inv = dict(res.get('inventory')) if isinstance(res.get('inventory'), dict) else {**inv_now, item: int(inv_now.get(item, 0)) + cnt}
                        post_obs = {**last_obs, 'inventory': post_inv}
                        seq += 1
                        samples.append(_make_sample(
                            system_prompt, _phase_contract(phase), post_obs,
                            'switch_mode', {'mode': 'thinking', 'payload': None},
                            f'Crafted {item}; subgoal milestone complete, returning to thinking mode for the next step.',
                            {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'switch_mode'},
                            history_turns=list(recent_phase_turns.get(phase, [])),
                        ))
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}

            elif tool == 'place_nearby' and isinstance(res, dict) and 'place_nearby' in allowed_tools:
                placed = str(res.get('placed', '')).removeprefix('minecraft:')
                inv_now = last_obs.get('inventory') if isinstance(last_obs.get('inventory'), dict) else {}
                if placed in ('crafting_table', 'furnace') and int(inv_now.get(placed, 0)) >= 1:
                    fargs = {'item': placed}
                    phase = _infer_phase('place_nearby', fargs, last_obs)
                    freason = f'Placing {placed} nearby for local crafting or smelting.'
                    p_pos = None
                    if isinstance(res.get('position'), dict):
                        p_pos = {k: int(res['position'][k]) for k in ('x', 'y', 'z')}
                    if placed == 'furnace' and p_pos is not None:
                        last_furnace_pos = p_pos
                        last_furnace_turn = (
                            'place_nearby',
                            {'item': 'furnace'},
                            freason,
                            {'placed': 'furnace', 'position': p_pos},
                        )
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, _phase_contract(phase), last_obs,
                        'place_nearby', fargs, freason,
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'place_nearby'},
                        history_turns=list(recent_phase_turns.get(phase, [])),
                    ))
                    push_turn(phase, 'place_nearby', fargs, freason, {'placed': placed, **({'position': p_pos} if p_pos else {})})
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}

            elif tool == 'dig_block' and isinstance(res, dict) and 'dig_block' in allowed_tools:
                dug = str(res.get('dug', '')).removeprefix('minecraft:')
                if dug in ORE_BLOCKS and last_inspected_ore and last_inspected_ore[0] == dug:
                    px, py, pz = last_inspected_ore[1]
                    pos_dict = {'x': px, 'y': py, 'z': pz}
                    ground_turn = (
                        'find_blocks',
                        {'block': dug, 'radius': 16, 'limit': 8},
                        f'Locating exact coordinates of nearby exposed {dug} before mining.',
                        {'blocks': [{'name': dug, 'position': pos_dict}]},
                    )
                    fargs = {'position': pos_dict, 'collect': True}
                    freason = f'Mining located {dug} at [{px}, {py}, {pz}] and collecting drops.'
                    phase = 'mine_iron'
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, _phase_contract(phase), last_obs,
                        'dig_block', fargs, freason,
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'dig_block'},
                        history_turns=[ground_turn],
                    ))
                    push_turn(phase, 'dig_block', fargs, freason, {'dug': dug, 'position': pos_dict})
                    last_inspected_ore = None
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}

            elif tool == 'smelt' and isinstance(res, dict) and 'smelt' in allowed_tools and last_furnace_pos is not None and last_furnace_turn is not None:
                inv = last_obs.get('inventory') if isinstance(last_obs.get('inventory'), dict) else {}
                raw_cnt = int(inv.get('raw_iron', 0))
                fuel = next((f for f in FUEL_ORDER if int(inv.get(f, 0)) > 0), None)
                if raw_cnt > 0 and fuel:
                    batch = min(8, raw_cnt)
                    fuel_cnt = 1 if fuel in ('coal', 'charcoal') else min(int(inv.get(fuel, 1)), batch)
                    fargs = {
                        'item': 'raw_iron', 'fuel': fuel, 'count': batch,
                        'furnace_position': dict(last_furnace_pos), 'fuel_count': fuel_cnt,
                    }
                    freason = f'Smelting {batch} raw_iron with {fuel} in the placed/located furnace at {last_furnace_pos} to produce iron_ingot.'
                    phase = 'smelt_iron'
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, _phase_contract(phase), last_obs,
                        'smelt', fargs, freason,
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'smelt'},
                        history_turns=[last_furnace_turn],
                    ))
                    push_turn(phase, 'smelt', fargs, freason, {'output': 'iron_ingot', 'produced': batch})
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}

            elif tool == 'query_recipe' and isinstance(res, dict) and 'query_recipe' in allowed_tools:
                it = str(res.get('item', '')).removeprefix('minecraft:')
                req = int(res.get('requested_count', 1) or 1)
                if it:
                    fargs = {'item': it, 'count': max(1, min(64, req))}
                    phase = _infer_phase('craft', fargs, last_obs)
                    freason = f'Checking exact crafting recipe and ingredient shortfall for {it}.'
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, _phase_contract(phase), last_obs,
                        'query_recipe', fargs, freason,
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'query_recipe'},
                        history_turns=list(recent_phase_turns.get(phase, [])),
                    ))

            elif tool == 'equip' and isinstance(res, dict) and 'equip' in allowed_tools:
                held = res.get('held')
                iname = held.get('name') if isinstance(held, dict) else (held if isinstance(held, str) else '')
                inv_now = last_obs.get('inventory') if isinstance(last_obs.get('inventory'), dict) else {}
                if iname in ('wooden_pickaxe', 'stone_pickaxe', 'iron_pickaxe', 'stone_sword', 'iron_sword') and int(inv_now.get(iname, 0)) >= 1:
                    fargs = {'item': iname, 'slot': 'hand'}
                    phase = 'mine_iron' if iname in ('stone_pickaxe', 'iron_pickaxe') else 'stone'
                    freason = f'Equipping {iname} in hand before mining or combat.'
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, _phase_contract(phase), last_obs,
                        'equip', fargs, freason,
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'equip'},
                        history_turns=list(recent_phase_turns.get(phase, [])),
                    ))
                    push_turn(phase, 'equip', fargs, freason, {'held': iname})
                    last_obs = {**last_obs, 'held_item': iname}

    return samples


def load_clean_native_task_v2(jsonl_path: Path, system_prompt: str, allowed_tools: set[str]) -> list[dict]:
    out: list[dict] = []
    if not jsonl_path.is_file():
        return out
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = row.get('messages') or []
        if len(msgs) < 2 or msgs[-1].get('role') != 'assistant':
            continue
        bad = False
        last_tool = None
        for m in msgs:
            if m.get('role') == 'system':
                continue
            if 'skill_' in str(m.get('content') or ''):
                bad = True
                break
            for tc in m.get('tool_calls') or []:
                fn = (tc.get('function') or {}).get('name', '')
                if fn not in allowed_tools:
                    bad = True
                    break
                last_tool = fn
            if bad:
                break
        if bad or last_tool is None:
            continue
        new_msgs = [{'role': 'system', 'content': system_prompt}, *msgs[1:]]
        out.append({'messages': new_msgs, 'meta': {**(row.get('meta') or {}), 'source': 'task_v2_native', 'tool': last_tool}})
    return out


def balance_and_split(samples: list[dict], *, max_per_tool: int = 240, valid_ratio: float = 0.12, seed: int = 20261123):
    rng = random.Random(seed)
    by_tool: dict[str, list[dict]] = {}
    for s in samples:
        t = (s.get('meta') or {}).get('tool', 'other')
        by_tool.setdefault(t, []).append(s)

    balanced: list[dict] = []
    for t, items in sorted(by_tool.items()):
        rng.shuffle(items)
        cap = max_per_tool if t != 'switch_mode' else min(160, max_per_tool)
        balanced.extend(items[:cap])

    rng.shuffle(balanced)
    n_valid = max(60, int(len(balanced) * valid_ratio))
    return balanced[n_valid:], balanced[:n_valid]
