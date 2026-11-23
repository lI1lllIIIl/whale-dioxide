"""Distill teacher rollouts + native-only datasets into a pure-native Task SFT dataset (0 skill_* tools).

Sources (strictly excluding blind evaluation seeds 20261120..20261127):
  1. Native-only examples from `datasets/task_v2_20261120/{train,valid}.jsonl`,
     re-prompted with `configs/harness/prompts/native-v1/task.txt`.
  2. Unfolded real substep trajectories from non-blind-seed `v8` teacher worlds
     (`collect_blocks`, `craft`, `place_nearby`, `dig_staircase`, `dig_tunnel`,
      `dig_block`, `smelt`, `equip`, and clean completion `switch_mode`).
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


def _make_sample(system_prompt: str, contract_payload: str, obs: dict, tool_name: str, tool_args: dict, reason: str, meta: dict) -> dict:
    user_entry = json.dumps({'kind': 'mode_entry', 'from': 'thinking', 'to': 'task', 'payload': contract_payload}, ensure_ascii=False, separators=(',', ':'))
    user_obs = json.dumps(_clean_obs_for_sft(obs), ensure_ascii=False, separators=(',', ':'))
    return {
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_entry},
            {'role': 'user', 'content': user_obs},
            {
                'role': 'assistant',
                'content': reason,
                'tool_calls': [{
                    'id': f'call_native_{abs(hash((tool_name, json.dumps(tool_args, sort_keys=True), meta.get("world", ""), meta.get("seq", 0)))) % 10**10}',
                    'type': 'function',
                    'function': {'name': tool_name, 'arguments': tool_args},
                }],
            },
        ],
        'meta': meta,
    }


def _heading_from_delta(dx: float, dz: float) -> str:
    if abs(dx) >= abs(dz):
        return 'east' if dx >= 0 else 'west'
    return 'south' if dz >= 0 else 'north'


def unfold_teacher_worlds(v8_root: Path, system_prompt: str, allowed_tools: set[str]) -> list[dict]:
    samples: list[dict] = []
    worlds = sorted(v8_root.glob('2*-*/*-*/events.jsonl'))
    for ev_path in worlds:
        wdir = ev_path.parent
        stage_dir = wdir.parent
        # Check worlds.json for blind seed safety
        wjson = stage_dir / 'worlds.json'
        if wjson.is_file():
            wmap = {w['tag']: w for w in json.loads(wjson.read_text())}
            wspec = wmap.get(wdir.name) or {}
            if wspec.get('seed') is not None and int(wspec['seed']) in BLIND_SEEDS:
                continue

        contract = json.dumps({
            'overall_goal': 'Survive in this natural world and progress through wood, stone, and iron tools.',
            'subgoal': 'Progress through wood, stone, and iron tools using native Minecraft tools.',
            'dimension': 'overworld',
        }, separators=(',', ':'))
        last_obs = None
        last_furnace_pos = None
        last_inspected_ore = None
        last_stair_y = None
        last_stair_pos = None
        seq = 0

        for line in ev_path.read_text().splitlines():
            e = json.loads(line)
            et = e.get('type')
            d = e.get('data') or {}
            if et == 'harness_transition' and d.get('from') == 'thinking' and d.get('to') == 'task':
                p = d.get('payload')
                if isinstance(p, str) and p.strip():
                    # Clean any mention of skill_* from historical contract text
                    if 'skill_' not in p:
                        contract = p
                continue
            if et != 'game_tool_result':
                continue
            tool = d.get('tool', '')
            status = d.get('status')
            res = (d.get('data') or {}).get('result')
            if status != 'succeeded' or res is None:
                continue

            if tool == 'observe' and isinstance(res, dict):
                prev_obs = last_obs
                last_obs = res
                # Track cumulative underground descent / horizontal gallery across 1-step observes!
                pos = res.get('pos')
                if isinstance(pos, list) and len(pos) == 3:
                    cx, cy, cz = float(pos[0]), float(pos[1]), float(pos[2])
                    if last_stair_y is None:
                        last_stair_y = (cx, cy, cz, res)
                    else:
                        sx, sy, sz, s_obs = last_stair_y
                        dy = cy - sy
                        dx, dz = cx - sx, cz - sz
                        if dy <= -3.0 and 16.0 < sy <= 66.0 and 'dig_staircase' in allowed_tools:
                            steps_n = max(3, min(6, int(round(-dy))))
                            heading = _heading_from_delta(dx, dz)
                            seq += 1
                            samples.append(_make_sample(
                                system_prompt, contract, s_obs,
                                'dig_staircase', {'direction': heading, 'steps': steps_n},
                                f'Descending safely toward iron mining level Y=16 via a {steps_n}-step {heading} staircase.',
                                {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'dig_staircase'},
                            ))
                            last_stair_y = (cx, cy, cz, res)
                        elif dy > 2.0:
                            last_stair_y = (cx, cy, cz, res)
                    if cy <= 22.0:
                        if last_stair_pos is None:
                            last_stair_pos = (cx, cy, cz, res)
                        else:
                            tx, ty, tz, t_obs = last_stair_pos
                            dx, dz = cx - tx, cz - tz
                            if abs(cy - ty) <= 1.0 and math.hypot(dx, dz) >= 3.5 and 'dig_tunnel' in allowed_tools:
                                heading = _heading_from_delta(dx, dz)
                                seq += 1
                                samples.append(_make_sample(
                                    system_prompt, contract, t_obs,
                                    'dig_tunnel', {'direction': heading, 'steps': 4},
                                    f'Branch mining horizontally {heading} at Y={int(round(ty))} to expose iron ore.',
                                    {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'dig_tunnel'},
                                ))
                                last_stair_pos = (cx, cy, cz, res)
                            elif abs(cy - ty) > 2.0:
                                last_stair_pos = (cx, cy, cz, res)
                continue

            if tool == 'inspect_block' and isinstance(res, dict):
                bname = str(res.get('name', ''))
                if bname in ORE_BLOCKS and isinstance(res.get('pos'), list) and len(res['pos']) == 3:
                    last_inspected_ore = (bname, [int(v) for v in res['pos']])
                continue

            if last_obs is None:
                continue

            if tool == 'collect_blocks' and isinstance(res, dict) and 'collect_blocks' in allowed_tools:
                blk = str(res.get('block', '')).removeprefix('minecraft:')
                dug = int(res.get('blocks_dug', 0) or sum((res.get('gained') or {}).values()))
                if blk and dug >= 1:
                    seq += 1
                    cnt = max(1, min(16, dug))
                    samples.append(_make_sample(
                        system_prompt, contract, last_obs,
                        'collect_blocks', {'block': blk, 'count': cnt, 'radius': 32},
                        f'Collecting {cnt} {blk} using native collect_blocks to gather required materials.',
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'collect_blocks'},
                    ))

            elif tool == 'craft' and isinstance(res, dict) and 'craft' in allowed_tools:
                item = str(res.get('crafted') or res.get('item') or '').removeprefix('minecraft:')
                gained = int(res.get('gained') or res.get('produced') or 1)
                if item in CRAFT_ITEMS_OF_INTEREST and gained >= 1:
                    seq += 1
                    cnt = max(1, min(64, gained))
                    samples.append(_make_sample(
                        system_prompt, contract, last_obs,
                        'craft', {'item': item, 'count': cnt},
                        f'Crafting {cnt} {item} from current inventory materials.',
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'craft'},
                    ))
                    if item in ('wooden_pickaxe', 'stone_pickaxe', 'furnace', 'iron_pickaxe') and 'switch_mode' in allowed_tools:
                        post_inv = dict(res.get('inventory')) if isinstance(res.get('inventory'), dict) else {**(last_obs.get('inventory') or {}), item: 1}
                        post_obs = {**last_obs, 'inventory': post_inv}
                        seq += 1
                        samples.append(_make_sample(
                            system_prompt, contract, post_obs,
                            'switch_mode', {'mode': 'thinking', 'payload': None},
                            f'Crafted {item}; subgoal milestone complete, returning to thinking mode for the next step.',
                            {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'switch_mode'},
                        ))

            elif tool == 'place_nearby' and isinstance(res, dict) and 'place_nearby' in allowed_tools:
                placed = str(res.get('placed', '')).removeprefix('minecraft:')
                if placed in ('crafting_table', 'furnace'):
                    if placed == 'furnace' and isinstance(res.get('position'), dict):
                        last_furnace_pos = {k: int(res['position'][k]) for k in ('x', 'y', 'z')}
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, contract, last_obs,
                        'place_nearby', {'item': placed},
                        f'Placing {placed} nearby for local crafting or smelting.',
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'place_nearby'},
                    ))

            elif tool == 'find_blocks' and isinstance(res, list) and res:
                first_b = res[0]
                if isinstance(first_b, dict) and first_b.get('name') == 'furnace' and isinstance(first_b.get('position'), dict):
                    last_furnace_pos = {k: int(first_b['position'][k]) for k in ('x', 'y', 'z')}

            elif tool == 'dig_block' and isinstance(res, dict) and 'dig_block' in allowed_tools:
                dug = str(res.get('dug', '')).removeprefix('minecraft:')
                if dug in ORE_BLOCKS and last_inspected_ore and last_inspected_ore[0] == dug:
                    px, py, pz = last_inspected_ore[1]
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, contract, last_obs,
                        'dig_block', {'position': {'x': px, 'y': py, 'z': pz}, 'collect': True},
                        f'Mining exposed {dug} at [{px}, {py}, {pz}] and collecting drops.',
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'dig_block'},
                    ))
                    last_inspected_ore = None

            elif tool == 'smelt' and isinstance(res, dict) and 'smelt' in allowed_tools and last_furnace_pos is not None:
                inv = last_obs.get('inventory') if isinstance(last_obs.get('inventory'), dict) else {}
                raw_cnt = int(inv.get('raw_iron', 0))
                fuel = next((f for f in FUEL_ORDER if int(inv.get(f, 0)) > 0), None)
                if raw_cnt > 0 and fuel:
                    batch = min(8, raw_cnt)
                    fuel_cnt = 1 if fuel in ('coal', 'charcoal') else min(int(inv.get(fuel, 1)), batch)
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, contract, last_obs,
                        'smelt', {
                            'item': 'raw_iron', 'fuel': fuel, 'count': batch,
                            'furnace_position': dict(last_furnace_pos), 'fuel_count': fuel_cnt,
                        },
                        f'Smelting {batch} raw_iron with {fuel} in the nearby furnace to produce iron_ingot.',
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'smelt'},
                    ))

            elif tool == 'equip' and isinstance(res, dict) and 'equip' in allowed_tools:
                held = res.get('held')
                iname = held.get('name') if isinstance(held, dict) else (held if isinstance(held, str) else '')
                if iname in ('wooden_pickaxe', 'stone_pickaxe', 'iron_pickaxe', 'stone_sword', 'iron_sword'):
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, contract, last_obs,
                        'equip', {'item': iname, 'slot': 'hand'},
                        f'Equipping {iname} in hand before mining or combat.',
                        {'source': 'v8_unfold', 'world': f'{stage_dir.name}/{wdir.name}', 'seq': seq, 'tool': 'equip'},
                    ))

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
        # Reject any sample referencing skill_* in any message or tool call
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


def main():
    parser = argparse.ArgumentParser(description='Build pure-native Task SFT dataset (0 skill_* tools).')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'datasets/native_task_v1_20261123')
    parser.add_argument('--v8-root', type=Path, default=ROOT / 'runs/iron-ppo-v8-zero-relapse-20261123/work/runs/iron')
    parser.add_argument('--max-per-tool', type=int, default=220)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed_tools = build_native_tools_bundle(out_dir / 'tools_bundle.json')
    system_prompt = (ROOT / 'configs/harness/prompts/native-v1/task.txt').read_text().strip()

    s_v2_train = load_clean_native_task_v2(ROOT / 'datasets/task_v2_20261120/train.jsonl', system_prompt, allowed_tools)
    s_v2_valid = load_clean_native_task_v2(ROOT / 'datasets/task_v2_20261120/valid.jsonl', system_prompt, allowed_tools)
    s_v8 = unfold_teacher_worlds(args.v8_root, system_prompt, allowed_tools)
    print(f'Extracted: task_v2_native={len(s_v2_train)+len(s_v2_valid)}, v8_unfolded={len(s_v8)}')

    train, valid = balance_and_split([*s_v2_train, *s_v2_valid, *s_v8], max_per_tool=args.max_per_tool)
    (out_dir / 'train.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in train) + '\n')
    (out_dir / 'valid.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in valid) + '\n')

    tr_tools = Counter((r.get('meta') or {}).get('tool') for r in train)
    va_tools = Counter((r.get('meta') or {}).get('tool') for r in valid)
    summary = {
        'out_dir': str(out_dir),
        'train_samples': len(train),
        'valid_samples': len(valid),
        'train_tool_counts': dict(tr_tools.most_common()),
        'valid_tool_counts': dict(va_tools.most_common()),
    }
    (out_dir / 'dataset_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

