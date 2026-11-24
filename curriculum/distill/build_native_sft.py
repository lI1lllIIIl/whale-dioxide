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
from pathlib import Path
import random

from curriculum import BLIND_SEEDS
from harness.game_skills import GAME_SKILL_TOOLS
from harness.game_tools import TOOLS as GAME_TOOLS
from harness.runner import Mode, switch_tool
from harness.task_conditions import assess_conditions

ROOT = Path(__file__).resolve().parents[2]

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


def unfold_teacher_worlds(v8_root: Path, system_prompt: str, allowed_tools: set[str]) -> list[dict]:
    samples: list[dict] = []
    worlds = sorted(v8_root.glob('2*-*/*-*/events.jsonl'))
    for ev_path in worlds:
        wdir = ev_path.parent
        stage_dir = wdir.parent
        # Check worlds.json for blind seed safety
        wjson = stage_dir / 'worlds.json'
        wmap = {w['tag']: w for w in json.loads(wjson.read_text())} if wjson.is_file() else {}
        seed = wmap.get(wdir.name, {}).get('seed')
        if seed is not None and int(seed) in BLIND_SEEDS:
            continue

        world = f'{stage_dir.name}/{wdir.name}'

        default_contract = json.dumps({
            'overall_goal': 'Survive in this natural world and progress through wood, stone, and iron tools.',
            'subgoal': 'Progress through wood, stone, and iron tools using native Minecraft tools.',
            'dimension': 'overworld',
        }, separators=(',', ':'))
        contract = default_contract
        last_obs = None
        last_furnace_pos = None
        last_inspected_ore = None
        actual_contract = None
        task_observation = None
        dig_calls = {}
        return_call = None
        seq = 0

        for event_line, line in enumerate(ev_path.read_text().splitlines(), 1):
            e = json.loads(line)
            et = e.get('type')
            d = e.get('data') or {}
            if et == 'harness_transition':
                if (d.get('from'), d.get('to')) == ('thinking', 'task'):
                    actual_contract = d.get('payload')
                    contract = default_contract
                    if isinstance(actual_contract, str) and actual_contract.strip() and 'skill_' not in actual_contract:
                        contract = actual_contract
                elif d.get('to') == 'thinking':
                    actual_contract = None
                    return_call = None
                continue
            if et == 'harness_model_request_world' and d.get('mode') == 'task':
                task_observation = None
                dig_calls = {}
                for message in reversed(d['messages']):
                    if message['role'] != 'user':
                        continue
                    try:
                        observation = json.loads(message['content'])
                    except (TypeError, ValueError):
                        continue
                    if isinstance(observation, dict) and observation.get('kind') == 'observation':
                        task_observation = observation['state']
                        break
            elif et == 'harness_model_response_world' and d.get('mode') == 'task':
                for call in d['reply']['message'].get('tool_calls') or []:
                    function = call['function']
                    if function['name'] in ('dig_staircase', 'dig_tunnel') and function['name'] in allowed_tools:
                        args = function['arguments']
                        try:
                            dig_calls[call['id']] = json.loads(args) if isinstance(args, str) else args
                        except ValueError:
                            continue
            elif et == 'harness_tool_result' and d.get('mode') == 'task':
                result = d['result']
                tool = result['tool']
                if result['status'] != 'succeeded':
                    continue
                if tool == 'switch_mode' and result.get('data', {}).get('to') == 'thinking':
                    return_call = (d['turn'], result['call_id'])
                if tool in ('dig_staircase', 'dig_tunnel') and result['call_id'] in dig_calls and task_observation:
                    receipt = result.get('data', {}).get('result') or {}
                    if receipt.get('blocks_dug', 0) > 0:
                        seq += 1
                        samples.append(_make_sample(
                            system_prompt, contract, task_observation, tool, dig_calls[result['call_id']],
                            '',
                            dict(source='v8_unfold', world=world, world_seed=seed, seq=seq, tool=tool,
                                 event_line=event_line, teacher_call_id=result['call_id']),
                        ))
            elif (et == 'ppo_task_boundary' and (d.get('source'), d.get('target')) == ('task', 'thinking')
                  and return_call is not None and return_call[0] == d['turn'] and 'switch_mode' in allowed_tools):
                call_id = return_call[1]
                return_call = None
                if not isinstance(actual_contract, str) or 'skill_' in actual_contract:
                    continue
                try:
                    assignment = json.loads(actual_contract)
                except ValueError:
                    continue
                if not isinstance(assignment, dict):
                    continue
                observation = d['observation']
                conditions = assignment.get('success_conditions')
                if assess_conditions(conditions, observation)['state'] == 'satisfied':
                    seq += 1
                    samples.append(_make_sample(
                        system_prompt, actual_contract, observation, 'switch_mode', {'mode': 'thinking', 'payload': None},
                        'The assigned success conditions are satisfied. Return to Thinking.',
                        dict(source='v8_unfold', world=world, world_seed=seed, seq=seq, tool='switch_mode',
                             event_line=event_line, teacher_call_id=call_id),
                    ))
            if et != 'game_tool_result':
                continue
            tool = d.get('tool', '')
            status = d.get('status')
            res = (d.get('data') or {}).get('result')
            if status != 'succeeded' or res is None:
                continue

            if tool == 'observe' and isinstance(res, dict):
                last_obs = res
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
                        {'source': 'v8_unfold', 'world': world, 'world_seed': seed, 'seq': seq, 'tool': 'collect_blocks'},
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
                        {'source': 'v8_unfold', 'world': world, 'world_seed': seed, 'seq': seq, 'tool': 'craft'},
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
                        {'source': 'v8_unfold', 'world': world, 'world_seed': seed, 'seq': seq, 'tool': 'place_nearby'},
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
                        {'source': 'v8_unfold', 'world': world, 'world_seed': seed, 'seq': seq, 'tool': 'dig_block'},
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
                        {'source': 'v8_unfold', 'world': world, 'world_seed': seed, 'seq': seq, 'tool': 'smelt'},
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
                        {'source': 'v8_unfold', 'world': world, 'world_seed': seed, 'seq': seq, 'tool': 'equip'},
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


def _world_group(sample):
    meta = sample['meta']
    seed = meta.get('world_seed')
    return ('seed', int(seed)) if seed is not None else ('trajectory', meta['world'])


def _input_key(sample):
    return json.dumps(sample['messages'][:-1], sort_keys=True, ensure_ascii=False)


def balance_and_split(teacher, *, legacy_train=(), legacy_valid=(), max_per_tool=240, valid_ratio=0.12, seed=20261123):
    rng = random.Random(seed)
    worlds = sorted({_world_group(sample) for sample in teacher})
    rng.shuffle(worlds)
    valid_count = min(len(worlds) - 1, max(1, round(len(worlds) * valid_ratio))) if worlds else 0
    valid_worlds = set(worlds[:valid_count])
    train, valid = list(legacy_train), list(legacy_valid)
    for sample in teacher:
        (valid if _world_group(sample) in valid_worlds else train).append(sample)

    train_episodes = {row['meta'].get('episode_id') for row in legacy_train} - {None}
    train_inputs = {_input_key(sample) for sample in train}
    valid = [sample for sample in valid if sample['meta'].get('episode_id') not in train_episodes
             and _input_key(sample) not in train_inputs]

    def balance(samples):
        by_tool = {}
        for sample in samples:
            by_tool.setdefault(sample['meta']['tool'], []).append(sample)
        balanced = []
        for tool, items in sorted(by_tool.items()):
            rng.shuffle(items)
            cap = min(160, max_per_tool) if tool == 'switch_mode' else max_per_tool
            balanced.extend(items[:cap])
        rng.shuffle(balanced)
        return balanced

    return balance(train), balance(valid)


def main():
    parser = argparse.ArgumentParser(description='Build pure-native Task SFT dataset (0 skill_* tools).')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'datasets/native_task_v2_20261123')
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

    train, valid = balance_and_split(s_v8, legacy_train=s_v2_train, legacy_valid=s_v2_valid, max_per_tool=args.max_per_tool)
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


# Shared pure helpers imported by build_recovery_sft.py and build_route_b_sft.py
FINDABLE_TARGETS = frozenset((*LOG_TYPES, *ORE_BLOCKS, 'stone', 'furnace', 'crafting_table'))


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


def _has_craft_prereqs(item: str, count: int, inv: dict) -> bool:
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


def _heading_from_delta(dx: float, dz: float) -> str:
    if abs(dx) >= abs(dz):
        return 'east' if dx >= 0 else 'west'
    return 'south' if dz >= 0 else 'north'
