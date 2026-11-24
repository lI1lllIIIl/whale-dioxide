"""Build Route B Pure-Native SFT datasets directly from confirmed v8 iron_pickaxe teacher worlds:

  1. Task Dataset (`datasets/native_task_routeB_masked_20261124`):
     - Multi-turn trajectories recorded from v8 iron_pickaxe worlds (ZERO old task_v2 noise, ZERO blind seeds).
     - Underground descent & horizontal mining operations folded cleanly into single `dig_staircase` / `dig_tunnel` calls.
     - Explicit `train_turn_indices`: ALL earlier assistant context turns (wood/prep/grounding) are kept in context
       with `labels = -100` (ZERO gradient!), computing gradients ONLY on the critical post-wood / underground
       mining (`dig_staircase`, `dig_tunnel`, ore mining, smelting, stone/iron crafting) & targeted recovery turns.

  2. Thinking Dataset (`datasets/native_thinking_routeB_v8clean_20261124`):
     - Built strictly from real pre-iron_pickaxe observations in confirmed v8 iron_pickaxe worlds
       (ZERO old noisy thinking_v2!).
     - Clean 4-phase linear native progression (wood -> stone+furnace -> dig_staircase/dig_tunnel raw_iron -> smelt+iron_pickaxe)
       with native budgets (`max_decisions: 24-28`), ZERO pickup-dropped / wait-15s / hallucinated subgoals.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re

from curriculum import BLIND_SEEDS
from curriculum.distill.build_native_sft import (
    CRAFT_ITEMS_OF_INTEREST,
    FINDABLE_TARGETS,
    FUEL_ORDER,
    LOG_TYPES,
    ORE_BLOCKS,
    PLANK_TYPES,
    ROOT,
    _clean_obs_for_sft,
    _has_craft_prereqs,
    _heading_from_delta,
    _infer_phase,
    _phase_contract,
    build_native_tools_bundle,
)
from curriculum.distill.build_native_full_sft import (
    ALL_GAME_SCHEMAS,
    JUNK_COLLECT_BLOCKS,
    JUNK_CRAFT_ITEMS,
    MAX_SAMPLE_CHARS,
    build_thinking_tools_bundle,
)
from curriculum.distill.build_recovery_sft import build_recovery_samples
from harness.game_tools import validate


def _is_blind_world(ev_path: Path) -> bool:
    wdir = ev_path.parent
    stage_dir = wdir.parent
    wjson = stage_dir / 'worlds.json'
    if wjson.is_file():
        wmap = {w['tag']: w for w in json.loads(wjson.read_text())}
        wspec = wmap.get(wdir.name) or {}
        if wspec.get('seed') is not None and int(wspec['seed']) in BLIND_SEEDS:
            return True
    return False


def _is_iron_world(ev_path: Path) -> bool:
    txt = ev_path.read_text(errors='ignore')
    return (
        '"crafted":"iron_pickaxe"' in txt
        or '"crafted": "iron_pickaxe"' in txt
        or '"iron_pickaxe":1' in txt
        or '"iron_pickaxe": 1' in txt
    )


def _build_masked_multiturn_sample(
    system_prompt: str,
    phase: str,
    prior_turns: list[tuple[str, dict, str, dict, str]],
    active_turns: list[tuple[dict, str, dict, str, dict]],
    meta: dict,
) -> dict:
    """Build a multi-turn trajectory where ALL `prior_turns` are masked (-100) and ONLY `active_turns` get gradient."""
    user_entry = json.dumps(
        {'kind': 'mode_entry', 'from': 'thinking', 'to': 'task', 'payload': _phase_contract(phase)},
        ensure_ascii=False,
        separators=(',', ':'),
    )
    msgs: list[dict] = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_entry},
    ]
    # Prior assistant turns: kept in conversation history for real context, NOT in train_turn_indices -> labels=-100!
    for idx, (p_fn, p_args, p_reason, p_res, p_status) in enumerate(prior_turns):
        cid = f'call_pre_{abs(hash((p_fn, json.dumps(p_args, sort_keys=True), meta.get("world", ""), meta.get("seq", 0), idx))) % 10**10}'
        msgs.append({'role': 'user', 'content': '{"kind":"observation","superseded_by_current_state":true}'})
        msgs.append({
            'role': 'assistant',
            'content': p_reason,
            'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': p_fn, 'arguments': p_args}}],
        })
        if p_status == 'succeeded':
            tool_payload = {'tool': p_fn, 'status': 'succeeded', 'data': p_res}
        else:
            tool_payload = {'tool': p_fn, 'status': 'failed', 'error': p_res}
        msgs.append({
            'role': 'tool',
            'tool_call_id': cid,
            'content': json.dumps(tool_payload, ensure_ascii=False, separators=(',', ':')),
        })

    # Active turns: ONLY these assistant indices are placed in train_turn_indices!
    train_turn_indices: list[int] = []
    for a_idx, (a_obs, a_fn, a_args, a_reason, a_res) in enumerate(active_turns):
        is_last = (a_idx == len(active_turns) - 1)
        if is_last:
            msgs.append({'role': 'user', 'content': json.dumps(_clean_obs_for_sft(a_obs), ensure_ascii=False, separators=(',', ':'))})
        else:
            msgs.append({'role': 'user', 'content': json.dumps(_clean_obs_for_sft(a_obs), ensure_ascii=False, separators=(',', ':'))})
        cid = f'call_act_{abs(hash((a_fn, json.dumps(a_args, sort_keys=True), meta.get("world", ""), meta.get("seq", 0), a_idx))) % 10**10}'
        train_turn_indices.append(len(msgs))
        msgs.append({
            'role': 'assistant',
            'content': a_reason,
            'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': a_fn, 'arguments': a_args}}],
        })
        if not is_last:
            msgs.append({
                'role': 'tool',
                'tool_call_id': cid,
                'content': json.dumps({'tool': a_fn, 'status': 'succeeded', 'data': a_res}, ensure_ascii=False, separators=(',', ':')),
            })

    return {
        'messages': msgs,
        'train_turn_indices': train_turn_indices,
        'meta': meta,
    }


def extract_v8_masked_task_samples(
    v8_roots: list[Path],
    system_prompt: str,
    allowed_tools: set[str],
) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Extract Route B masked multi-turn Task samples + clean pre-iron Thinking observations from v8 iron worlds."""
    samples: list[dict] = []
    thinking_obs_pool: list[tuple[dict, str]] = []

    worlds: list[Path] = []
    for root in v8_roots:
        if not root.is_dir():
            continue
        for ev_path in sorted(root.rglob('events.jsonl')):
            if 'learning-prefix' in ev_path.parts:
                continue
            if _is_blind_world(ev_path):
                continue
            if not _is_iron_world(ev_path):
                continue
            worlds.append(ev_path)

    print(f'Route B confirmed non-blind iron_pickaxe v8 worlds: {len(worlds)}')

    for ev_path in worlds:
        wdir = ev_path.parent
        stage_dir = wdir.parent
        world_tag = f'{stage_dir.name}/{wdir.name}'

        last_obs = None
        last_furnace_pos = None
        last_furnace_turn = None
        last_inspected_ore = None
        last_stair_y = None
        last_stair_pos = None
        iron_done = False
        seq = 0
        # Chronological rolling history of prior turns (always masked -100 in output samples!)
        prior_history: list[tuple[str, dict, str, dict, str]] = []

        def push_prior(fn: str, args: dict, reason: str, res: dict, status: str = 'succeeded') -> None:
            prior_history.append((fn, args, reason, res, status))
            if len(prior_history) > 3:
                del prior_history[:-3]

        for line in ev_path.read_text().splitlines():
            e = json.loads(line)
            et = e.get('type')
            d = e.get('data') or {}

            # Capture real pre-iron Thinking observations directly from v8 harness_model_request!
            if not iron_done and et == 'harness_model_request' and d.get('mode') == 'thinking':
                for m in reversed(d.get('messages') or []):
                    if m.get('role') == 'user':
                        try:
                            o = json.loads(m['content'])
                        except Exception:
                            o = None
                        if isinstance(o, dict) and o.get('kind') == 'observation' and isinstance(o.get('state'), dict):
                            thinking_obs_pool.append((o['state'], world_tag))
                            break
                continue

            if et != 'game_tool_result':
                continue
            tool = d.get('tool', '')
            status = d.get('status')
            res = (d.get('data') or {}).get('result')
            if status != 'succeeded' or res is None:
                continue

            if tool == 'observe' and isinstance(res, dict):
                last_obs = dict(res)
                inv = res.get('inventory') if isinstance(res.get('inventory'), dict) else {}
                if int(inv.get('iron_pickaxe', 0)) > 0:
                    iron_done = True
                else:
                    # Always capture smelt_iron transition observations + wood/stone/mine_iron observations!
                    if (int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0))) >= 3 or seq % 3 == 0:
                        thinking_obs_pool.append((dict(res), world_tag))

                pos = res.get('pos')
                if isinstance(pos, list) and len(pos) == 3 and not iron_done:
                    cx, cy, cz = float(pos[0]), float(pos[1]), float(pos[2])
                    if last_stair_y is None:
                        last_stair_y = (cx, cy, cz, dict(res))
                    else:
                        sx, sy, sz, s_obs = last_stair_y
                        dy = cy - sy
                        dx, dz = cx - sx, cz - sz
                        if dy <= -3.0 and 16.0 < sy <= 68.0 and 'dig_staircase' in allowed_tools:
                            steps_n = max(3, min(6, int(round(-dy))))
                            heading = _heading_from_delta(dx, dz)
                            fargs = {'direction': heading, 'steps': steps_n}
                            freason = f'Descending safely toward iron mining level Y=16 via a {steps_n}-step {heading} staircase.'
                            fres = {'steps_dug': steps_n, 'direction': heading, 'y': int(round(cy))}
                            seq += 1
                            samples.append(_build_masked_multiturn_sample(
                                system_prompt, 'mine_iron', list(prior_history),
                                [(s_obs, 'dig_staircase', fargs, freason, fres)],
                                {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'dig_staircase'},
                            ))
                            push_prior('dig_staircase', fargs, freason, fres)
                            last_stair_y = (cx, cy, cz, dict(res))
                        elif dy > 2.0:
                            last_stair_y = (cx, cy, cz, dict(res))

                    if cy <= 24.0:
                        if last_stair_pos is None:
                            last_stair_pos = (cx, cy, cz, dict(res))
                        else:
                            tx, ty, tz, t_obs = last_stair_pos
                            dx, dz = cx - tx, cz - tz
                            if abs(cy - ty) <= 1.5 and math.hypot(dx, dz) >= 3.2 and 'dig_tunnel' in allowed_tools:
                                heading = _heading_from_delta(dx, dz)
                                fargs = {'direction': heading, 'steps': 4}
                                freason = f'Branch-mining horizontally {heading} at Y={int(round(ty))} via dig_tunnel to expose iron ore.'
                                fres = {'steps_dug': 4, 'direction': heading}
                                seq += 1
                                samples.append(_build_masked_multiturn_sample(
                                    system_prompt, 'mine_iron', list(prior_history),
                                    [(t_obs, 'dig_tunnel', fargs, freason, fres)],
                                    {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'dig_tunnel'},
                                ))
                                push_prior('dig_tunnel', fargs, freason, fres)
                                last_stair_pos = (cx, cy, cz, dict(res))
                            elif abs(cy - ty) > 2.0:
                                last_stair_pos = (cx, cy, cz, dict(res))
                continue

            if iron_done:
                continue

            if tool == 'inspect_block' and isinstance(res, dict):
                bname = str(res.get('name', ''))
                if bname in ORE_BLOCKS and isinstance(res.get('pos'), list) and len(res['pos']) == 3:
                    last_inspected_ore = (bname, [int(v) for v in res['pos']])
                continue

            if last_obs is None:
                continue

            inv_now = last_obs.get('inventory') if isinstance(last_obs.get('inventory'), dict) else {}
            past_wood = (
                int(inv_now.get('wooden_pickaxe', 0)) > 0
                or int(inv_now.get('stone_pickaxe', 0)) > 0
                or int(inv_now.get('cobblestone', 0)) > 0
            )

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
                            'Locating nearby furnace coordinates before smelting.',
                            {'blocks': [{'name': 'furnace', 'position': fpos}]},
                            'succeeded',
                        )
                    if bname in (*ORE_BLOCKS, 'stone', 'furnace'):
                        fargs = {'block': bname, 'radius': 32 if bname != 'furnace' else 24, 'limit': 10}
                        freason = f'Searching nearby blocks for {bname} coordinates.'
                        compact = [{'name': b.get('name'), 'position': b.get('position')} for b in res[:3] if isinstance(b, dict)]
                        phase = _infer_phase('find_blocks', fargs, last_obs)
                        seq += 1
                        samples.append(_build_masked_multiturn_sample(
                            system_prompt, phase, list(prior_history),
                            [(last_obs, 'find_blocks', fargs, freason, {'blocks': compact})],
                            {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'find_blocks'},
                        ))
                        push_prior('find_blocks', fargs, freason, {'blocks': compact})

            elif tool == 'collect_blocks' and isinstance(res, dict) and 'collect_blocks' in allowed_tools:
                blk = str(res.get('block', '')).removeprefix('minecraft:')
                dug = int(res.get('blocks_dug', 0) or sum((res.get('gained') or {}).values()))
                if blk and dug >= 1:
                    cnt = max(1, min(16, dug))
                    fargs = {'block': blk, 'count': cnt, 'radius': 32}
                    freason = f'Collecting {cnt} {blk} using native collect_blocks.'
                    fres = {'block': blk, 'blocks_dug': dug, 'gained': res.get('gained') or {}}
                    # Wood logs only go into masked prior_history (no gradient on wood!); stone & ores get active gradient!
                    if blk in ('stone', *ORE_BLOCKS):
                        phase = _infer_phase('collect_blocks', fargs, last_obs)
                        seq += 1
                        samples.append(_build_masked_multiturn_sample(
                            system_prompt, phase, list(prior_history),
                            [(last_obs, 'collect_blocks', fargs, freason, fres)],
                            {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'collect_blocks'},
                        ))
                    push_prior('collect_blocks', fargs, freason, fres)
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}
                    _ri = int(res['inventory'].get('raw_iron', 0)) + int(res['inventory'].get('iron_ingot', 0))
                    if _ri >= 3 and int(res['inventory'].get('iron_pickaxe', 0)) == 0:
                        thinking_obs_pool.append((dict(last_obs), world_tag))

            elif tool == 'craft' and isinstance(res, dict) and 'craft' in allowed_tools:
                item = str(res.get('crafted') or res.get('item') or '').removeprefix('minecraft:')
                gained = int(res.get('gained') or res.get('produced') or 1)
                if item == 'iron_pickaxe':
                    iron_done = True
                if item in CRAFT_ITEMS_OF_INTEREST and gained >= 1 and _has_craft_prereqs(item, gained, inv_now):
                    cnt = max(1, min(64, gained))
                    fargs = {'item': item, 'count': cnt}
                    freason = f'Crafting {cnt} {item} from current inventory materials.'
                    fres = {'crafted': item, 'gained': cnt}
                    # Post-wood milestone crafts get active gradient; wood crafts stay as masked prior context!
                    if item in ('stone_pickaxe', 'stone_sword', 'furnace', 'iron_pickaxe', 'iron_sword', 'torch') or (item == 'stick' and past_wood):
                        phase = _infer_phase('craft', fargs, last_obs)
                        seq += 1
                        samples.append(_build_masked_multiturn_sample(
                            system_prompt, phase, list(prior_history),
                            [(last_obs, 'craft', fargs, freason, fres)],
                            {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'craft'},
                        ))
                        if item in ('stone_pickaxe', 'furnace', 'iron_pickaxe') and 'switch_mode' in allowed_tools:
                            post_inv = dict(res.get('inventory')) if isinstance(res.get('inventory'), dict) else {**inv_now, item: int(inv_now.get(item, 0)) + cnt}
                            post_obs = {**last_obs, 'inventory': post_inv}
                            seq += 1
                            samples.append(_build_masked_multiturn_sample(
                                system_prompt, phase, [*prior_history[-2:], ('craft', fargs, freason, fres, 'succeeded')],
                                [(post_obs, 'switch_mode', {'mode': 'thinking', 'payload': None},
                                  f'Crafted {item}; milestone complete, returning to thinking mode.', {'from': 'task', 'to': 'thinking'})],
                                {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'switch_mode'},
                            ))
                    push_prior('craft', fargs, freason, fres)
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}
                    _ri = int(res['inventory'].get('raw_iron', 0)) + int(res['inventory'].get('iron_ingot', 0))
                    if _ri >= 3 and int(res['inventory'].get('iron_pickaxe', 0)) == 0:
                        thinking_obs_pool.append((dict(last_obs), world_tag))

            elif tool == 'place_nearby' and isinstance(res, dict) and 'place_nearby' in allowed_tools:
                placed = str(res.get('placed', '')).removeprefix('minecraft:')
                if placed in ('crafting_table', 'furnace') and int(inv_now.get(placed, 0)) >= 1:
                    fargs = {'item': placed}
                    freason = f'Placing {placed} nearby for crafting or smelting.'
                    p_pos = {k: int(res['position'][k]) for k in ('x', 'y', 'z')} if isinstance(res.get('position'), dict) else None
                    fres = {'placed': placed, **({'position': p_pos} if p_pos else {})}
                    if placed == 'furnace' and p_pos is not None:
                        last_furnace_pos = p_pos
                        last_furnace_turn = ('place_nearby', {'item': 'furnace'}, freason, fres, 'succeeded')
                    if past_wood or placed == 'furnace':
                        phase = _infer_phase('place_nearby', fargs, last_obs)
                        seq += 1
                        samples.append(_build_masked_multiturn_sample(
                            system_prompt, phase, list(prior_history),
                            [(last_obs, 'place_nearby', fargs, freason, fres)],
                            {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'place_nearby'},
                        ))
                    push_prior('place_nearby', fargs, freason, fres)
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}
                    _ri = int(res['inventory'].get('raw_iron', 0)) + int(res['inventory'].get('iron_ingot', 0))
                    if _ri >= 3 and int(res['inventory'].get('iron_pickaxe', 0)) == 0:
                        thinking_obs_pool.append((dict(last_obs), world_tag))

            elif tool == 'dig_block' and isinstance(res, dict) and 'dig_block' in allowed_tools:
                dug = str(res.get('dug', '')).removeprefix('minecraft:')
                if dug in ORE_BLOCKS and last_inspected_ore and last_inspected_ore[0] == dug:
                    px, py, pz = last_inspected_ore[1]
                    pos_dict = {'x': px, 'y': py, 'z': pz}
                    ground_turn = (
                        'find_blocks',
                        {'block': dug, 'radius': 16, 'limit': 8},
                        f'Locating exact coordinates of exposed {dug} before mining.',
                        {'blocks': [{'name': dug, 'position': pos_dict}]},
                        'succeeded',
                    )
                    fargs = {'position': pos_dict, 'collect': True}
                    freason = f'Mining located {dug} at [{px}, {py}, {pz}] and collecting drops.'
                    seq += 1
                    samples.append(_build_masked_multiturn_sample(
                        system_prompt, 'mine_iron', [*prior_history[-1:], ground_turn],
                        [(last_obs, 'dig_block', fargs, freason, {'dug': dug, 'position': pos_dict})],
                        {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'dig_block'},
                    ))
                    push_prior('dig_block', fargs, freason, {'dug': dug, 'position': pos_dict})
                    last_inspected_ore = None
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}
                    _ri = int(res['inventory'].get('raw_iron', 0)) + int(res['inventory'].get('iron_ingot', 0))
                    if _ri >= 3 and int(res['inventory'].get('iron_pickaxe', 0)) == 0:
                        thinking_obs_pool.append((dict(last_obs), world_tag))

            elif tool == 'smelt' and isinstance(res, dict) and 'smelt' in allowed_tools and last_furnace_pos and last_furnace_turn:
                raw_cnt = int(inv_now.get('raw_iron', 0))
                fuel = next((f for f in FUEL_ORDER if int(inv_now.get(f, 0)) > 0), None)
                if raw_cnt > 0 and fuel:
                    batch = min(8, raw_cnt)
                    fuel_cnt = 1 if fuel in ('coal', 'charcoal') else min(int(inv_now.get(fuel, 1)), batch)
                    fargs = {
                        'item': 'raw_iron', 'fuel': fuel, 'count': batch,
                        'furnace_position': dict(last_furnace_pos), 'fuel_count': fuel_cnt,
                    }
                    freason = f'Smelting {batch} raw_iron with {fuel} at furnace {last_furnace_pos} to produce iron_ingot.'
                    seq += 1
                    samples.append(_build_masked_multiturn_sample(
                        system_prompt, 'smelt_iron', [*prior_history[-1:], last_furnace_turn],
                        [(last_obs, 'smelt', fargs, freason, {'output': 'iron_ingot', 'produced': batch})],
                        {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'smelt'},
                    ))
                    push_prior('smelt', fargs, freason, {'output': 'iron_ingot', 'produced': batch})
                if isinstance(res.get('inventory'), dict):
                    last_obs = {**last_obs, 'inventory': dict(res['inventory'])}
                    _ri = int(res['inventory'].get('raw_iron', 0)) + int(res['inventory'].get('iron_ingot', 0))
                    if _ri >= 3 and int(res['inventory'].get('iron_pickaxe', 0)) == 0:
                        thinking_obs_pool.append((dict(last_obs), world_tag))

            elif tool == 'equip' and isinstance(res, dict) and 'equip' in allowed_tools:
                held = res.get('held')
                iname = held.get('name') if isinstance(held, dict) else (held if isinstance(held, str) else '')
                if iname in ('wooden_pickaxe', 'stone_pickaxe', 'iron_pickaxe') and int(inv_now.get(iname, 0)) >= 1:
                    fargs = {'item': iname, 'slot': 'hand'}
                    freason = f'Equipping {iname} in hand before mining.'
                    phase = 'mine_iron' if iname != 'wooden_pickaxe' else 'stone'
                    seq += 1
                    samples.append(_build_masked_multiturn_sample(
                        system_prompt, phase, list(prior_history),
                        [(last_obs, 'equip', fargs, freason, {'held': iname})],
                        {'source': 'v8_routeB_masked', 'world': world_tag, 'seq': seq, 'tool': 'equip'},
                    ))
                    push_prior('equip', fargs, freason, {'held': iname})
                    last_obs = {**last_obs, 'held_item': iname}

    return samples, thinking_obs_pool


def build_clean_v8_thinking_dataset(
    thinking_obs_pool: list[tuple[dict, str]],
    out_dir: Path,
    *,
    max_per_phase: int = 130,
    seed: int = 20261124,
) -> dict:
    """Build 100% pure 4-phase linear Thinking SFT directly from real v8 iron_pickaxe world observations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    build_thinking_tools_bundle(out_dir / 'tools_bundle.json')
    system_prompt = (ROOT / 'configs/harness/prompts/native-v1/thinking.txt').read_text().strip()

    by_phase: dict[str, list[dict]] = {'wood': [], 'stone': [], 'mine_iron': [], 'smelt_iron': []}
    seen = set()

    for idx, (obs, wtag) in enumerate(thinking_obs_pool):
        inv = obs.get('inventory') if isinstance(obs.get('inventory'), dict) else {}
        if int(inv.get('iron_pickaxe', 0)) > 0:
            continue
        has_wood_pick = int(inv.get('wooden_pickaxe', 0)) > 0
        has_stone_pick = int(inv.get('stone_pickaxe', 0)) > 0
        has_furnace = int(inv.get('furnace', 0)) > 0
        raw_iron = int(inv.get('raw_iron', 0))
        iron_ingot = int(inv.get('iron_ingot', 0))
        coal = int(inv.get('coal', 0)) + int(inv.get('charcoal', 0))
        nb = set((obs.get('nearby_blocks') or {}).get('names') or [])
        pos = obs.get('pos') or [0, 64, 0]
        y = int(round(float(pos[1]))) if len(pos) >= 2 else 64

        if not has_wood_pick and not has_stone_pick:
            phase = 'wood'
            local_log = next((l for l in LOG_TYPES if l in nb), 'oak_log')
            payload = {
                'overall_goal': 'Survive in this natural world and progress cleanly through wood, stone, and iron_pickaxe.',
                'subgoal': f'Collect local wood logs ({local_log}), craft planks, crafting_table, sticks, and wooden_pickaxe.',
                'dimension': 'overworld',
                'success_conditions': [{'kind': 'item', 'item': 'wooden_pickaxe', 'count': 1}],
                'return_conditions': ['wooden_pickaxe crafted and held in inventory', 'Blocked after 2 failed attempts'],
                'next_action': f'Use collect_blocks for {local_log}, craft planks/crafting_table/stick, place_nearby(crafting_table), craft wooden_pickaxe, then switch_mode(thinking).',
                'fallback': 'Return to thinking mode via switch_mode(mode="thinking", payload=null) if blocked.',
                'budget': {'max_decisions': 24, 'max_seconds': 180},
            }
            reason = 'No usable pickaxe yet; delegating wood gathering and wooden_pickaxe crafting directly.'
        elif not has_stone_pick or not has_furnace:
            phase = 'stone'
            payload = {
                'overall_goal': 'Survive in this natural world and progress cleanly through wood, stone, and iron_pickaxe.',
                'subgoal': 'Equip wooden_pickaxe, mine cobblestone from stone (or dig_staircase 4 steps if none exposed), and craft stone_pickaxe and furnace.',
                'dimension': 'overworld',
                'success_conditions': [
                    {'kind': 'item', 'item': 'stone_pickaxe', 'count': 1},
                    {'kind': 'item', 'item': 'furnace', 'count': 1},
                ],
                'return_conditions': ['Both stone_pickaxe and furnace are in inventory', 'Blocked after 2 failed attempts'],
                'next_action': 'Equip wooden_pickaxe, collect_blocks(stone) or dig_staircase(steps=4) to expose stone, craft stone_pickaxe and furnace at crafting_table, then switch_mode(thinking).',
                'fallback': 'Return to thinking mode via switch_mode(mode="thinking", payload=null) if blocked.',
                'budget': {'max_decisions': 24, 'max_seconds': 180},
            }
            reason = 'Have wooden_pickaxe; immediately advancing to cobblestone mining, stone_pickaxe, and furnace without detours.'
        elif (raw_iron + iron_ingot) < 3:
            phase = 'mine_iron'
            payload = {
                'overall_goal': 'Survive in this natural world and progress cleanly through wood, stone, and iron_pickaxe.',
                'subgoal': f'Equip stone_pickaxe, descend from Y={y} toward Y=16 via dig_staircase, branch-mine with dig_tunnel, and collect at least 3 raw_iron and coal.',
                'dimension': 'overworld',
                'success_conditions': [{'kind': 'item', 'item': 'raw_iron', 'count': 3}],
                'return_conditions': ['At least 3 raw_iron collected', 'Blocked or hazard requires replanning'],
                'next_action': 'Equip stone_pickaxe; if Y>20 use dig_staircase toward Y=16; at Y<=20 use dig_tunnel and find_blocks/collect_blocks for iron_ore and coal_ore.',
                'fallback': 'Return to thinking mode via switch_mode(mode="thinking", payload=null) if blocked.',
                'budget': {'max_decisions': 28, 'max_seconds': 240},
            }
            reason = f'Have stone_pickaxe and furnace at Y={y} with {raw_iron} raw_iron; descending via dig_staircase/dig_tunnel to mine iron_ore and coal.'
        else:
            phase = 'smelt_iron'
            payload = {
                'overall_goal': 'Survive in this natural world and progress cleanly through wood, stone, and iron_pickaxe.',
                'subgoal': 'Place furnace and crafting_table, smelt raw_iron into at least 3 iron_ingot, and craft iron_pickaxe.',
                'dimension': 'overworld',
                'success_conditions': [{'kind': 'item', 'item': 'iron_pickaxe', 'count': 1}],
                'return_conditions': ['iron_pickaxe crafted and in inventory', 'Missing fuel or blocked'],
                'next_action': 'place_nearby(furnace), smelt raw_iron using coal or planks at the returned furnace_position, place_nearby(crafting_table), and craft iron_pickaxe.',
                'fallback': 'Return to thinking mode via switch_mode(mode="thinking", payload=null) if blocked.',
                'budget': {'max_decisions': 24, 'max_seconds': 200},
            }
            reason = f'Have {raw_iron} raw_iron and {iron_ingot} iron_ingot (coal={coal}); delegating smelting and iron_pickaxe crafting.'

        dk = (phase, round(float(pos[0]) / 4), y // 3, round(float(pos[2]) / 4), raw_iron, iron_ingot, int(has_stone_pick), int(has_furnace))
        if dk in seen:
            continue
        seen.add(dk)

        entry = json.dumps({
            'kind': 'mode_entry',
            'from': 'task' if phase != 'wood' else None,
            'to': 'thinking',
            'payload': 'Survive in this natural world and progress cleanly through wood, stone, and iron_pickaxe.'
            if phase == 'wood' else json.dumps({'kind': 'task_return', 'condition_state': 'satisfied'}, separators=(',', ':')),
        }, ensure_ascii=False, separators=(',', ':'))
        obs_msg = json.dumps(_clean_obs_for_sft(obs), ensure_ascii=False, separators=(',', ':'))
        row = {
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': entry},
                {'role': 'user', 'content': obs_msg},
                {
                    'role': 'assistant',
                    'content': reason,
                    'tool_calls': [{
                        'id': f'call_th_{abs(hash((phase, wtag, idx))) % 10**10}',
                        'type': 'function',
                        'function': {'name': 'switch_mode', 'arguments': {'mode': 'task', 'payload': payload}},
                    }],
                },
            ],
            'meta': {'source': 'v8_clean_thinking', 'phase': phase, 'world': wtag},
        }
        if sum(len(str(m.get('content') or '')) for m in row['messages']) <= MAX_SAMPLE_CHARS:
            by_phase[phase].append(row)

    rng = random.Random(seed)
    balanced = []
    for ph, items in sorted(by_phase.items()):
        rng.shuffle(items)
        balanced.extend(items[:max_per_phase])
    rng.shuffle(balanced)
    n_valid = max(50, int(len(balanced) * 0.14))
    valid, train = balanced[:n_valid], balanced[n_valid:]

    (out_dir / 'train.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in train) + '\n')
    (out_dir / 'valid.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in valid) + '\n')
    summary = {
        'out_dir': str(out_dir),
        'train_samples': len(train),
        'valid_samples': len(valid),
        'phase_counts_train': dict(Counter(r['meta']['phase'] for r in train)),
        'phase_counts_raw': {k: len(v) for k, v in by_phase.items()},
    }
    (out_dir / 'dataset_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Build Route B masked Task + clean v8 Thinking datasets.')
    parser.add_argument('--task-out', type=Path, default=ROOT / 'datasets/native_task_routeB_masked_20261124')
    parser.add_argument('--thinking-out', type=Path, default=ROOT / 'datasets/native_thinking_routeB_v8clean_20261124')
    parser.add_argument('--max-per-tool', type=int, default=140)
    args = parser.parse_args()

    v8_roots = [
        ROOT / 'runs/iron-ppo-v6-hybrid-restore-20261122/work/runs/iron',
        ROOT / 'runs/iron-ppo-v7-anti-relapse-20261122/work/runs/iron',
        ROOT / 'runs/iron-ppo-v8-zero-relapse-20261123/work/runs/iron',
        ROOT / 'runs/routeB-native-masked-20261124/v8-teacher-1321-4seed',
    ]

    task_out = args.task_out.resolve()
    task_out.mkdir(parents=True, exist_ok=True)
    allowed_tools = build_native_tools_bundle(task_out / 'tools_bundle.json')
    system_prompt = (ROOT / 'configs/harness/prompts/native-v1/task.txt').read_text().strip()

    raw_task, thinking_obs_pool = extract_v8_masked_task_samples(v8_roots, system_prompt, allowed_tools)

    # Add focused stone/underground error-recovery turns (with earlier failed turn masked -100!)
    rec_all = build_recovery_samples(v8_roots, system_prompt, allowed_tools, seed=20261124)
    rec_focus_cats = {
        'no_iron_dig_staircase', 'no_iron_dig_tunnel', 'miss_cobble_to_stone',
        'miss_tool_to_stick', 'need_table_place', 'drops_recover', 'double_fail_stoploss',
    }
    rec_selected = []
    for r in rec_all:
        if r.get('meta', {}).get('recovery') in rec_focus_cats:
            # Explicit train_turn_indices = ONLY the final recovery assistant turn (mask out failed prior turn!)
            r['train_turn_indices'] = [len(r['messages']) - 1]
            rec_selected.append(r)

    # Strict clean, schema validate, zero macro skill_ leaks, dedup
    kept = []
    seen = set()
    dropped = Counter()
    for s in [*raw_task, *rec_selected]:
        msgs = s['messages']
        if sum(len(str(m.get('content') or '')) for m in msgs) > MAX_SAMPLE_CHARS:
            dropped['too_long'] += 1
            continue
        if any(re.search(r'skill_(?!refs\b)', json.dumps(m)) for m in msgs):
            dropped['skill_leak'] += 1
            continue
        t_idxs = s.get('train_turn_indices') or [len(msgs) - 1]
        ok = True
        last_fn = None
        last_args = None
        for ti in t_idxs:
            tcs = msgs[ti].get('tool_calls') or []
            if len(tcs) != 1:
                ok = False
                break
            fn = (tcs[0].get('function') or {}).get('name', '')
            fargs = (tcs[0].get('function') or {}).get('arguments')
            if fn not in allowed_tools or not isinstance(fargs, dict):
                ok = False
                break
            if fn in ALL_GAME_SCHEMAS:
                try:
                    validate(ALL_GAME_SCHEMAS[fn], fargs)
                except Exception:
                    dropped['schema_err'] += 1
                    ok = False
                    break
            if fn == 'collect_blocks' and fargs.get('block') in JUNK_COLLECT_BLOCKS:
                dropped['junk_block'] += 1
                ok = False
                break
            if fn == 'craft' and fargs.get('item') in JUNK_CRAFT_ITEMS:
                dropped['junk_craft'] += 1
                ok = False
                break
            last_fn, last_args = fn, fargs
        if not ok or last_fn is None:
            continue
        obs_key = str(msgs[-2].get('content', ''))[:200]
        dk = (last_fn, json.dumps(last_args, sort_keys=True), obs_key)
        if dk in seen:
            dropped['dup'] += 1
            continue
        seen.add(dk)
        kept.append({**s, 'meta': {**(s.get('meta') or {}), 'tool': last_fn}})

    # Balance with dedicated priority on dig_staircase & dig_tunnel
    rng = random.Random(20261124)
    by_tool: dict[str, list[dict]] = {}
    for s in kept:
        by_tool.setdefault(s['meta']['tool'], []).append(s)

    balanced = []
    for t, items in sorted(by_tool.items()):
        rng.shuffle(items)
        if t in ('dig_staircase', 'dig_tunnel'):
            cap = int(args.max_per_tool * 1.4)  # Extra focus on teammate's dig_staircase & dig_tunnel!
        elif t == 'switch_mode':
            cap = min(80, args.max_per_tool)
        else:
            cap = args.max_per_tool
        balanced.extend(items[:cap])
    rng.shuffle(balanced)
    n_valid = max(80, int(len(balanced) * 0.12))
    task_valid, task_train = balanced[:n_valid], balanced[n_valid:]

    (task_out / 'train.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in task_train) + '\n')
    (task_out / 'valid.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in task_valid) + '\n')

    task_summary = {
        'out_dir': str(task_out),
        'train_samples': len(task_train),
        'valid_samples': len(task_valid),
        'dropped': dict(dropped),
        'train_tool_counts': dict(Counter(r['meta']['tool'] for r in task_train).most_common()),
        'train_source_counts': dict(Counter(r['meta']['source'] for r in task_train).most_common()),
        'avg_prior_masked_turns': round(
            sum(sum(1 for i, m in enumerate(r['messages']) if m['role'] == 'assistant' and i not in r['train_turn_indices']) for r in task_train)
            / max(1, len(task_train)),
            2,
        ),
    }
    (task_out / 'dataset_summary.json').write_text(json.dumps(task_summary, indent=2) + '\n')

    thinking_summary = build_clean_v8_thinking_dataset(thinking_obs_pool, args.thinking_out.resolve())
    print('=== ROUTE B MASKED TASK SUMMARY ===')
    print(json.dumps(task_summary, indent=2))
    print('=== ROUTE B CLEAN V8 THINKING SUMMARY ===')
    print(json.dumps(thinking_summary, indent=2))


if __name__ == '__main__':
    main()

