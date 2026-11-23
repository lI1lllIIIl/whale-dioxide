"""Generate grounded multi-turn Error-Recovery SFT samples for Pure-Native Task 9B.

Uses real observations from non-blind teacher worlds and exact mc-agent-api error payloads
so the model learns to recover immediately from every top live failure mode instead of
retrying the same failing call in a loop:
  - craft(need_crafting_table) -> place_nearby(crafting_table) or craft(crafting_table)
  - craft(missing_ingredients) -> craft(planks) / craft(stick) / collect_blocks(log|stone) / query_recipe
  - craft(bad_args: sticks) -> craft(stick)
  - place_nearby(missing_item) -> craft(crafting_table|furnace)
  - collect_blocks(no_candidates) -> switch to biome log in nearby_blocks / dig_staircase / dig_tunnel / find_blocks
  - collect_blocks(insufficient_drops, blocks_dug>0) -> recover_drops
  - dig_block(path_not_found|out_of_reach) -> collect_blocks or dig_tunnel
  - 2x consecutive failures -> stop-loss switch_mode(thinking)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from curriculum import BLIND_SEEDS
from curriculum.distill.build_native_sft import (
    LOG_TYPES,
    PLANK_TYPES,
    _clean_obs_for_sft,
    _phase_contract,
)


def _make_recovery_sample(
    system_prompt: str,
    phase: str,
    obs: dict,
    failed_turns: list[tuple[str, dict, str, dict]],
    recovery_fn: str,
    recovery_args: dict,
    recovery_reason: str,
    meta: dict,
) -> dict:
    user_entry = json.dumps(
        {'kind': 'mode_entry', 'from': 'thinking', 'to': 'task', 'payload': _phase_contract(phase)},
        ensure_ascii=False,
        separators=(',', ':'),
    )
    msgs: list[dict] = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_entry},
    ]
    for idx, (f_fn, f_args, f_reason, f_err) in enumerate(failed_turns):
        cid = f'call_rec_{abs(hash((f_fn, json.dumps(f_args, sort_keys=True), meta.get("tag", ""), idx))) % 10**10}'
        msgs.append({'role': 'user', 'content': '{"kind":"observation","superseded_by_current_state":true}'})
        msgs.append({
            'role': 'assistant',
            'content': f_reason,
            'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': f_fn, 'arguments': f_args}}],
        })
        msgs.append({
            'role': 'tool',
            'tool_call_id': cid,
            'content': json.dumps({'tool': f_fn, 'status': 'failed', 'error': f_err}, ensure_ascii=False, separators=(',', ':')),
        })
    msgs.append({'role': 'user', 'content': json.dumps(_clean_obs_for_sft(obs), ensure_ascii=False, separators=(',', ':'))})
    rcid = f'call_fix_{abs(hash((recovery_fn, json.dumps(recovery_args, sort_keys=True), meta.get("tag", "")))) % 10**10}'
    msgs.append({
        'role': 'assistant',
        'content': recovery_reason,
        'tool_calls': [{'id': rcid, 'type': 'function', 'function': {'name': recovery_fn, 'arguments': recovery_args}}],
    })
    return {'messages': msgs, 'meta': {**meta, 'source': 'recovery_sft', 'tool': recovery_fn}}


def _collect_real_obs_pool(teacher_roots: list[Path], limit: int = 800) -> list[dict]:
    """Sample real non-blind observations across surface & underground stages."""
    pool: list[dict] = []
    for root in teacher_roots:
        if not root.is_dir():
            continue
        for ev_path in sorted(root.rglob('events.jsonl')):
            if 'learning-prefix' in ev_path.parts:
                continue
            wdir = ev_path.parent
            stage_dir = wdir.parent
            wjson = stage_dir / 'worlds.json'
            if wjson.is_file():
                wmap = {w['tag']: w for w in json.loads(wjson.read_text())}
                wspec = wmap.get(wdir.name) or {}
                if wspec.get('seed') is not None and int(wspec['seed']) in BLIND_SEEDS:
                    continue
            step = 0
            for line in ev_path.read_text().splitlines():
                e = json.loads(line)
                if e.get('type') != 'game_tool_result':
                    continue
                d = e.get('data') or {}
                if d.get('tool') == 'observe' and d.get('status') == 'succeeded':
                    res = (d.get('data') or {}).get('result')
                    if isinstance(res, dict) and isinstance(res.get('inventory'), dict) and isinstance(res.get('pos'), list):
                        step += 1
                        if step % 6 == 1:
                            pool.append(res)
                            if len(pool) >= limit:
                                return pool
    return pool


def build_recovery_samples(
    teacher_roots: list[Path],
    system_prompt: str,
    allowed_tools: set[str],
    *,
    seed: int = 20261123,
) -> list[dict]:
    rng = random.Random(seed)
    obs_pool = _collect_real_obs_pool(teacher_roots, limit=900)
    rng.shuffle(obs_pool)
    out: list[dict] = []
    counts: dict[str, int] = {}

    def add(cat: str, cap: int, sample: dict) -> None:
        if counts.get(cat, 0) >= cap:
            return
        counts[cat] = counts.get(cat, 0) + 1
        out.append(sample)

    for idx, obs in enumerate(obs_pool):
        inv = dict(obs.get('inventory') or {})
        pos = obs.get('pos') or [0, 64, 0]
        y = float(pos[1]) if len(pos) >= 2 else 64.0
        nb_names = set((obs.get('nearby_blocks') or {}).get('names') or [])
        log_in_inv = next((l for l in LOG_TYPES if int(inv.get(l, 0)) > 0), None)
        plank_in_inv = next((p for p in PLANK_TYPES if int(inv.get(p, 0)) > 0), None)
        total_planks = sum(int(inv.get(p, 0)) for p in PLANK_TYPES)
        sticks = int(inv.get('stick', 0))
        cobble = int(inv.get('cobblestone', 0))
        raw_iron = int(inv.get('raw_iron', 0))
        iron_ingot = int(inv.get('iron_ingot', 0))

        # 1. craft(stick) failed missing_ingredients (0 planks, has logs) -> craft(<log>_planks)
        if total_planks < 2 and log_in_inv and 'craft' in allowed_tools:
            plank_name = log_in_inv.replace('_log', '_planks')
            add('miss_stick_to_planks', 28, _make_recovery_sample(
                system_prompt, 'wood', obs,
                [('craft', {'item': 'stick', 'count': 4}, 'Crafting sticks.', {
                    'code': 'missing_ingredients', 'message': 'could not craft stick: server placed no result',
                    'details': {'example_recipe_needs': {'oak_planks': 2}, 'inventory': inv},
                })],
                'craft', {'item': plank_name, 'count': 4},
                f'craft(stick) failed because I lack planks; converting {log_in_inv} into {plank_name} first.',
                {'tag': f'r1_{idx}', 'recovery': 'miss_stick_to_planks'},
            ))

        # 2. craft(stick) failed missing_ingredients (0 planks, 0 logs) -> collect local log or oak_log
        if total_planks < 2 and not log_in_inv and 'collect_blocks' in allowed_tools:
            local_log = next((l for l in LOG_TYPES if l in nb_names), 'oak_log')
            add('miss_stick_to_log', 22, _make_recovery_sample(
                system_prompt, 'wood', obs,
                [('craft', {'item': 'stick', 'count': 4}, 'Crafting sticks.', {
                    'code': 'missing_ingredients', 'message': 'could not craft stick: server placed no result',
                    'details': {'example_recipe_needs': {'oak_planks': 2}, 'inventory': inv},
                })],
                'collect_blocks', {'block': local_log, 'count': 3, 'radius': 32},
                f'I have neither planks nor logs to craft sticks; gathering {local_log} instead of retrying craft.',
                {'tag': f'r2_{idx}', 'recovery': 'miss_stick_to_log'},
            ))

        # 3. craft(tool) failed need_crafting_table -> place_nearby(crafting_table) when table in inv
        if int(inv.get('crafting_table', 0)) >= 1 and 'place_nearby' in allowed_tools:
            target_tool = 'stone_pickaxe' if cobble >= 3 else 'wooden_pickaxe'
            add('need_table_place', 28, _make_recovery_sample(
                system_prompt, 'stone' if cobble >= 3 else 'wood', obs,
                [('craft', {'item': target_tool, 'count': 1}, f'Crafting {target_tool}.', {
                    'code': 'need_crafting_table', 'message': f'{target_tool} needs a crafting table within 32 blocks', 'details': {},
                })],
                'place_nearby', {'item': 'crafting_table'},
                f'craft({target_tool}) needs a placed crafting table; placing crafting_table from inventory first.',
                {'tag': f'r3_{idx}', 'recovery': 'need_table_place'},
            ))

        # 4. craft(tool) or place_nearby(crafting_table) failed with no table in inv, planks>=4 -> craft(crafting_table)
        if int(inv.get('crafting_table', 0)) == 0 and total_planks >= 4 and 'craft' in allowed_tools:
            add('need_table_craft', 24, _make_recovery_sample(
                system_prompt, 'wood', obs,
                [('place_nearby', {'item': 'crafting_table'}, 'Placing crafting_table nearby.', {
                    'code': 'missing_item', 'message': 'no crafting_table in inventory', 'details': {'inventory': inv},
                })],
                'craft', {'item': 'crafting_table', 'count': 1},
                'No crafting_table in inventory yet; crafting crafting_table from 4 planks before placing it.',
                {'tag': f'r4_{idx}', 'recovery': 'need_table_craft'},
            ))

        # 5. craft(stone_pickaxe / iron_pickaxe) failed missing_ingredients (missing sticks, has planks>=2) -> craft(stick)
        if sticks < 2 and total_planks >= 2 and (cobble >= 3 or iron_ingot >= 3) and 'craft' in allowed_tools:
            target_tool = 'iron_pickaxe' if iron_ingot >= 3 else 'stone_pickaxe'
            add('miss_tool_to_stick', 24, _make_recovery_sample(
                system_prompt, 'smelt_iron' if iron_ingot >= 3 else 'stone', obs,
                [('craft', {'item': target_tool, 'count': 1}, f'Crafting {target_tool}.', {
                    'code': 'missing_ingredients', 'message': f'could not craft {target_tool}: server placed no result',
                    'details': {'inventory': inv},
                })],
                'craft', {'item': 'stick', 'count': 4},
                f'craft({target_tool}) failed due to insufficient sticks; crafting 4 sticks from planks first.',
                {'tag': f'r5_{idx}', 'recovery': 'miss_tool_to_stick'},
            ))

        # 6. craft(stone_pickaxe / furnace) failed missing_ingredients (cobble < 8) -> collect_blocks(stone)
        if cobble < 8 and int(inv.get('wooden_pickaxe', 0)) + int(inv.get('stone_pickaxe', 0)) >= 1 and 'collect_blocks' in allowed_tools:
            target_item = 'furnace' if cobble < 8 else 'stone_pickaxe'
            add('miss_cobble_to_stone', 22, _make_recovery_sample(
                system_prompt, 'stone', obs,
                [('craft', {'item': target_item, 'count': 1}, f'Crafting {target_item}.', {
                    'code': 'missing_ingredients', 'message': f'could not craft {target_item}: server placed no result',
                    'details': {'inventory': inv},
                })],
                'collect_blocks', {'block': 'stone', 'count': max(3, 8 - cobble), 'radius': 24},
                f'Not enough cobblestone ({cobble}) for {target_item}; mining stone with pickaxe first.',
                {'tag': f'r6_{idx}', 'recovery': 'miss_cobble_to_stone'},
            ))

        # 7. craft(bad_args: sticks) -> craft(stick)
        if total_planks >= 2 and 'craft' in allowed_tools:
            add('bad_item_name_stick', 12, _make_recovery_sample(
                system_prompt, 'wood', obs,
                [('craft', {'item': 'sticks', 'count': 4}, 'Crafting sticks.', {
                    'code': 'bad_args', 'message': 'unknown item sticks', 'details': {},
                })],
                'craft', {'item': 'stick', 'count': 4},
                'Registry name is singular stick (not sticks); calling craft(item="stick", count=4).',
                {'tag': f'r7_{idx}', 'recovery': 'bad_item_name_stick'},
            ))

        # 8. craft failed with uncertain shortfall -> query_recipe(item)
        if 'query_recipe' in allowed_tools and (cobble >= 2 or raw_iron >= 2):
            q_item = 'iron_pickaxe' if raw_iron >= 2 else 'furnace'
            add('fail_to_query_recipe', 18, _make_recovery_sample(
                system_prompt, 'smelt_iron' if q_item == 'iron_pickaxe' else 'stone', obs,
                [('craft', {'item': q_item, 'count': 1}, f'Attempting to craft {q_item}.', {
                    'code': 'missing_ingredients', 'message': f'could not craft {q_item}: server placed no result',
                    'details': {'inventory': inv},
                })],
                'query_recipe', {'item': q_item, 'count': 1},
                f'Checking exact recipe and missing ingredients for {q_item} via query_recipe before retrying.',
                {'tag': f'r8_{idx}', 'recovery': 'fail_to_query_recipe'},
            ))

        # 9. collect_blocks(oak_log) no_candidates when another log type is in nearby_blocks -> switch log type!
        other_log = next((l for l in LOG_TYPES if l != 'oak_log' and l in nb_names), None)
        if other_log and 'collect_blocks' in allowed_tools:
            add('wrong_biome_log', 24, _make_recovery_sample(
                system_prompt, 'wood', obs,
                [('collect_blocks', {'block': 'oak_log', 'count': 4, 'radius': 32}, 'Collecting oak_log.', {
                    'code': 'no_candidates', 'message': 'No exposed candidates found for this registry block name in the search radius',
                    'details': {'gained': {}, 'blocks_dug': 0},
                })],
                'collect_blocks', {'block': other_log, 'count': 4, 'radius': 32},
                f'No oak_log nearby, but nearby_blocks shows {other_log}; collecting {other_log} instead.',
                {'tag': f'r9_{idx}', 'recovery': 'wrong_biome_log'},
            ))

        # 10. collect_blocks(iron_ore) no_candidates: y > 22 -> dig_staircase; y <= 22 -> dig_tunnel
        if int(inv.get('stone_pickaxe', 0)) >= 1 and 'dig_staircase' in allowed_tools and 'dig_tunnel' in allowed_tools:
            heading = rng.choice(['north', 'south', 'east', 'west'])
            if y > 24.0:
                add('no_iron_dig_staircase', 24, _make_recovery_sample(
                    system_prompt, 'mine_iron', obs,
                    [('collect_blocks', {'block': 'iron_ore', 'count': 3, 'radius': 32}, 'Looking for exposed iron_ore.', {
                        'code': 'no_candidates', 'message': 'No exposed candidates found for this registry block name in the search radius',
                        'details': {'gained': {}, 'blocks_dug': 0},
                    })],
                    'dig_staircase', {'direction': heading, 'steps': 5},
                    f'No exposed iron_ore at Y={int(y)}; descending via a 5-step {heading} staircase toward iron level Y=16.',
                    {'tag': f'r10a_{idx}', 'recovery': 'no_iron_dig_staircase'},
                ))
            elif y <= 22.0:
                add('no_iron_dig_tunnel', 24, _make_recovery_sample(
                    system_prompt, 'mine_iron', obs,
                    [('collect_blocks', {'block': 'iron_ore', 'count': 3, 'radius': 32}, 'Mining nearby iron_ore.', {
                        'code': 'no_candidates', 'message': 'No exposed candidates found for this registry block name in the search radius',
                        'details': {'gained': {}, 'blocks_dug': 0},
                    })],
                    'dig_tunnel', {'direction': heading, 'steps': 4},
                    f'No exposed iron_ore in current gallery at Y={int(y)}; branch-mining {heading} via dig_tunnel to expose new ore.',
                    {'tag': f'r10b_{idx}', 'recovery': 'no_iron_dig_tunnel'},
                ))

        # 11. collect_blocks(insufficient_drops with blocks_dug>=2, gained={}) -> recover_drops
        if 'recover_drops' in allowed_tools and (y < 40 or 'stone' in nb_names):
            add('drops_recover', 18, _make_recovery_sample(
                system_prompt, 'mine_iron' if y < 40 else 'stone', obs,
                [('collect_blocks', {'block': 'iron_ore' if y < 40 else 'stone', 'count': 3, 'radius': 24}, 'Collecting blocks.', {
                    'code': 'insufficient_drops', 'message': 'Candidate budget exhausted before collecting the requested drops',
                    'details': {'gained': {}, 'blocks_dug': 3},
                })],
                'recover_drops', {'timeout': 10000},
                'Blocks were broken but drops were not picked up; calling recover_drops to pick up nearby dropped items.',
                {'tag': f'r11_{idx}', 'recovery': 'drops_recover'},
            ))

        # 12. 2x consecutive failures -> stop-loss switch_mode(thinking)
        if 'switch_mode' in allowed_tools:
            add('double_fail_stoploss', 22, _make_recovery_sample(
                system_prompt, 'mine_iron' if y < 40 else 'wood', obs,
                [
                    ('collect_blocks', {'block': 'iron_ore' if y < 40 else 'oak_log', 'count': 3, 'radius': 32}, 'Trying to collect target blocks.', {
                        'code': 'no_candidates', 'message': 'No exposed candidates found for this registry block name in the search radius', 'details': {},
                    }),
                    ('navigate', {'position': {'x': int(pos[0]) + 12, 'y': int(y), 'z': int(pos[2])}}, 'Moving to search a new area.', {
                        'code': 'path_not_found', 'message': 'No path to the goal!', 'details': {},
                    }),
                ],
                'switch_mode', {'mode': 'thinking', 'payload': None},
                'Two consecutive attempts failed with no_candidates and path_not_found; returning to thinking mode to replan rather than looping.',
                {'tag': f'r12_{idx}', 'recovery': 'double_fail_stoploss'},
            ))

    rng.shuffle(out)
    return out
