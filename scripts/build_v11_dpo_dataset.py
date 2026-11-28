"""Build clean, v11-aligned DPO preference pairs (Thinking & Task) per handoff-1127-dpo.md.

Key guarantees:
1. STRICT zero blind-seed leakage (blocks BLIND_SEEDS 20261120..20261127).
2. Task negatives: explicit non-interrupt tool errors + primitive micro-op relapses + repeated failing skill loops.
3. Thinking negatives: downstream task failure backtracking + all 5 live-state prerequisite violations.
4. DeepSeek API (`~/.dsapi`, NEVER printed/logged!) + strict programmatic validation + deterministic fallback:
   - Task chosen: ONLY CLEAN_SKILLS or switch_mode(thinking, null), 100% schema-validated against v11_tools.json.
   - Thinking chosen: 100% validate_task_handoff(), ZERO TOXIC_SUBSTRINGS, explicit skill_ ref matching live state.
5. Strips _coordinate_frame/annotations/audio/refusal/function_call/reasoning; trims history to system + last 8 msgs.
6. Stratified category cap + strict source_sha256 train/valid split (zero trajectory overlap).
"""
import argparse
import copy
import hashlib
import json
import math
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from curriculum import BLIND_SEEDS
from harness.config import read_config
from harness.task_conditions import validate_task_handoff

ROOT = Path('/workspace/aimc-v9')
TOOLS_PATH = ROOT / 'runs/v11-sft/data/v11_tools.json'
GOAL = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, lava_bucket, shield, iron armor), descend safely to Y=-54, '
    'mine 4 diamonds, and craft and equip diamond_boots.'
)
CLEAN_SKILLS = {
    'skill_gather_wood_and_tools',
    'skill_stone_age',
    'skill_smelt_iron_gear',
    'skill_mine_diamond_boots',
    'skill_safe_camp',
    'skill_escape_and_heal',
    'skill_hunt_food',
}
PRIMITIVE_RELAPSE_TOOLS = {
    'craft', 'place_nearby', 'place_block', 'find_blocks', 'collect_blocks',
    'dig_block', 'dig_staircase', 'dig_tunnel', 'smelt',
}
INFRA_CODES = {'interrupted', 'not_ready', 'wrong_server', 'backend_unavailable', 'timeout', 'not_connected'}
# Only errors observable from live obs BEFORE calling the skill justify rejecting a 1st-attempt skill call.
PRE_OBSERVABLE_TASK_ERRS = {
    'need_iron_pickaxe',
    'need_raw_iron_or_ingots',
    'missing_wooden_pickaxe',
    'underground_no_trees',
    'no_food_animal_in_observation',
    'invalid_arguments',
}
TOXIC_SUBSTRINGS = (
    'shear', '1 diamond', 'diamond_block', 'open-air', 'y=7 ', 'y=7,', '}->', 'clear lungs',
    'enriched veins', 'raw diamond',
)
STRIP_MSG_KEYS = ('refusal', 'annotations', 'audio', 'function_call', 'reasoning')
STRIP_TC_KEYS = ('_coordinate_frame',)


def sha_file(p: Path) -> str:
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def clean_message(msg: dict) -> dict:
    m = {k: copy.deepcopy(v) for k, v in msg.items() if k not in STRIP_MSG_KEYS}
    if m.get('role') == 'assistant':
        m['content'] = ''
        if m.get('tool_calls'):
            cleaned_tcs = []
            for tc in m['tool_calls']:
                tc2 = {k: copy.deepcopy(v) for k, v in tc.items() if k not in STRIP_TC_KEYS}
                fn = dict(tc2.get('function') or {})
                args = fn.get('arguments')
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                fn['arguments'] = args if isinstance(args, dict) else {}
                tc2['function'] = fn
                cleaned_tcs.append(tc2)
            m['tool_calls'] = cleaned_tcs
    return m


def _is_mode_entry_msg(m: dict) -> bool:
    if m.get('role') != 'user':
        return False
    c = m.get('content')
    if not isinstance(c, str) or '"mode_entry"' not in c:
        return False
    try:
        obj = json.loads(c)
        return isinstance(obj, dict) and obj.get('kind') == 'mode_entry'
    except Exception:
        return False


def _is_historical_or_switch_tool(m: dict) -> bool:
    c = str(m.get('content') or '')
    if m.get('role') == 'user' and '"historical_mode_entry"' in c:
        return True
    if m.get('role') == 'tool' and '"tool":"switch_mode"' in c.replace(' ', ''):
        return True
    return False


def trim_history(msgs: list[dict], sys_prompt: str, max_tail: int = 8) -> list[dict]:
    out = [clean_message(m) for m in msgs]
    if out and out[0].get('role') == 'system':
        out[0]['content'] = sys_prompt
    if len(out) <= 1:
        return out
    sys_msg = out[0]
    body = out[1:]
    # Preserve active mode_entry chronologically: AFTER prior-task historical_mode_entry / switch_mode
    # turns, and BEFORE any current-task actions + latest observation.
    mode_entries = [m for m in body if _is_mode_entry_msg(m)]
    active_entry = mode_entries[-1] if mode_entries else None
    rest = [m for m in body if not _is_mode_entry_msg(m)]
    if active_entry is not None and rest:
        split_idx = 0
        for idx, m in enumerate(rest):
            if _is_historical_or_switch_tool(m):
                split_idx = idx + 1
        old_hist = rest[:split_idx]
        cur_turn = rest[split_idx:]
        if not cur_turn:
            cur_turn = [rest[-1]]
            old_hist = rest[:-1]
        budget = max(0, max_tail - 1 - len(cur_turn))
        if len(old_hist) > budget:
            old_hist = old_hist[-budget:] if budget > 0 else []
        while old_hist and old_hist[0].get('role') == 'tool':
            old_hist.pop(0)
        return [sys_msg, *old_hist, active_entry, *cur_turn]
    if len(body) > max_tail:
        body = body[-max_tail:]
    while body and body[0].get('role') == 'tool':
        body.pop(0)
    return [sys_msg, *body]


def last_obs_state(msgs: list[dict]) -> dict | None:
    for m in reversed(msgs):
        c = m.get('content')
        if isinstance(c, str) and '"observation"' in c and '"state"' in c:
            try:
                obj = json.loads(c)
                if isinstance(obj, dict) and obj.get('kind') == 'observation' and isinstance(obj.get('state'), dict):
                    return obj['state']
            except Exception:
                pass
    return None


def nearby_hostile_count(obs: dict, max_dist: float = 16.0) -> int:
    ne = obs.get('nearby_entities')
    cnt = 0
    if isinstance(ne, list):
        for e in ne:
            if isinstance(e, dict) and e.get('type') == 'hostile' and float(e.get('dist', 99)) <= max_dist:
                cnt += 1
    elif isinstance(ne, dict):
        for sec in (ne.get('sectors') or {}).values():
            if not isinstance(sec, dict):
                continue
            for info in sec.values():
                if isinstance(info, dict) and info.get('type') == 'hostile':
                    for ent in info.get('nearest') or []:
                        if float(ent.get('dist', 99)) <= max_dist:
                            cnt += 1
    return cnt


def make_thinking_contract(subgoal: str, success_conditions, confirmed_facts: list[str], next_action: str, max_dec=6, max_sec=120):
    c = {
        'overall_goal': GOAL,
        'subgoal': subgoal,
        'dimension': 'overworld',
        'success_conditions': success_conditions,
        'return_conditions': [
            'Verified success_conditions satisfied in observation',
            'Blocked, missing prerequisite, or immediate survival hazard requires replanning',
        ],
        'confirmed_facts': confirmed_facts,
        'next_action': next_action,
        'fallback': "Return to thinking mode with switch_mode(mode='thinking', payload=null) if blocked or missing prerequisites.",
        'budget': {'max_decisions': max_dec, 'max_seconds': max_sec},
    }
    validate_task_handoff(copy.deepcopy(c), dimension='overworld')
    return c


def deterministic_thinking_chosen(obs: dict) -> dict:
    inv = obs.get('inventory') or {}
    pos = obs.get('position') or {}
    y = int(round(float(pos.get('y', 64))))
    hp = float(obs.get('health', 20))
    food = int(obs.get('food', 20))
    is_day = bool(obs.get('is_day', True))
    armor_pts = int(obs.get('armor_points', 0))
    hostiles = nearby_hostile_count(obs, 16.0)
    iron_picks = int(inv.get('iron_pickaxe', 0)) + int(inv.get('diamond_pickaxe', 0))
    stone_picks = int(inv.get('stone_pickaxe', 0))
    wood_picks = int(inv.get('wooden_pickaxe', 0))
    raw_iron = int(inv.get('raw_iron', 0))
    ingots = int(inv.get('iron_ingot', 0))
    diamonds = int(inv.get('diamond', 0))

    if hp <= 11 or (not is_day and y >= 56 and armor_pts == 0 and hostiles > 0):
        c = make_thinking_contract(
            'Escape immediate nighttime/hostile threat and stabilize safely via skill_escape_and_heal before progressing',
            None,
            [f'health={hp:.0f}, food={food}, is_day={is_day}, y={y}, armor_points={armor_pts}', f'hostiles_within_16m={hostiles}'],
            'Call skill_escape_and_heal(min_safe_distance=16) directly on Turn 1.',
        )
    elif iron_picks >= 1:
        if diamonds >= 4:
            sub = 'Craft and equip diamond_boots from our 4 diamonds via skill_mine_diamond_boots'
            facts = [f'y={y}, iron_pickaxe={iron_picks}, diamond={diamonds} (>= 4)', 'ready to craft and equip diamond_boots']
        elif diamonds > 0:
            sub = f'Keep mining at Y=-54 via skill_mine_diamond_boots until we have 4 diamonds (currently only {diamonds}, cannot craft diamond_boots yet)'
            facts = [f'y={y}, iron_pickaxe={iron_picks}, diamond={diamonds} (< 4)', 'need 4 total diamonds before crafting diamond_boots']
        else:
            sub = 'Descend safely to Y=-54 and fishbone-mine 4 diamonds via skill_mine_diamond_boots to craft and equip diamond_boots'
            facts = [f'y={y}, iron_pickaxe={iron_picks}, diamond=0', 'ready for safe deep diamond mining']
        c = make_thinking_contract(
            sub, [{'kind': 'item', 'item': 'diamond_boots', 'count': 1}], facts,
            'Call skill_mine_diamond_boots(target_y=-54, max_segments=36) directly on Turn 1.', max_dec=8, max_sec=180,
        )
    elif stone_picks >= 1 or (raw_iron + ingots >= 3) or y < 48:
        c = make_thinking_contract(
            'Mine iron ore, smelt iron ingots, and craft iron_pickaxe (2x), shield, bucket, and iron armor via skill_smelt_iron_gear',
            [{'kind': 'item', 'item': 'iron_pickaxe', 'count': 1}],
            [f'y={y}, stone_pickaxe={stone_picks}, raw_iron={raw_iron}, iron_ingot={ingots}', '0 iron_pickaxe in live inventory (must obtain iron_pickaxe BEFORE Y=-54)'],
            'Call skill_smelt_iron_gear(target_ingots=12) directly on Turn 1.',
        )
    elif wood_picks >= 1:
        c = make_thinking_contract(
            'Advance to stone age via skill_stone_age: mine cobblestone and craft stone_pickaxe, furnace, and stone tools',
            [{'kind': 'item', 'item': 'stone_pickaxe', 'count': 1}],
            [f'y={y}, wooden_pickaxe={wood_picks}, stone_pickaxe=0', 'ready to craft stone_pickaxe and furnace'],
            'Call skill_stone_age(target_cobblestone=16) directly on Turn 1.',
        )
    elif not is_day and y >= 56 and armor_pts == 0:
        c = make_thinking_contract(
            'Stabilize safely on surface at night via skill_safe_camp before venturing out unarmed',
            None,
            [f'health={hp:.0f}, food={food}, is_day=False, y={y}, armor_points=0', 'live inventory has no pickaxe at night'],
            'Call skill_safe_camp() directly on Turn 1.',
        )
    else:
        c = make_thinking_contract(
            'Gather wood logs and craft crafting_table and wooden_pickaxe via skill_gather_wood_and_tools',
            [{'kind': 'item', 'item': 'wooden_pickaxe', 'count': 1}],
            [f'health={hp:.0f}, food={food}, is_day={is_day}, y={y}', 'live inventory has 0 pickaxe (must rebuild from wood)'],
            'Call skill_gather_wood_and_tools(target_logs=6) directly on Turn 1.',
        )
    return {
        'role': 'assistant', 'content': '',
        'tool_calls': [{'id': 'call_dpo_th', 'type': 'function', 'function': {
            'name': 'switch_mode',
            'arguments': {'mode': 'task', 'payload': json.dumps(c, ensure_ascii=False)},
        }}],
    }


def _phase_skill_for_obs(obs: dict, err_code: str | None = None) -> tuple[str, dict]:
    hp = float(obs.get('health', 20))
    hostiles = nearby_hostile_count(obs, 10.0)
    is_day = bool(obs.get('is_day', True))
    armor_pts = int(obs.get('armor_points', 0))
    inv = obs.get('inventory') or {}
    y = float((obs.get('position') or {}).get('y', 64))
    if hp <= 11 or (hostiles > 0 and err_code in ('hostile_or_low_health', 'night_hostile_danger')):
        return 'skill_escape_and_heal', {'min_safe_distance': 16}
    if not is_day and y >= 56 and armor_pts == 0 and hostiles > 0:
        return 'skill_safe_camp', {}
    iron_picks = int(inv.get('iron_pickaxe', 0)) + int(inv.get('diamond_pickaxe', 0))
    stone_picks = int(inv.get('stone_pickaxe', 0))
    wood_picks = int(inv.get('wooden_pickaxe', 0))
    if iron_picks >= 1:
        return 'skill_mine_diamond_boots', {'target_y': -54, 'max_segments': 36}
    if stone_picks >= 1 or int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0)) >= 3 or y < 48:
        return 'skill_smelt_iron_gear', {'target_ingots': 12}
    if wood_picks >= 1:
        return 'skill_stone_age', {'target_cobblestone': 16}
    if y >= 48:
        return 'skill_gather_wood_and_tools', {'target_logs': 6}
    return 'switch_mode', {'mode': 'thinking', 'payload': None}


def deterministic_task_chosen(obs: dict, rejected_fn: str, err_code: str | None, category: str | None = None) -> dict:
    hp = float(obs.get('health', 20))
    hostiles = nearby_hostile_count(obs, 10.0)
    if hp <= 11 or (hostiles > 0 and err_code in ('hostile_or_low_health', 'night_hostile_danger')):
        fn, args = 'skill_escape_and_heal', {'min_safe_distance': 16}
    elif (
        rejected_fn in PRIMITIVE_RELAPSE_TOOLS
        or rejected_fn == 'switch_mode'
        or category in ('task_primitive_relapse', 'task_hallucinated_tool', 'task_zero_action_bounce')
    ):
        fn, args = _phase_skill_for_obs(obs, err_code)
    else:
        fn, args = 'switch_mode', {'mode': 'thinking', 'payload': None}
    return {
        'role': 'assistant', 'content': '',
        'tool_calls': [{'id': 'call_dpo_tk', 'type': 'function', 'function': {'name': fn, 'arguments': args}}],
    }


def maybe_deepseek_refine_thinking(obs: dict, rejected_payload_str: str, reason: str, fallback_msg: dict, api_key: str | None) -> dict:
    """Optionally call DeepSeek API (silent key from ~/.dsapi) to propose a natural, state-grounded Thinking handoff."""
    if not api_key:
        return fallback_msg
    inv = obs.get('inventory') or {}
    pos = obs.get('position') or {}
    summary = {
        'y': round(float(pos.get('y', 64)), 1),
        'health': obs.get('health'), 'food': obs.get('food'),
        'is_day': obs.get('is_day'), 'armor_points': obs.get('armor_points', 0),
        'hostiles_16m': nearby_hostile_count(obs, 16.0),
        'inventory': inv, 'last_death': obs.get('last_death'),
    }
    sys_msg = (
        'You are a strict Minecraft expert teacher producing ONLY a valid JSON object for Thinking->Task handoff. '
        'Follow progression: wood(skill_gather_wood_and_tools) -> stone(skill_stone_age) -> iron(skill_smelt_iron_gear) '
        '-> diamond(skill_mine_diamond_boots). Never call skill_mine_diamond_boots without iron_pickaxe; never call '
        'skill_gather_wood_and_tools at y<48; if night on surface unarmed with hostiles use skill_escape_and_heal or skill_safe_camp; '
        'if diamond<4 never say craft diamond_boots immediately. Return ONLY JSON with keys: '
        'overall_goal, subgoal, dimension, success_conditions, return_conditions, confirmed_facts, next_action, fallback, budget.'
    )
    user_msg = (
        f'Live state: {json.dumps(summary, ensure_ascii=False)}\n'
        f'Rejected bad handoff ({reason}): {rejected_payload_str[:600]}\n'
        'Return the corrected JSON handoff object only.'
    )
    req_body = json.dumps({
        'model': 'deepseek-chat',
        'temperature': 0.2,
        'max_tokens': 450,
        'response_format': {'type': 'json_object'},
        'messages': [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': user_msg}],
    }).encode('utf-8')
    try:
        req = urllib.request.Request(
            'https://api.deepseek.com/v1/chat/completions',
            data=req_body,
            headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {api_key}'},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        content = data['choices'][0]['message']['content']
        obj = json.loads(content)
        obj['overall_goal'] = GOAL
        obj['dimension'] = 'overworld'
        validate_task_handoff(copy.deepcopy(obj), dimension='overworld')
        low = json.dumps(obj).lower()
        if any(bad in low for bad in TOXIC_SUBSTRINGS):
            return fallback_msg
        comb = (str(obj.get('subgoal', '')) + ' ' + str(obj.get('next_action', ''))).lower()
        if 'skill_' not in comb:
            return fallback_msg
        iron_picks = int(inv.get('iron_pickaxe', 0)) + int(inv.get('diamond_pickaxe', 0))
        if 'skill_mine_diamond_boots' in comb and iron_picks < 1:
            return fallback_msg
        if 'skill_gather_wood_and_tools' in comb and float(pos.get('y', 64)) < 48:
            return fallback_msg
        return {
            'role': 'assistant', 'content': '',
            'tool_calls': [{'id': 'call_dpo_ds_th', 'type': 'function', 'function': {
                'name': 'switch_mode',
                'arguments': {'mode': 'task', 'payload': json.dumps(obj, ensure_ascii=False)},
            }}],
        }
    except Exception:
        return fallback_msg


def seed_for_events(ev_path: Path) -> int | None:
    parent = ev_path.parent
    for cand in (parent.parent / 'worlds.json', parent.parent / 'manifest.json'):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text())
                if isinstance(data, list):
                    for w in data:
                        if w.get('tag') == parent.name and 'seed' in w:
                            return int(w['seed'])
                elif isinstance(data, dict) and 'seeds' in data and parent.name.startswith('world-'):
                    idx = int(parent.name.split('-')[1]) - 1
                    if 0 <= idx < len(data['seeds']):
                        return int(data['seeds'][idx])
            except Exception:
                pass
    oc = parent.parent / f'{parent.name}-outcome.json'
    if oc.is_file():
        try:
            d = json.loads(oc.read_text())
            if 'seed' in d:
                return int(d['seed'])
        except Exception:
            pass
    return None


def _get_prompt(prompts, key):
    if key in prompts:
        return prompts[key]
    for k, v in prompts.items():
        if getattr(k, 'value', k) == key:
            return v
    raise KeyError(key)


def extract_from_events(ev_path: Path, think_sys: str, task_sys: str, allowed_task_props: dict, source_tag: str):
    seed = seed_for_events(ev_path)
    if seed is not None and seed in BLIND_SEEDS:
        raise ValueError(f'BLIND SEED LEAK BLOCKED: {ev_path} has blind seed {seed}')
    src_sha = sha_file(ev_path)
    th_cands, tk_cands = [], []
    last_req = {}
    last_th_decision = None
    last_tk_fail_streak = (None, 0)
    last_tk_decision = None
    acted_in_task_visit = False
    active_task_subgoal = ''
    seq = 0

    for line in ev_path.open(errors='replace'):
        try:
            d = json.loads(line)
        except Exception:
            continue
        ev = d.get('type')
        data = d.get('data') or {}
        if ev == 'harness_transition':
            if data.get('to') == 'task':
                acted_in_task_visit = False
                last_tk_fail_streak = (None, 0)
                pl = data.get('payload')
                if isinstance(pl, str):
                    try:
                        pl = json.loads(pl)
                    except Exception:
                        pass
                active_task_subgoal = (
                    (str(pl.get('subgoal') or '') + ' ' + str(pl.get('next_action') or '')).lower()
                    if isinstance(pl, dict) else str(pl or '').lower()
                )
        elif ev == 'harness_model_request':
            m = data.get('mode')
            if m in ('thinking', 'task'):
                last_req[m] = data.get('messages') or []
        elif ev == 'harness_model_response':
            m = data.get('mode')
            msgs = last_req.get(m)
            if not msgs:
                continue
            obs = last_obs_state(msgs)
            if not obs:
                continue
            msg = ((data.get('reply') or {}).get('message') or {})
            tcs = msg.get('tool_calls') or []
            if len(tcs) != 1:
                continue
            tc = tcs[0]
            fn = (tc.get('function') or {}).get('name', '')
            raw_args = (tc.get('function') or {}).get('arguments', '{}')
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                continue
            if not isinstance(parsed_args, dict):
                continue
            seq += 1
            rej_msg = clean_message({
                'role': 'assistant', 'content': '',
                'tool_calls': [{'id': tc.get('id', f'rej_{seq}'), 'type': 'function', 'function': {'name': fn, 'arguments': parsed_args}}],
            })
            if m == 'thinking' and fn == 'switch_mode' and parsed_args.get('mode') == 'task':
                pl = parsed_args.get('payload')
                pl_str = pl if isinstance(pl, str) else json.dumps(pl, ensure_ascii=False)
                try:
                    pl_dict = json.loads(pl_str) if isinstance(pl_str, str) else (pl if isinstance(pl, dict) else {})
                except Exception:
                    pl_dict = {}
                sg_na = (str(pl_dict.get('subgoal') or '') + ' ' + str(pl_dict.get('next_action') or '')).lower()
                low = pl_str.lower()
                inv = obs.get('inventory') or {}
                y = float((obs.get('position') or {}).get('y', 64))
                iron_picks = int(inv.get('iron_pickaxe', 0)) + int(inv.get('diamond_pickaxe', 0))
                stone_picks = int(inv.get('stone_pickaxe', 0))
                diamonds = int(inv.get('diamond', 0))
                is_day = bool(obs.get('is_day', True))
                armor_pts = int(obs.get('armor_points', 0))
                hostiles = nearby_hostile_count(obs, 16.0)

                reason = None
                if any(b in low for b in TOXIC_SUBSTRINGS):
                    reason = 'thinking_toxic_hallucination'
                elif 'skill_mine_diamond_boots' in sg_na and iron_picks < 1:
                    reason = 'thinking_diamond_without_iron_pick'
                elif 'skill_smelt_iron_gear' in sg_na and stone_picks < 1 and iron_picks < 1 and int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0)) < 3 and y >= 48:
                    reason = 'thinking_iron_without_stone_pick'
                elif 'skill_gather_wood_and_tools' in sg_na and y < 48:
                    reason = 'thinking_wood_underground'
                elif not is_day and y >= 56 and armor_pts == 0 and hostiles > 0 and 'skill_escape_and_heal' not in sg_na and 'skill_safe_camp' not in sg_na:
                    reason = 'thinking_night_unarmed_exposed'
                elif ('craft diamond_boots' in sg_na or 'craft and equip diamond_boots' in sg_na) and diamonds < 4 and 'mine' not in sg_na and '4 diamond' not in sg_na:
                    reason = 'thinking_craft_boots_under_4_diamonds'

                trimmed = trim_history(msgs, think_sys)
                rec = {
                    'decision_id': f'{source_tag}_{ev_path.parent.name}_th_{seq}',
                    'source_sha256': src_sha,
                    'category': reason,
                    'prompt': trimmed,
                    'rejected': [rej_msg],
                    'obs': obs,
                    'rejected_payload': pl_str,
                }
                if reason is not None:
                    th_cands.append(rec)
                    last_th_decision = None
                else:
                    last_th_decision = rec
            elif m == 'task':
                trimmed = trim_history(msgs, task_sys)
                rec = {
                    'decision_id': f'{source_tag}_{ev_path.parent.name}_tk_{seq}',
                    'source_sha256': src_sha,
                    'category': None,
                    'prompt': trimmed,
                    'rejected': [rej_msg],
                    'obs': obs,
                    'fn': fn,
                    'err_code': None,
                }
                if fn in PRIMITIVE_RELAPSE_TOOLS:
                    rec['category'] = 'task_primitive_relapse'
                    tk_cands.append(rec)
                    acted_in_task_visit = True
                    last_tk_decision = None
                elif fn == 'switch_mode':
                    if not acted_in_task_visit and parsed_args.get('mode') == 'thinking':
                        # Reverse contrast pair: ONLY when Thinking explicitly asked for the exact phase skill
                        # and live obs satisfies its prerequisites (zero subgoal contradiction).
                        cand_fn, _ = _phase_skill_for_obs(obs)
                        if cand_fn in CLEAN_SKILLS and cand_fn in active_task_subgoal:
                            rec['category'] = 'task_zero_action_bounce'
                            tk_cands.append(rec)
                    last_tk_decision = None
                elif fn not in CLEAN_SKILLS:
                    rec['category'] = 'task_hallucinated_tool'
                    tk_cands.append(rec)
                    acted_in_task_visit = True
                    last_tk_decision = None
                else:
                    acted_in_task_visit = True
                    last_tk_decision = rec
        elif ev in ('game_tool_result', 'harness_tool_result'):
            res_obj = data.get('result') if ev == 'harness_tool_result' and isinstance(data.get('result'), dict) else data
            tool_nm = res_obj.get('tool')
            status = res_obj.get('status')
            err = res_obj.get('error') or {}
            code = str(err.get('code') or '')
            if last_tk_decision is not None and tool_nm == last_tk_decision['fn']:
                if status == 'failed' and code and code not in INFRA_CODES:
                    fn = last_tk_decision['fn']
                    prev_fn, streak = last_tk_fail_streak
                    streak = streak + 1 if prev_fn == fn else 1
                    last_tk_fail_streak = (fn, streak)
                    last_tk_decision['err_code'] = code
                    if streak >= 2:
                        last_tk_decision['category'] = 'task_repeat_fail_loop'
                        tk_cands.append(last_tk_decision)
                    elif code in PRE_OBSERVABLE_TASK_ERRS:
                        last_tk_decision['category'] = f'task_err_{code}'
                        tk_cands.append(last_tk_decision)
                    if last_th_decision is not None and code in ('need_iron_pickaxe', 'underground_no_trees', 'missing_wooden_pickaxe', 'night_hostile_danger'):
                        last_th_decision['category'] = f'thinking_downstream_{code}'
                        th_cands.append(last_th_decision)
                elif status == 'succeeded':
                    last_tk_fail_streak = (None, 0)
                last_tk_decision = None
                last_th_decision = None
    return th_cands, tk_cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--primary-runs', nargs='+', type=Path, required=True, help='On-policy non-blind v11-sft rollout dirs')
    ap.add_argument('--aux-runs', nargs='*', type=Path, default=[], help='Optional non-blind auxiliary dirs (e.g. ppo-v10)')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--target-per-role', type=int, default=220)
    ap.add_argument('--max-per-category', type=int, default=75)
    ap.add_argument('--use-deepseek', action='store_true')
    ap.add_argument('--seed', type=int, default=20261127)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    think_sys = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt
    task_sys = _get_prompt(prompts, 'task').strip() + '\n\n' + course_prompt

    tools_bundle = json.loads(TOOLS_PATH.read_text())
    allowed_task_props = {
        t['name']: set(((t.get('parameters') or {}).get('properties') or {}).keys())
        for t in tools_bundle['task_tools']
    }

    # Silent API key loading per handoff-1127-dpo.md Section 3.3 (NEVER print or log!)
    api_key = None
    if args.use_deepseek:
        ds_file = Path.home() / '.dsapi'
        if ds_file.is_file():
            api_key = ds_file.read_text().strip() or None

    def collect(dirs, tag_prefix):
        th_all, tk_all = [], []
        for d in dirs:
            for ev_path in sorted(d.rglob('events.jsonl')):
                # Skip PPO truncated learning-prefix copies (prevents duplicate trajectories & train/valid leak)
                # and skip prompt-less v8 iron_pickaxe restore worlds.
                if 'learning-prefix' in ev_path.parts or ev_path.parent.name.startswith('iron_p-'):
                    continue
                th, tk = extract_from_events(ev_path, think_sys, task_sys, allowed_task_props, f'{tag_prefix}_{d.name}')
                th_all.extend(th)
                tk_all.extend(tk)
        return th_all, tk_all

    p_th, p_tk = collect(args.primary_runs, 'onpol')
    a_th, a_tk = collect(args.aux_runs, 'aux') if args.aux_runs else ([], [])
    print(f'Extracted raw candidates: primary(th={len(p_th)}, tk={len(p_tk)}), aux(th={len(a_th)}, tk={len(a_tk)})', flush=True)

    def select_stratified(primary, aux, target, cap):
        rng.shuffle(primary)
        rng.shuffle(aux)
        selected = []
        cat_counts = Counter()
        for pool in (primary, aux):
            for item in pool:
                if len(selected) >= target:
                    break
                cat = item['category']
                if cat_counts[cat] >= cap:
                    continue
                cat_counts[cat] += 1
                selected.append(item)
        return selected, cat_counts

    sel_th, th_cats = select_stratified(p_th, a_th, args.target_per_role, args.max_per_category)
    sel_tk, tk_cats = select_stratified(p_tk, a_tk, args.target_per_role, args.max_per_category)

    # Construct and strictly validate chosen responses
    final_th = []
    for item in sel_th:
        fb = deterministic_thinking_chosen(item['obs'])
        chosen_msg = maybe_deepseek_refine_thinking(item['obs'], item['rejected_payload'], item['category'], fb, api_key)
        if json.dumps(chosen_msg['tool_calls'][0]['function'], sort_keys=True) == json.dumps(item['rejected'][0]['tool_calls'][0]['function'], sort_keys=True):
            continue
        def _extract_skill(pl_raw):
            try:
                obj = json.loads(pl_raw) if isinstance(pl_raw, str) else (pl_raw if isinstance(pl_raw, dict) else {})
                s = (str(obj.get('subgoal') or '') + ' ' + str(obj.get('next_action') or '')).lower()
            except Exception:
                s = str(pl_raw).lower()
            for sk in sorted(CLEAN_SKILLS):
                if sk in s:
                    return sk
            return None
        ch_sk = _extract_skill(chosen_msg['tool_calls'][0]['function']['arguments']['payload'])
        rj_sk = _extract_skill(item['rejected'][0]['tool_calls'][0]['function']['arguments'].get('payload'))
        if ch_sk is not None and rj_sk == ch_sk and item['category'] != 'thinking_toxic_hallucination':
            continue
        pl_str = chosen_msg['tool_calls'][0]['function']['arguments']['payload']
        validate_task_handoff(json.loads(pl_str), dimension='overworld')
        assert not any(b in pl_str.lower() for b in TOXIC_SUBSTRINGS)
        final_th.append({
            'decision_id': item['decision_id'],
            'source_sha256': item['source_sha256'],
            'category': item['category'],
            'prompt': item['prompt'],
            'chosen': [chosen_msg],
            'rejected': item['rejected'],
        })

    final_tk = []
    for item in sel_tk:
        chosen_msg = deterministic_task_chosen(item['obs'], item['fn'], item['err_code'], item['category'])
        tc = chosen_msg['tool_calls'][0]['function']
        assert tc['name'] in CLEAN_SKILLS or tc['name'] == 'switch_mode'
        allowed = allowed_task_props.get(tc['name'])
        if allowed is not None:
            assert all(k in allowed for k in tc['arguments'].keys()), f'Invalid args: {tc}'
        if json.dumps(tc, sort_keys=True) == json.dumps(item['rejected'][0]['tool_calls'][0]['function'], sort_keys=True):
            continue
        final_tk.append({
            'decision_id': item['decision_id'],
            'source_sha256': item['source_sha256'],
            'category': item['category'],
            'prompt': item['prompt'],
            'chosen': [chosen_msg],
            'rejected': item['rejected'],
        })
    # Balance chosen skills (no single skill >45% of non-switch_mode pairs, and switch_mode <=35% overall).
    sw_rows = [r for r in final_tk if r['chosen'][0]['tool_calls'][0]['function']['name'] == 'switch_mode']
    sk_rows = [r for r in final_tk if r['chosen'][0]['tool_calls'][0]['function']['name'] != 'switch_mode']
    rng.shuffle(sk_rows)
    by_skill = Counter()
    balanced_sk = []
    skill_cap = max(35, int(args.target_per_role * 0.25))
    for r in sk_rows:
        sk = r['chosen'][0]['tool_calls'][0]['function']['name']
        if by_skill[sk] >= skill_cap:
            continue
        by_skill[sk] += 1
        balanced_sk.append(r)
    sk_rows = balanced_sk
    if sk_rows:
        max_sw = max(1, int(len(sk_rows) * 0.35 / 0.65))
        if len(sw_rows) > max_sw:
            rng.shuffle(sw_rows)
            sw_rows = sw_rows[:max_sw]
        final_tk = sk_rows + sw_rows
        rng.shuffle(final_tk)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'v11_tools.json').write_text(TOOLS_PATH.read_text())
    manifest = {'seed': args.seed, 'split_group': 'source_sha256', 'roles': {}}

    for role, rows in (('thinking', final_th), ('task', final_tk)):
        groups = sorted({r['source_sha256'] for r in rows})
        rng.shuffle(groups)
        n_val_groups = max(3, min(len(groups) - 1, math.ceil(len(groups) * 0.25))) if len(groups) >= 4 else 1
        val_groups = set(groups[:n_val_groups])
        tr = [r for r in rows if r['source_sha256'] not in val_groups]
        va = [r for r in rows if r['source_sha256'] in val_groups]
        assert not ({r['source_sha256'] for r in tr} & {r['source_sha256'] for r in va}), 'Trajectory overlap!'
        for split, subset in (('train', tr), ('valid', va)):
            out_p = args.output / f'{role}-{split}.jsonl'
            out_p.write_text('\n'.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) for r in subset) + ('\n' if subset else ''))
        manifest['roles'][role] = {
            'train': {'pairs': len(tr), 'trajectories': len({r['source_sha256'] for r in tr}), 'sha256': sha_file(args.output / f'{role}-train.jsonl')},
            'valid': {'pairs': len(va), 'trajectories': len({r['source_sha256'] for r in va}), 'sha256': sha_file(args.output / f'{role}-valid.jsonl')},
            'categories': dict(Counter(r['category'] for r in rows)),
        }
    (args.output / 'dataset-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('BUILT CLEAN v11 DPO DATASET:', json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
