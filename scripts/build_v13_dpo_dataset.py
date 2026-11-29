"""Build clean, strictly non-blind, anti-forgetting v13 continuation DPO+NLL datasets (Thinking & Task).

Continuation anchors:
  - Thinking: v12-ppo/64-thinking -> fixes fake skill_hunt_* hallucinations, invalid_task_conditions,
              post-pickaxe_exhausted wrong calls, and post-diamond OOD by cleanly chaining
              diamond_boots -> diamond_pickaxe -> skill_build_nether_portal!
  - Task:     v12.1-dpo/task -> adds deterministic skill_build_nether_portal invocation, gently trims
              residual pre-boots Turn-1 bounce, while strictly preserving Turn-2+ protected switch_mode
              and anti-forgetting replay across wood/stone/iron/diamond/survival!

Hard guarantees:
  1. STRICT ZERO BLIND-SEED LEAK: blocks BLIND_SEEDS (20261120..20261127) and any eval-* directory.
  2. ZERO trajectory overlap (strict source_sha256 split for both roles).
  3. ZERO label contradiction (only pre-observable errors & Turn-2+ repeat_fail_loop reject skills).
  4. 100% live tool schema (v13_tools.json includes skill_build_nether_portal & craft_diamond_pickaxe).
  5. 100% validate_task_handoff() verified Thinking chosen contracts; ZERO fake/toxic substrings.
"""
import argparse
import copy
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from curriculum import BLIND_SEEDS
from harness.config import read_config
from harness.hybrid_skills import HYBRID_TOOLS
from harness.task_conditions import validate_task_handoff

ROOT = Path('/workspace/aimc-v9')
BASE_V11_TOOLS = ROOT / 'runs/v11-sft/data/v11_tools.json'

GOAL_V13 = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
    'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
)

CLEAN_SKILLS = {
    'skill_gather_wood_and_tools',
    'skill_stone_age',
    'skill_smelt_iron_gear',
    'skill_mine_diamond_boots',
    'skill_build_nether_portal',
    'skill_safe_camp',
    'skill_escape_and_heal',
    'skill_hunt_food',
}
PRIMITIVE_RELAPSE_TOOLS = {
    'craft', 'place_nearby', 'place_block', 'find_blocks', 'collect_blocks',
    'dig_block', 'dig_staircase', 'dig_tunnel', 'smelt', 'watch_blocks',
}
INFRA_CODES = {'interrupted', 'not_ready', 'wrong_server', 'backend_unavailable', 'timeout', 'not_connected'}
PRE_OBSERVABLE_SWITCH_ERRS = {
    'need_raw_iron_or_ingots',
    'missing_wooden_pickaxe',
    'underground_no_trees',
    'no_food_animal_in_observation',
    'invalid_arguments',
}
TOXIC_SUBSTRINGS = (
    'shear', '1 diamond', 'diamond_block', 'open-air', 'y=7 ', 'y=7,', '}->', 'clear lungs',
    'enriched veins', 'raw diamond', 'afk stash', 'weightlifter', 'skill_craft_boat',
    'skill_hunt_deploy_bait', 'skill_hunt_scarce_food', 'skill_hunt_and_shelter',
)
STRIP_MSG_KEYS = ('refusal', 'annotations', 'audio', 'function_call', 'reasoning')
STRIP_TC_KEYS = ('_coordinate_frame',)


def sha_file(p: Path) -> str:
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build_live_v13_tools_bundle() -> dict:
    """Refresh task_tools with all live HYBRID_TOOLS schemas including skill_build_nether_portal."""
    bundle = json.loads(BASE_V11_TOOLS.read_text())
    live_by_name = {t['name']: copy.deepcopy(t) for t in HYBRID_TOOLS}
    updated_task = []
    seen = set()
    for t in bundle['task_tools']:
        nm = t['name']
        seen.add(nm)
        updated_task.append(live_by_name[nm] if nm in live_by_name else t)
    if 'skill_build_nether_portal' not in seen and 'skill_build_nether_portal' in live_by_name:
        updated_task.append(live_by_name['skill_build_nether_portal'])
    bundle['task_tools'] = updated_task
    return bundle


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


def trim_history(msgs: list[dict], sys_prompt: str, max_tail: int = 5) -> list[dict]:
    out = [clean_message(m) for m in msgs]
    if out and out[0].get('role') == 'system':
        out[0]['content'] = sys_prompt
    if len(out) <= 1:
        return out
    sys_msg = out[0]
    body = out[1:]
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


def nearby_hostile_count(obs: dict, max_dist: float = 14.0) -> int:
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


def has_diamond_boots(obs: dict) -> bool:
    inv = obs.get('inventory') or {}
    if int(inv.get('diamond_boots', 0)) > 0:
        return True
    eq = obs.get('equipment') or obs.get('armor') or {}
    feet = eq.get('feet')
    if isinstance(feet, dict):
        return feet.get('name') == 'diamond_boots'
    return feet == 'diamond_boots'


def has_diamond_pickaxe(obs: dict) -> bool:
    inv = obs.get('inventory') or {}
    if int(inv.get('diamond_pickaxe', 0)) > 0:
        return True
    held = obs.get('held') or obs.get('held_item')
    if isinstance(held, dict):
        return held.get('name') == 'diamond_pickaxe'
    return held == 'diamond_pickaxe'


def rewrite_active_mode_entry(msgs: list[dict], new_payload_str: str) -> list[dict]:
    """Return a deep copy of msgs with the last mode_entry payload replaced by new_payload_str."""
    out = copy.deepcopy(msgs)
    for m in reversed(out):
        if _is_mode_entry_msg(m):
            obj = json.loads(m['content'])
            obj['payload'] = new_payload_str
            m['content'] = json.dumps(obj, ensure_ascii=False)
            break
    return out


def make_thinking_contract(subgoal: str, success_conditions, confirmed_facts: list[str], next_action: str, max_dec=6, max_sec=180):
    c = {
        'overall_goal': GOAL_V13,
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


def deterministic_thinking_chosen(obs: dict, *, force_iron_for_portal: bool = False) -> tuple[str, dict]:
    """Return (expected_skill_name, assistant_tool_call_msg) grounded 100% in live obs."""
    inv = obs.get('inventory') or {}
    pos = obs.get('position') or {}
    y = int(round(float(pos.get('y', 64))))
    hp = float(obs.get('health', 20))
    food = int(obs.get('food', 20))
    is_day = bool(obs.get('is_day', True))
    armor_pts = int(obs.get('armor_points', 0))
    hostiles = nearby_hostile_count(obs, 16.0)
    iron_picks = int(inv.get('iron_pickaxe', 0))
    stone_picks = int(inv.get('stone_pickaxe', 0))
    wood_picks = int(inv.get('wooden_pickaxe', 0))
    raw_iron = int(inv.get('raw_iron', 0))
    ingots = int(inv.get('iron_ingot', 0))
    diamonds = int(inv.get('diamond', 0))
    obsidian = int(inv.get('obsidian', 0))
    boots = has_diamond_boots(obs)
    dpick = has_diamond_pickaxe(obs)
    has_water_or_bkt = int(inv.get('water_bucket', 0)) > 0 or int(inv.get('bucket', 0)) > 0

    if hp <= 11 or (not is_day and y >= 56 and armor_pts == 0 and hostiles > 0):
        sk = 'skill_escape_and_heal'
        c = make_thinking_contract(
            'Escape immediate nighttime/hostile threat and stabilize safely via skill_escape_and_heal before progressing',
            None,
            [f'health={hp:.0f}, food={food}, is_day={is_day}, y={y}, armor_points={armor_pts}', f'hostiles_within_16m={hostiles}'],
            'Call skill_escape_and_heal(min_safe_distance=16) directly on Turn 1.',
            max_dec=4, max_sec=120,
        )
    elif force_iron_for_portal:
        sk = 'skill_smelt_iron_gear'
        c = make_thinking_contract(
            'Craft bucket/water_bucket and smelt iron_ingot needed for Nether Portal via skill_smelt_iron_gear',
            [{'kind': 'item', 'item': 'iron_ingot', 'count': 1}],
            [f'y={y}, diamond_pickaxe={int(dpick)}, water_bucket_or_bucket={has_water_or_bkt}, iron_ingot={ingots}', 'need bucket/iron for skill_build_nether_portal'],
            'Call skill_smelt_iron_gear(target_ingots=6) directly on Turn 1.',
            max_dec=6, max_sec=180,
        )
    elif dpick or obsidian >= 10:
        sk = 'skill_build_nether_portal'
        c = make_thinking_contract(
            'Build, light, and enter a Nether Portal via skill_build_nether_portal (cast 10 obsidian from lava pool, craft/ignite portal, enter the_nether)',
            None,
            [f'y={y}, diamond_boots={int(boots)}, diamond_pickaxe={int(dpick)}, obsidian={obsidian}, water_bucket_or_bucket={has_water_or_bkt}', 'ready to execute deterministic Nether Portal workflow'],
            'Call skill_build_nether_portal(enter_nether=true, get_hot_stuff=true) directly on Turn 1.',
            max_dec=6, max_sec=300,
        )
    elif boots and iron_picks >= 1:
        sk = 'skill_mine_diamond_boots'
        c = make_thinking_contract(
            'Continue mining at Y=-54 via skill_mine_diamond_boots(craft_diamond_pickaxe=true) to mine 3 more diamonds and craft diamond_pickaxe',
            [{'kind': 'item', 'item': 'diamond_pickaxe', 'count': 1}],
            [f'y={y}, diamond_boots=1, diamond_pickaxe=0, iron_pickaxe={iron_picks}, diamond={diamonds}', 'need diamond_pickaxe before Nether Portal'],
            'Call skill_mine_diamond_boots(target_y=-54, max_segments=36, craft_diamond_pickaxe=true) directly on Turn 1.',
            max_dec=8, max_sec=240,
        )
    elif iron_picks >= 1:
        sk = 'skill_mine_diamond_boots'
        if diamonds >= 4:
            sub = 'Craft and equip diamond_boots from our 4 diamonds via skill_mine_diamond_boots'
            facts = [f'y={y}, iron_pickaxe={iron_picks}, diamond={diamonds} (>= 4)', 'ready to craft and equip diamond_boots']
        else:
            sub = f'Descend safely to Y=-54 and fishbone-mine 4 diamonds via skill_mine_diamond_boots to craft and equip diamond_boots (currently {diamonds} diamonds)'
            facts = [f'y={y}, iron_pickaxe={iron_picks}, diamond={diamonds}', 'ready for safe deep diamond mining']
        c = make_thinking_contract(
            sub, [{'kind': 'item', 'item': 'diamond_boots', 'count': 1}], facts,
            'Call skill_mine_diamond_boots(target_y=-54, max_segments=36) directly on Turn 1.',
            max_dec=8, max_sec=240,
        )
    elif stone_picks >= 1 or (raw_iron + ingots >= 3) or y < 48:
        sk = 'skill_smelt_iron_gear'
        c = make_thinking_contract(
            'Mine iron ore, smelt iron ingots, and craft 2x-3x iron_pickaxe, bucket, shield, and iron armor via skill_smelt_iron_gear',
            [{'kind': 'item', 'item': 'iron_pickaxe', 'count': 1}],
            [f'y={y}, stone_pickaxe={stone_picks}, raw_iron={raw_iron}, iron_ingot={ingots}', '0 iron_pickaxe in live inventory (must obtain iron_pickaxe BEFORE Y=-54)'],
            'Call skill_smelt_iron_gear(target_ingots=12) directly on Turn 1.',
            max_dec=6, max_sec=180,
        )
    elif wood_picks >= 1:
        sk = 'skill_stone_age'
        c = make_thinking_contract(
            'Advance to stone age via skill_stone_age: mine cobblestone and craft stone_pickaxe, furnace, and stone tools',
            [{'kind': 'item', 'item': 'stone_pickaxe', 'count': 1}],
            [f'y={y}, wooden_pickaxe={wood_picks}, stone_pickaxe=0', 'ready to craft stone_pickaxe and furnace'],
            'Call skill_stone_age(target_cobblestone=16) directly on Turn 1.',
            max_dec=6, max_sec=150,
        )
    elif not is_day and y >= 56 and armor_pts == 0:
        sk = 'skill_safe_camp'
        c = make_thinking_contract(
            'Stabilize safely on surface at night via skill_safe_camp before venturing out unarmed',
            None,
            [f'health={hp:.0f}, food={food}, is_day=False, y={y}, armor_points=0', 'live inventory has no pickaxe at night'],
            'Call skill_safe_camp() directly on Turn 1.',
            max_dec=4, max_sec=120,
        )
    else:
        sk = 'skill_gather_wood_and_tools'
        c = make_thinking_contract(
            'Gather wood logs and craft crafting_table and wooden_pickaxe via skill_gather_wood_and_tools',
            [{'kind': 'item', 'item': 'wooden_pickaxe', 'count': 1}],
            [f'health={hp:.0f}, food={food}, is_day={is_day}, y={y}', 'live inventory has 0 pickaxe (must rebuild from wood)'],
            'Call skill_gather_wood_and_tools(target_logs=6) directly on Turn 1.',
            max_dec=6, max_sec=150,
        )
    return sk, {
        'role': 'assistant', 'content': '',
        'tool_calls': [{'id': 'call_dpo_v13_th', 'type': 'function', 'function': {
            'name': 'switch_mode',
            'arguments': {'mode': 'task', 'payload': json.dumps(c, ensure_ascii=False)},
        }}],
    }


def phase_skill_for_task(obs: dict, active_subgoal: str = '', err_code: str | None = None) -> tuple[str, dict]:
    hp = float(obs.get('health', 20))
    hostiles_close = nearby_hostile_count(obs, 10.0)
    is_day = bool(obs.get('is_day', True))
    armor_pts = int(obs.get('armor_points', 0))
    inv = obs.get('inventory') or {}
    y = float((obs.get('position') or {}).get('y', 64))

    if hp <= 11 or (hostiles_close > 0 and err_code in ('hostile_or_low_health', 'night_hostile_danger')):
        return 'skill_escape_and_heal', {'min_safe_distance': 16}
    if not is_day and y >= 56 and armor_pts == 0 and hostiles_close > 0:
        return 'skill_safe_camp', {}

    iron_picks = int(inv.get('iron_pickaxe', 0))
    stone_picks = int(inv.get('stone_pickaxe', 0))
    wood_picks = int(inv.get('wooden_pickaxe', 0))
    boots = has_diamond_boots(obs)
    dpick = has_diamond_pickaxe(obs)
    obsidian = int(inv.get('obsidian', 0))

    if dpick or obsidian >= 10:
        return 'skill_build_nether_portal', {'enter_nether': True, 'get_hot_stuff': True}
    if boots and iron_picks >= 1:
        return 'skill_mine_diamond_boots', {'target_y': -54, 'max_segments': 36, 'craft_diamond_pickaxe': True}
    if iron_picks >= 1:
        if 'skill_smelt_iron_gear' in active_subgoal and iron_picks < 2 and (int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0)) >= 3 or stone_picks >= 1):
            return 'skill_smelt_iron_gear', {'target_ingots': 12}
        want_dpick = 'diamond_pickaxe' in active_subgoal or 'craft_diamond_pickaxe' in active_subgoal
        args = {'target_y': -54, 'max_segments': 36}
        if want_dpick:
            args['craft_diamond_pickaxe'] = True
        return 'skill_mine_diamond_boots', args
    if stone_picks >= 1 or int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0)) >= 3 or y < 48:
        return 'skill_smelt_iron_gear', {'target_ingots': 12}
    if wood_picks >= 1:
        return 'skill_stone_age', {'target_cobblestone': 16}
    if y >= 48:
        return 'skill_gather_wood_and_tools', {'target_logs': 6}
    return 'switch_mode', {'mode': 'thinking', 'payload': None}


def make_tool_msg(fn: str, args: dict) -> dict:
    return {
        'role': 'assistant',
        'content': '',
        'tool_calls': [{
            'id': 'call_dpo_v13_tk',
            'type': 'function',
            'function': {'name': fn, 'arguments': args},
        }],
    }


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


def _find_fake_skills(text: str) -> list[str]:
    found = re.findall(r'\bskill_[a-z0-9_]+\b', text.lower())
    return [s for s in found if s not in CLEAN_SKILLS]


def extract_from_events(ev_path: Path, think_sys: str, task_sys: str, source_tag: str, max_tail: int):
    if any(part.startswith('eval-') for part in ev_path.parts):
        raise ValueError(f'EVAL DIRECTORY BLOCKED: {ev_path}')
    seed = seed_for_events(ev_path)
    if seed is not None and seed in BLIND_SEEDS:
        raise ValueError(f'BLIND SEED LEAK BLOCKED: {ev_path} has blind seed {seed}')

    src_sha = sha_file(ev_path)
    th_cands, tk_cands = [], []
    last_req = {}
    last_th_decision = None
    last_tk_decision = None
    last_tk_fail_streak = (None, 0)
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
                last_tk_decision = None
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
                iron_p = int(inv.get('iron_pickaxe', 0))
                stone_p = int(inv.get('stone_pickaxe', 0))
                boots = has_diamond_boots(obs)
                dpick = has_diamond_pickaxe(obs)
                obsidian = int(inv.get('obsidian', 0))
                is_day = bool(obs.get('is_day', True))
                armor_pts = int(obs.get('armor_points', 0))
                hostiles = nearby_hostile_count(obs, 16.0)
                hp = float(obs.get('health', 20))

                handoff_invalid = False
                try:
                    validate_task_handoff(copy.deepcopy(pl_dict), dimension='overworld')
                except Exception:
                    handoff_invalid = True

                bucket = None
                cat = None
                if handoff_invalid:
                    bucket, cat = 'T3_prereq_hallucination', 'thinking_invalid_task_conditions'
                elif _find_fake_skills(pl_str) or any(b in low for b in TOXIC_SUBSTRINGS):
                    bucket, cat = 'T3_prereq_hallucination', 'thinking_fake_or_toxic_skill'
                elif (dpick or obsidian >= 10) and 'skill_build_nether_portal' not in sg_na and 'skill_escape_and_heal' not in sg_na and 'skill_safe_camp' not in sg_na:
                    # Has diamond_pickaxe (or 10 obsidian) but did manual watch_blocks/dig_tunnel/re-mining instead of skill_build_nether_portal!
                    bucket, cat = 'T1_nether_portal_progression', 'thinking_post_dpick_use_portal_skill'
                elif boots and not dpick and iron_p >= 1 and ('skill_mine_diamond_boots' not in sg_na or 'diamond_pickaxe' not in sg_na) and 'skill_escape_and_heal' not in sg_na:
                    bucket, cat = 'T2_post_boots_dpick', 'thinking_post_boots_get_dpick'
                elif 'skill_mine_diamond_boots' in sg_na and iron_p < 1 and not dpick:
                    bucket, cat = 'T3_prereq_hallucination', 'thinking_diamond_without_iron_pick'
                elif 'skill_smelt_iron_gear' in sg_na and stone_p < 1 and iron_p < 1 and not dpick and int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0)) < 3 and y >= 48:
                    bucket, cat = 'T3_prereq_hallucination', 'thinking_iron_without_stone_pick'
                elif 'skill_gather_wood_and_tools' in sg_na and y < 48:
                    bucket, cat = 'T3_prereq_hallucination', 'thinking_wood_underground'
                elif (hp <= 11 or (not is_day and y >= 56 and armor_pts == 0 and hostiles > 0)) and 'skill_escape_and_heal' not in sg_na and 'skill_safe_camp' not in sg_na:
                    bucket, cat = 'T4_survival_replay', 'thinking_night_or_low_hp_survival'

                trimmed = trim_history(msgs, think_sys, max_tail=max_tail)
                ch_sk, ch_msg = deterministic_thinking_chosen(obs)
                if cat == 'thinking_diamond_without_iron_pick':
                    cat = 'thinking_diamond_needs_iron_smelt' if ch_sk == 'skill_smelt_iron_gear' else 'thinking_diamond_after_death_wood'
                rec = {
                    'decision_id': f'{source_tag}_{ev_path.parent.name}_th_{seq}',
                    'source_sha256': src_sha,
                    'bucket': bucket,
                    'category': cat,
                    'prompt': trimmed,
                    'chosen': [ch_msg],
                    'rejected': [rej_msg],
                    'chosen_skill': ch_sk,
                    'rejected_payload': pl_str,
                    'obs': obs,
                }
                if bucket is not None:
                    # Ensure meaningful contrast (different skill, OR schema/toxic/dpick-flag fix)
                    if ch_sk not in sg_na or cat in ('thinking_invalid_task_conditions', 'thinking_fake_or_toxic_skill', 'thinking_post_boots_get_dpick'):
                        th_cands.append(rec)
                    last_th_decision = None
                else:
                    last_th_decision = rec

            elif m == 'task':
                trimmed = trim_history(msgs, task_sys, max_tail=max_tail)
                base_rec = {
                    'decision_id': f'{source_tag}_{ev_path.parent.name}_tk_{seq}',
                    'source_sha256': src_sha,
                    'prompt': trimmed,
                    'rejected': [rej_msg],
                    'obs': obs,
                    'fn': fn,
                    'subgoal': active_task_subgoal,
                }
                dpick = has_diamond_pickaxe(obs)
                boots = has_diamond_boots(obs)
                obsidian = int((obs.get('inventory') or {}).get('obsidian', 0))
                hp = float(obs.get('health', 20))
                close_hostiles = nearby_hostile_count(obs, 8.0)

                if (dpick or obsidian >= 10) and fn != 'skill_build_nether_portal' and hp >= 13 and close_hostiles == 0:
                    # Bucket A: Post-diamond_pickaxe -> MUST call skill_build_nether_portal!
                    # Filter out unrelated subgoals (e.g., salmon/food/jump anchor) so we never train Task to contradict Thinking.
                    portal_related = any(k in active_task_subgoal for k in (
                        'nether', 'portal', 'obsidian', 'lava', 'flint', 'gravel', 'y=-54', 'y=-5', 'deep',
                    ))
                    if portal_related and (
                        (fn == 'switch_mode' and not acted_in_task_visit)
                        or fn in PRIMITIVE_RELAPSE_TOOLS
                        or fn == 'skill_mine_diamond_boots'
                    ):
                        rec = dict(base_rec)
                        rec['bucket'] = 'A_nether_portal'
                        if fn == 'switch_mode':
                            rec['category'] = 'task_portal_turn1_bounce'
                        else:
                            rec['category'] = f'task_portal_replace_{fn}'
                        # Align ~75% of active mode_entry payloads to clean v13 skill_build_nether_portal handoff
                        # (in-distribution with v13-Thinking); keep ~25% legacy obsidian/lava-pool phrasing for robustness.
                        strict_legacy_ok = any(k in active_task_subgoal for k in ('obsidian', 'lava', 'portal', 'nether')) and 'skill_' not in active_task_subgoal
                        if (seq % 4 != 0) or not strict_legacy_ok:
                            _, clean_th_msg = deterministic_thinking_chosen(obs)
                            clean_pl = clean_th_msg['tool_calls'][0]['function']['arguments']['payload']
                            rec['prompt'] = rewrite_active_mode_entry(trimmed, clean_pl)
                        rec['chosen'] = [make_tool_msg('skill_build_nether_portal', {'enter_nether': True, 'get_hot_stuff': True})]
                        tk_cands.append(rec)
                    if fn != 'switch_mode':
                        acted_in_task_visit = True
                    last_tk_decision = None
                elif fn == 'switch_mode':
                    if not acted_in_task_visit and parsed_args.get('mode') == 'thinking':
                        cand_fn, cand_args = phase_skill_for_task(obs, active_task_subgoal)
                        is_surv_sub = ('skill_escape_and_heal' in active_task_subgoal or 'skill_safe_camp' in active_task_subgoal)
                        if cand_fn in CLEAN_SKILLS:
                            sub_matches = (cand_fn in active_task_subgoal) or (
                                cand_fn == 'skill_mine_diamond_boots'
                                and cand_args.get('craft_diamond_pickaxe')
                                and ('diamond_pickaxe' in active_task_subgoal or 'skill_mine_diamond_boots' in active_task_subgoal)
                            )
                            healthy_ok = (hp >= 13 and close_hostiles == 0) or (is_surv_sub and cand_fn in ('skill_escape_and_heal', 'skill_safe_camp'))
                            if sub_matches and healthy_ok:
                                rec = dict(base_rec)
                                rec['bucket'] = 'B_turn1_anti_idle'
                                rec['category'] = 'task_turn1_post_boots_dpick' if cand_args.get('craft_diamond_pickaxe') else f'task_turn1_idle_{cand_fn}'
                                rec['chosen'] = [make_tool_msg(cand_fn, cand_args)]
                                tk_cands.append(rec)
                    last_tk_decision = None
                elif fn in PRIMITIVE_RELAPSE_TOOLS:
                    cand_fn, cand_args = phase_skill_for_task(obs, active_task_subgoal)
                    if cand_fn in CLEAN_SKILLS:
                        rec = dict(base_rec)
                        rec['bucket'] = 'E_anti_forgetting'
                        rec['category'] = 'task_primitive_relapse'
                        rec['chosen'] = [make_tool_msg(cand_fn, cand_args)]
                        tk_cands.append(rec)
                    acted_in_task_visit = True
                    last_tk_decision = None
                elif fn not in CLEAN_SKILLS:
                    cand_fn, cand_args = phase_skill_for_task(obs, active_task_subgoal)
                    if cand_fn in CLEAN_SKILLS:
                        rec = dict(base_rec)
                        rec['bucket'] = 'E_anti_forgetting'
                        rec['category'] = 'task_hallucinated_tool'
                        rec['chosen'] = [make_tool_msg(cand_fn, cand_args)]
                        tk_cands.append(rec)
                    acted_in_task_visit = True
                    last_tk_decision = None
                else:
                    acted_in_task_visit = True
                    last_tk_decision = base_rec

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
                    obs = last_tk_decision['obs']
                    inv = obs.get('inventory') or {}
                    hp = float(obs.get('health', 20))
                    if hp <= 11 or code in ('hostile_or_low_health', 'night_hostile_danger'):
                        if fn != 'skill_escape_and_heal':
                            rec = dict(last_tk_decision)
                            rec['bucket'] = 'D_smart_recovery'
                            rec['category'] = f'task_recover_escape_{code}'
                            rec['chosen'] = [make_tool_msg('skill_escape_and_heal', {'min_safe_distance': 16})]
                            tk_cands.append(rec)
                    elif code == 'need_iron_pickaxe' and fn == 'skill_mine_diamond_boots':
                        rec = dict(last_tk_decision)
                        if int(inv.get('stone_pickaxe', 0)) >= 1 or int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0)) >= 3:
                            rec['bucket'] = 'D_smart_recovery'
                            rec['category'] = 'task_recover_need_iron_pickaxe'
                            rec['chosen'] = [make_tool_msg('skill_smelt_iron_gear', {'target_ingots': 12})]
                        else:
                            rec['bucket'] = 'C_protected_switch'
                            rec['category'] = 'task_switch_need_iron_pickaxe'
                            rec['chosen'] = [make_tool_msg('switch_mode', {'mode': 'thinking', 'payload': None})]
                        tk_cands.append(rec)
                    elif streak >= 2:
                        rec = dict(last_tk_decision)
                        rec['bucket'] = 'C_protected_switch'
                        rec['category'] = 'task_repeat_fail_loop'
                        rec['chosen'] = [make_tool_msg('switch_mode', {'mode': 'thinking', 'payload': None})]
                        tk_cands.append(rec)
                    elif code in PRE_OBSERVABLE_SWITCH_ERRS:
                        rec = dict(last_tk_decision)
                        rec['bucket'] = 'C_protected_switch'
                        rec['category'] = f'task_switch_{code}'
                        rec['chosen'] = [make_tool_msg('switch_mode', {'mode': 'thinking', 'payload': None})]
                        tk_cands.append(rec)
                    if last_th_decision is not None and code in ('need_iron_pickaxe', 'underground_no_trees', 'missing_wooden_pickaxe', 'night_hostile_danger'):
                        ch_sk, ch_msg = deterministic_thinking_chosen(last_th_decision['obs'])
                        th_rec = dict(last_th_decision)
                        th_rec['bucket'] = 'T3_prereq_hallucination'
                        th_rec['category'] = f'thinking_downstream_{code}'
                        th_rec['chosen'] = [ch_msg]
                        th_rec['chosen_skill'] = ch_sk
                        if ch_sk not in th_rec['rejected_payload'].lower():
                            th_cands.append(th_rec)
                elif status == 'succeeded':
                    last_tk_fail_streak = (None, 0)
                last_tk_decision = None
                last_th_decision = None
    return th_cands, tk_cands


def split_by_sha(rows: list[dict], seed: int, bucket_weights: dict[str, int]):
    groups = defaultdict(list)
    for r in rows:
        groups[r['source_sha256']].append(r)
    shas = sorted(groups.keys())
    best = None
    best_score = -1e9
    for trial in range(300):
        rng = random.Random(seed + trial)
        sh = list(shas)
        rng.shuffle(sh)
        n_val = max(3, min(len(sh) - 1, math.ceil(len(sh) * 0.22))) if len(sh) >= 4 else 1
        val_set = set(sh[:n_val])
        tr = [r for r in rows if r['source_sha256'] not in val_set]
        va = [r for r in rows if r['source_sha256'] in val_set]
        if not tr or not va:
            continue
        frac = len(va) / len(rows)
        if not (0.16 <= frac <= 0.30):
            continue
        va_b = Counter(r['bucket'] for r in va)
        score = sum(min(va_b.get(b, 0), w) for b, w in bucket_weights.items()) - abs(frac - 0.22) * 20
        if score > best_score:
            best_score = score
            best = (tr, va)
    assert best is not None, 'Failed to split dataset cleanly by source_sha256'
    tr, va = best
    assert not ({r['source_sha256'] for r in tr} & {r['source_sha256'] for r in va}), 'Trajectory overlap!'
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--primary-runs', nargs='+', type=Path, required=True)
    ap.add_argument('--aux-runs', nargs='*', type=Path, default=[])
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--max-tail', type=int, default=5)
    ap.add_argument('--seed', type=int, default=20261129)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    think_sys = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt
    task_sys = _get_prompt(prompts, 'task').strip() + '\n\n' + course_prompt

    tools_bundle = build_live_v13_tools_bundle()
    allowed_task_props = {
        t['name']: set(((t.get('parameters') or {}).get('properties') or {}).keys())
        for t in tools_bundle['task_tools']
    }

    def collect(dirs, tag_prefix):
        th_all, tk_all = [], []
        for d in dirs:
            for ev_path in sorted(d.rglob('events.jsonl')):
                if 'learning-prefix' in ev_path.parts or ev_path.parent.name.startswith('iron_p-'):
                    continue
                if 'failed-qa' in str(ev_path):
                    continue
                th, tk = extract_from_events(ev_path, think_sys, task_sys, f'{tag_prefix}_{d.name}', args.max_tail)
                th_all.extend(th)
                tk_all.extend(tk)
        return th_all, tk_all

    p_th, p_tk = collect(args.primary_runs, 'onpol')
    a_th, a_tk = collect(args.aux_runs, 'aux') if args.aux_runs else ([], [])

    print('RAW THINKING primary:', Counter(r['bucket'] for r in p_th), Counter(r['category'] for r in p_th))
    print('RAW THINKING aux    :', Counter(r['bucket'] for r in a_th), Counter(r['category'] for r in a_th))
    print('RAW TASK     primary:', Counter(r['bucket'] for r in p_tk), Counter(r['category'] for r in p_tk))
    print('RAW TASK     aux    :', Counter(r['bucket'] for r in a_tk), Counter(r['category'] for r in a_tk))

    def clean_th(pool):
        out = []; seen = set()
        for r in pool:
            if r['decision_id'] in seen:
                continue
            ch_fn = r['chosen'][0]['tool_calls'][0]['function']
            rj_fn = r['rejected'][0]['tool_calls'][0]['function']
            if json.dumps(ch_fn, sort_keys=True) == json.dumps(rj_fn, sort_keys=True):
                continue
            pl_str = ch_fn['arguments']['payload']
            validate_task_handoff(json.loads(pl_str), dimension='overworld')
            assert not any(b in pl_str.lower() for b in TOXIC_SUBSTRINGS)
            assert not _find_fake_skills(pl_str)
            seen.add(r['decision_id'])
            out.append(r)
        return out

    def clean_tk(pool):
        out = []; seen = set()
        for r in pool:
            if r['decision_id'] in seen:
                continue
            ch_fn = r['chosen'][0]['tool_calls'][0]['function']
            rj_fn = r['rejected'][0]['tool_calls'][0]['function']
            if json.dumps(ch_fn, sort_keys=True) == json.dumps(rj_fn, sort_keys=True):
                continue
            assert ch_fn['name'] in CLEAN_SKILLS or ch_fn['name'] == 'switch_mode', f'Bad chosen {ch_fn}'
            allowed = allowed_task_props.get(ch_fn['name'])
            if allowed is not None:
                assert all(k in allowed for k in ch_fn['arguments'].keys()), f'Bad args {ch_fn}'
            seen.add(r['decision_id'])
            out.append(r)
        return out

    p_th, a_th = clean_th(p_th), clean_th(a_th)
    p_tk, a_tk = clean_tk(p_tk), clean_tk(a_tk)

    def pick_buckets(prim, aux, targets: dict[str, tuple[int, int]]):
        selected = []
        for bname, (tgt, cat_cap) in targets.items():
            pb = [r for r in prim if r['bucket'] == bname]
            ab = [r for r in aux if r['bucket'] == bname]
            rng.shuffle(pb)
            rng.shuffle(ab)
            picked = []
            cc = Counter()
            for pool in (pb, ab):
                for r in pool:
                    if len(picked) >= tgt:
                        break
                    if cc[r['category']] >= cat_cap:
                        continue
                    cc[r['category']] += 1
                    picked.append(r)
            selected.extend(picked)
        rng.shuffle(selected)
        return selected

    sel_th = pick_buckets(p_th, a_th, {
        'T1_nether_portal_progression': (22, 22),
        'T2_post_boots_dpick': (12, 12),
        'T3_prereq_hallucination': (46, 9),
        'T4_survival_replay': (16, 16),
    })
    sel_tk = pick_buckets(p_tk, a_tk, {
        'A_nether_portal': (26, 12),
        'B_turn1_anti_idle': (40, 8),
        'C_protected_switch': (34, 12),
        'D_smart_recovery': (12, 8),
        'E_anti_forgetting': (16, 10),
    })

    def fmt_rows(rows):
        return [{
            'decision_id': r['decision_id'],
            'source_sha256': r['source_sha256'],
            'bucket': r['bucket'],
            'category': r['category'],
            'prompt': r['prompt'],
            'chosen': r['chosen'],
            'rejected': r['rejected'],
        } for r in rows]

    th_tr, th_va = split_by_sha(fmt_rows(sel_th), args.seed, {
        'T1_nether_portal_progression': 5, 'T2_post_boots_dpick': 3,
        'T3_prereq_hallucination': 6, 'T4_survival_replay': 3,
    })
    tk_tr, tk_va = split_by_sha(fmt_rows(sel_tk), args.seed + 77, {
        'A_nether_portal': 6, 'B_turn1_anti_idle': 7, 'C_protected_switch': 7,
        'D_smart_recovery': 2, 'E_anti_forgetting': 3,
    })

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'v11_tools.json').write_text(json.dumps(tools_bundle, ensure_ascii=False, indent=2) + '\n')

    def summarize(subset, is_thinking=False):
        if is_thinking:
            ch_sk = Counter()
            for r in subset:
                pl = r['chosen'][0]['tool_calls'][0]['function']['arguments']['payload'].lower()
                sk = next((s for s in sorted(CLEAN_SKILLS) if s in pl), 'other')
                ch_sk[sk] += 1
            return {
                'pairs': len(subset), 'trajectories': len({r['source_sha256'] for r in subset}),
                'buckets': dict(Counter(r['bucket'] for r in subset)),
                'categories': dict(Counter(r['category'] for r in subset)),
                'chosen_skills': dict(ch_sk),
            }
        return {
            'pairs': len(subset), 'trajectories': len({r['source_sha256'] for r in subset}),
            'buckets': dict(Counter(r['bucket'] for r in subset)),
            'categories': dict(Counter(r['category'] for r in subset)),
            'chosen_tools': dict(Counter(r['chosen'][0]['tool_calls'][0]['function']['name'] for r in subset)),
            'rejected_tools': dict(Counter(r['rejected'][0]['tool_calls'][0]['function']['name'] for r in subset)),
        }

    manifest = {
        'seed': args.seed, 'max_tail': args.max_tail, 'split_group': 'source_sha256',
        'blind_seeds_blocked': sorted(int(s) for s in BLIND_SEEDS),
        'roles': {},
    }
    for role, tr, va, is_th in (('thinking', th_tr, th_va, True), ('task', tk_tr, tk_va, False)):
        for split, subset in (('train', tr), ('valid', va)):
            out_p = args.output / f'{role}-{split}.jsonl'
            out_p.write_text('\n'.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) for r in subset) + '\n')
        manifest['roles'][role] = {
            'train': summarize(tr, is_th),
            'valid': summarize(va, is_th),
        }
    (args.output / 'dataset-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('\n=== BUILT CLEAN v13 ANTI-FORGETTING DPO DATASET ===')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
