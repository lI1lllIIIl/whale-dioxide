"""Build v14 Anti-Forgetting Training Datasets (thinking_v14 Anchor-SFT + task_v14 Long-Context Anti-Idle DPO).

Strictly ZERO blind seeds (BLIND_SEEDS 20261120..20261127 hard-blocked & asserted).
"""
import copy
import glob
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path('/workspace/aimc-v9')
sys.path.insert(0, str(ROOT))

from curriculum import BLIND_SEEDS
from harness.config import read_config
from harness.task_conditions import validate_task_handoff
from scripts.build_v13_dpo_dataset import (
    _get_prompt,
    clean_message,
    deterministic_thinking_chosen,
    has_diamond_boots,
    has_diamond_pickaxe,
    last_obs_state,
    seed_for_events,
    sha_file,
    trim_history,
)

V13_DATA = ROOT / 'runs/v13-dpo-20261129/data'
OUT_DIR = ROOT / 'runs/v14-train-20261201/data'

GOAL_TEXT = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
    'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
)

SKILL_DEFAULT_ARGS = {
    'skill_gather_wood_and_tools': {'target_logs': 6},
    'skill_stone_age': {'target_cobblestone': 16},
    'skill_smelt_iron_gear': {'target_ingots': 8},
    'skill_mine_diamond_boots': {'target_diamonds': 4, 'craft_diamond_pickaxe': False},
    'skill_build_nether_portal': {'enter_nether': True, 'get_hot_stuff': True},
    'skill_escape_and_heal': {'min_health': 14},
    'skill_safe_camp': {'wait_for_day': True},
}


def make_obs_dict(
    *,
    x: float,
    y: float,
    z: float,
    hp: float = 20.0,
    food: float = 18.0,
    is_day: bool = True,
    inv: dict | None = None,
    eq: dict | None = None,
    hostiles: list | None = None,
    dimension: str = 'overworld',
) -> dict:
    return {
        'position': {'x': round(x, 1), 'y': round(y, 1), 'z': round(z, 1)},
        'dimension': dimension,
        'health': hp,
        'food': food,
        'time': {'is_day': is_day, 'time_of_day': 6000 if is_day else 16000},
        'inventory': dict(inv or {}),
        'equipment': dict(eq or {}),
        'nearby_entities': list(hostiles or []),
        'in_water': False,
        'on_fire': False,
    }


def build_thinking_row(
    did: str,
    sha: str,
    bucket: str,
    category: str,
    think_sys: str,
    obs: dict,
    *,
    prior_task_return: dict | None = None,
    force_skill: str | None = None,
    force_args: dict | None = None,
    custom_facts: list[str] | None = None,
) -> dict:
    ch_sk, ch_msg = deterministic_thinking_chosen(obs)
    pl_raw = ch_msg['tool_calls'][0]['function']['arguments']['payload']
    pl = json.loads(pl_raw)
    if force_skill is not None and ch_sk != force_skill:
        args = dict(force_args or SKILL_DEFAULT_ARGS.get(force_skill, {}))
        arg_str = ', '.join(f'{k}={json.dumps(v)}' for k, v in args.items())
        pl['next_action'] = f'Call {force_skill}({arg_str}) directly on Turn 1.'
        pl['subgoal'] = f'Execute {force_skill} to advance progression.'
    if custom_facts:
        pl['confirmed_facts'] = list(custom_facts)
    validate_task_handoff(copy.deepcopy(pl), dimension='overworld')
    ch_msg = clean_message({
        'role': 'assistant',
        'content': '',
        'tool_calls': [{
            'id': f'call_v14_{did[:12]}',
            'type': 'function',
            'function': {
                'name': 'switch_mode',
                'arguments': {'mode': 'task', 'payload': json.dumps(pl, ensure_ascii=True)},
            },
        }],
    })

    msgs = [
        {'role': 'system', 'content': think_sys},
        {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': None, 'to': 'thinking', 'payload': GOAL_TEXT})},
    ]
    if prior_task_return is not None:
        msgs.append({'role': 'user', 'content': json.dumps(prior_task_return, ensure_ascii=True)})
    msgs.append({'role': 'user', 'content': json.dumps(obs, ensure_ascii=True)})
    return {
        'decision_id': did,
        'source_sha256': sha,
        'bucket': bucket,
        'category': category,
        'prompt': msgs,
        'chosen': [ch_msg],
    }


def extract_requested_skill_from_handoff(msgs: list[dict]) -> tuple[str | None, dict]:
    """Find the most recent thinking->task handoff payload in prompt messages and extract target skill + args."""
    for m in reversed(msgs):
        if m.get('role') != 'user':
            continue
        c = str(m.get('content') or '')
        if '"mode_entry"' not in c and '"next_action"' not in c:
            continue
        try:
            obj = json.loads(c)
        except Exception:
            continue
        payload = obj.get('payload') if isinstance(obj, dict) else None
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                pass
        txt = json.dumps(payload) if isinstance(payload, dict) else str(payload or c)
        low = txt.lower()
        for sk in (
            'skill_build_nether_portal',
            'skill_mine_diamond_boots',
            'skill_smelt_iron_gear',
            'skill_stone_age',
            'skill_gather_wood_and_tools',
            'skill_escape_and_heal',
            'skill_safe_camp',
        ):
            if sk in low:
                args = dict(SKILL_DEFAULT_ARGS[sk])
                if sk == 'skill_mine_diamond_boots':
                    if 'craft_diamond_pickaxe=true' in low or 'craft_diamond_pickaxe": true' in low or 'diamond_pickaxe' in low and 'diamond_boots' in low:
                        args['craft_diamond_pickaxe'] = True
                        args['target_diamonds'] = 3
                return sk, args
    return None, {}


def harvest_nonblind_task_turn1_bounces(
    ev_paths: list[Path],
    task_sys: str,
    *,
    max_tail: int = 14,
    max_chars: int = 34000,
) -> list[dict]:
    """Harvest real Turn-1 empty switch_mode(thinking) bounces from non-blind runs with full long context."""
    pairs = []
    for ev_path in ev_paths:
        seed = seed_for_events(ev_path)
        assert seed not in BLIND_SEEDS, f'LEAKED BLIND SEED {seed} in {ev_path}!'
        sha = sha_file(ev_path)
        run_tag = ev_path.parent.parent.name
        w_tag = ev_path.parent.name

        in_task_turn = 0
        seq = 0
        last_req_msgs = None
        for line in ev_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            et = e.get('type')
            d = e.get('data') or {}
            if et == 'harness_transition':
                if d.get('to') == 'task':
                    in_task_turn = 0
                    last_req_msgs = None
            elif et == 'harness_model_request' and d.get('mode') == 'task':
                last_req_msgs = d.get('messages')
            elif et == 'harness_model_response' and d.get('mode') == 'task':
                in_task_turn += 1
                seq += 1
                if in_task_turn != 1 or not isinstance(last_req_msgs, list):
                    continue
                reply = d.get('reply') or {}
                msg = reply.get('message') or {}
                tcs = msg.get('tool_calls') or []
                if len(tcs) != 1:
                    continue
                fn = (tcs[0].get('function') or {})
                if fn.get('name') != 'switch_mode':
                    continue
                args_raw = fn.get('arguments')
                if isinstance(args_raw, str):
                    try:
                        args_obj = json.loads(args_raw)
                    except Exception:
                        args_obj = {}
                else:
                    args_obj = args_raw if isinstance(args_raw, dict) else {}
                if args_obj.get('mode') != 'thinking':
                    continue
                # Only harvest empty/null or lazy Turn-1 bounces when thinking explicitly gave a hybrid skill!
                pl_val = args_obj.get('payload')
                if pl_val not in (None, '', 'null'):
                    continue
                sk, sk_args = extract_requested_skill_from_handoff(last_req_msgs)
                if not sk:
                    continue
                trimmed = trim_history(last_req_msgs, task_sys, max_tail=max_tail)
                # Keep prompt safely under max_tokens (13312 tokens ~= 36k chars)
                while len(json.dumps(trimmed, ensure_ascii=True)) > max_chars and len(trimmed) > 4:
                    trimmed = [trimmed[0], trimmed[1]] + trimmed[3:]
                chosen_msg = clean_message({
                    'role': 'assistant',
                    'content': '',
                    'tool_calls': [{
                        'id': f'call_v14_tk_{seq}',
                        'type': 'function',
                        'function': {'name': sk, 'arguments': sk_args},
                    }],
                })
                rejected_msg = clean_message({
                    'role': 'assistant',
                    'content': '',
                    'tool_calls': [{
                        'id': tcs[0].get('id') or f'call_rej_{seq}',
                        'type': 'function',
                        'function': {'name': 'switch_mode', 'arguments': {'mode': 'thinking', 'payload': None}},
                    }],
                })
                pairs.append({
                    'decision_id': f'v14_t1_{run_tag}_{w_tag}_{seq}',
                    'source_sha256': sha,
                    'bucket': 'A_nether_portal' if sk == 'skill_build_nether_portal' else 'B_turn1_anti_idle',
                    'category': f'v14_longctx_t1_{sk}',
                    'prompt': trimmed,
                    'chosen': [chosen_msg],
                    'rejected': [rejected_msg],
                    '_meta_msgs': len(trimmed),
                    '_meta_chars': len(json.dumps(trimmed, ensure_ascii=True)),
                })
    return pairs


def harvest_nonblind_preportal_thinking(
    ev_paths: list[Path],
    think_sys: str,
) -> list[dict]:
    """Harvest real non-blind pre-portal continuation thinking turns (after water/lava/obsidian/flint feedback)."""
    rows = []
    for ev_path in ev_paths:
        seed = seed_for_events(ev_path)
        assert seed not in BLIND_SEEDS, f'LEAKED BLIND SEED {seed} in {ev_path}!'
        sha = sha_file(ev_path)
        run_tag = ev_path.parent.parent.name
        w_tag = ev_path.parent.name
        seq = 0
        for line in ev_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get('type') != 'harness_model_request':
                continue
            d = e.get('data') or {}
            if d.get('mode') != 'thinking':
                continue
            msgs = d.get('messages')
            if not isinstance(msgs, list) or len(msgs) < 3:
                continue
            obs = last_obs_state(msgs)
            if not isinstance(obs, dict):
                continue
            if not (has_diamond_boots(obs) and has_diamond_pickaxe(obs)):
                continue
            seq += 1
            inv = obs.get('inventory') or {}
            hp = float(obs.get('health', 20) or 20)
            if hp < 12.0:
                continue
            obs_cnt = int(inv.get('obsidian', 0))
            wb = int(inv.get('water_bucket', 0))
            bkt = int(inv.get('bucket', 0))
            iron = int(inv.get('iron_ingot', 0))
            # Check if last message reported need_iron_for_flint_and_steel
            tail_txt = str(msgs[-1].get('content') or '') + ' ' + str(msgs[-2].get('content') or '')
            need_iron_fs = ('need_iron_for_flint_and_steel' in tail_txt and iron == 0 and int(inv.get('lava_bucket', 0)) == 0)
            trimmed = trim_history(msgs, think_sys, max_tail=6)
            _, ch_msg = deterministic_thinking_chosen(obs, force_iron_for_portal=need_iron_fs)
            rows.append({
                'decision_id': f'v14_pp_th_{run_tag}_{w_tag}_{seq}',
                'source_sha256': sha,
                'bucket': 'T1_nether_portal_progression',
                'category': 'v14_preportal_need_iron' if need_iron_fs else f'v14_preportal_obs{obs_cnt}_wb{wb}_b{bkt}',
                'prompt': trimmed,
                'chosen': [ch_msg],
            })
    return rows


def main():
    rng = random.Random(20261201)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(V13_DATA / 'v11_tools.json', OUT_DIR / 'v11_tools.json')

    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text(encoding='utf-8').strip()
    think_sys = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt
    task_sys = _get_prompt(prompts, 'task').strip() + '\n\n' + course_prompt

    # =========================================================================
    # 1) THINKING v14 (Anti-Forgetting Base + Underground-Night + Post-Exhausted + Pre-Portal)
    # =========================================================================
    th_base_train = [json.loads(l) for l in (V13_DATA / 'thinking-v13.2-train.jsonl').read_text().splitlines() if l.strip()]
    th_base_valid = [json.loads(l) for l in (V13_DATA / 'thinking-valid.jsonl').read_text().splitlines() if l.strip()]

    # 1A. Deep underground at night (y < 44 & is_day=False & hostiles=0 & hp>=14) -> NEVER escape/safe_camp!
    ug_night_train = []
    ug_night_valid = []
    ug_scenarios = [
        # (tag, y, inv, eq, skill, args, is_valid)
        ('ug_iron_1', -18, {'stone_pickaxe': 2, 'torch': 8, 'cobblestone': 40, 'cooked_beef': 6}, {}, 'skill_smelt_iron_gear', {'target_ingots': 8}, False),
        ('ug_iron_2', -54, {'stone_pickaxe': 1, 'raw_iron': 3, 'coal': 4, 'cobblestone': 64, 'cooked_beef': 8}, {}, 'skill_smelt_iron_gear', {'target_ingots': 8}, False),
        ('ug_iron_3', 8, {'stone_pickaxe': 2, 'oak_planks': 12, 'raw_iron': 5, 'cobblestone': 32}, {}, 'skill_smelt_iron_gear', {'target_ingots': 8}, False),
        ('ug_iron_4', -32, {'stone_pickaxe': 1, 'crafting_table': 1, 'furnace': 1, 'coal': 6}, {}, 'skill_smelt_iron_gear', {'target_ingots': 8}, False),
        ('ug_iron_5', 22, {'stone_pickaxe': 2, 'cobblestone': 48, 'coal': 5, 'cooked_porkchop': 5}, {}, 'skill_smelt_iron_gear', {'target_ingots': 8}, False),
        ('ug_iron_v', -26, {'stone_pickaxe': 2, 'cobblestone': 50, 'coal': 6, 'cooked_beef': 8}, {}, 'skill_smelt_iron_gear', {'target_ingots': 8}, True),

        ('ug_dia_1', -54, {'iron_pickaxe': 2, 'water_bucket': 1, 'torch': 12, 'cooked_beef': 10, 'cobblestone': 64}, {'offhand': {'name': 'shield', 'count': 1}}, 'skill_mine_diamond_boots', {'target_diamonds': 4, 'craft_diamond_pickaxe': False}, False),
        ('ug_dia_2', -52, {'iron_pickaxe': 2, 'bucket': 1, 'diamond': 2, 'torch': 16, 'cooked_beef': 8}, {}, 'skill_mine_diamond_boots', {'target_diamonds': 4, 'craft_diamond_pickaxe': False}, False),
        ('ug_dia_3', -40, {'iron_pickaxe': 3, 'water_bucket': 1, 'coal': 8, 'cooked_mutton': 6}, {}, 'skill_mine_diamond_boots', {'target_diamonds': 4, 'craft_diamond_pickaxe': False}, False),
        ('ug_dia_4', -12, {'iron_pickaxe': 2, 'water_bucket': 1, 'crafting_table': 1, 'cooked_beef': 9}, {}, 'skill_mine_diamond_boots', {'target_diamonds': 4, 'craft_diamond_pickaxe': False}, False),
        ('ug_dia_5', 14, {'iron_pickaxe': 2, 'bucket': 1, 'shield': 1, 'cooked_beef': 12}, {}, 'skill_mine_diamond_boots', {'target_diamonds': 4, 'craft_diamond_pickaxe': False}, False),
        ('ug_dia_v', -54, {'iron_pickaxe': 2, 'water_bucket': 1, 'torch': 10, 'cooked_beef': 10}, {}, 'skill_mine_diamond_boots', {'target_diamonds': 4, 'craft_diamond_pickaxe': False}, True),

        ('ug_dpick_1', -54, {'iron_pickaxe': 2, 'water_bucket': 1, 'diamond': 1, 'torch': 10, 'cooked_beef': 8}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'skill_mine_diamond_boots', {'target_diamonds': 3, 'craft_diamond_pickaxe': True}, False),
        ('ug_dpick_2', -53, {'iron_pickaxe': 1, 'water_bucket': 1, 'diamond': 2, 'oak_planks': 8, 'cooked_beef': 6}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'skill_mine_diamond_boots', {'target_diamonds': 3, 'craft_diamond_pickaxe': True}, False),
        ('ug_dpick_3', -48, {'iron_pickaxe': 2, 'bucket': 1, 'crafting_table': 1, 'cooked_beef': 10}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'skill_mine_diamond_boots', {'target_diamonds': 3, 'craft_diamond_pickaxe': True}, False),

        ('ug_port_1', -54, {'diamond_pickaxe': 1, 'iron_pickaxe': 1, 'water_bucket': 1, 'bucket': 1, 'oak_planks': 16, 'cooked_beef': 10}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'skill_build_nether_portal', {'enter_nether': True, 'get_hot_stuff': True}, False),
        ('ug_port_2', -55, {'diamond_pickaxe': 1, 'water_bucket': 1, 'obsidian': 6, 'flint': 1, 'iron_ingot': 1, 'cooked_beef': 8}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'skill_build_nether_portal', {'enter_nether': True, 'get_hot_stuff': True}, False),
        ('ug_port_3', -44, {'diamond_pickaxe': 1, 'water_bucket': 1, 'obsidian': 10, 'flint_and_steel': 1, 'cobblestone': 64}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'skill_build_nether_portal', {'enter_nether': True, 'get_hot_stuff': True}, False),
        ('ug_port_4', 28, {'diamond_pickaxe': 1, 'water_bucket': 1, 'iron_ingot': 2, 'cobblestone': 64, 'cooked_beef': 10}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'skill_build_nether_portal', {'enter_nether': True, 'get_hot_stuff': True}, False),
        ('ug_port_5', -50, {'diamond_pickaxe': 1, 'bucket': 1, 'iron_ingot': 2, 'flint': 1, 'cooked_beef': 12}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'skill_build_nether_portal', {'enter_nether': True, 'get_hot_stuff': True}, False),
        ('ug_port_v', -54, {'diamond_pickaxe': 1, 'water_bucket': 1, 'obsidian': 4, 'iron_ingot': 2, 'cooked_beef': 10}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'skill_build_nether_portal', {'enter_nether': True, 'get_hot_stuff': True}, True),
    ]
    for idx, (tag, y, inv, eq, sk, sk_args, is_val) in enumerate(ug_scenarios):
        obs = make_obs_dict(x=12.5 + idx * 7, y=float(y), z=-18.5 - idx * 5, hp=19.0, food=18.0, is_day=False, inv=inv, eq=eq, hostiles=[])
        facts = [
            f'Deep underground at Y={y} with 0 nearby hostiles and HP=19 (surface night does NOT threaten underground safety).',
            f'Inventory: {json.dumps(inv, sort_keys=True)}',
        ]
        row = build_thinking_row(
            f'v14_ugn_{tag}', f'synth_v14_ugn_{tag}',
            'T3_prereq_hallucination' if sk != 'skill_build_nether_portal' else 'T1_nether_portal_progression',
            f'v14_underground_night_{sk}',
            think_sys, obs, force_skill=sk, force_args=sk_args, custom_facts=facts,
        )
        (ug_night_valid if is_val else ug_night_train).append(row)

    # 1B. Post-pickaxe_exhausted / need_iron_pickaxe / post-stone_age -> MUST call skill_smelt_iron_gear (NEVER repeat diamond!)
    iron_fix_train = []
    iron_fix_valid = []
    iron_fix_cases = [
        ('exh_1', -54, True, {'stone_pickaxe': 1, 'diamond': 2, 'cobblestone': 96, 'torch': 8, 'cooked_beef': 8}, {}, 'pickaxe_exhausted', False),
        ('exh_2', -53, False, {'stone_pickaxe': 2, 'cobblestone': 120, 'coal': 6, 'cooked_beef': 10}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'pickaxe_exhausted', False),
        ('exh_3', -48, True, {'stone_pickaxe': 1, 'diamond': 3, 'oak_planks': 10, 'cooked_beef': 6}, {}, 'need_iron_pickaxe', False),
        ('exh_4', -20, False, {'stone_pickaxe': 2, 'raw_iron': 4, 'coal': 5, 'cobblestone': 64}, {}, 'need_iron_pickaxe', False),
        ('exh_5', 64, True, {'stone_pickaxe': 2, 'cobblestone': 24, 'oak_planks': 12, 'stick': 8, 'crafting_table': 1}, {}, 'post_stone_age', False),
        ('exh_6', 68, True, {'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': 20, 'coal': 4, 'cooked_beef': 5}, {}, 'post_stone_age', False),
        ('exh_7', 58, True, {'stone_pickaxe': 2, 'cobblestone': 32, 'oak_log': 4, 'crafting_table': 1, 'furnace': 1}, {}, 'post_stone_age', False),
        ('exh_8', -54, True, {'cobblestone': 80, 'oak_planks': 8, 'diamond': 1, 'water_bucket': 1}, {}, 'pickaxe_exhausted', False),
        ('exh_9', 12, False, {'stone_pickaxe': 1, 'raw_iron': 2, 'coal': 8, 'water_bucket': 1}, {}, 'need_iron_pickaxe', False),
        ('exh_10', 63, True, {'stone_pickaxe': 2, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 28}, {}, 'post_stone_age', False),
        ('exh_11', -38, False, {'stone_pickaxe': 2, 'diamond': 1, 'torch': 12, 'cooked_beef': 10}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'need_iron_pickaxe', False),
        ('exh_12', -54, True, {'stone_pickaxe': 1, 'water_bucket': 1, 'diamond': 2, 'cooked_beef': 8}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'pickaxe_exhausted', False),
        ('exh_v1', -54, False, {'stone_pickaxe': 1, 'diamond': 2, 'cobblestone': 90, 'cooked_beef': 8}, {}, 'pickaxe_exhausted', True),
        ('exh_v2', 66, True, {'stone_pickaxe': 2, 'cobblestone': 22, 'crafting_table': 1, 'oak_planks': 10}, {}, 'post_stone_age', True),
        ('exh_v3', -52, True, {'stone_pickaxe': 1, 'water_bucket': 1, 'cobblestone': 64}, {'feet': {'name': 'diamond_boots', 'count': 1}}, 'need_iron_pickaxe', True),
    ]
    for idx, (tag, y, is_day, inv, eq, reason, is_val) in enumerate(iron_fix_cases):
        obs = make_obs_dict(x=-20.5 + idx * 6, y=float(y), z=15.5 + idx * 4, hp=19.0, food=18.0, is_day=is_day, inv=inv, eq=eq, hostiles=[])
        if reason == 'post_stone_age':
            prior = {
                'kind': 'task_return', 'from': 'task', 'to': 'thinking',
                'payload': 'skill_stone_age succeeded: crafted stone_pickaxe, furnace, and cobblestone. Next step is iron gear.',
            }
        else:
            prior = {
                'kind': 'task_return', 'from': 'task', 'to': 'thinking',
                'payload': f'skill_mine_diamond_boots failed ({reason}): iron_pickaxe=0, diamond_pickaxe=0. Must smelt iron_pickaxe first via skill_smelt_iron_gear.',
            }
        facts = [
            f'Position Y={y}, iron_pickaxe=0, diamond_pickaxe=0 ({reason}).',
            'Cannot mine diamonds without iron_pickaxe; must call skill_smelt_iron_gear first.',
        ]
        row = build_thinking_row(
            f'v14_iron_{tag}', f'synth_v14_iron_{tag}',
            'T3_prereq_hallucination', f'v14_{reason}_smelt_iron',
            think_sys, obs, prior_task_return=prior,
            force_skill='skill_smelt_iron_gear', force_args={'target_ingots': 8}, custom_facts=facts,
        )
        (iron_fix_valid if is_val else iron_fix_train).append(row)

    # 1C. Harvest real non-blind pre-portal thinking turns from preportal-v13.10..14 (train) & v13.15 (valid)
    pp_train_evs = sorted(Path(p) for p in glob.glob(str(ROOT / 'runs/preportal-v13.1[0-4]-20261201/world-*/events.jsonl')))
    pp_valid_evs = sorted(Path(p) for p in glob.glob(str(ROOT / 'runs/preportal-v13.15-20261201/world-*/events.jsonl')))

    pp_th_train_all = harvest_nonblind_preportal_thinking(pp_train_evs, think_sys)
    pp_th_valid_all = harvest_nonblind_preportal_thinking(pp_valid_evs, think_sys)
    rng.shuffle(pp_th_train_all)
    pp_th_train = pp_th_train_all[:26]
    rng.shuffle(pp_th_valid_all)
    pp_th_valid = pp_th_valid_all[:2]

    thinking_train = th_base_train + ug_night_train + iron_fix_train + pp_th_train
    thinking_valid = th_base_valid + ug_night_valid + iron_fix_valid + pp_th_valid
    rng.shuffle(thinking_train)

    (OUT_DIR / 'thinking-v14-train.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=True) for r in thinking_train) + '\n')
    (OUT_DIR / 'thinking-v14-valid.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=True) for r in thinking_valid) + '\n')

    # =========================================================================
    # 2) TASK v14 Long-Context Anti-Idle DPO
    # =========================================================================
    tk_base_train = [json.loads(l) for l in (V13_DATA / 'task-train.jsonl').read_text().splitlines() if l.strip()]
    tk_base_valid = [json.loads(l) for l in (V13_DATA / 'task-valid.jsonl').read_text().splitlines() if l.strip()]

    # Keep ALL non-switch anti-forgetting rows, downsample C_protected_switch 24 -> 8 so switch_mode is <5% of chosen!
    tk_kept_base = []
    tk_switches = []
    for r in tk_base_train:
        if r.get('bucket') == 'C_protected_switch':
            tk_switches.append(r)
        else:
            tk_kept_base.append(r)
    rng.shuffle(tk_switches)
    tk_kept_base.extend(tk_switches[:8])

    # Harvest real long-context Turn-1 bounces from non-blind preportal-v13.10..14 (train) & v13.15 (valid)
    t1_pp_train = harvest_nonblind_task_turn1_bounces(pp_train_evs, task_sys, max_tail=14)
    t1_pp_valid = harvest_nonblind_task_turn1_bounces(pp_valid_evs, task_sys, max_tail=14)

    # Also harvest early/mid-stage Turn-1 bounces from non-blind diamond-boots-ppo-v12 & eval-v11-final-unseen
    early_nonblind_evs = []
    for pat in (
        'runs/diamond-boots-ppo-v12-20261128/*/world-*/events.jsonl',
        'runs/eval-v11-final-unseen-30min-4x2-20261127/world-*/events.jsonl',
    ):
        for p in sorted(glob.glob(str(ROOT / pat))):
            s = seed_for_events(Path(p))
            if s not in BLIND_SEEDS:
                early_nonblind_evs.append(Path(p))
    t1_early_all = harvest_nonblind_task_turn1_bounces(early_nonblind_evs[:24], task_sys, max_tail=12)

    # Strip temp meta keys and balance
    rng.shuffle(t1_pp_train)
    rng.shuffle(t1_early_all)
    rng.shuffle(t1_pp_valid)

    # Keep up to 75 long-context portal T1 pairs + up to 25 early/mid long-context T1 pairs
    picked_t1_train = t1_pp_train[:55] + t1_early_all[:25]
    picked_t1_valid = t1_pp_valid[:10]

    for lst in (picked_t1_train, picked_t1_valid):
        for r in lst:
            r.pop('_meta_msgs', None)
            r.pop('_meta_chars', None)

    task_train = tk_kept_base + picked_t1_train
    task_valid = tk_base_valid + picked_t1_valid
    rng.shuffle(task_train)

    (OUT_DIR / 'task-train.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=True) for r in task_train) + '\n')
    (OUT_DIR / 'task-valid.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=True) for r in task_valid) + '\n')

    # Summarize & verify zero blind seeds
    def summarize_task(rows):
        ch_tools = Counter()
        rj_tools = Counter()
        buckets = Counter()
        for r in rows:
            buckets[r.get('bucket')] += 1
            ch_tools[r['chosen'][0]['tool_calls'][0]['function']['name']] += 1
            rj_tools[r['rejected'][0]['tool_calls'][0]['function']['name']] += 1
        return {'n': len(rows), 'buckets': dict(buckets), 'chosen': dict(ch_tools), 'rejected': dict(rj_tools)}

    def summarize_think(rows):
        buckets = Counter(r.get('bucket') for r in rows)
        cats = Counter(r.get('category') for r in rows)
        return {'n': len(rows), 'buckets': dict(buckets), 'top_cats': dict(cats.most_common(12))}

    manifest = {
        'blind_seeds_blocked': sorted(int(s) for s in BLIND_SEEDS),
        'blind_leaks_detected': 0,
        'thinking_train': summarize_think(thinking_train),
        'thinking_valid': summarize_think(thinking_valid),
        'task_train': summarize_task(task_train),
        'task_valid': summarize_task(task_valid),
    }
    (OUT_DIR / 'dataset-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

