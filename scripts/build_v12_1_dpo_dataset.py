"""Build anti-forgetting v12.1 Task continuation DPO+NLL dataset (continuing from v12-ppo 65-task).

Design goals:
1. STRICT ZERO BLIND-SEED LEAKAGE: hard-blocks BLIND_SEEDS (20261120..20261127) and any eval-* directory.
2. Balanced 4-bucket composition to cut Turn-1 idle bounce (51.3% -> ~20%) WITHOUT breaking Turn-2+ error handoffs
   (avoiding v11.1-dpo's over-suppression of switch_mode):
   - Bucket A (~45%): task_turn1_anti_idle (Turn-1 healthy prerequisite-satisfied bounce: rejected=switch_mode, chosen=phase skill,
     including post-boots diamond_pickaxe progression).
   - Bucket B (~30%): task_protected_switch_mode (Turn-2+ repeat-fail / missing-prereq / no-food-animal: chosen=switch_mode,
     rejected=failing/looping skill). Explicitly preserves clean handbacks!
   - Bucket C (~10%): task_smart_recovery (need_iron_pickaxe -> skill_smelt_iron_gear; low-HP/night -> skill_escape_and_heal).
   - Bucket D (~15%): task_anti_forgetting_replay (primitive relapse / hallucinated tool -> composite skill).
3. Matches live Task runtime: history_turns=4 (max_tail=5) and live tool schema including craft_diamond_pickaxe.
4. Strict source_sha256 train/valid split (zero trajectory overlap).
"""
import argparse
import copy
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from curriculum import BLIND_SEEDS
from harness.config import read_config
from harness.hybrid_skills import HYBRID_TOOLS

ROOT = Path('/workspace/aimc-v9')
BASE_V11_TOOLS = ROOT / 'runs/v11-sft/data/v11_tools.json'

CLEAN_SKILLS = {
    'skill_gather_wood_and_tools',
    'skill_stone_age',
    'skill_smelt_iron_gear',
    'skill_mine_diamond_boots',
    'skill_safe_camp',
    'skill_escape_and_heal',
    'skill_hunt_food',
}
SKIP_SKILLS = {'skill_build_nether_portal', 'watch_blocks'}
PRIMITIVE_RELAPSE_TOOLS = {
    'craft', 'place_nearby', 'place_block', 'find_blocks', 'collect_blocks',
    'dig_block', 'dig_staircase', 'dig_tunnel', 'smelt',
}
INFRA_CODES = {'interrupted', 'not_ready', 'wrong_server', 'backend_unavailable', 'timeout', 'not_connected'}
# ONLY pre-observable errors (100% predictable from live obs BEFORE calling the skill)
# may reject a 1st-attempt call. Runtime outcomes like skill_incomplete/pickaxe_exhausted
# are ONLY rejected on Turn 2+ repeat_fail_loop (streak >= 2) to guarantee ZERO label contradiction!
PRE_OBSERVABLE_SWITCH_ERRS = {
    'need_raw_iron_or_ingots',
    'missing_wooden_pickaxe',
    'underground_no_trees',
    'no_food_animal_in_observation',
    'invalid_arguments',
}
PORTAL_KEYWORDS = (
    'nether_portal', 'nether portal', 'obsidian', 'flint_and_steel', 'flint and steel',
    'gravel', 'watch_blocks', 'skill_build_nether_portal', 'enter the nether',
)
STRIP_MSG_KEYS = ('refusal', 'annotations', 'audio', 'function_call', 'reasoning')
STRIP_TC_KEYS = ('_coordinate_frame',)


def sha_file(p: Path) -> str:
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build_live_tools_bundle() -> dict:
    """Refresh task_tools with live HYBRID_SKILL_TOOLS schemas (adds craft_diamond_pickaxe)."""
    bundle = json.loads(BASE_V11_TOOLS.read_text())
    live_by_name = {t['name']: copy.deepcopy(t) for t in HYBRID_TOOLS}
    updated_task = []
    for t in bundle['task_tools']:
        nm = t['name']
        if nm in live_by_name:
            updated_task.append(live_by_name[nm])
        else:
            updated_task.append(t)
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


def nearby_hostile_count(obs: dict, max_dist: float = 12.0) -> int:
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


def phase_skill_for_obs(obs: dict, active_subgoal: str = '', err_code: str | None = None) -> tuple[str, dict]:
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
    dia_picks = int(inv.get('diamond_pickaxe', 0))
    stone_picks = int(inv.get('stone_pickaxe', 0))
    wood_picks = int(inv.get('wooden_pickaxe', 0))
    boots = has_diamond_boots(obs)

    # Post-boots progression to diamond_pickaxe
    if boots and dia_picks == 0 and iron_picks >= 1:
        return 'skill_mine_diamond_boots', {'target_y': -54, 'max_segments': 36, 'craft_diamond_pickaxe': True}
    # If already has both boots and diamond_pickaxe, hand back to thinking (do not force idle mining)
    if boots and dia_picks >= 1:
        return 'switch_mode', {'mode': 'thinking', 'payload': None}

    # Explicit backup iron pickaxe / iron gear request when iron_picks == 1 and stone/iron available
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


def make_tool_msg(fn: str, args: dict) -> dict:
    return {
        'role': 'assistant',
        'content': '',
        'tool_calls': [{
            'id': 'call_dpo_v12_1',
            'type': 'function',
            'function': {'name': fn, 'arguments': args},
        }],
    }


def extract_task_candidates(ev_path: Path, task_sys: str, source_tag: str, max_tail: int, allow_portal_filter: bool):
    if any(part.startswith('eval-') for part in ev_path.parts):
        raise ValueError(f'EVAL DIRECTORY BLOCKED: {ev_path}')
    seed = seed_for_events(ev_path)
    if seed is not None and seed in BLIND_SEEDS:
        raise ValueError(f'BLIND SEED LEAK BLOCKED: {ev_path} has blind seed {seed}')

    src_sha = sha_file(ev_path)
    cands = []
    last_task_msgs = None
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
        elif ev == 'harness_model_request' and data.get('mode') == 'task':
            last_task_msgs = data.get('messages') or []
        elif ev == 'harness_model_response' and data.get('mode') == 'task':
            if not last_task_msgs:
                continue
            obs = last_obs_state(last_task_msgs)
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

            if fn in SKIP_SKILLS or (allow_portal_filter and any(kw in active_task_subgoal for kw in PORTAL_KEYWORDS)):
                if fn != 'switch_mode':
                    acted_in_task_visit = True
                last_tk_decision = None
                continue

            seq += 1
            trimmed = trim_history(last_task_msgs, task_sys, max_tail=max_tail)
            rej_msg = clean_message({
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': tc.get('id', f'rej_{seq}'), 'type': 'function', 'function': {'name': fn, 'arguments': parsed_args}}],
            })
            base_rec = {
                'decision_id': f'{source_tag}_{ev_path.parent.name}_tk_{seq}',
                'source_sha256': src_sha,
                'prompt': trimmed,
                'rejected': [rej_msg],
                'obs': obs,
                'fn': fn,
                'subgoal': active_task_subgoal,
            }

            if fn == 'switch_mode':
                # Bucket A: Turn-1 Anti-Idle ONLY when healthy, prerequisites strictly satisfied, and subgoal agrees!
                if not acted_in_task_visit and parsed_args.get('mode') == 'thinking':
                    hp = float(obs.get('health', 20))
                    close_hostiles = nearby_hostile_count(obs, 8.0)
                    cand_fn, cand_args = phase_skill_for_obs(obs, active_task_subgoal)
                    is_survival_sub = ('skill_escape_and_heal' in active_task_subgoal or 'skill_safe_camp' in active_task_subgoal)
                    if cand_fn in CLEAN_SKILLS:
                        # Subgoal must explicitly match cand_fn (or post-boots diamond_pickaxe continuation)
                        sub_matches = (cand_fn in active_task_subgoal) or (
                            cand_fn == 'skill_mine_diamond_boots'
                            and cand_args.get('craft_diamond_pickaxe')
                            and ('diamond_pickaxe' in active_task_subgoal or 'skill_mine_diamond_boots' in active_task_subgoal)
                        )
                        healthy_ok = (hp >= 13 and close_hostiles == 0) or (is_survival_sub and cand_fn in ('skill_escape_and_heal', 'skill_safe_camp'))
                        if sub_matches and healthy_ok:
                            rec = dict(base_rec)
                            tag = 'task_turn1_post_boots_dpick' if cand_args.get('craft_diamond_pickaxe') else f'task_turn1_idle_{cand_fn}'
                            rec['bucket'] = 'A_turn1_anti_idle'
                            rec['category'] = tag
                            rec['chosen'] = [make_tool_msg(cand_fn, cand_args)]
                            cands.append(rec)
                last_tk_decision = None
            elif fn in PRIMITIVE_RELAPSE_TOOLS:
                cand_fn, cand_args = phase_skill_for_obs(obs, active_task_subgoal)
                if cand_fn in CLEAN_SKILLS:
                    rec = dict(base_rec)
                    rec['bucket'] = 'D_anti_forgetting'
                    rec['category'] = 'task_primitive_relapse'
                    rec['chosen'] = [make_tool_msg(cand_fn, cand_args)]
                    cands.append(rec)
                acted_in_task_visit = True
                last_tk_decision = None
            elif fn not in CLEAN_SKILLS:
                cand_fn, cand_args = phase_skill_for_obs(obs, active_task_subgoal)
                if cand_fn in CLEAN_SKILLS:
                    rec = dict(base_rec)
                    rec['bucket'] = 'D_anti_forgetting'
                    rec['category'] = 'task_hallucinated_tool'
                    rec['chosen'] = [make_tool_msg(cand_fn, cand_args)]
                    cands.append(rec)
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
                    # Bucket C: Smart Recovery
                    if hp <= 11 or code in ('hostile_or_low_health', 'night_hostile_danger'):
                        if fn != 'skill_escape_and_heal':
                            rec = dict(last_tk_decision)
                            rec['bucket'] = 'C_smart_recovery'
                            rec['category'] = f'task_recover_escape_{code}'
                            rec['chosen'] = [make_tool_msg('skill_escape_and_heal', {'min_safe_distance': 16})]
                            cands.append(rec)
                    elif code == 'need_iron_pickaxe' and fn == 'skill_mine_diamond_boots':
                        rec = dict(last_tk_decision)
                        if int(inv.get('stone_pickaxe', 0)) >= 1 or int(inv.get('raw_iron', 0)) + int(inv.get('iron_ingot', 0)) >= 3:
                            rec['bucket'] = 'C_smart_recovery'
                            rec['category'] = 'task_recover_need_iron_pickaxe'
                            rec['chosen'] = [make_tool_msg('skill_smelt_iron_gear', {'target_ingots': 12})]
                        else:
                            rec['bucket'] = 'B_protected_switch'
                            rec['category'] = 'task_switch_need_iron_pickaxe'
                            rec['chosen'] = [make_tool_msg('switch_mode', {'mode': 'thinking', 'payload': None})]
                        cands.append(rec)
                    # Bucket B: Protected Legitimate switch_mode
                    elif streak >= 2:
                        rec = dict(last_tk_decision)
                        rec['bucket'] = 'B_protected_switch'
                        rec['category'] = 'task_repeat_fail_loop'
                        rec['chosen'] = [make_tool_msg('switch_mode', {'mode': 'thinking', 'payload': None})]
                        cands.append(rec)
                    elif code in PRE_OBSERVABLE_SWITCH_ERRS:
                        rec = dict(last_tk_decision)
                        rec['bucket'] = 'B_protected_switch'
                        rec['category'] = f'task_switch_{code}'
                        rec['chosen'] = [make_tool_msg('switch_mode', {'mode': 'thinking', 'payload': None})]
                        cands.append(rec)
                elif status == 'succeeded':
                    last_tk_fail_streak = (None, 0)
                last_tk_decision = None
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--primary-runs', nargs='+', type=Path, required=True)
    ap.add_argument('--aux-runs', nargs='*', type=Path, default=[])
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--max-tail', type=int, default=5)
    ap.add_argument('--seed', type=int, default=20261129)
    ap.add_argument('--target-a', type=int, default=44, help='Bucket A: Turn-1 anti-idle')
    ap.add_argument('--target-b', type=int, default=36, help='Bucket B: Protected switch_mode (pre-observable + repeat loop)')
    ap.add_argument('--target-c', type=int, default=14, help='Bucket C: Smart recovery')
    ap.add_argument('--target-d', type=int, default=22, help='Bucket D: Anti-forgetting replay')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    task_sys = _get_prompt(prompts, 'task').strip() + '\n\n' + course_prompt

    tools_bundle = build_live_tools_bundle()
    allowed_task_props = {
        t['name']: set(((t.get('parameters') or {}).get('properties') or {}).keys())
        for t in tools_bundle['task_tools']
    }

    def collect(dirs, tag_prefix):
        out = []
        for d in dirs:
            allow_portal_filter = ('nether-portal' in d.name)
            for ev_path in sorted(d.rglob('events.jsonl')):
                if 'learning-prefix' in ev_path.parts or ev_path.parent.name.startswith('iron_p-'):
                    continue
                if 'failed-qa' in str(ev_path):
                    continue
                out.extend(extract_task_candidates(ev_path, task_sys, f'{tag_prefix}_{d.name}', args.max_tail, allow_portal_filter))
        return out

    prim = collect(args.primary_runs, 'onpol')
    aux = collect(args.aux_runs, 'aux') if args.aux_runs else []

    print('Raw primary counts by bucket:', Counter(r['bucket'] for r in prim))
    print('Raw primary counts by cat:', Counter(r['category'] for r in prim))
    print('Raw aux counts by bucket:', Counter(r['bucket'] for r in aux))
    print('Raw aux counts by cat:', Counter(r['category'] for r in aux))

    # Validate every candidate & drop identical chosen==rejected
    def clean_pool(pool):
        ok = []
        seen_ids = set()
        for r in pool:
            if r['decision_id'] in seen_ids:
                continue
            ch_fn = r['chosen'][0]['tool_calls'][0]['function']
            rj_fn = r['rejected'][0]['tool_calls'][0]['function']
            if json.dumps(ch_fn, sort_keys=True) == json.dumps(rj_fn, sort_keys=True):
                continue
            assert ch_fn['name'] in CLEAN_SKILLS or ch_fn['name'] == 'switch_mode', f'Bad chosen {ch_fn}'
            allowed = allowed_task_props.get(ch_fn['name'])
            if allowed is not None:
                assert all(k in allowed for k in ch_fn['arguments'].keys()), f'Invalid args {ch_fn}'
            seen_ids.add(r['decision_id'])
            ok.append(r)
        return ok

    prim = clean_pool(prim)
    aux = clean_pool(aux)

    # Select balanced buckets, prioritizing primary (v12/v13) first, then aux (v11)
    def pick_bucket(bucket_name, target, per_cat_cap=None):
        p_b = [r for r in prim if r['bucket'] == bucket_name]
        a_b = [r for r in aux if r['bucket'] == bucket_name]
        rng.shuffle(p_b)
        rng.shuffle(a_b)
        picked = []
        cat_cnt = Counter()
        for pool in (p_b, a_b):
            for r in pool:
                if len(picked) >= target:
                    break
                c = r['category']
                if per_cat_cap and cat_cnt[c] >= per_cat_cap:
                    continue
                cat_cnt[c] += 1
                picked.append(r)
        return picked

    sel_a = pick_bucket('A_turn1_anti_idle', args.target_a, per_cat_cap=10)
    sel_b = pick_bucket('B_protected_switch', args.target_b, per_cat_cap=14)
    sel_c = pick_bucket('C_smart_recovery', args.target_c, per_cat_cap=10)
    sel_d = pick_bucket('D_anti_forgetting', args.target_d, per_cat_cap=14)

    all_sel = sel_a + sel_b + sel_c + sel_d
    rng.shuffle(all_sel)

    # Format final rows
    final_rows = [{
        'decision_id': r['decision_id'],
        'source_sha256': r['source_sha256'],
        'bucket': r['bucket'],
        'category': r['category'],
        'prompt': r['prompt'],
        'chosen': r['chosen'],
        'rejected': r['rejected'],
    } for r in all_sel]

    # Strict source_sha256 train/valid split (~22% valid, stratified to include all buckets in valid)
    groups_by_sha = defaultdict(list)
    for r in final_rows:
        groups_by_sha[r['source_sha256']].append(r)
    shas = sorted(groups_by_sha.keys())
    best_split = None
    best_score = -1e9
    for trial in range(200):
        tr_rng = random.Random(args.seed + trial)
        sh = list(shas)
        tr_rng.shuffle(sh)
        n_val = max(3, min(len(sh) - 1, math.ceil(len(sh) * 0.22)))
        val_set = set(sh[:n_val])
        tr = [r for r in final_rows if r['source_sha256'] not in val_set]
        va = [r for r in final_rows if r['source_sha256'] in val_set]
        if not (0.16 <= len(va) / max(1, len(final_rows)) <= 0.30):
            continue
        va_b = Counter(r['bucket'] for r in va)
        # Prefer valid containing both A_turn1_anti_idle and B_protected_switch cleanly
        score = min(va_b.get('A_turn1_anti_idle', 0), 8) + min(va_b.get('B_protected_switch', 0), 6) + min(va_b.get('C_smart_recovery', 0), 2) + min(va_b.get('D_anti_forgetting', 0), 3) - abs(len(va) / len(final_rows) - 0.22) * 20
        if score > best_score:
            best_score = score
            best_split = (tr, va)
    assert best_split is not None, 'Failed to find valid split'
    tr, va = best_split
    assert not ({r['source_sha256'] for r in tr} & {r['source_sha256'] for r in va}), 'Trajectory overlap!'

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'v11_tools.json').write_text(json.dumps(tools_bundle, ensure_ascii=False, indent=2) + '\n')
    for split, subset in (('train', tr), ('valid', va)):
        out_p = args.output / f'task-{split}.jsonl'
        out_p.write_text('\n'.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) for r in subset) + '\n')

    def summarize(subset):
        return {
            'pairs': len(subset),
            'trajectories': len({r['source_sha256'] for r in subset}),
            'buckets': dict(Counter(r['bucket'] for r in subset)),
            'categories': dict(Counter(r['category'] for r in subset)),
            'chosen_tools': dict(Counter(r['chosen'][0]['tool_calls'][0]['function']['name'] for r in subset)),
            'rejected_tools': dict(Counter(r['rejected'][0]['tool_calls'][0]['function']['name'] for r in subset)),
        }

    manifest = {
        'seed': args.seed,
        'max_tail': args.max_tail,
        'split_group': 'source_sha256',
        'blind_seeds_blocked': sorted(int(s) for s in BLIND_SEEDS),
        'task': {
            'train': summarize(tr),
            'valid': summarize(va),
        },
    }
    (args.output / 'dataset-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('\n=== BUILT v12.1 ANTI-FORGETTING TASK DPO DATASET ===')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
