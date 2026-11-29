"""Build balanced, anti-overfit v13.2 Thinking Anchor-SFT dataset:
- Fixes all 4 bottlenecks exposed by v13.1 QA_GATE:
  1) Balances all 7 skills (~20-40 rows each) so safe_camp (night unarmed), escape_and_heal (low HP/night),
     deep post-exhausted iron, ready-for-diamond, and Nether Portal all get clean gradient signal.
  2) Keeps ~55 real verbatim clean 64-thinking turns (filtered for zero contradiction, e.g., never
     keeping verbatim iron turns when iron_pickaxe >= 2 & bucket >= 1) as natural-language entropy anchors.
  3) Includes ~15 short-context (1-turn obs) examples for portal / deep-iron / ready-for-diamond so
     cold-start & post-return decisions are equally crisp.
  4) Strict pure-ASCII, ZERO blind seeds, ZERO trajectory overlap with thinking-valid.jsonl.
"""
import copy
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path('/workspace/aimc-v9')
sys.path.insert(0, str(ROOT))

from curriculum import BLIND_SEEDS
from harness.config import read_config
from harness.task_conditions import validate_task_handoff
from scripts.build_v13_dpo_dataset import (
    CLEAN_SKILLS,
    TOXIC_SUBSTRINGS,
    _find_fake_skills,
    _get_prompt,
    clean_message,
    deterministic_thinking_chosen,
    has_diamond_boots,
    has_diamond_pickaxe,
    last_obs_state,
    nearby_hostile_count,
    seed_for_events,
    sha_file,
    trim_history,
)

BAD_PARAM_SUBSTRINGS = (
    'food_patrol_radius', 'max_hops', 'min_safe_lead', 'bounded_lure',
    'crab_enrage', 'wet_atoumet', 'skill.', 'stunning_throw',
)

GOAL_TEXT = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
    'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
)


def extract_skill(pl_str: str) -> str:
    try:
        d = json.loads(pl_str)
    except Exception:
        return ''
    txt = (str(d.get('subgoal') or '') + ' ' + str(d.get('next_action') or '')).lower()
    for s in CLEAN_SKILLS:
        if s in txt:
            return s
    return ''


def is_ascii_clean(pl_str: str) -> bool:
    return not any(ord(c) > 127 for c in pl_str)


def is_clean_verbatim_handoff(pl_str: str) -> bool:
    if not is_ascii_clean(pl_str):
        return False
    low = pl_str.lower()
    if any(t in low for t in TOXIC_SUBSTRINGS):
        return False
    if any(b in low for b in BAD_PARAM_SUBSTRINGS):
        return False
    if _find_fake_skills(pl_str):
        return False
    try:
        pl = json.loads(pl_str)
        validate_task_handoff(copy.deepcopy(pl), dimension='overworld')
    except Exception:
        return False
    if 'skill_smelt_iron_gear' in low and 'max_segments' in low:
        return False
    if 'skill_safe_camp' in low and 'target_food' in low:
        return False
    return True


def make_short_prompt(msgs_now: list[dict], think_sys: str) -> list[dict] | None:
    """Build a crisp 1-turn cold-start prompt from the latest observation message."""
    last_obs_msg = None
    for m in reversed(msgs_now):
        if m.get('role') == 'user':
            c = str(m.get('content') or '')
            if '"observation"' in c or '"inventory"' in c:
                last_obs_msg = {'role': 'user', 'content': c}
                break
    if not last_obs_msg:
        return None
    return [
        {'role': 'system', 'content': think_sys},
        {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': None, 'to': 'thinking', 'payload': GOAL_TEXT})},
        last_obs_msg,
    ]


def main():
    data_dir = ROOT / 'runs/v13-dpo-20261129/data'
    base_sft = [json.loads(l) for l in (data_dir / 'thinking-sft-train.jsonl').read_text().splitlines() if l.strip()]
    va_rows = [json.loads(l) for l in (data_dir / 'thinking-valid.jsonl').read_text().splitlines() if l.strip()]
    val_shas = {r['source_sha256'] for r in va_rows}
    existing_ids = {r['decision_id'] for r in base_sft}

    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    think_sys = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt

    verbatim_pools = {k: [] for k in (
        'skill_gather_wood_and_tools',
        'skill_stone_age',
        'skill_smelt_iron_gear',
        'skill_mine_diamond_boots',
        'skill_escape_and_heal',
        'skill_safe_camp',
    )}
    extra_portal = []
    extra_portal_short = []
    extra_deep_iron = []
    extra_deep_iron_short = []
    extra_ready_diamond = []
    extra_safe_camp = []
    extra_escape = []

    src_dirs = [
        ROOT / 'runs/diamond-boots-ppo-v12-20261128',
        ROOT / 'runs/nether-portal-ppo-v13-20261128',
        ROOT / 'runs/diamond-boots-ppo-v11-20261127',
        ROOT / 'runs/diamond-boots-ppo-v10-20261125',
    ]

    for d in src_dirs:
        if not d.is_dir():
            continue
        for ev_path in sorted(d.rglob('events.jsonl')):
            if any(part.startswith('eval-') for part in ev_path.parts):
                continue
            if 'learning-prefix' in ev_path.parts or 'failed-qa' in str(ev_path):
                continue
            seed = seed_for_events(ev_path)
            if seed is not None and seed in BLIND_SEEDS:
                continue
            sha = sha_file(ev_path)
            if sha in val_shas:
                continue
            last_th_msgs = None
            seq = 0
            for line in ev_path.open(errors='replace'):
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                ev = obj.get('type')
                data = obj.get('data') or {}
                if ev == 'harness_model_request' and data.get('mode') == 'thinking':
                    last_th_msgs = data.get('messages') or []
                elif ev == 'harness_model_response' and data.get('mode') == 'thinking' and last_th_msgs:
                    seq += 1
                    obs = last_obs_state(last_th_msgs)
                    msgs_now = last_th_msgs
                    last_th_msgs = None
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
                    if fn != 'switch_mode' or not isinstance(parsed_args, dict) or parsed_args.get('mode') != 'task':
                        continue
                    pl = parsed_args.get('payload')
                    pl_str = pl if isinstance(pl, str) else json.dumps(pl, ensure_ascii=False)

                    ch_sk, ch_msg = deterministic_thinking_chosen(obs)
                    ch_pl = ch_msg['tool_calls'][0]['function']['arguments']['payload']
                    if not is_ascii_clean(ch_pl):
                        continue

                    inv = obs.get('inventory') or {}
                    y = float((obs.get('position') or {}).get('y', 64))
                    hp = float(obs.get('health', 20) or 20)
                    is_day = bool((obs.get('time') or {}).get('is_day', True))
                    hostiles = nearby_hostile_count(obs)
                    dpick = has_diamond_pickaxe(obs)
                    dboots = has_diamond_boots(obs)
                    obsidian = int(inv.get('obsidian', 0))
                    iron_p = int(inv.get('iron_pickaxe', 0))
                    stone_p = int(inv.get('stone_pickaxe', 0))
                    bucket = int(inv.get('bucket', 0)) + int(inv.get('water_bucket', 0)) + int(inv.get('lava_bucket', 0))

                    # 1) Verbatim clean 64-thinking anchors (zero-contradiction filtered!)
                    if 'diamond-boots-ppo' in d.name and is_clean_verbatim_handoff(pl_str):
                        got_sk = extract_skill(pl_str)
                        matches = (got_sk == ch_sk) or (got_sk == 'skill_safe_camp' and ch_sk == 'skill_escape_and_heal')
                        # Block contradictory verbatim smelt_iron when already ready for diamond (iron_p>=2 & bucket>=1)
                        if got_sk == 'skill_smelt_iron_gear' and iron_p >= 2 and bucket >= 1:
                            matches = False
                        if matches and got_sk in verbatim_pools:
                            did = f'verb_{d.name}_{ev_path.parent.name}_th_{seq}'
                            if did not in existing_ids:
                                trimmed = trim_history(msgs_now, think_sys, max_tail=5)
                                clean_tc = clean_message({
                                    'role': 'assistant', 'content': '',
                                    'tool_calls': [{'id': f'call_verb_{seq}', 'type': 'function', 'function': {'name': 'switch_mode', 'arguments': {'mode': 'task', 'payload': pl_str}}}],
                                })
                                verbatim_pools[got_sk].append({
                                    'decision_id': did, 'source_sha256': sha,
                                    'bucket': f'VERB_{got_sk}', 'category': f'verbatim_{got_sk}',
                                    'prompt': trimmed, 'chosen': [clean_tc],
                                })

                    # 2) Targeted balanced corrective & progression samples
                    if (dpick or obsidian >= 10) and ch_sk == 'skill_build_nether_portal':
                        did = f'xport2_{d.name}_{ev_path.parent.name}_th_{seq}'
                        if did not in existing_ids:
                            extra_portal.append({
                                'decision_id': did, 'source_sha256': sha,
                                'bucket': 'T1_nether_portal_progression', 'category': 'extra_nether_portal',
                                'prompt': trim_history(msgs_now, think_sys, max_tail=5), 'chosen': [ch_msg],
                            })
                            sp = make_short_prompt(msgs_now, think_sys)
                            if sp:
                                extra_portal_short.append({
                                    'decision_id': did + '_s', 'source_sha256': sha,
                                    'bucket': 'T1_nether_portal_progression', 'category': 'extra_nether_portal_short',
                                    'prompt': sp, 'chosen': [ch_msg],
                                })
                    elif y < -10 and iron_p == 0 and (stone_p >= 1 or int(inv.get('diamond', 0)) >= 1) and ch_sk == 'skill_smelt_iron_gear':
                        did = f'xdeepiron2_{d.name}_{ev_path.parent.name}_th_{seq}'
                        if did not in existing_ids:
                            extra_deep_iron.append({
                                'decision_id': did, 'source_sha256': sha,
                                'bucket': 'T3_prereq_hallucination', 'category': 'extra_deep_iron_recovery',
                                'prompt': trim_history(msgs_now, think_sys, max_tail=5), 'chosen': [ch_msg],
                            })
                            sp = make_short_prompt(msgs_now, think_sys)
                            if sp:
                                extra_deep_iron_short.append({
                                    'decision_id': did + '_s', 'source_sha256': sha,
                                    'bucket': 'T3_prereq_hallucination', 'category': 'extra_deep_iron_short',
                                    'prompt': sp, 'chosen': [ch_msg],
                                })
                    elif iron_p >= 2 and bucket >= 1 and not dboots and y > -20 and ch_sk == 'skill_mine_diamond_boots':
                        did = f'xrdia2_{d.name}_{ev_path.parent.name}_th_{seq}'
                        if did not in existing_ids:
                            sp = make_short_prompt(msgs_now, think_sys)
                            extra_ready_diamond.append({
                                'decision_id': did, 'source_sha256': sha,
                                'bucket': 'T2_ready_diamond', 'category': 'extra_ready_for_diamond',
                                'prompt': sp if (sp and seq % 2 == 0) else trim_history(msgs_now, think_sys, max_tail=5),
                                'chosen': [ch_msg],
                            })
                    elif ch_sk == 'skill_safe_camp':
                        did = f'xcamp2_{d.name}_{ev_path.parent.name}_th_{seq}'
                        if did not in existing_ids:
                            extra_safe_camp.append({
                                'decision_id': did, 'source_sha256': sha,
                                'bucket': 'T4_survival_replay', 'category': 'extra_safe_camp',
                                'prompt': trim_history(msgs_now, think_sys, max_tail=5), 'chosen': [ch_msg],
                            })
                    elif ch_sk == 'skill_escape_and_heal' and (hp <= 12 or (not is_day and hostiles >= 1)):
                        did = f'xesc2_{d.name}_{ev_path.parent.name}_th_{seq}'
                        if did not in existing_ids:
                            extra_escape.append({
                                'decision_id': did, 'source_sha256': sha,
                                'bucket': 'T4_survival_replay', 'category': 'extra_escape_low_hp_night',
                                'prompt': trim_history(msgs_now, think_sys, max_tail=5), 'chosen': [ch_msg],
                            })

    rng = random.Random(20261130)

    def sample_diverse(pool, k, max_per_sha=3):
        cand = list(pool)
        rng.shuffle(cand)
        per_sha = Counter()
        picked = []
        for r in cand:
            if len(picked) >= k:
                break
            if per_sha[r['source_sha256']] >= max_per_sha:
                continue
            per_sha[r['source_sha256']] += 1
            picked.append(r)
        if len(picked) < k:
            seen = {r['decision_id'] for r in picked}
            for r in cand:
                if len(picked) >= k:
                    break
                if r['decision_id'] not in seen:
                    picked.append(r)
        return picked

    # Keep ~55 clean verbatim natural-language anchors (strictly balanced, zero contradiction!)
    verb_targets = {
        'skill_gather_wood_and_tools': 10,
        'skill_stone_age': 10,
        'skill_smelt_iron_gear': 10,
        'skill_mine_diamond_boots': 10,
        'skill_escape_and_heal': 8,
        'skill_safe_camp': 6,
    }
    added = []
    for sk, tgt in verb_targets.items():
        got = sample_diverse(verbatim_pools[sk], tgt, max_per_sha=2)
        print(f'Verbatim {sk:28s}: raw={len(verbatim_pools[sk]):4d} picked={len(got)}')
        added.extend(got)

    # Boost EVERY critical progression & recovery bucket!
    for label, pool, tgt, mps in (
        ('extra_portal', extra_portal, 12, 2),
        ('extra_portal_short', extra_portal_short, 8, 2),
        ('extra_deep_iron', extra_deep_iron, 10, 2),
        ('extra_deep_iron_short', extra_deep_iron_short, 6, 2),
        ('extra_ready_diamond', extra_ready_diamond, 12, 2),
        ('extra_safe_camp', extra_safe_camp, 16, 3),
        ('extra_escape', extra_escape, 12, 2),
    ):
        got = sample_diverse(pool, tgt, max_per_sha=mps)
        print(f'Extra    {label:28s}: raw={len(pool):4d} picked={len(got)}')
        added.extend(got)

    # Filter base_sft for pure ASCII too
    clean_base = []
    for r in base_sft:
        pl = r['chosen'][0]['tool_calls'][0]['function']['arguments']['payload']
        if is_ascii_clean(pl):
            clean_base.append(r)

    merged = []
    seen_ids = set()
    for r in clean_base + added:
        if r['decision_id'] in seen_ids:
            continue
        seen_ids.add(r['decision_id'])
        assert r['source_sha256'] not in val_shas, 'OVERLAP!'
        pl = r['chosen'][0]['tool_calls'][0]['function']['arguments']['payload']
        assert is_ascii_clean(pl), f'Non-ASCII in {r["decision_id"]}'
        merged.append(r)

    rng.shuffle(merged)
    out_path = data_dir / 'thinking-v13.2-train.jsonl'
    with out_path.open('w', encoding='utf-8') as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    skills = Counter(extract_skill(r['chosen'][0]['tool_calls'][0]['function']['arguments']['payload']) for r in merged)
    shas = {r['source_sha256'] for r in merged}
    print(f'\nWrote {out_path}: rows={len(merged)} unique_trajs={len(shas)} val_overlap={len(shas & val_shas)}')
    print('Skill distribution:', dict(skills.most_common()))


if __name__ == '__main__':
    main()
