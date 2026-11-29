"""Build diverse, anti-overfit v13.1 Thinking Anchor-SFT dataset combining:
1) ~120 REAL verbatim clean winning 64-thinking turns (natural language distribution anchor, prevents T>0 gibberish!)
2) Clean rewritten corrective + new-skill turns (Nether Portal, post-boots diamond_pickaxe, post-exhausted iron,
   night survival + safe_camp, fake-skill/invalid-condition fixes).
Strictly non-blind (blocks BLIND_SEEDS & eval-*) and ZERO trajectory overlap with thinking-valid.jsonl!
"""
import copy
import json
import random
import re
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
from scripts.train_v13_thinking_sft import extract_skill_from_payload

# Known hallucinated parameter names we NEVER allow in clean replay turns
BAD_PARAM_SUBSTRINGS = (
    'food_patrol_radius', 'max_hops', 'min_safe_lead', 'bounded_lure',
    'crab_enrage', 'wet_atoumet', 'skill.', 'stunning_throw',
)


def is_clean_verbatim_handoff(pl_str: str) -> bool:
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
    # Block wrong extra args on skill_smelt_iron_gear / skill_hunt_food / skill_safe_camp
    if 'skill_smelt_iron_gear' in low and 'max_segments' in low:
        return False
    if 'skill_safe_camp' in low and 'target_food' in low:
        return False
    return True


def main():
    data_dir = ROOT / 'runs/v13-dpo-20261129/data'
    base_sft = [json.loads(l) for l in (data_dir / 'thinking-sft-train.jsonl').read_text().splitlines() if l.strip()]
    va_rows = [json.loads(l) for l in (data_dir / 'thinking-valid.jsonl').read_text().splitlines() if l.strip()]
    val_shas = {r['source_sha256'] for r in va_rows}
    existing_ids = {r['decision_id'] for r in base_sft}

    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    think_sys = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt

    # Pool 1: Real verbatim clean 64-thinking turns (natural phrasing anchor!)
    verbatim_pools = {
        'skill_gather_wood_and_tools': [],
        'skill_stone_age': [],
        'skill_smelt_iron_gear': [],
        'skill_mine_diamond_boots': [],
        'skill_escape_and_heal': [],
        'skill_safe_camp': [],
    }
    # Pool 2: Extra targeted corrective turns (portal, deep post-exhausted iron, safe_camp)
    extra_portal = []
    extra_deep_iron = []
    extra_safe_camp = []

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
                    inv = obs.get('inventory') or {}
                    y = float((obs.get('position') or {}).get('y', 64))
                    dpick = has_diamond_pickaxe(obs)
                    obsidian = int(inv.get('obsidian', 0))
                    iron_p = int(inv.get('iron_pickaxe', 0))
                    stone_p = int(inv.get('stone_pickaxe', 0))

                    # 1) Verbatim clean 64-thinking anchor turns (from v12/v11/v10 diamond-boots runs)
                    if 'diamond-boots-ppo' in d.name and is_clean_verbatim_handoff(pl_str):
                        got_sk = extract_skill_from_payload(pl_str)
                        matches = (got_sk == ch_sk) or (got_sk == 'skill_safe_camp' and ch_sk == 'skill_escape_and_heal')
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

                    # 2) Targeted extra corrective samples
                    if (dpick or obsidian >= 10) and ch_sk == 'skill_build_nether_portal':
                        did = f'xport_{d.name}_{ev_path.parent.name}_th_{seq}'
                        if did not in existing_ids:
                            extra_portal.append({
                                'decision_id': did, 'source_sha256': sha,
                                'bucket': 'T1_nether_portal_progression', 'category': 'extra_nether_portal',
                                'prompt': trim_history(msgs_now, think_sys, max_tail=5), 'chosen': [ch_msg],
                            })
                    elif y < -10 and iron_p == 0 and stone_p >= 1 and ch_sk == 'skill_smelt_iron_gear':
                        did = f'xdeepiron_{d.name}_{ev_path.parent.name}_th_{seq}'
                        if did not in existing_ids:
                            extra_deep_iron.append({
                                'decision_id': did, 'source_sha256': sha,
                                'bucket': 'T3_prereq_hallucination', 'category': 'extra_deep_iron_recovery',
                                'prompt': trim_history(msgs_now, think_sys, max_tail=5), 'chosen': [ch_msg],
                            })
                    elif ch_sk == 'skill_safe_camp':
                        did = f'xcamp_{d.name}_{ev_path.parent.name}_th_{seq}'
                        if did not in existing_ids:
                            extra_safe_camp.append({
                                'decision_id': did, 'source_sha256': sha,
                                'bucket': 'T4_survival_replay', 'category': 'extra_safe_camp',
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

    verb_targets = {
        'skill_gather_wood_and_tools': 20,
        'skill_stone_age': 20,
        'skill_smelt_iron_gear': 24,
        'skill_mine_diamond_boots': 28,
        'skill_escape_and_heal': 20,
        'skill_safe_camp': 8,
    }
    added = []
    for sk, tgt in verb_targets.items():
        got = sample_diverse(verbatim_pools[sk], tgt, max_per_sha=3)
        print(f'Verbatim {sk:28s}: raw={len(verbatim_pools[sk]):4d} picked={len(got)}')
        added.extend(got)

    for label, pool, tgt in (
        ('extra_portal', extra_portal, 10),
        ('extra_deep_iron', extra_deep_iron, 10),
        ('extra_safe_camp', extra_safe_camp, 6),
    ):
        got = sample_diverse(pool, tgt, max_per_sha=2)
        print(f'Extra    {label:28s}: raw={len(pool):4d} picked={len(got)}')
        added.extend(got)

    # Deduplicate & verify
    merged = []
    seen_ids = set()
    for r in base_sft + added:
        if r['decision_id'] in seen_ids:
            continue
        seen_ids.add(r['decision_id'])
        merged.append({k: r[k] for k in ('decision_id', 'source_sha256', 'bucket', 'category', 'prompt', 'chosen')})
    rng.shuffle(merged)
    assert not ({r['source_sha256'] for r in merged} & val_shas), 'Overlap with valid!'

    out_path = data_dir / 'thinking-v13.1-train.jsonl'
    out_path.write_text('\n'.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) for r in merged) + '\n')
    skills = Counter(
        extract_skill_from_payload(r['chosen'][0]['tool_calls'][0]['function']['arguments']['payload'])
        for r in merged
    )
    verb_cnt = sum(1 for r in merged if r['bucket'].startswith('VERB_'))
    print(f'\nWrote {len(merged)} rows ({len({r["source_sha256"] for r in merged})} trajectories, {verb_cnt} verbatim 64-thinking anchors) -> {out_path}')
    print('Chosen skills:', dict(skills))


if __name__ == '__main__':
    main()
