"""Augment thinking-train.jsonl with strictly non-blind, zero-overlap replay examples for under-represented
phases (pre-boots diamond_boots, post-boots diamond_pickaxe, and iron-age/post-exhausted iron) so
Anchor-SFT achieves balanced coverage across all 6 progression phases + survival without forgetting.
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
    _get_prompt,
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


def main():
    data_dir = ROOT / 'runs/v13-dpo-20261129/data'
    tr_rows = [json.loads(l) for l in (data_dir / 'thinking-train.jsonl').read_text().splitlines() if l.strip()]
    va_rows = [json.loads(l) for l in (data_dir / 'thinking-valid.jsonl').read_text().splitlines() if l.strip()]
    val_shas = {r['source_sha256'] for r in va_rows}
    existing_ids = {r['decision_id'] for r in tr_rows}

    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    think_sys = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt

    pools = {'diamond_boots': [], 'post_boots_dpick': [], 'iron_age': []}
    src_dirs = [
        ROOT / 'runs/diamond-boots-ppo-v12-20261128',
        ROOT / 'runs/nether-portal-ppo-v13-20261128',
        ROOT / 'runs/diamond-boots-ppo-v11-20261127',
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
                continue  # Strict zero trajectory overlap with valid!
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
                    if not obs:
                        continue
                    hp = float(obs.get('health', 20))
                    is_day = bool(obs.get('is_day', True))
                    y = float((obs.get('position') or {}).get('y', 64))
                    armor_pts = int(obs.get('armor_points', 0))
                    hostiles = nearby_hostile_count(obs, 16.0)
                    if hp <= 12 or (not is_day and y >= 56 and armor_pts == 0 and hostiles > 0):
                        continue
                    inv = obs.get('inventory') or {}
                    iron_p = int(inv.get('iron_pickaxe', 0))
                    stone_p = int(inv.get('stone_pickaxe', 0))
                    boots = has_diamond_boots(obs)
                    dpick = has_diamond_pickaxe(obs)
                    obsidian = int(inv.get('obsidian', 0))

                    tag = None
                    if not dpick and obsidian < 10 and boots and iron_p >= 1:
                        tag = 'post_boots_dpick'
                    elif not dpick and not boots and obsidian < 10 and iron_p >= 2:
                        tag = 'diamond_boots'
                    elif not dpick and not boots and iron_p == 0 and (stone_p >= 1 or y < 48):
                        tag = 'iron_age'

                    if tag is None:
                        continue
                    did = f'sft_replay_{d.name}_{ev_path.parent.name}_th_{seq}'
                    if did in existing_ids:
                        continue
                    ch_sk, ch_msg = deterministic_thinking_chosen(obs)
                    pl = json.loads(ch_msg['tool_calls'][0]['function']['arguments']['payload'])
                    validate_task_handoff(copy.deepcopy(pl), dimension='overworld')
                    trimmed = trim_history(last_th_msgs, think_sys, max_tail=5)
                    pools[tag].append({
                        'decision_id': did,
                        'source_sha256': sha,
                        'bucket': f'SFT_replay_{tag}',
                        'category': f'sft_replay_{tag}',
                        'prompt': trimmed,
                        'chosen': [ch_msg],
                    })
                    last_th_msgs = None

    rng = random.Random(20261129)
    targets = {'diamond_boots': 12, 'post_boots_dpick': 7, 'iron_age': 6}
    added = []
    for tag, tgt in targets.items():
        cand = pools[tag]
        rng.shuffle(cand)
        # Prefer trajectory diversity: max 2 per trajectory first
        per_sha = Counter()
        picked = []
        for r in cand:
            if len(picked) >= tgt:
                break
            if per_sha[r['source_sha256']] >= 2:
                continue
            per_sha[r['source_sha256']] += 1
            picked.append(r)
        if len(picked) < tgt:
            picked_ids = {r['decision_id'] for r in picked}
            for r in cand:
                if len(picked) >= tgt:
                    break
                if r['decision_id'] not in picked_ids:
                    picked.append(r)
        print(f'Pool {tag}: raw={len(cand)}, picked={len(picked)}')
        added.extend(picked)

    # Strip rejected key and merge
    out_rows = [
        {k: r[k] for k in ('decision_id', 'source_sha256', 'bucket', 'category', 'prompt', 'chosen')}
        for r in tr_rows
    ] + added
    rng.shuffle(out_rows)
    assert not ({r['source_sha256'] for r in out_rows} & val_shas), 'Overlap with valid!'
    out_path = data_dir / 'thinking-sft-train.jsonl'
    out_path.write_text('\n'.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) for r in out_rows) + '\n')

    skills = Counter(
        extract_skill_from_payload(r['chosen'][0]['tool_calls'][0]['function']['arguments']['payload'])
        for r in out_rows
    )
    print(f'Wrote {len(out_rows)} rows ({len({r["source_sha256"] for r in out_rows})} trajectories) -> {out_path}')
    print('Chosen skills:', dict(skills))


if __name__ == '__main__':
    main()
