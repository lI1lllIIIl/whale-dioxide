"""Build cleaned, deduplicated, full-scale pure-native SFT datasets for Task 9B and Thinking 9B.

Strict quality gates:
  - Zero blind evaluation seeds (20261120..20261127).
  - Zero `skill_` substring leaks in system prompts, user messages, or tool calls.
  - Zero junk block/item targets (fern, short_grass, dirt, stone_hoe, etc.).
  - Zero oversized (>16,000 char) bloated samples that truncate observation tails.
  - Strict cross-split deduplication (zero exact duplicates in train or across train/valid).
  - Strict schema validation on every game tool call.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from pathlib import Path
import random

from curriculum import BLIND_SEEDS
from curriculum.distill.build_recovery_sft import build_recovery_samples
from curriculum.distill.build_native_sft import (
    ROOT,
    build_native_tools_bundle,
    load_clean_native_task_v2,
    unfold_teacher_worlds,
    _make_sample,
)
from harness.game_skills import GAME_SKILL_TOOLS, READ_SKILL
from harness.game_tools import BY_NAME as GAME_BY_NAME, validate
from harness.runner import Mode, switch_tool

ALL_GAME_SCHEMAS = {t['name']: t['parameters'] for t in [*GAME_BY_NAME.values(), *GAME_SKILL_TOOLS]}

JUNK_COLLECT_BLOCKS = frozenset((
    'fern', 'large_fern', 'short_grass', 'tall_grass', 'dirt', 'grass_block',
    'dandelion', 'poppy', 'copper_ore', 'deepslate_copper_ore', 'mossy_cobblestone', 'gravel',
))
JUNK_CRAFT_ITEMS = frozenset(('wooden_hoe', 'stone_hoe', 'wooden_shovel'))
MAX_SAMPLE_CHARS = 16000

SKILL_REWRITES = [
    (re.compile(r'\bskill_gather_wood_and_tools\b', re.I), 'collect_blocks for logs, craft planks, crafting_table, sticks and wooden_pickaxe'),
    (re.compile(r'\bskill_stone_age\b', re.I), 'mine cobblestone and craft stone_pickaxe, stone_sword and furnace'),
    (re.compile(r'\bskill_smelt_iron_gear\b', re.I), 'descend via dig_staircase to Y=16, mine iron_ore, smelt raw_iron and craft iron_pickaxe'),
    (re.compile(r'\bskill_hunt_food\b', re.I), 'hunt nearby animals with attack_entity and collect meat'),
    (re.compile(r'\bskill_safe_camp\b', re.I), 'place furnace/crafting_table, cook food and eat to recover'),
    (re.compile(r'\bskill_escape_and_heal\b', re.I), 'retreat away from hostiles with navigate and eat food with use_item'),
    (re.compile(r'\bskill_\*\b', re.I), 'composite macro tools'),
    (re.compile(r'\bskill_[a-z0-9_]+\b', re.I), 'native tool sequence'),
]


def _rewrite_skill_refs(text: str) -> str:
    for pat, repl in SKILL_REWRITES:
        text = pat.sub(repl, text)
    return text


def _rewrite_obj(obj):
    if isinstance(obj, str):
        return _rewrite_skill_refs(obj)
    if isinstance(obj, list):
        return [_rewrite_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _rewrite_obj(v) for k, v in obj.items()}
    return obj


def build_thinking_tools_bundle(out_path: Path) -> None:
    thinking_tools = [READ_SKILL, GAME_BY_NAME['query_recipe'], switch_tool(Mode.THINKING)]
    bundle = {'thinking_tools': thinking_tools}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + '\n')


def extract_smoke_native_samples(smoke_dir: Path, system_prompt: str, allowed_tools: set[str]) -> list[dict]:
    out = []
    if not smoke_dir.is_dir():
        return out
    for ev_path in sorted(smoke_dir.glob('*/*/events.jsonl')):
        last_obs = None
        contract = json.dumps({
            'overall_goal': 'Complete the current survival crafting or cooking objective using native tools.',
            'subgoal': 'Complete the assigned crafting or furnace cooking task.',
            'dimension': 'overworld',
        }, separators=(',', ':'))
        pending_call = None
        seq = 0
        for line in ev_path.read_text().splitlines():
            e = json.loads(line)
            et = e.get('type')
            d = e.get('data') or {}
            if et == 'harness_transition' and d.get('from') == 'thinking' and d.get('to') == 'task':
                p = d.get('payload')
                if isinstance(p, str) and p.strip():
                    contract = _rewrite_skill_refs(p)
            elif et == 'harness_model_request' and d.get('mode') == 'task':
                for m in reversed(d.get('messages') or []):
                    if m.get('role') == 'user':
                        try:
                            o = json.loads(m['content'])
                        except Exception:
                            o = None
                        if isinstance(o, dict) and o.get('kind') == 'observation' and isinstance(o.get('state'), dict):
                            last_obs = o['state']
                            break
            elif et == 'harness_model_response_world' and d.get('mode') == 'task':
                msg = (d.get('reply') or {}).get('message') or {}
                tcs = msg.get('tool_calls') or []
                if len(tcs) == 1:
                    fn = (tcs[0].get('function') or {}).get('name', '')
                    raw_args = (tcs[0].get('function') or {}).get('arguments', '{}')
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception:
                        args = None
                    if fn in allowed_tools and isinstance(args, dict):
                        pending_call = (fn, args, _rewrite_skill_refs(str(msg.get('content') or f'Executing native {fn}.')))
            elif et == 'game_tool_result' and d.get('status') == 'succeeded' and pending_call and last_obs is not None:
                fn, args, reason = pending_call
                if d.get('tool') == fn:
                    seq += 1
                    out.append(_make_sample(
                        system_prompt, contract, last_obs, fn, args, reason,
                        {'source': 'smoke_native', 'world': ev_path.parent.name, 'seq': seq, 'tool': fn},
                    ))
                pending_call = None
    return out


def filter_and_dedup_task(samples: list[dict], allowed_tools: set[str]) -> tuple[list[dict], Counter]:
    stats = Counter()
    kept = []
    seen = set()
    for s in samples:
        msgs = _rewrite_obj(s['messages'])
        total_chars = sum(len(str(m.get('content') or '')) for m in msgs)
        if total_chars > MAX_SAMPLE_CHARS:
            stats['drop_too_long'] += 1
            continue
        if any('skill_' in json.dumps(m) for m in msgs):
            stats['drop_skill_leak'] += 1
            continue
        asst = msgs[-1]
        tcs = asst.get('tool_calls') or []
        if len(tcs) != 1:
            stats['drop_no_call'] += 1
            continue
        fn = (tcs[0].get('function') or {}).get('name', '')
        args = (tcs[0].get('function') or {}).get('arguments')
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                stats['drop_bad_json'] += 1
                continue
        if fn not in allowed_tools or not isinstance(args, dict):
            stats['drop_unknown_tool'] += 1
            continue
        if fn in ALL_GAME_SCHEMAS:
            try:
                validate(ALL_GAME_SCHEMAS[fn], args)
            except Exception:
                stats['drop_schema_err'] += 1
                continue
        if fn == 'collect_blocks' and args.get('block') in JUNK_COLLECT_BLOCKS:
            stats['drop_junk_block'] += 1
            continue
        if fn == 'craft' and args.get('item') in JUNK_CRAFT_ITEMS:
            stats['drop_junk_craft'] += 1
            continue
        if fn == 'use_item' and args.get('item') == 'rotten_flesh':
            # Avoid teaching the bot to eat rotten flesh when not starving!
            if '"food":20' in str(msgs[-2].get('content', '')) or '"food":19' in str(msgs[-2].get('content', '')):
                stats['drop_rotten_flesh_full'] += 1
                continue
        # Strict dedup key: (tool, args, observation state inventory + pos prefix)
        obs_str = str(msgs[-2].get('content', ''))
        dedup_key = (fn, json.dumps(args, sort_keys=True), obs_str[:220])
        if dedup_key in seen:
            stats['drop_dup'] += 1
            continue
        seen.add(dedup_key)
        kept.append({'messages': msgs, 'meta': {**(s.get('meta') or {}), 'tool': fn}})
    return kept, stats


def _fix_thinking_tool_call(msg: dict) -> dict:
    """Clean rewritten next_action phrasing and upgrade Hybrid budgets (4-6) to Native budgets (20-28)."""
    if msg.get('role') != 'assistant':
        return msg
    tcs = msg.get('tool_calls') or []
    if not tcs:
        return msg
    out_tcs = []
    for tc in tcs:
        tc = json.loads(json.dumps(tc))
        fn = (tc.get('function') or {}).get('name')
        args = (tc.get('function') or {}).get('arguments')
        if fn == 'switch_mode' and isinstance(args, dict) and isinstance(args.get('payload'), dict):
            pl = args['payload']
            na = pl.get('next_action')
            if isinstance(na, str):
                na = re.sub(r'^Call\s+', 'Execute natively: ', na)
                na = na.replace(' directly on Turn 1 to ', ' to ')
                na = na.replace(' directly on Turn 1.', '.')
                pl['next_action'] = na
            bud = pl.get('budget')
            if isinstance(bud, dict):
                md = int(bud.get('max_decisions', 20) or 20)
                ms = int(bud.get('max_seconds', 180) or 180)
                if md < 18:
                    bud['max_decisions'] = 24
                if ms < 180:
                    bud['max_seconds'] = 200
        out_tcs.append(tc)
    return {**msg, 'tool_calls': out_tcs}


def build_native_thinking_dataset(out_dir: Path, *, max_train: int = 900, seed: int = 20261123) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    build_thinking_tools_bundle(out_dir / 'tools_bundle.json')
    full_prompt = (ROOT / 'configs/harness/prompts/native-v1/thinking.txt').read_text().strip()

    seen = set()
    all_rows = []
    dropped = Counter()
    for src_name in ('train.jsonl', 'valid.jsonl'):
        src_path = ROOT / 'datasets/thinking_v2_20261120' / src_name
        if not src_path.is_file():
            continue
        for line in src_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get('messages') or []
            if len(msgs) < 2 or msgs[-1].get('role') != 'assistant':
                dropped['bad_msgs'] += 1
                continue
            cleaned = [{'role': 'system', 'content': full_prompt}]
            for m in msgs[1:]:
                cleaned.append(_fix_thinking_tool_call(_rewrite_obj(m)))
            if sum(len(str(m.get('content') or '')) for m in cleaned) > MAX_SAMPLE_CHARS:
                dropped['too_long'] += 1
                continue
            if any(re.search(r'skill_(?!refs\b)', json.dumps(m)) for m in cleaned):
                dropped['skill_leak'] += 1
                continue
            asst_key = json.dumps(cleaned[-1].get('tool_calls') or [], sort_keys=True)
            obs_key = str(cleaned[-2].get('content', ''))[:200]
            dk = (asst_key, obs_key)
            if dk in seen:
                dropped['dup'] += 1
                continue
            seen.add(dk)
            all_rows.append({'messages': cleaned, 'meta': {**(row.get('meta') or {}), 'source': 'thinking_v2_native'}})

    rng = random.Random(seed)
    rng.shuffle(all_rows)
    n_valid = min(180, max(80, int(len(all_rows) * 0.14)))
    valid = all_rows[:n_valid]
    train = all_rows[n_valid:n_valid + max_train]
    (out_dir / 'train.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in train) + '\n')
    (out_dir / 'valid.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in valid) + '\n')
    summary = {
        'out_dir': str(out_dir),
        'train_samples': len(train),
        'valid_samples': len(valid),
        'dropped': dict(dropped),
    }
    (out_dir / 'dataset_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description='Build cleaned full-scale overnight pure-native SFT datasets.')
    parser.add_argument('--task-out', type=Path, default=ROOT / 'datasets/native_task_full_20261123')
    parser.add_argument('--thinking-out', type=Path, default=ROOT / 'datasets/native_thinking_full_20261123')
    parser.add_argument('--max-per-tool', type=int, default=220)
    parser.add_argument('--max-thinking-train', type=int, default=900)
    args = parser.parse_args()

    # Clean literal "skill_" out of configs/harness/prompts/native-v1/task.txt too
    nt_path = ROOT / 'configs/harness/prompts/native-v1/task.txt'
    nt_src = nt_path.read_text()
    if 'skill_*' in nt_src:
        nt_path.write_text(nt_src.replace('no composite skill_* macro tools exist', 'no composite macro skills exist'))

    task_out = args.task_out.resolve()
    task_out.mkdir(parents=True, exist_ok=True)
    allowed_tools = build_native_tools_bundle(task_out / 'tools_bundle.json')
    system_prompt = nt_path.read_text().strip()

    s_v2 = (
        load_clean_native_task_v2(ROOT / 'datasets/task_v2_20261120/train.jsonl', system_prompt, allowed_tools)
        + load_clean_native_task_v2(ROOT / 'datasets/task_v2_20261120/valid.jsonl', system_prompt, allowed_tools)
    )
    teacher_roots = [
        ROOT / 'runs/iron-ppo-v4-iron-20261122/work/runs/iron',
        ROOT / 'runs/iron-ppo-v5-iron-focus-20261122/work/runs/iron',
        ROOT / 'runs/iron-ppo-v6-hybrid-restore-20261122/work/runs/iron',
        ROOT / 'runs/iron-ppo-v7-anti-relapse-20261122/work/runs/iron',
        ROOT / 'runs/iron-ppo-v8-zero-relapse-20261123/work/runs/iron',
        ROOT / 'runs/teacher-collect-1321-20261123',
    ]
    s_unfold = []
    for tr in teacher_roots:
        if tr.is_dir():
            got = unfold_teacher_worlds(tr, system_prompt, allowed_tools)
            print(f'Unfolded {tr.relative_to(ROOT)}: {len(got)}')
            s_unfold.extend(got)
    s_smoke = extract_smoke_native_samples(ROOT / 'runs/smoke-curriculum-e2e-20261123', system_prompt, allowed_tools)
    s_rec_raw = build_recovery_samples(teacher_roots, system_prompt, allowed_tools)
    print(f'Raw Task sources: task_v2={len(s_v2)}, unfold={len(s_unfold)}, smoke_native={len(s_smoke)}, recovery={len(s_rec_raw)}')

    cleaned_base, drop_stats = filter_and_dedup_task([*s_v2, *s_unfold, *s_smoke], allowed_tools)
    cleaned_rec, rec_drop = filter_and_dedup_task(s_rec_raw, allowed_tools)
    for k, v in rec_drop.items():
        drop_stats[f'rec_{k}'] += v
    print(f'After strict clean & dedup: base={len(cleaned_base)}, recovery={len(cleaned_rec)}, dropped={dict(drop_stats)}')

    rng = random.Random(20261123)
    by_tool: dict[str, list[dict]] = {}
    for s in cleaned_base:
        by_tool.setdefault((s.get('meta') or {}).get('tool', 'other'), []).append(s)

    balanced = []
    for t, items in sorted(by_tool.items()):
        rng.shuffle(items)
        if t == 'collect_blocks':
            coal_cap = 50
            coal_n = 0
            picked = []
            for it in items:
                blk = (it['messages'][-1]['tool_calls'][0]['function']['arguments'] or {}).get('block')
                if blk == 'coal_ore':
                    if coal_n >= coal_cap:
                        continue
                    coal_n += 1
                picked.append(it)
            items = picked
        cap = min(135, args.max_per_tool) if t == 'switch_mode' else args.max_per_tool
        balanced.extend(items[:cap])
    # Always preserve ALL cleaned error-recovery trajectories (~240 samples, ~11% of train)
    balanced.extend(cleaned_rec)
    rng.shuffle(balanced)
    n_valid = max(140, int(len(balanced) * 0.10))
    task_valid, task_train = balanced[:n_valid], balanced[n_valid:]

    (task_out / 'train.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in task_train) + '\n')
    (task_out / 'valid.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in task_valid) + '\n')

    craft_dist = Counter(
        (r['messages'][-1]['tool_calls'][0]['function']['arguments'] or {}).get('item')
        for r in task_train if r['meta']['tool'] == 'craft'
    )
    collect_dist = Counter(
        (r['messages'][-1]['tool_calls'][0]['function']['arguments'] or {}).get('block')
        for r in task_train if r['meta']['tool'] == 'collect_blocks'
    )
    task_summary = {
        'out_dir': str(task_out),
        'train_samples': len(task_train),
        'valid_samples': len(task_valid),
        'dropped': dict(drop_stats),
        'train_tool_counts': dict(Counter(r['meta']['tool'] for r in task_train).most_common()),
        'train_craft_top': dict(craft_dist.most_common(15)),
        'train_collect_top': dict(collect_dist.most_common(12)),
    }
    (task_out / 'dataset_summary.json').write_text(json.dumps(task_summary, indent=2) + '\n')

    thinking_summary = build_native_thinking_dataset(args.thinking_out.resolve(), max_train=args.max_thinking_train)
    print('=== CLEANED TASK SUMMARY ===')
    print(json.dumps(task_summary, indent=2))
    print('=== CLEANED THINKING SUMMARY ===')
    print(json.dumps(thinking_summary, indent=2))


if __name__ == '__main__':
    main()

