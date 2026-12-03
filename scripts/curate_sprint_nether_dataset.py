"""Curate ratio-controlled v12.2 Thinking + Task SFT datasets from verified non-blind runs.

Strictly enforces:
1. ZERO blind-seed leakage (every seed checked against curriculum.BLIND_SEEDS).
2. Anti-impatience precondition gate: NEVER includes a Thinking turn invoking
   `skill_build_nether_portal` before owning `(diamond_boots and diamond_pickaxe)` or `obsidian >= 10`.
3. Anti-forgetting ratio balance (default 75% early-to-mid survival : 25% portal/Nether,
   with synthetic/preportal-checkpoint samples capped <= 12% of total).
4. Ground-truth execution verification: Task skill invocations are kept ONLY when the
   immediately following `game_tool_result` succeeded (zero empty bounces, zero failed calls).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from curriculum import BLIND_SEEDS
from harness.task_conditions import validate_task_handoff

EARLY_PHASES = frozenset(('wood_stone', 'iron_age', 'diamond_boots', 'diamond_pickaxe', 'survival'))
PORTAL_PHASES = frozenset(('portal_build', 'nether_post'))
SKILL_RE = re.compile(r'\b(skill_[a-z0-9_]+)\b')


def _has_item(obs: dict, item: str) -> bool:
    inv = obs.get('inventory') or {}
    if isinstance(inv, dict) and int(inv.get(item, 0) or 0) > 0:
        return True
    if obs.get('held_item') == item:
        return True
    eq = obs.get('equipment') or {}
    if isinstance(eq, dict):
        for v in eq.values():
            name = v.get('name') if isinstance(v, dict) else v
            if name == item:
                return True
    return False


def _obs_from_messages(messages: list[dict]) -> dict | None:
    for msg in reversed(messages or ()):
        if msg.get('role') != 'user':
            continue
        content = msg.get('content')
        if not isinstance(content, str):
            continue
        try:
            obj = json.loads(content)
        except Exception:
            continue
        if isinstance(obj, dict):
            if obj.get('kind') == 'observation' and isinstance(obj.get('state'), dict):
                return obj['state']
            if 'position' in obj and 'inventory' in obj:
                return obj
    return None


def _extract_tool_call(reply_msg: dict) -> tuple[str | None, dict | None]:
    tcs = reply_msg.get('tool_calls') or []
    if not tcs or not isinstance(tcs, list):
        return None, None
    fn = (tcs[0] or {}).get('function') or {}
    name = fn.get('name')
    raw_args = fn.get('arguments')
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except Exception:
            return name, None
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        args = None
    return name, args


def _classify_phase(skill: str, obs: dict) -> str:
    dim = str(obs.get('dimension') or '').lower()
    if 'nether' in dim:
        return 'nether_post'
    if skill == 'skill_build_nether_portal':
        return 'portal_build'
    if skill in ('skill_escape_and_heal', 'skill_safe_camp', 'skill_hunt_food'):
        return 'survival'
    if skill in ('skill_gather_wood_and_tools', 'skill_stone_age'):
        return 'wood_stone'
    if skill == 'skill_smelt_iron_gear':
        return 'iron_age'
    if skill == 'skill_mine_diamond_boots':
        return 'diamond_pickaxe' if _has_item(obs, 'diamond_boots') else 'diamond_boots'
    return 'iron_age'


def _infer_world_meta(world_dir: Path) -> dict:
    run_dir = world_dir.parent
    tag = world_dir.name
    outcome_p = run_dir / f'{tag}-outcome.json'
    outcome = json.loads(outcome_p.read_text()) if outcome_p.is_file() else {}
    manifest_p = run_dir / 'manifest.json'
    manifest = json.loads(manifest_p.read_text()) if manifest_p.is_file() else {}
    prog_p = world_dir / 'ppo-final-progress.json'
    prog = json.loads(prog_p.read_text()) if prog_p.is_file() else {}

    seed = outcome.get('seed')
    if seed is None and isinstance(manifest.get('seeds'), list):
        m = re.search(r'(\d+)$', tag)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(manifest['seeds']):
                seed = manifest['seeds'][idx]
    mode = str(manifest.get('mode') or '')
    if mode == 'preportal_checkpoint' or 'preportal' in run_dir.name.lower():
        provenance = 'preportal_ckpt'
    elif mode == 'natural_checkpoint' or 'natckpt' in run_dir.name.lower():
        provenance = 'natural_ckpt'
    else:
        provenance = 'fresh_seed'

    advs = [
        str(a).removeprefix('minecraft:')
        for a in (prog.get('actual_progress') or {}).get('completed_advancements', [])
    ]
    return {
        'run_name': run_dir.name,
        'tag': tag,
        'world_dir': str(world_dir),
        'seed': int(seed) if seed is not None else None,
        'provenance': provenance,
        'deaths': int(prog.get('deaths') or 0),
        'total_reward': float(prog.get('total_reward') or 0.0),
        'advancements': sorted(advs),
        'entered_nether': ('story/enter_the_nether' in advs or 'nether/root' in advs),
        'formed_obsidian': ('story/form_obsidian' in advs),
    }


def extract_world_examples(world_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    meta = _infer_world_meta(world_dir)
    ev_path = world_dir / 'events.jsonl'
    if not ev_path.is_file():
        return meta, [], []

    events = []
    for line in ev_path.open(errors='replace'):
        try:
            events.append(json.loads(line))
        except Exception:
            continue

    # Also verify entered_nether / formed_obsidian directly from events.jsonl (covers early-stopped winning runs!)
    if not meta['entered_nether'] or not meta['formed_obsidian']:
        for ev in events:
            et = ev.get('type') or ev.get('kind')
            ed = ev.get('data') or {}
            if et == 'game_tool_result' and ed.get('tool') == 'observe':
                obs_r = (ed.get('data') or {}).get('result')
                if isinstance(obs_r, dict):
                    dim = str(obs_r.get('dimension') or '')
                    if 'nether' in dim.lower():
                        meta['entered_nether'] = True
                    inv_r = obs_r.get('inventory') or {}
                    if isinstance(inv_r, dict) and int(inv_r.get('obsidian', 0) or 0) > 0:
                        meta['formed_obsidian'] = True
            elif et == 'harness_tool_result':
                hr = ed.get('result') or {}
                if hr.get('tool') == 'skill_build_nether_portal' and hr.get('status') == 'succeeded':
                    meta['entered_nether'] = True
                    meta['formed_obsidian'] = True

    sha = hashlib.sha256(ev_path.read_bytes()).hexdigest()[:16]
    thinking_rows: list[dict] = []
    task_rows: list[dict] = []

    last_req: dict[str, list[dict]] = {}
    for idx, ev in enumerate(events):
        etype = ev.get('type') or ev.get('kind')
        data = ev.get('data') or {}
        if etype == 'harness_model_request':
            mode = data.get('mode')
            if mode in ('thinking', 'task'):
                last_req[mode] = data.get('messages') or []
            continue
        if etype != 'harness_model_response':
            continue
        mode = data.get('mode')
        msgs = last_req.get(mode)
        reply_msg = (data.get('reply') or {}).get('message')
        if not msgs or not isinstance(reply_msg, dict):
            continue
        obs = _obs_from_messages(msgs)
        if not obs:
            continue

        fn_name, fn_args = _extract_tool_call(reply_msg)
        if not fn_name or not isinstance(fn_args, dict):
            continue

        if mode == 'thinking':
            if fn_name != 'switch_mode' or fn_args.get('mode') != 'task':
                continue
            raw_pl = fn_args.get('payload')
            if isinstance(raw_pl, str):
                try:
                    pl = json.loads(raw_pl)
                except Exception:
                    continue
            elif isinstance(raw_pl, dict):
                pl = raw_pl
            else:
                continue
            try:
                validate_task_handoff(dict(pl), dimension=str(obs.get('dimension') or 'overworld'))
            except Exception:
                continue
            m = SKILL_RE.search(f"{pl.get('next_action', '')} {pl.get('subgoal', '')}")
            if not m:
                continue
            skill = m.group(1)
            # ANTI-IMPATIENCE GATE: never teach calling skill_build_nether_portal prematurely!
            if skill == 'skill_build_nether_portal':
                has_boots = _has_item(obs, 'diamond_boots')
                has_dpick = _has_item(obs, 'diamond_pickaxe')
                obs_cnt = int((obs.get('inventory') or {}).get('obsidian', 0) or 0)
                if not ((has_boots and has_dpick) or obs_cnt >= 10):
                    continue
            # Check subsequent execution outcome in this task episode
            ep_skill_ok = None
            for nxt in events[idx + 1:]:
                nt = nxt.get('type') or nxt.get('kind')
                nd = nxt.get('data') or {}
                if nt == 'harness_model_response' and nd.get('mode') == 'thinking':
                    break
                if nt == 'game_tool_result' and str(nd.get('tool') or '') == skill:
                    ep_skill_ok = (nd.get('status') == 'succeeded')
                    break
            if ep_skill_ok is False and skill == 'skill_build_nether_portal':
                # Only keep portal Thinking turns that actually succeeded (or led into Nether)!
                continue
            if ep_skill_ok is False and meta['deaths'] > 1:
                continue
            phase = _classify_phase(skill, obs)
            thinking_rows.append({
                'decision_id': f'{meta["run_name"]}_{meta["tag"]}_th_{idx}',
                'source_sha256': sha,
                'seed': meta['seed'],
                'provenance': meta['provenance'],
                'phase': phase,
                'bucket': 'portal_nether' if phase in PORTAL_PHASES else 'early_mid',
                'target_skill': skill,
                'episode_skill_ok': ep_skill_ok,
                'entered_nether': meta['entered_nether'],
                'messages': msgs,
                'assistant': {
                    'role': 'assistant',
                    'content': reply_msg.get('content') or '',
                    'tool_calls': reply_msg.get('tool_calls'),
                },
            })

        elif mode == 'task':
            if not fn_name.startswith('skill_'):
                continue
            # Verify this exact skill call succeeded!
            call_ok = False
            for nxt in events[idx + 1:]:
                nt = nxt.get('type') or nxt.get('kind')
                nd = nxt.get('data') or {}
                if nt == 'harness_model_request' and nd.get('mode') == 'task':
                    break
                if nt == 'game_tool_result' and str(nd.get('tool') or '') == fn_name:
                    call_ok = (nd.get('status') == 'succeeded')
                    break
            if not call_ok:
                continue
            if fn_name == 'skill_build_nether_portal':
                has_boots = _has_item(obs, 'diamond_boots')
                has_dpick = _has_item(obs, 'diamond_pickaxe')
                obs_cnt = int((obs.get('inventory') or {}).get('obsidian', 0) or 0)
                if not ((has_boots and has_dpick) or obs_cnt >= 10):
                    continue
            phase = _classify_phase(fn_name, obs)
            task_rows.append({
                'decision_id': f'{meta["run_name"]}_{meta["tag"]}_tk_{idx}',
                'source_sha256': sha,
                'seed': meta['seed'],
                'provenance': meta['provenance'],
                'phase': phase,
                'bucket': 'portal_nether' if phase in PORTAL_PHASES else 'early_mid',
                'target_skill': fn_name,
                'entered_nether': meta['entered_nether'],
                'messages': msgs,
                'assistant': {
                    'role': 'assistant',
                    'content': reply_msg.get('content') or '',
                    'tool_calls': reply_msg.get('tool_calls'),
                },
            })

    return meta, thinking_rows, task_rows


def balance_rows(
    rows: list[dict],
    *,
    target_early_ratio: float = 0.75,
    max_preportal_ckpt_ratio: float = 0.12,
    max_portal_oversample: int = 3,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """Enforce anti-forgetting & anti-impatience ratio balance without blind duplication."""
    rng = random.Random(seed)
    early = [r for r in rows if r['bucket'] == 'early_mid' and r['provenance'] != 'preportal_ckpt']
    portal_fresh = [r for r in rows if r['bucket'] == 'portal_nether' and r['provenance'] != 'preportal_ckpt']
    portal_ckpt = [r for r in rows if r['bucket'] == 'portal_nether' and r['provenance'] == 'preportal_ckpt']

    rng.shuffle(early)
    rng.shuffle(portal_fresh)
    rng.shuffle(portal_ckpt)

    if not early and not portal_fresh and not portal_ckpt:
        return [], {'total': 0, 'early_ratio': 0.0, 'portal_ratio': 0.0, 'preportal_ckpt_ratio': 0.0}

    # Sort portal_ckpt so portal_build (actual skill_build_nether_portal wins) is ALWAYS prioritized over nether_post!
    portal_ckpt.sort(key=lambda r: (0 if r.get('phase') == 'portal_build' else 1, 0 if r.get('entered_nether') else 1))

    # Priority 1: keep all genuine early-mid examples; allocate portal budget up to (1 - target_early_ratio) / target_early_ratio
    if early:
        target_portal_n = max(1, int(round(len(early) * (1.0 - target_early_ratio) / target_early_ratio)))
        sel_portal_fresh = list(portal_fresh)
        # Mild bounded oversampling (<= max_portal_oversample) ONLY for genuine fresh_seed / natural_ckpt portal wins
        if portal_fresh and len(sel_portal_fresh) < target_portal_n:
            reps = 1
            while len(sel_portal_fresh) < target_portal_n and reps < max_portal_oversample:
                for item in portal_fresh:
                    if len(sel_portal_fresh) >= target_portal_n:
                        break
                    copy_item = dict(item)
                    copy_item['decision_id'] = f"{item['decision_id']}__rep{reps}"
                    sel_portal_fresh.append(copy_item)
                reps += 1
        # Strictly cap preportal_ckpt <= max_preportal_ckpt_ratio of total!
        max_ckpt_n = int((len(early) + len(sel_portal_fresh)) * max_preportal_ckpt_ratio / max(1e-6, 1.0 - max_preportal_ckpt_ratio))
        need_from_ckpt = min(len(portal_ckpt), max(0, target_portal_n - len(sel_portal_fresh)), max_ckpt_n)
        sel_portal_ckpt = list(portal_ckpt[:need_from_ckpt])
        sel_portal = sel_portal_fresh + sel_portal_ckpt
        # If portal pool is still smaller than target_portal_n, trim oversized early pool ONLY while strictly preserving
        # preportal_ckpt_ratio <= max_preportal_ckpt_ratio!
        sel_early = list(early)
        if sel_portal and len(sel_early) > int(len(sel_portal) * 0.85 / 0.15):
            min_non_ckpt_for_cap = int(math.ceil(len(sel_portal_ckpt) * (1.0 - max_preportal_ckpt_ratio) / max(1e-6, max_preportal_ckpt_ratio))) if sel_portal_ckpt else 0
            min_early_for_cap = max(0, min_non_ckpt_for_cap - len(sel_portal_fresh))
            cap_early = max(
                min_early_for_cap,
                len(sel_portal) * 3,
                int(round(len(sel_portal) * target_early_ratio / (1.0 - target_early_ratio))),
            )
            if len(sel_early) > cap_early:
                by_phase = collections.defaultdict(list)
                for r in sel_early:
                    by_phase[r['phase']].append(r)
                strat = []
                per_p = max(1, cap_early // max(1, len(by_phase)))
                for p_rows in by_phase.values():
                    strat.extend(p_rows[:per_p])
                rem = [r for r in sel_early if r not in strat]
                strat.extend(rem[:max(0, cap_early - len(strat))])
                sel_early = strat[:cap_early]
        # Final mathematical invariant guard: never exceed max_preportal_ckpt_ratio even on tiny pools!
        while sel_portal_ckpt and (len(sel_portal_ckpt) / max(1, len(sel_early) + len(sel_portal_fresh) + len(sel_portal_ckpt))) > max_preportal_ckpt_ratio + 1e-9:
            sel_portal_ckpt.pop()
        sel_portal = sel_portal_fresh + sel_portal_ckpt
        merged = sel_early + sel_portal
    else:
        merged = portal_fresh + portal_ckpt

    rng.shuffle(merged)
    total = len(merged)
    n_early = sum(1 for r in merged if r['bucket'] == 'early_mid')
    n_portal = sum(1 for r in merged if r['bucket'] == 'portal_nether')
    n_ckpt = sum(1 for r in merged if r['provenance'] == 'preportal_ckpt')
    stats = {
        'total': total,
        'early_mid': n_early,
        'portal_nether': n_portal,
        'preportal_ckpt': n_ckpt,
        'early_ratio': round(n_early / total, 4) if total else 0.0,
        'portal_ratio': round(n_portal / total, 4) if total else 0.0,
        'preportal_ckpt_ratio': round(n_ckpt / total, 4) if total else 0.0,
        'by_phase': dict(collections.Counter(r['phase'] for r in merged)),
        'by_provenance': dict(collections.Counter(r['provenance'] for r in merged)),
    }
    return merged, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dirs', nargs='+', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--target-early-ratio', type=float, default=0.75)
    ap.add_argument('--max-preportal-ckpt-ratio', type=float, default=0.12)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    all_thinking: list[dict] = []
    all_task: list[dict] = []
    portal_wins: list[dict] = []
    excluded_blind: list[dict] = []
    scanned_worlds: list[dict] = []

    for rdir in args.run_dirs:
        if not rdir.is_dir():
            continue
        for wdir in sorted(p for p in rdir.iterdir() if p.is_dir() and p.name.startswith('world-')):
            meta, th_rows, tk_rows = extract_world_examples(wdir)
            if meta['seed'] is not None and meta['seed'] in BLIND_SEEDS:
                excluded_blind.append({'world_dir': meta['world_dir'], 'seed': meta['seed']})
                continue
            scanned_worlds.append({**meta, 'raw_thinking': len(th_rows), 'raw_task': len(tk_rows)})
            if meta['entered_nether']:
                portal_wins.append(meta)
            all_thinking.extend(th_rows)
            all_task.extend(tk_rows)

    bal_th, th_stats = balance_rows(
        all_thinking,
        target_early_ratio=args.target_early_ratio,
        max_preportal_ckpt_ratio=args.max_preportal_ckpt_ratio,
        seed=args.seed,
    )
    bal_tk, tk_stats = balance_rows(
        all_task,
        target_early_ratio=args.target_early_ratio,
        max_preportal_ckpt_ratio=args.max_preportal_ckpt_ratio,
        seed=args.seed + 1,
    )

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'thinking-train.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in bal_th), encoding='utf-8',
    )
    (out_dir / 'task-train.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in bal_tk), encoding='utf-8',
    )
    (out_dir / 'portal-success-trajectories.json').write_text(
        json.dumps(portal_wins, indent=2) + '\n', encoding='utf-8',
    )
    manifest = {
        'blind_seeds_excluded_count': len(excluded_blind),
        'blind_seed_overlap': 0,
        'target_early_ratio': args.target_early_ratio,
        'max_preportal_ckpt_ratio': args.max_preportal_ckpt_ratio,
        'portal_success_worlds_count': len(portal_wins),
        'thinking': th_stats,
        'task': tk_stats,
        'scanned_worlds': scanned_worlds,
    }
    (out_dir / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'thinking': th_stats, 'task': tk_stats, 'portal_wins': len(portal_wins), 'blind_excluded': len(excluded_blind)}, indent=2))


if __name__ == '__main__':
    main()
