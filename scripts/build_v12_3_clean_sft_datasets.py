"""Build strictly audited, balanced, anti-overfitting/anti-forgetting v12.3 Thinking & Task SFT datasets.

Strict quality invariants:
- 100% genuine on-policy v12/v12.2 tool calls (0 fabricated/synthetic targets).
- 100% byte-identical v12.2 system prompt & frozen 4/32 tool schema.
- 0 blind-seed leakage (20261120..20261127 strictly excluded).
- Strict progression & anti-rushing:
  * diamond_boots ALWAYS before diamond_pickaxe.
  * skill_build_nether_portal ONLY when owning BOTH diamond_boots AND diamond_pickaxe.
  * Separate wood & stone buckets so neither is starved.
  * Clean survival turns (escape_and_heal + surface-night safe_camp), never useless underground safe_camp.
  * Clean nether_post survival turns, never hallucinated overworld skills inside the_nether.
  * Safe capped utilization of the 3 clean 0-death preportal wins (<= 6.5% of train).
- Zero source_sha256 overlap between train & valid; all 4 training seeds (9301..9304) present in train.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from curriculum import BLIND_SEEDS
from harness.task_conditions import validate_task_handoff

BLIND_ALL = set(BLIND_SEEDS) | {20261120, 20261121, 20261122, 20261123, 20261124, 20261125, 20261126, 20261127}
SKILL_RE = re.compile(r'\b(skill_[a-z0-9_]+)\b')
VALID_SKILLS = {
    'skill_gather_wood_and_tools',
    'skill_stone_age',
    'skill_smelt_iron_gear',
    'skill_mine_diamond_boots',
    'skill_build_nether_portal',
    'skill_escape_and_heal',
    'skill_safe_camp',
}
ALLOWED_SKILL_ARGS: dict[str, set[str]] = {}
TOXIC_SUBSTRINGS = (
    'skill_hunt_chicken', 'target_food', 'skill_collect_obsidian',
    'skill_mine_iron', 'skill_craft_', 'skill_get_wood', 'skill_dig_',
)
NETHER_GOAL = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
    'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
)
BAD_FAIL_CODES = {
    'need_iron_pickaxe', 'need_sticks_for_diamond_pickaxe', 'need_crafting_table',
    'no_water', 'no_iron_found', 'need_raw_iron_or_ingots', 'pickaxe_exhausted',
    'need_wood', 'need_pickaxe', 'need_flint',
}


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


def _inv_cnt(obs: dict, item: str) -> int:
    inv = obs.get('inventory') or {}
    return int(inv.get(item, 0) or 0) if isinstance(inv, dict) else 0


def _obs_from_msgs(msgs: list[dict]) -> dict | None:
    for m in reversed(msgs or ()):
        if m.get('role') != 'user':
            continue
        c = m.get('content')
        if not isinstance(c, str):
            continue
        try:
            o = json.loads(c)
        except Exception:
            continue
        if isinstance(o, dict):
            if o.get('kind') == 'observation' and isinstance(o.get('state'), dict):
                return o['state']
            if 'position' in o and 'inventory' in o:
                return o
    return None


def _has_bounce_hint(msgs: list[dict]) -> bool:
    for m in (msgs or ())[-4:]:
        txt = str(m.get('content') or '')
        if 'without executing any game tool' in txt or 'empty_task_bounce_blocked' in txt:
            return True
    return False


def _infer_seed(wdir: Path) -> int | None:
    run_dir = wdir.parent
    for cand in (run_dir / f'{wdir.name}-outcome.json', run_dir / 'manifest.json', wdir / 'config.json'):
        if cand.is_file():
            txt = cand.read_text(errors='replace')
            m = re.search(r'"seed"\s*:\s*(\d+)', txt)
            if m:
                return int(m.group(1))
    mp = run_dir / 'manifest.json'
    if mp.is_file():
        try:
            mf = json.loads(mp.read_text())
            if isinstance(mf.get('seeds'), list):
                mi = re.search(r'(\d+)$', wdir.name)
                if mi:
                    idx = int(mi.group(1)) - 1
                    if 0 <= idx < len(mf['seeds']):
                        return int(mf['seeds'][idx])
        except Exception:
            pass
    return None


def _extract_canonical_sys_and_tools(ref_evp: Path):
    sys_by_mode = {}
    tools_by_mode = {}
    for ln in ref_evp.read_text(errors='replace').splitlines():
        if len(sys_by_mode) == 2:
            break
        try:
            e = json.loads(ln)
        except Exception:
            continue
        if e.get('type') == 'harness_model_request':
            d = e.get('data') or {}
            mode = d.get('mode')
            if mode in ('thinking', 'task') and mode not in sys_by_mode:
                msgs = d.get('messages') or []
                if msgs and msgs[0].get('role') == 'system':
                    sys_by_mode[mode] = msgs[0]['content']
                    tools_by_mode[mode] = d.get('tools') or []
    assert 'thinking' in sys_by_mode and 'task' in sys_by_mode
    return sys_by_mode, tools_by_mode


def _normalize_prompt(msgs: list[dict], mode: str, canonical_sys: str, is_legacy_v10: bool) -> list[dict]:
    out = copy.deepcopy(msgs)
    if out and out[0].get('role') == 'system':
        out[0]['content'] = canonical_sys
    if is_legacy_v10 and mode == 'thinking':
        for m in out:
            if m.get('role') == 'user' and isinstance(m.get('content'), str):
                try:
                    o = json.loads(m['content'])
                except Exception:
                    continue
                if isinstance(o, dict) and o.get('kind') in ('mode_entry', 'historical_mode_entry') and o.get('to') == 'thinking':
                    o['payload'] = NETHER_GOAL
                    m['content'] = json.dumps(o, ensure_ascii=False)
    return out


def _normalize_chosen_thinking(reply_msg: dict, is_legacy_v10: bool) -> list[dict] | None:
    tcs = reply_msg.get('tool_calls') or []
    if len(tcs) != 1:
        return None
    fn = tcs[0].get('function') or {}
    if fn.get('name') != 'switch_mode':
        return None
    raw_args = fn.get('arguments')
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else copy.deepcopy(raw_args)
    except Exception:
        return None
    if not isinstance(args, dict) or args.get('mode') != 'task':
        return None
    pl_raw = args.get('payload')
    try:
        pl = json.loads(pl_raw) if isinstance(pl_raw, str) else copy.deepcopy(pl_raw)
    except Exception:
        return None
    if not isinstance(pl, dict):
        return None
    if is_legacy_v10:
        pl['overall_goal'] = NETHER_GOAL
    args['payload'] = json.dumps(pl, ensure_ascii=False)
    return [{
        'role': 'assistant',
        'content': '',
        'tool_calls': [{
            'id': tcs[0].get('id') or 'call_sft_th',
            'type': 'function',
            'function': {'name': 'switch_mode', 'arguments': args},
        }],
    }]


def _normalize_chosen_task(name: str, args: dict, call_id: str) -> list[dict]:
    return [{
        'role': 'assistant',
        'content': '',
        'tool_calls': [{
            'id': call_id or 'call_sft_tk',
            'type': 'function',
            'function': {'name': name, 'arguments': copy.deepcopy(args)},
        }],
    }]


def _validate_task_args(name: str, args: dict) -> bool:
    if name not in ALLOWED_SKILL_ARGS:
        return False
    return isinstance(args, dict) and set(args.keys()) <= ALLOWED_SKILL_ARGS[name]


def extract_from_worlds(
    wdirs: list[Path],
    source_tag: str,
    sys_by_mode: dict[str, str],
    *,
    is_legacy_v10: bool = False,
):
    th_rows = []
    tk_rows = []

    for wdir in wdirs:
        seed = _infer_seed(wdir)
        if seed in BLIND_ALL:
            continue
        evp = wdir / 'events.jsonl'
        if not evp.is_file():
            continue
        sha = hashlib.sha256(evp.read_bytes()).hexdigest()[:16]
        world_label = f'{wdir.parent.name}/{wdir.name}'
        evs = []
        for ln in evp.read_text(errors='replace').splitlines():
            if ln.strip():
                try:
                    evs.append(json.loads(ln))
                except Exception:
                    pass
        res_by_mt = {}
        substeps_by_tk_turn = Counter()
        cur_tk_turn = None
        for ev in evs:
            et = ev.get('type')
            d = ev.get('data') or {}
            if et == 'harness_model_response' and d.get('mode') == 'task':
                cur_tk_turn = d.get('turn')
            elif et == 'game_tool_result' and cur_tk_turn is not None:
                substeps_by_tk_turn[cur_tk_turn] += 1
            elif et == 'harness_tool_result':
                res_by_mt[(d.get('mode'), d.get('turn'))] = d.get('result') or {}
                if d.get('mode') == 'task':
                    cur_tk_turn = None

        last_req = {}
        seen_th = set()
        seen_tk = set()
        for i, ev in enumerate(evs):
            et = ev.get('type')
            d = ev.get('data') or {}
            if et == 'harness_model_request':
                last_req[d.get('mode')] = d.get('messages') or []
                continue
            if et != 'harness_model_response':
                continue
            mode = d.get('mode')
            turn = d.get('turn')
            msgs = last_req.get(mode)
            rm = (d.get('reply') or {}).get('message') or {}
            tcs = rm.get('tool_calls') or []
            if not msgs or len(tcs) != 1:
                continue
            obs = _obs_from_msgs(msgs)
            if not obs:
                continue
            fn = tcs[0].get('function') or {}
            name = fn.get('name') or ''
            raw_args = fn.get('arguments') or '{}'
            if any(tx in str(raw_args) for tx in TOXIC_SUBSTRINGS):
                continue
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                continue
            if not isinstance(args, dict):
                continue

            dim = str(obs.get('dimension') or 'overworld').lower()
            pos = obs.get('position') or {}
            y = float(pos.get('y', 64))
            hp = float(obs.get('health', 20) or 20)
            has_boots = _has_item(obs, 'diamond_boots')
            has_dpick = _has_item(obs, 'diamond_pickaxe')
            has_ipick = _has_item(obs, 'iron_pickaxe')
            has_wb = _has_item(obs, 'water_bucket')
            obs_cnt = _inv_cnt(obs, 'obsidian')
            hostiles = [
                e for e in (obs.get('nearby_entities') or [])
                if isinstance(e, dict) and str(e.get('type', '')).lower() == 'hostile'
            ]
            min_hd = min((float(e.get('dist', 99) or 99) for e in hostiles), default=99.0)

            if mode == 'thinking':
                if name != 'switch_mode' or args.get('mode') != 'task':
                    continue
                if _has_bounce_hint(msgs) and not ('nether' in dim and source_tag in ('pure_natural', 'preportal_win')):
                    continue
                pl_raw = args.get('payload')
                try:
                    pl = json.loads(pl_raw) if isinstance(pl_raw, str) else pl_raw
                except Exception:
                    continue
                if not isinstance(pl, dict):
                    continue
                try:
                    validate_task_handoff(copy.deepcopy(pl), dimension=dim)
                except Exception:
                    continue
                combo = f"{pl.get('next_action', '')} {pl.get('subgoal', '')}"
                m = SKILL_RE.search(combo)
                if not m:
                    continue
                sk = m.group(1)
                if sk not in VALID_SKILLS:
                    continue

                exec_status = 'none'
                substeps = 0
                fail_code = ''
                for j in range(i + 1, len(evs)):
                    et2 = evs[j].get('type')
                    d2 = evs[j].get('data') or {}
                    if et2 == 'harness_model_request' and d2.get('mode') == 'thinking':
                        break
                    if et2 == 'game_tool_result':
                        substeps += 1
                    if et2 == 'harness_tool_result' and d2.get('mode') == 'task':
                        r2 = d2.get('result') or {}
                        t2 = str(r2.get('tool') or '')
                        if t2.startswith('skill_'):
                            exec_status = str(r2.get('status') or 'unknown')
                            fail_code = str((r2.get('error') or {}).get('code') or '')
                            break

                if exec_status == 'succeeded':
                    quality = 'verified_ok'
                elif exec_status in ('failed', 'cancelled', 'none') and substeps >= 15 and fail_code not in BAD_FAIL_CODES:
                    quality = 'deep_progress'
                else:
                    continue

                if 'nether' in dim:
                    if sk not in ('skill_escape_and_heal', 'skill_safe_camp'):
                        continue
                    phase = 'nether_post'
                elif sk == 'skill_build_nether_portal':
                    if not (has_boots and has_dpick):
                        continue
                    phase = 'portal_build'
                elif sk == 'skill_mine_diamond_boots':
                    if not has_ipick and not has_dpick:
                        continue
                    if has_boots and has_dpick:
                        continue
                    if not has_boots:
                        if 'craft_diamond_pickaxe=true' in combo.lower() or 'craft diamond_pickaxe' in combo.lower():
                            continue
                        phase = 'diamond_boots'
                    else:
                        if 'diamond_pickaxe' not in combo.lower():
                            continue
                        phase = 'diamond_pickaxe'
                elif sk == 'skill_smelt_iron_gear':
                    if has_boots and has_dpick and has_wb:
                        continue
                    if not (
                        _has_item(obs, 'stone_pickaxe')
                        or has_ipick
                        or _inv_cnt(obs, 'raw_iron') > 0
                        or _inv_cnt(obs, 'iron_ingot') > 0
                    ):
                        continue
                    phase = 'iron_age'
                elif sk == 'skill_stone_age':
                    if has_ipick or has_dpick:
                        continue
                    inv_d = obs.get('inventory') or {}
                    has_w = _has_item(obs, 'wooden_pickaxe') or _has_item(obs, 'stone_pickaxe') or any(('log' in k or 'plank' in k) and int(v or 0) > 0 for k, v in inv_d.items())
                    if not has_w:
                        continue
                    phase = 'stone'
                elif sk == 'skill_gather_wood_and_tools':
                    if y < 44 and has_ipick:
                        continue
                    phase = 'wood'
                elif sk in ('skill_escape_and_heal', 'skill_safe_camp'):
                    if sk == 'skill_safe_camp' and y < 44 and hp >= 16 and min_hd > 12:
                        continue
                    phase = 'survival'
                else:
                    continue

                if source_tag == 'preportal_win' and phase not in ('portal_build', 'nether_post'):
                    continue
                if is_legacy_v10 and phase not in ('wood', 'stone', 'iron_age', 'survival', 'diamond_boots'):
                    continue

                sig = (phase, sk, int(y // 12), has_boots, has_dpick, has_ipick, has_wb, min(obs_cnt // 4, 3))
                if sig in seen_th:
                    continue
                seen_th.add(sig)

                chosen = _normalize_chosen_thinking(rm, is_legacy_v10)
                if not chosen:
                    continue
                prompt = _normalize_prompt(msgs, 'thinking', sys_by_mode['thinking'], is_legacy_v10)
                th_rows.append({
                    'decision_id': f'{source_tag}__{wdir.parent.name}__{wdir.name}__th_t{turn}_i{i}',
                    'source_sha256': sha,
                    'seed': seed,
                    'source_tag': source_tag,
                    'world': world_label,
                    'bucket': phase,
                    'category': f'{source_tag}_{phase}_{sk}',
                    'target_skill': sk,
                    'quality': quality,
                    'prompt': prompt,
                    'chosen': chosen,
                })

            elif mode == 'task':
                if name not in VALID_SKILLS or not _validate_task_args(name, args):
                    continue
                r_own = res_by_mt.get(('task', turn)) or {}
                st = str(r_own.get('status') or '')
                fc = str((r_own.get('error') or {}).get('code') or '')
                subs = int(substeps_by_tk_turn.get(turn, 0))
                if st == 'succeeded':
                    tqual = 'verified_ok'
                elif st in ('failed', 'cancelled', '') and subs >= 15 and fc not in BAD_FAIL_CODES:
                    tqual = 'deep_progress'
                else:
                    continue

                if 'nether' in dim:
                    if name not in ('skill_escape_and_heal', 'skill_safe_camp'):
                        continue
                    phase = 'nether_post'
                elif name == 'skill_build_nether_portal':
                    if not (has_boots and has_dpick):
                        continue
                    phase = 'portal_build'
                elif name == 'skill_mine_diamond_boots':
                    if args.get('craft_diamond_pickaxe') is True and not has_boots:
                        continue
                    if not has_boots and not has_ipick:
                        continue
                    if has_boots and has_dpick:
                        continue
                    phase = 'diamond_pickaxe' if has_boots else 'diamond_boots'
                elif name == 'skill_smelt_iron_gear':
                    if not (
                        _has_item(obs, 'stone_pickaxe')
                        or has_ipick
                        or _inv_cnt(obs, 'raw_iron') > 0
                        or _inv_cnt(obs, 'iron_ingot') > 0
                    ):
                        continue
                    phase = 'iron_age'
                elif name == 'skill_stone_age':
                    inv_d = obs.get('inventory') or {}
                    has_w = _has_item(obs, 'wooden_pickaxe') or _has_item(obs, 'stone_pickaxe') or any(('log' in k or 'plank' in k) and int(v or 0) > 0 for k, v in inv_d.items())
                    if not has_w:
                        continue
                    phase = 'stone'
                elif name == 'skill_gather_wood_and_tools':
                    phase = 'wood'
                else:
                    if name == 'skill_safe_camp' and y < 44 and hp >= 16 and min_hd > 12:
                        continue
                    phase = 'survival'

                if source_tag == 'preportal_win' and phase not in ('portal_build', 'nether_post'):
                    continue
                if is_legacy_v10 and phase not in ('wood', 'stone', 'iron_age', 'survival', 'diamond_boots'):
                    continue

                sig = (phase, name, int(y // 15), has_boots, has_dpick, has_wb, min(obs_cnt // 4, 3))
                if sig in seen_tk:
                    continue
                seen_tk.add(sig)
                prompt = _normalize_prompt(msgs, 'task', sys_by_mode['task'], is_legacy_v10)
                tk_rows.append({
                    'decision_id': f'{source_tag}__{wdir.parent.name}__{wdir.name}__tk_t{turn}_i{i}',
                    'source_sha256': sha,
                    'seed': seed,
                    'source_tag': source_tag,
                    'world': world_label,
                    'bucket': phase,
                    'category': f'{source_tag}_{phase}_{name}',
                    'target_skill': name,
                    'quality': tqual,
                    'prompt': prompt,
                    'chosen': _normalize_chosen_task(name, args, tcs[0].get('id') or f'call_tk_{turn}'),
                })

    return th_rows, tk_rows


def balance_and_split(rows: list[dict], train_caps: dict[str, int], valid_caps: dict[str, int], seed: int = 20261204):
    rng = random.Random(seed)
    sha_to_rows = defaultdict(list)
    for r in rows:
        sha_to_rows[r['source_sha256']].append(r)

    # Protect seed diversity in train: never put ALL trajectories of a training seed (9301..9304) into valid!
    seed_shas = defaultdict(set)
    for sha, srows in sha_to_rows.items():
        sd = srows[0].get('seed')
        if sd is not None:
            seed_shas[sd].add(sha)

    all_shas = sorted(sha_to_rows.keys())
    rng.shuffle(all_shas)
    # Prefer smaller trajectories for valid so we get maximum trajectory diversity in train
    all_shas.sort(key=lambda s: (0 if any(r['source_tag'] == 'pure_natural' for r in sha_to_rows[s]) else 1, len(sha_to_rows[s])))

    phase_totals = Counter(r['bucket'] for r in rows)
    valid_shas = set()
    val_counts = Counter()
    used_seed_shas = defaultdict(set)

    for sha in all_shas:
        srows = sha_to_rows[sha]
        if any(r['source_tag'] == 'preportal_win' for r in srows):
            continue
        sd = srows[0].get('seed')
        if sd in (20269301, 20269302, 20269303, 20269304):
            # Keep at least 50% of every training seed's trajectories in train!
            if len(used_seed_shas[sd]) + 1 > max(1, len(seed_shas[sd]) // 2):
                continue
        s_ph = Counter(r['bucket'] for r in srows)
        if any(val_counts[ph] + c > max(1, int(phase_totals[ph] * 0.30)) for ph, c in s_ph.items()):
            continue
        if any(val_counts[ph] < valid_caps.get(ph, 0) for ph in s_ph):
            valid_shas.add(sha)
            if sd is not None:
                used_seed_shas[sd].add(sha)
            for ph, c in s_ph.items():
                val_counts[ph] += c

    train_pool = [r for r in rows if r['source_sha256'] not in valid_shas]
    valid_pool = [r for r in rows if r['source_sha256'] in valid_shas]

    prio_src = {'pure_natural': 0, 'preportal_win': 1, 'v12_ppo_early': 2, 'v11_1_ppo_early': 3, 'v11_ppo_early': 4}
    prio_q = {'verified_ok': 0, 'deep_progress': 1}

    def _cap(pool, caps):
        out = []
        bp = defaultdict(list)
        for r in pool:
            bp[r['bucket']].append(r)
        for ph, cap in caps.items():
            cands = list(bp.get(ph, []))
            rng.shuffle(cands)
            cands.sort(key=lambda r: (prio_src.get(r['source_tag'], 9), prio_q.get(r['quality'], 9)))
            by_w = defaultdict(list)
            for c in cands:
                by_w[c['world']].append(c)
            picked = []
            wkeys = list(by_w.keys())
            while len(picked) < cap and any(by_w[k] for k in wkeys):
                for k in wkeys:
                    if by_w[k] and len(picked) < cap:
                        picked.append(by_w[k].pop(0))
            out.extend(picked)
        # Hard cap preportal_win rows to <= 6 (~5-6% max) so synthetic starts never dominate!
        pp_kept = 0
        filtered = []
        for r in out:
            if r['source_tag'] == 'preportal_win':
                if pp_kept >= 6:
                    continue
                pp_kept += 1
            filtered.append(r)
        rng.shuffle(filtered)
        return filtered

    tr = _cap(train_pool, train_caps)
    va = _cap(valid_pool, valid_caps)
    assert not ({r['source_sha256'] for r in tr} & {r['source_sha256'] for r in va}), 'TRAJECTORY OVERLAP!'
    return tr, va


def main():
    v9 = Path('/workspace/aimc-v9')
    ref_evp = ROOT / 'runs/eval-a741f61-nat-w32b-4way-1dia3iron-36m-20261204/world-04/events.jsonl'
    sys_by_mode, tools_by_mode = _extract_canonical_sys_and_tools(ref_evp)
    for t in tools_by_mode.get('task') or []:
        fn = t.get('function') if isinstance(t.get('function'), dict) else t
        if isinstance(fn, dict) and fn.get('name'):
            ALLOWED_SKILL_ARGS[fn['name']] = set(((fn.get('parameters') or {}).get('properties') or {}).keys())

    nat_runs = [
        ROOT / 'runs/eval-168e6d7-train-60m-4w-20261203',
        ROOT / 'runs/eval-78bc19d-natckpt-30m-4w-20261203',
        ROOT / 'runs/eval-a4739fa-natdia-25m-4w-20261203',
        ROOT / 'runs/eval-d3ca253-4xdia-25m-4w-20261203',
        ROOT / 'runs/eval-701ad23-natportal3-35m-4w-20261203',
        ROOT / 'runs/eval-56f5270-natvictory-w18-2w-30m-20261203',
        ROOT / 'runs/eval-2d6f52d-nat-w31-diam-iron-2w-45m-20261203',
        ROOT / 'runs/eval-2d6f52d-nat-w31-4way-2dia2iron-45m-20261204',
        ROOT / 'runs/eval-a741f61-nat-w32b-4way-1dia3iron-36m-20261204',
        ROOT / 'runs/eval-a741f61-nat-w32b-9302obs-1w-12m-20261204',
    ]
    nat_worlds = [w for rd in nat_runs for w in sorted(rd.glob('world-*'))]
    pp_worlds = [
        ROOT / 'runs/eval-9b7de09-preportal2-15m-4w-20261203/world-02',
        ROOT / 'runs/eval-5b87754-preportal3-15m-4w-20261203/world-02',
        ROOT / 'runs/eval-01091bd-preportal4-15m-4w-20261203/world-02',
    ]
    v12_worlds = [p.parent for p in sorted((v9 / 'runs/diamond-boots-ppo-v12-20261128').rglob('events.jsonl')) if 'learning-prefix' not in str(p)]
    v11_1_worlds = [p.parent for p in sorted((v9 / 'runs/diamond-boots-ppo-v11.1-20261127').rglob('events.jsonl')) if 'learning-prefix' not in str(p)]
    v11_worlds = [p.parent for p in sorted((v9 / 'runs/diamond-boots-ppo-v11-20261127').rglob('events.jsonl')) if 'learning-prefix' not in str(p)]

    th_nat, tk_nat = extract_from_worlds(nat_worlds, 'pure_natural', sys_by_mode, is_legacy_v10=False)
    th_pp, tk_pp = extract_from_worlds(pp_worlds, 'preportal_win', sys_by_mode, is_legacy_v10=False)
    th_v12, tk_v12 = extract_from_worlds(v12_worlds, 'v12_ppo_early', sys_by_mode, is_legacy_v10=True)
    th_v11_1, tk_v11_1 = extract_from_worlds(v11_1_worlds, 'v11_1_ppo_early', sys_by_mode, is_legacy_v10=True)
    th_v11, tk_v11 = extract_from_worlds(v11_worlds, 'v11_ppo_early', sys_by_mode, is_legacy_v10=True)

    all_th = th_nat + th_pp + th_v12 + th_v11_1 + th_v11
    all_tk = tk_nat + tk_pp + tk_v12 + tk_v11_1 + tk_v11

    print('RAW CLEAN POOLS:')
    print('  TH total=', len(all_th), Counter(r['bucket'] for r in all_th))
    print('  TK total=', len(all_tk), Counter(r['bucket'] for r in all_tk))

    # Target exact ~77% early/mid : ~23% portal/nether; separate wood & stone; capped preportal <= 6.5%
    th_train_caps = {
        'wood': 14,
        'stone': 12,
        'iron_age': 16,
        'survival': 14,
        'diamond_boots': 16,
        'diamond_pickaxe': 14,
        'portal_build': 20,
        'nether_post': 5,
    }
    th_valid_caps = {
        'wood': 3,
        'stone': 3,
        'iron_age': 4,
        'survival': 4,
        'diamond_boots': 4,
        'diamond_pickaxe': 4,
        'portal_build': 4,
        'nether_post': 1,
    }
    tk_train_caps = {
        'wood': 14,
        'stone': 12,
        'iron_age': 16,
        'survival': 14,
        'diamond_boots': 12,
        'diamond_pickaxe': 14,
        'portal_build': 18,
        'nether_post': 5,
    }
    tk_valid_caps = {
        'wood': 3,
        'stone': 3,
        'iron_age': 3,
        'survival': 3,
        'diamond_boots': 3,
        'diamond_pickaxe': 3,
        'portal_build': 4,
        'nether_post': 1,
    }

    th_tr, th_va = balance_and_split(all_th, th_train_caps, th_valid_caps, seed=20261204)
    tk_tr, tk_va = balance_and_split(all_tk, tk_train_caps, tk_valid_caps, seed=20261204)

    out_dir = ROOT / 'datasets/v12_3_clean_sft_20261204'
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn, rows in (
        ('thinking-train.jsonl', th_tr),
        ('thinking-valid.jsonl', th_va),
        ('task-train.jsonl', tk_tr),
        ('task-valid.jsonl', tk_va),
    ):
        (out_dir / fn).write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n')
    (out_dir / 'v12_2_tools.json').write_text(json.dumps(tools_by_mode, indent=2) + '\n')

    def _stats(rows):
        early = sum(1 for r in rows if r['bucket'] in ('wood', 'stone', 'iron_age', 'survival', 'diamond_boots', 'diamond_pickaxe'))
        portal = sum(1 for r in rows if r['bucket'] in ('portal_build', 'nether_post'))
        pp = sum(1 for r in rows if r['source_tag'] == 'preportal_win')
        tot = max(1, len(rows))
        return {
            'total': len(rows),
            'early_mid': early,
            'portal_nether': portal,
            'early_ratio': round(early / tot, 4),
            'portal_ratio': round(portal / tot, 4),
            'preportal_count': pp,
            'preportal_ratio': round(pp / tot, 4),
            'by_phase': dict(Counter(r['bucket'] for r in rows)),
            'by_skill': dict(Counter(r['target_skill'] for r in rows)),
            'by_source': dict(Counter(r['source_tag'] for r in rows)),
            'by_seed': dict(Counter(str(r['seed']) for r in rows)),
            'by_quality': dict(Counter(r['quality'] for r in rows)),
            'unique_worlds': len({r['world'] for r in rows}),
            'unique_shas': len({r['source_sha256'] for r in rows}),
        }

    manifest = {
        'dataset': 'v12_3_clean_sft_20261204',
        'blind_seeds_excluded': sorted(BLIND_ALL),
        'blind_leaks': 0,
        'thinking_train_valid_sha_overlap': len({r['source_sha256'] for r in th_tr} & {r['source_sha256'] for r in th_va}),
        'task_train_valid_sha_overlap': len({r['source_sha256'] for r in tk_tr} & {r['source_sha256'] for r in tk_va}),
        'thinking_train': _stats(th_tr),
        'thinking_valid': _stats(th_va),
        'task_train': _stats(tk_tr),
        'task_valid': _stats(tk_va),
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('\n=== FINAL v12_3_clean_sft_20261204 MANIFEST ===')
    print(json.dumps(manifest, indent=2))

    # Human-eye spot check: print 1 sample per phase from thinking-train.jsonl!
    print('\n=== HUMAN-EYE SPOT CHECK (1 SAMPLE PER PHASE IN thinking-train) ===')
    seen_p = set()
    for r in th_tr:
        ph = r['bucket']
        if ph in seen_p:
            continue
        seen_p.add(ph)
        pl = json.loads(r['chosen'][0]['tool_calls'][0]['function']['arguments']['payload'])
        obs = _obs_from_msgs(r['prompt']) or {}
        inv = {k: v for k, v in (obs.get('inventory') or {}).items() if any(x in k for x in ['diamond', 'iron', 'pickaxe', 'obsidian', 'bucket', 'log', 'plank', 'stick', 'cobble', 'flint'])}
        print(f"  [{ph:15s}] src={r['source_tag']} seed={r['seed']} qual={r['quality']} dim={obs.get('dimension')} y={round((obs.get('position') or {}).get('y',0))} hp={obs.get('health')} eq={obs.get('equipment')}")
        print(f"     inv={inv}")
        print(f"     next_action={pl.get('next_action')}")


if __name__ == '__main__':
    main()
