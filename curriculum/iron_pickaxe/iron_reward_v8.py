"""Smooth v6-calibrated iron PPO reward + bounded anti-relapse shaping (training only).

Builds directly on iron_reward_v6 (same smooth scale to preserve v6 Critic calibration):
1. Strips side-quest advancements (adventure/*, husbandry/*) on both Thinking and Task.
2. Credits datapack raw_iron (+0.25 first 3, +0.10 rest), first_furnace (+0.25),
   smelt_iron (+0.5), iron_pickaxe (+1.0), obtain_armor (+0.5).
3. Bounded anti-relapse shaping when holding stone_pickaxe and missing iron_pickaxe:
   - Task: manual dig_block / collect_blocks / find_blocks gets -0.05 per step (capped -0.50/world).
     Also manual collect_blocks for stone when holding wooden_pickaxe and missing stone_pickaxe -> -0.05.
   - Thinking: switch_mode(task) without 'skill_smelt_iron_gear' (unless hurt/hungry escape/camp)
     OR containing underground coordinates [x, y<55, z] / non-null target_position -> -0.10 (capped -0.40/world).
"""
import json, re
from datetime import datetime

SIDE_QUEST_PREFIXES = ('minecraft:adventure/', 'minecraft:husbandry/')
COORD_RE = re.compile(r'\[\s*-?\d+(?:\.\d+)?\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*-?\d+(?:\.\d+)?\s*\]')

def readlines(p):
    with p.open() as stream:
        return [json.loads(l) for l in stream if l.strip()]

def _obs_from_messages(messages):
    for m in reversed(messages or []):
        if m.get('role') == 'user':
            try:
                v = json.loads(m.get('content', ''))
                if isinstance(v, dict) and v.get('kind') == 'observation':
                    return v
            except Exception:
                pass
    return None

def apply(world, episodes, role, cutoff=None):
    by_id = {s['decision_id']: s for ep in episodes for s in ep['steps']}
    events = readlines(world / 'events.jsonl')
    timeline = []
    # Map decision_id -> (state_before, tool_calls) for clean anti-relapse auditing
    last_state = {}
    decision_ctx = {}
    for e in events:
        d = e['data']; k = e['type']
        stamp = datetime.fromisoformat(e['timestamp']).timestamp()
        if k == 'harness_model_request':
            ob = _obs_from_messages(d.get('messages'))
            if ob and isinstance(ob.get('state'), dict):
                last_state[d.get('mode')] = ob['state']
        elif k == 'harness_model_response_world':
            mode = d.get('mode')
            rid = d['reply'].get('response_id')
            if mode == role:
                timeline.append((stamp, rid))
                tcs = (d['reply'].get('message') or {}).get('tool_calls') or []
                decision_ctx[rid] = (dict(last_state.get(mode) or {}), tcs)
        elif role == 'task' and k == 'harness_transition':
            timeline.append((stamp, None))

    audit = []

    # 1. Strip side-quest advancements & add smooth iron/armor focus bonuses
    if role == 'thinking':
        for ep in episodes:
            role_rewards = (ep.get('reward_accounting') or {}).get('role_rewards') or []
            for step, rr in zip(ep['steps'], role_rewards):
                earned = rr.get('earned_advancements') or []
                tr = step['transition']; comps = tr.setdefault('components', {})
                for adv in earned:
                    if any(adv.startswith(pref) for pref in SIDE_QUEST_PREFIXES):
                        tr['reward'] -= 1.0
                        comps['stripped_side_quest'] = comps.get('stripped_side_quest', 0.0) - 1.0
                        audit.append(dict(kind='strip_side_quest', adv=adv, value=-1.0, decision_id=step['decision_id']))
                    elif adv == 'minecraft:story/smelt_iron':
                        tr['reward'] += 0.5
                        comps['smelt_iron_bonus'] = comps.get('smelt_iron_bonus', 0.0) + 0.5
                        audit.append(dict(kind='smelt_iron_bonus', adv=adv, value=0.5, decision_id=step['decision_id']))
                    elif adv == 'minecraft:story/iron_tools':
                        tr['reward'] += 1.0
                        comps['iron_pickaxe_bonus'] = comps.get('iron_pickaxe_bonus', 0.0) + 1.0
                        audit.append(dict(kind='iron_pickaxe_bonus', adv=adv, value=1.0, decision_id=step['decision_id']))
                    elif adv == 'minecraft:story/obtain_armor':
                        tr['reward'] += 0.5
                        comps['iron_armor_bonus'] = comps.get('iron_armor_bonus', 0.0) + 0.5
                        audit.append(dict(kind='iron_armor_bonus', adv=adv, value=0.5, decision_id=step['decision_id']))
    else:
        seen_bonus = set()
        for e in events:
            if e['type'] != 'global_reward':
                continue
            stamp = datetime.fromisoformat(e['timestamp']).timestamp()
            if cutoff is not None and stamp >= cutoff:
                continue
            owner = next((rid for t, rid in reversed(timeline) if t <= stamp), None)
            step = by_id.get(owner)
            if step is None:
                continue
            tr = step['transition']; comps = tr.setdefault('components', {})
            for ch in (e['data'].get('changes') or []):
                if ch.get('kind') != 'milestone':
                    continue
                adv = ch.get('advancement') or ch.get('id') or ''
                weight = float(ch.get('weight', 0.0))
                if any(adv.startswith(pref) for pref in SIDE_QUEST_PREFIXES) and weight > 0:
                    tr['reward'] -= weight
                    comps['stripped_side_quest'] = comps.get('stripped_side_quest', 0.0) - weight
                    audit.append(dict(kind='strip_side_quest', adv=adv, value=-weight, decision_id=owner))
                elif ('smelt_iron' in adv) and 'smelt_iron' not in seen_bonus:
                    seen_bonus.add('smelt_iron')
                    tr['reward'] += 0.5
                    comps['smelt_iron_bonus'] = comps.get('smelt_iron_bonus', 0.0) + 0.5
                    audit.append(dict(kind='smelt_iron_bonus', adv=adv, value=0.5, decision_id=owner))
                elif ('iron_tools' in adv or 'iron_pickaxe' in adv) and 'iron_pickaxe' not in seen_bonus:
                    seen_bonus.add('iron_pickaxe')
                    tr['reward'] += 1.0
                    comps['iron_pickaxe_bonus'] = comps.get('iron_pickaxe_bonus', 0.0) + 1.0
                    audit.append(dict(kind='iron_pickaxe_bonus', adv=adv, value=1.0, decision_id=owner))
                elif ('obtain_armor' in adv or 'iron_armor' in adv) and 'iron_armor' not in seen_bonus:
                    seen_bonus.add('iron_armor')
                    tr['reward'] += 0.5
                    comps['iron_armor_bonus'] = comps.get('iron_armor_bonus', 0.0) + 0.5
                    audit.append(dict(kind='iron_armor_bonus', adv=adv, value=0.5, decision_id=owner))

    # 2. Credit verifiable datapack raw_iron and first_furnace events
    previous = 0
    obj_path = world.parent / (world.name + '-objective.jsonl')
    if obj_path.is_file():
        for row in readlines(obj_path):
            if cutoff is not None and row['time'] >= cutoff:
                continue
            if row['kind'] == 'iron':
                count = min(16, row['total'])
                first3_delta = max(0, min(3, count) - min(3, previous))
                rest_delta = max(0, count - max(3, previous))
                reward = first3_delta * 0.25 + rest_delta * 0.10
                previous = count
            else:
                reward = 0.25
            owner = next((rid for t, rid in reversed(timeline) if t <= row['time']), None)
            step = by_id.get(owner)
            audit.append({**row, 'value': reward, 'credited': step is not None, 'decision_id': owner})
            if step is None:
                continue
            tr = step['transition']
            key = 'mined_raw_iron' if row['kind'] == 'iron' else 'first_furnace'
            tr['components'][key] = tr['components'].get(key, 0.0) + reward
            tr['reward'] += reward

    # 3. Bounded zero-relapse shaping (eliminates surface/underground coord relapse, raw_iron>=3 hoarding, and stone_age relapse!)
    relapse_total = 0.0
    relapse_cap = -0.50
    for ep in episodes:
        for step in ep['steps']:
            if relapse_total <= relapse_cap:
                break
            rid = step['decision_id']
            st, tcs = decision_ctx.get(rid, ({}, []))
            raw_inv = st.get('inventory')
            if isinstance(raw_inv, list):
                inv = {}
                for it in raw_inv:
                    if isinstance(it, dict) and it.get('name'):
                        inv[it['name']] = inv.get(it['name'], 0) + int(it.get('count', 1))
            elif isinstance(raw_inv, dict):
                inv = raw_inv
            else:
                inv = {}
            held = st.get('held_item') or ((st.get('held') or {}).get('name') if isinstance(st.get('held'), dict) else None)
            has_wood_pk = int(inv.get('wooden_pickaxe', 0)) > 0 or held == 'wooden_pickaxe'
            has_stone_pk = int(inv.get('stone_pickaxe', 0)) > 0 or held == 'stone_pickaxe'
            has_iron_pk = any(int(inv.get(p, 0)) > 0 or held == p for p in ('iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe'))
            raw_iron_cnt = int(inv.get('raw_iron', 0))
            in_water = bool(st.get('in_water') or st.get('submerged'))
            hurt_or_hungry = float(st.get('health', 20) or 20) < 12 or float(st.get('food', 20) or 20) <= 6
            penalty = 0.0
            reason = None
            if role == 'task' and tcs:
                fn = (tcs[0].get('function') or {}).get('name', '')
                if has_stone_pk and not has_iron_pk and fn in ('dig_block', 'collect_blocks', 'find_blocks'):
                    if raw_iron_cnt >= 3:
                        penalty = -0.10; reason = f'task_hoard_raw_iron_manual_{fn}'
                    else:
                        penalty = -0.05; reason = f'task_manual_{fn}_with_stone_pick'
                elif has_wood_pk and not has_stone_pk and not has_iron_pk and fn in ('collect_blocks', 'dig_block'):
                    args_str = str((tcs[0].get('function') or {}).get('arguments', ''))
                    if 'stone' in args_str or 'cobble' in args_str:
                        penalty = -0.05; reason = 'task_manual_stone_collect'
            elif role == 'thinking' and not has_iron_pk and not in_water and not hurt_or_hungry and tcs:
                fn = (tcs[0].get('function') or {}).get('name', '')
                if fn == 'switch_mode':
                    try:
                        a = json.loads((tcs[0].get('function') or {}).get('arguments', '{}'))
                        p = a.get('payload')
                        if isinstance(p, str): p = json.loads(p)
                        if isinstance(p, dict):
                            sub = str(p.get('subgoal', ''))
                            tgt = p.get('target_position')
                            sub_l = sub.lower()
                            has_any_coord = bool(COORD_RE.search(sub))
                            is_safety = ('skill_escape_and_heal' in sub_l) or ('skill_safe_camp' in sub_l)
                            if has_stone_pk and not is_safety:
                                if raw_iron_cnt >= 3 and 'skill_smelt_iron_gear' not in sub_l:
                                    penalty = -0.15; reason = 'thinking_hoard_raw_iron_no_smelt'
                                elif 'skill_smelt_iron_gear' not in sub_l:
                                    if has_any_coord or tgt is not None or any(w in sub_l for w in ('iron', 'mine', 'explore', 'wait', 'dig', 'smelt', 'craft iron_pickaxe')):
                                        penalty = -0.10; reason = 'thinking_relapse_no_skill_smelt'
                            elif has_wood_pk and not has_stone_pk and not is_safety:
                                if 'skill_stone_age' not in sub_l:
                                    if has_any_coord or tgt is not None or any(w in sub_l for w in ('stone', 'cobble', 'mine', 'pickaxe', 'furnace')):
                                        penalty = -0.10; reason = 'thinking_relapse_no_skill_stone'
                    except Exception:
                        pass
            if penalty < 0.0:
                applied = max(penalty, relapse_cap - relapse_total)
                if applied < 0.0:
                    tr = step['transition']
                    tr['components']['anti_relapse_penalty'] = tr['components'].get('anti_relapse_penalty', 0.0) + applied
                    tr['reward'] += applied
                    relapse_total += applied
                    audit.append(dict(kind='anti_relapse', reason=reason, value=applied, decision_id=rid))

    for ep in episodes:
        ep['reward'] = sum(s['transition']['reward'] for s in ep['steps'])
    (world / 'iron-reward.json').write_text(json.dumps(audit, indent=2))
