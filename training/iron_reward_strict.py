"""Strict iron-pickaxe-focused PPO reward shaping (training only; blind eval always uses official global_reward).

Zeros out distracting side-quest advancements (adventure/kill_a_mob, adventure/root, husbandry/*)
so PPO cannot farm easy surface combat rewards instead of progressing wood -> stone -> iron_pickaxe.
"""
import json
from datetime import datetime

SIDE_QUEST_PREFIXES = (
    'minecraft:adventure/',
    'minecraft:husbandry/',
)


def readlines(p):
    with p.open() as stream:
        return [json.loads(l) for l in stream if l.strip()]


def apply(world, episodes, role, cutoff=None):
    # 1. Strip off-track side-quest advancement rewards from training signal
    for ep in episodes:
        for step in ep['steps']:
            tr = step['transition']
            comps = tr.get('components') or {}
            removed = 0.0
            for key in list(comps.keys()):
                if any(pref in key for pref in SIDE_QUEST_PREFIXES) or 'kill_a_mob' in key:
                    removed += float(comps.pop(key, 0.0))
            if removed != 0.0:
                tr['reward'] -= removed
            # Boost iron smelting & iron_pickaxe milestones strongly
            for key, val in list(comps.items()):
                if 'iron_pickaxe' in key or 'iron_tools' in key:
                    bonus = 3.0
                    comps['iron_pickaxe_focus_bonus'] = comps.get('iron_pickaxe_focus_bonus', 0.0) + bonus
                    tr['reward'] += bonus
                elif 'smelt_iron' in key:
                    bonus = 1.0
                    comps['smelt_iron_focus_bonus'] = comps.get('smelt_iron_focus_bonus', 0.0) + bonus
                    tr['reward'] += bonus

    # 2. Credit verifiable mined raw_iron and first_furnace events from datapack ledger
    by_id = {s['decision_id']: s for ep in episodes for s in ep['steps']}
    events = readlines(world / 'events.jsonl')
    timeline = []
    for e in events:
        d = e['data']
        k = e['type']
        stamp = datetime.fromisoformat(e['timestamp']).timestamp()
        if k == 'harness_model_response_world' and d['mode'] == role:
            timeline.append((stamp, d['reply'].get('response_id')))
        elif role == 'task' and k == 'harness_transition':
            timeline.append((stamp, None))
    previous = 0
    audit = []
    obj_path = world.parent / (world.name + '-objective.jsonl')
    if obj_path.is_file():
        for row in readlines(obj_path):
            if cutoff is not None and row['time'] >= cutoff:
                continue
            if row['kind'] == 'iron':
                count = min(16, row['total'])
                # High dense reward on first 3 raw_iron (+0.5 each), tapered after
                first3_delta = max(0, min(3, count) - min(3, previous))
                rest_delta = max(0, count - max(3, previous))
                reward = first3_delta * 0.5 + rest_delta * 0.125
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

    for ep in episodes:
        ep['reward'] = sum(s['transition']['reward'] for s in ep['steps'])
    (world / 'iron-reward.json').write_text(json.dumps(audit, indent=2))
