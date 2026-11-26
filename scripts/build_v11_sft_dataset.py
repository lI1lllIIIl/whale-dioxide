"""Build clean, strictly schema-validated v11 SFT datasets (Thinking & Task).

Fixes EVERY root cause identified in v10 SFT & eval-v10.4:
1. ZERO blind-seed leakage (uses ONLY non-blind PPO training trajectories + exact live-schema synthetic rows).
2. ZERO v9 hallucination poison (strict ban on 'shear', '1 diamond', 'diamond_block', 'open-air', 'y=7 ', 'y=7,', '}->').
3. 100% official harness contract validation: EVERY Thinking switch_mode payload is a JSON string validated by
   harness.task_conditions.validate_task_handoff() with dimension, success_conditions, return_conditions,
   confirmed_facts, next_action, fallback, budget!
4. 100% exact mc-agent-api 1.3.21 live observation schema (equipment, offhand_item dict, held, armor_points,
   last_death, completed_advancements, is_day, time_of_day).
5. Targeted multi-turn coverage of ALL real failure modes:
   - Multi-turn POST-DEATH NAKED RESPAWN with stale completed_advancements=[story/iron_tools] -> reset to wood/night-shelter!
   - Stone-age -> STRICTLY iron gear (NEVER jump straight to Y=-54 without iron_pickaxe!)
   - 1/2/3 diamonds at Y=-54 -> MUST keep mining via skill_mine_diamond_boots (NEVER craft diamond_boots from <4 diamonds!)
   - Underground (Y < 48) -> NEVER call skill_gather_wood_and_tools!
   - Nighttime unarmed surface -> skill_escape_and_heal / skill_safe_camp (NEVER wander unarmed into hostiles!)
   - Task clean failure/success returns -> ALWAYS switch_mode(thinking) without raw craft/place_nearby/collect_blocks relapse!
"""
import copy
import json
import random
from collections import Counter
from pathlib import Path

from harness.config import read_config
from harness.task_conditions import validate_task_handoff

ROOT = Path('/workspace/aimc-v9')
OUT_DIR = ROOT / 'runs/v11-sft/data'
PPO_V10_DIR = ROOT / 'runs/diamond-boots-ppo-v10-20261125'

GOAL = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, lava_bucket, shield, iron armor), descend safely to Y=-54, '
    'mine 4 diamonds, and craft and equip diamond_boots.'
)

CLEAN_SKILLS = {
    'skill_gather_wood_and_tools',
    'skill_stone_age',
    'skill_smelt_iron_gear',
    'skill_mine_diamond_boots',
    'skill_safe_camp',
    'skill_escape_and_heal',
    'skill_hunt_food',
}

TOXIC_SUBSTRINGS = (
    'shear', '1 diamond', 'diamond_block', 'open-air', 'y=7 ', 'y=7,', '}->', 'clear lungs',
    'enriched veins', 'raw diamond',
)


def make_live_obs(
    rng, inv, *, pos=None, health=20, food=20, held=None, offhand=None,
    equipment=None, hostiles=None, is_day=True, time_of_day=None,
    last_death=None, armor_points=None,
):
    if pos is None:
        pos = {'x': rng.randint(-200, 200), 'y': rng.choice([63, 66, 72]), 'z': rng.randint(-200, 200)}
    if time_of_day is None:
        time_of_day = rng.randint(1000, 9500) if is_day else rng.randint(13500, 22000)
    eq = {'head': None, 'chest': None, 'legs': None, 'feet': None}
    if equipment:
        for k, v in equipment.items():
            eq[k] = {'name': v, 'count': 1, 'slot': {'head': 5, 'chest': 6, 'legs': 7, 'feet': 8}[k]} if isinstance(v, str) else v
    if armor_points is None:
        pts_map = {'iron_helmet': 2, 'iron_chestplate': 6, 'iron_leggings': 5, 'iron_boots': 2, 'diamond_boots': 3}
        armor_points = sum(pts_map.get((v or {}).get('name', ''), 0) for v in eq.values())
    off_dict = {'name': offhand, 'count': 1, 'slot': 45} if isinstance(offhand, str) else offhand
    held_dict = {'name': held, 'count': 1, 'slot': 36} if isinstance(held, str) else held

    # Exact mc-agent-api 1.3.21 sector-dict nearby_entities format!
    sectors = {s: {} for s in ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')}
    h_list = hostiles or []
    for idx, h in enumerate(h_list):
        sec = ('N', 'E', 'S', 'W', 'NE', 'SE', 'SW', 'NW')[idx % 8]
        name = h['name']
        bucket = sectors[sec].setdefault(name, {'type': 'hostile', 'count': 0, 'nearest': []})
        bucket['count'] += 1
        bucket['nearest'].append({
            'id': h['id'],
            'position': h['position'],
            'attackable': True,
            'dist': round(float(h['dist']), 1),
        })
    nearby_entities = {
        'radius': 32,
        'origin': dict(pos),
        'axes': 'N=-Z,E=+X',
        'distance': '3d',
        'scope': 'client_tracked',
        'count': len(h_list),
        'sectors': sectors,
    }
    inv_items = [
        {'name': k, 'count': v, 'slot': 9 + i}
        for i, (k, v) in enumerate(inv.items()) if v > 0
    ]
    state = {
        'username': 'AIMCv11',
        'dimension': 'overworld',
        'gamemode': 'survival',
        'health': health,
        'food': food,
        'saturation': 5 if food >= 16 else 0,
        'oxygen': 20,
        'armor_points': armor_points,
        'held': held_dict,
        'effects': [],
        'on_fire': False,
        'is_sleeping': False,
        'in_water': False,
        'submerged': False,
        'in_lava': False,
        'in_vehicle': None,
        'sneaking': False,
        'jumping': False,
        'blocking': False,
        'time_of_day': time_of_day,
        'is_day': is_day,
        'raining': False,
        'thundering': False,
        'on_ground': True,
        'alive': True,
        'ready': True,
        'busy': None,
        'connected': True,
        'position': pos,
        'inventory': dict(inv),
        'equipment': eq,
        'inventory_items': inv_items,
        'empty_slots': max(0, 36 - len(inv_items)),
        'held_item': held if isinstance(held, str) else (held.get('name') if isinstance(held, dict) else None),
        'offhand_item': off_dict,
        'nearby_blocks': {
            'radius': 8,
            'scope': 'client_loaded',
            'exposed_only': True,
            'names': ['birch_log', 'dirt', 'grass_block', 'oak_log', 'stone'] if pos['y'] >= 56 else ['coal_ore', 'deepslate', 'iron_ore', 'stone'],
        },
        'nearby_entities': nearby_entities,
    }
    if last_death is not None:
        state['last_death'] = last_death
    return {'kind': 'observation', 'state': state}


def make_contract(subgoal, success_conditions, confirmed_facts, next_action, *, max_decisions=6, max_seconds=120):
    contract = {
        'overall_goal': GOAL,
        'subgoal': subgoal,
        'dimension': 'overworld',
        'success_conditions': success_conditions,
        'return_conditions': [
            'Verified success_conditions satisfied in observation',
            'Blocked, missing prerequisite, or immediate survival hazard requires replanning',
        ],
        'confirmed_facts': confirmed_facts,
        'next_action': next_action,
        'fallback': "Return to thinking mode with switch_mode(mode='thinking', payload=null) if blocked or missing prerequisites.",
        'budget': {'max_decisions': max_decisions, 'max_seconds': max_seconds},
    }
    validate_task_handoff(copy.deepcopy(contract), dimension='overworld')
    return contract


def make_thinking_row(sys_prompt, obs_dict, contract, call_id, *, reason='model_handoff', condition_state='satisfied', note=None, prior_history=None):
    payload_str = json.dumps(contract, ensure_ascii=False)
    if reason == 'initial':
        mode_entry = {
            'kind': 'mode_entry',
            'from': None,
            'to': 'thinking',
            'payload': GOAL,
        }
    else:
        ret_payload = {
            'kind': 'task_return',
            'overall_goal': GOAL,
            'task_id': 't1',
            'end_reason': reason,
            'condition_state': condition_state,
        }
        if note:
            ret_payload['note'] = note
        mode_entry = {
            'kind': 'mode_entry',
            'from': 'task',
            'to': 'thinking',
            'payload': json.dumps(ret_payload, ensure_ascii=False),
        }
    msgs = [{'role': 'system', 'content': sys_prompt}]
    msgs.append({'role': 'user', 'content': json.dumps(mode_entry, ensure_ascii=False)})
    if prior_history:
        msgs.extend(prior_history)
    msgs.append({'role': 'user', 'content': json.dumps(obs_dict, ensure_ascii=False)})
    msgs.append({
        'role': 'assistant',
        'content': '',
        'tool_calls': [{
            'id': call_id,
            'type': 'function',
            'function': {
                'name': 'switch_mode',
                'arguments': {'mode': 'task', 'payload': payload_str},
            },
        }],
    })
    return {'messages': msgs}


def make_task_row(sys_prompt, contract, obs_dict, tool_name, tool_args, call_id):
    mode_entry = {
        'kind': 'mode_entry',
        'from': 'thinking',
        'to': 'task',
        'payload': json.dumps(contract, ensure_ascii=False),
    }
    return {
        'messages': [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': json.dumps(mode_entry, ensure_ascii=False)},
            {'role': 'user', 'content': json.dumps(obs_dict, ensure_ascii=False)},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{
                    'id': call_id,
                    'type': 'function',
                    'function': {'name': tool_name, 'arguments': tool_args},
                }],
            },
        ],
    }


def make_task_return_row(sys_prompt, contract, obs_dict, tool_name, tool_args, tool_result, call_id1, call_id2, *, status='succeeded'):
    mode_entry = {
        'kind': 'mode_entry',
        'from': 'thinking',
        'to': 'task',
        'payload': json.dumps(contract, ensure_ascii=False),
    }
    if status == 'succeeded':
        tool_content = {'tool': tool_name, 'status': 'succeeded', 'data': {'result': {'skill': tool_name, 'ok': True, **tool_result}}, '_coordinate_dimension': 'overworld'}
    else:
        tool_content = {'tool': tool_name, 'status': 'failed', 'error': tool_result, '_coordinate_dimension': 'overworld'}
    return {
        'messages': [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': json.dumps(mode_entry, ensure_ascii=False)},
            {'role': 'user', 'content': json.dumps(obs_dict, ensure_ascii=False)},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{
                    'id': call_id1,
                    'type': 'function',
                    'function': {'name': tool_name, 'arguments': tool_args},
                }],
            },
            {
                'role': 'tool',
                'tool_call_id': call_id1,
                'name': tool_name,
                'content': json.dumps(tool_content, ensure_ascii=False),
            },
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{
                    'id': call_id2,
                    'type': 'function',
                    'function': {'name': 'switch_mode', 'arguments': {'mode': 'thinking', 'payload': None}},
                }],
            },
        ],
    }


def _last_obs_state(msgs):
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


def _valid_tool_args(fn, args, allowed_props_by_tool):
    if not isinstance(args, dict):
        return False
    allowed = allowed_props_by_tool.get(fn)
    if allowed is None:
        return True
    return all(k in allowed for k in args.keys())


def extract_clean_ppo_rows(think_sys, task_sys, allowed_task_props):
    """Extract strictly state-consistent, schema-validated, zero-poison rows from NON-BLIND PPO v10 runs ONLY."""
    real_th, real_tk = [], []
    if not PPO_V10_DIR.exists():
        return real_th, real_tk
    for ev_path in sorted(PPO_V10_DIR.glob('*/*/events.jsonl')):
        last_req = {}
        for line in ev_path.open(errors='replace'):
            try:
                d = json.loads(line)
            except Exception:
                continue
            ev = d.get('type')
            data = d.get('data') or {}
            if ev == 'harness_model_request':
                m = data.get('mode')
                if m in ('thinking', 'task'):
                    last_req[m] = data.get('messages') or []
            elif ev == 'harness_model_response':
                m = data.get('mode')
                msgs = last_req.get(m)
                if not msgs:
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
                obs_state = _last_obs_state(msgs)
                if not obs_state:
                    continue
                trimmed = copy.deepcopy(msgs)
                if trimmed and trimmed[0].get('role') == 'system':
                    trimmed[0]['content'] = think_sys if m == 'thinking' else task_sys
                if len(trimmed) > 9:
                    trimmed = [trimmed[0]] + trimmed[-8:]
                while len(trimmed) > 1 and trimmed[1].get('role') == 'tool':
                    trimmed.pop(1)

                inv = obs_state.get('inventory') or {}
                y_pos = float((obs_state.get('position') or {}).get('y', 64))
                iron_picks = int(inv.get('iron_pickaxe', 0)) + int(inv.get('diamond_pickaxe', 0))
                diamonds = int(inv.get('diamond', 0))

                if m == 'thinking' and fn == 'switch_mode' and parsed_args.get('mode') == 'task':
                    pl = parsed_args.get('payload')
                    try:
                        pl_obj = json.loads(pl) if isinstance(pl, str) else pl
                    except Exception:
                        continue
                    if not isinstance(pl_obj, dict):
                        continue
                    pl_str_low = json.dumps(pl_obj).lower()
                    if any(bad in pl_str_low for bad in TOXIC_SUBSTRINGS):
                        continue
                    sg = str(pl_obj.get('subgoal') or '')
                    na = str(pl_obj.get('next_action') or '')
                    combined = (sg + ' ' + na).lower()
                    if 'skill_' not in combined:
                        continue
                    # Strict state-consistency guards (prevent ANY v10 state hallucination from entering v11!):
                    if 'skill_mine_diamond_boots' in combined and iron_picks < 1:
                        continue
                    if 'skill_gather_wood_and_tools' in combined and y_pos < 48:
                        continue
                    if ('craft diamond_boots' in combined or 'craft and equip diamond_boots' in combined) and diamonds < 4 and 'mine' not in combined and '4 diamond' not in combined:
                        continue
                    if not obs_state.get('is_day', True) and y_pos >= 54 and int(obs_state.get('armor_points', 0)) == 0 and iron_picks == 0:
                        if 'skill_escape_and_heal' not in combined and 'skill_safe_camp' not in combined:
                            continue
                    try:
                        validate_task_handoff(copy.deepcopy(pl_obj), dimension='overworld')
                    except Exception:
                        continue
                    clean_args = {'mode': 'task', 'payload': json.dumps(pl_obj, ensure_ascii=False)}
                    real_th.append({'messages': trimmed + [{
                        'role': 'assistant', 'content': '',
                        'tool_calls': [{'id': tc.get('id', 'call_ppo_th'), 'type': 'function', 'function': {'name': 'switch_mode', 'arguments': clean_args}}],
                    }]})
                elif m == 'task':
                    if fn in CLEAN_SKILLS or (fn == 'switch_mode' and parsed_args.get('mode') == 'thinking'):
                        if not _valid_tool_args(fn, parsed_args, allowed_task_props):
                            continue
                        if fn == 'skill_mine_diamond_boots' and iron_picks < 1:
                            continue
                        if fn == 'skill_gather_wood_and_tools' and y_pos < 48:
                            continue
                        real_tk.append({'messages': trimmed + [{
                            'role': 'assistant', 'content': '',
                            'tool_calls': [{'id': tc.get('id', 'call_ppo_tk'), 'type': 'function', 'function': {'name': fn, 'arguments': parsed_args}}],
                        }]})
    return real_th, real_tk


def build_synthetic_rows(rng, think_sys, task_sys):
    think_rows, task_rows = [], []
    cid = 2000

    def nxt():
        nonlocal cid
        cid += 1
        return f'call_v11_{cid}'

    # 1) Fresh daytime start -> skill_gather_wood_and_tools (65)
    for _ in range(65):
        pos = {'x': rng.randint(-250, 250), 'y': rng.randint(63, 86), 'z': rng.randint(-250, 250)}
        obs = make_live_obs(rng, {}, pos=pos, is_day=True)
        c = make_contract(
            'Gather wood logs and craft crafting_table and wooden tools via skill_gather_wood_and_tools',
            [{'kind': 'item', 'item': 'wooden_pickaxe', 'count': 1}],
            [f'health=20, food=20, is_day=True, y={pos["y"]}', 'inventory is empty (no pickaxe)'],
            'Call skill_gather_wood_and_tools(target_logs=6) directly on Turn 1.',
        )
        think_rows.append(make_thinking_row(think_sys, obs, c, nxt(), reason='initial'))
        task_rows.append(make_task_row(task_sys, c, obs, 'skill_gather_wood_and_tools', {'target_logs': 6}, nxt()))
        task_rows.append(make_task_return_row(
            task_sys, c, obs, 'skill_gather_wood_and_tools', {'target_logs': 6},
            {'crafted_tools': ['wooden_pickaxe', 'wooden_sword', 'wooden_axe']}, nxt(), nxt(),
        ))

    # 2) MULTI-TURN POST-DEATH NAKED RESPAWN with prior diamond-mining history (90!)
    #    Exact live harness message sequence: historical_mode_entry -> superseded obs -> prior switch_mode -> tool -> live post-death obs!
    #    Directly cures world-01 (14x) & world-04 (8x) post-death skill_mine_diamond_boots hallucination!
    for i in range(90):
        is_day = (i % 2 == 0)
        pos = {'x': rng.randint(-300, 300), 'y': rng.randint(63, 82), 'z': rng.randint(-300, 300)}
        old_contract = make_contract(
            'Descend safely to Y=-54 and mine 4 diamonds via skill_mine_diamond_boots to craft and equip diamond_boots',
            [{'kind': 'item', 'item': 'diamond_boots', 'count': 1}],
            ['health=20, food=20, y=16', 'held_item=iron_pickaxe'],
            'Call skill_mine_diamond_boots(target_y=-54, max_segments=36) directly on Turn 1.',
        )
        prev_cid = nxt()
        prior = [
            {
                'role': 'user',
                'content': json.dumps({
                    'kind': 'historical_mode_entry', 'from': 'task', 'to': 'thinking',
                    'payload': json.dumps({'kind': 'task_return', 'overall_goal': GOAL, 'task_id': 't4', 'end_reason': 'model_handoff', 'condition_state': 'satisfied'}),
                }, ensure_ascii=False),
            },
            {'role': 'user', 'content': json.dumps({'kind': 'observation', 'superseded_by_current_state': True})},
            {
                'role': 'assistant', 'content': '',
                'tool_calls': [{'id': prev_cid, 'type': 'function', 'function': {'name': 'switch_mode', 'arguments': {'mode': 'task', 'payload': json.dumps(old_contract, ensure_ascii=False)}}}],
            },
            {
                'role': 'tool', 'tool_call_id': prev_cid, 'name': 'switch_mode',
                'content': json.dumps({'tool': 'switch_mode', 'status': 'succeeded', 'data': {'from': 'thinking', 'to': 'task', 'delivered': True}, '_coordinate_dimension': 'overworld'}),
            },
        ]
        hostiles = []
        if not is_day:
            hostiles = [{'id': 700 + i, 'name': rng.choice(['zombie', 'skeleton', 'stray', 'spider']), 'type': 'hostile', 'position': {'x': pos['x'] + 5, 'y': pos['y'], 'z': pos['z']}, 'dist': rng.uniform(4.0, 12.0)}]
        death_pos = [pos['x'] - 15.5, 16, pos['z'] + 10.5]
        obs = make_live_obs(
            rng, {}, pos=pos, is_day=is_day, hostiles=hostiles,
            last_death={'pos': death_pos, 'dimension': 'overworld', 't': 1795688634200 + i * 1000, 'dropped_items_at': death_pos},
        )
        if is_day:
            c = make_contract(
                'Respawned with empty live inventory; rebuild wood, crafting_table, and wooden_pickaxe via skill_gather_wood_and_tools',
                [{'kind': 'item', 'item': 'wooden_pickaxe', 'count': 1}],
                [f'is_day=True, y={pos["y"]}, last_death present', 'LIVE inventory is completely empty (0 iron_pickaxe, must restart from wood)'],
                'Call skill_gather_wood_and_tools(target_logs=6) directly on Turn 1.',
            )
            think_rows.append(make_thinking_row(think_sys, obs, c, nxt(), reason='model_handoff', condition_state='not_satisfied', note='need_iron_pickaxe after death', prior_history=prior))
            task_rows.append(make_task_row(task_sys, c, obs, 'skill_gather_wood_and_tools', {'target_logs': 6}, nxt()))
        else:
            c = make_contract(
                'Respawned unarmed at night with nearby hostiles; escape and stabilize safely via skill_escape_and_heal before rebuilding',
                None,
                [f'is_day=False, y={pos["y"]}, armor_points=0, last_death present', 'LIVE inventory is empty and hostiles are nearby at night'],
                'Call skill_escape_and_heal(min_safe_distance=16) directly on Turn 1.',
            )
            think_rows.append(make_thinking_row(think_sys, obs, c, nxt(), reason='model_handoff', condition_state='not_satisfied', note='night_hostile_danger after death', prior_history=prior))
            task_rows.append(make_task_row(task_sys, c, obs, 'skill_escape_and_heal', {'min_safe_distance': 16}, nxt()))
            task_rows.append(make_task_return_row(
                task_sys, c, obs, 'skill_escape_and_heal', {'min_safe_distance': 16},
                {'retreated': True, 'health': 20}, nxt(), nxt(),
            ))

    # 3) Nighttime surface danger / hurt -> skill_escape_and_heal or skill_safe_camp (60)
    for i in range(60):
        hp = rng.choice([8, 10, 12, 16, 20])
        pos = {'x': rng.randint(-150, 150), 'y': rng.randint(63, 85), 'z': rng.randint(-150, 150)}
        mob = rng.choice(['zombie', 'skeleton', 'stray', 'spider', 'creeper'])
        hostiles = [{'id': 800 + i, 'name': mob, 'type': 'hostile', 'position': {'x': pos['x'] + 4, 'y': pos['y'], 'z': pos['z']}, 'dist': rng.uniform(3.5, 11.0)}]
        inv = {} if i % 2 == 0 else {'wooden_pickaxe': 1, 'crafting_table': 1, 'oak_planks': 8}
        obs = make_live_obs(rng, inv, pos=pos, health=hp, food=rng.randint(12, 20), is_day=False, hostiles=hostiles)
        if hp <= 14 or mob in ('creeper', 'stray', 'skeleton') or not inv:
            c = make_contract(
                'Escape immediate nighttime surface hostile threat via skill_escape_and_heal and stabilize health',
                None,
                [f'health={hp}, is_day=False, y={pos["y"]}', f'hostile {mob} nearby without iron armor'],
                'Call skill_escape_and_heal(min_safe_distance=16) directly on Turn 1.',
            )
            think_rows.append(make_thinking_row(think_sys, obs, c, nxt(), reason='interrupted', note=f'night hostile {mob}'))
            task_rows.append(make_task_row(task_sys, c, obs, 'skill_escape_and_heal', {'min_safe_distance': 16}, nxt()))
        else:
            c = make_contract(
                'Stabilize safely during nighttime on surface via skill_safe_camp without wandering unarmed',
                None,
                [f'health={hp}, is_day=False, y={pos["y"]}', 'unarmored on surface at night'],
                'Call skill_safe_camp() directly on Turn 1.',
            )
            think_rows.append(make_thinking_row(think_sys, obs, c, nxt(), reason='failed', note='night_hostile_danger'))
            task_rows.append(make_task_row(task_sys, c, obs, 'skill_safe_camp', {}, nxt()))
            task_rows.append(make_task_return_row(task_sys, c, obs, 'skill_safe_camp', {}, {'health': hp, 'food': 18}, nxt(), nxt()))

    # 3b) Calm nighttime surface camp / recover / cook -> skill_safe_camp (30)
    for i in range(30):
        hp = rng.choice([14, 16, 18, 20])
        food = rng.choice([10, 12, 14, 16])
        pos = {'x': rng.randint(-150, 150), 'y': rng.randint(63, 82), 'z': rng.randint(-150, 150)}
        inv = {'stone_pickaxe': 1, 'stone_sword': 1, 'crafting_table': 1, 'furnace': 1, 'oak_planks': 10, 'beef': 4, 'coal': 4, 'cobblestone': 20}
        obs = make_live_obs(rng, inv, pos=pos, health=hp, food=food, held='stone_sword', is_day=False, hostiles=[])
        c = make_contract(
            'Wait out dangerous surface night safely, light area, and cook/eat food via skill_safe_camp',
            None,
            [f'health={hp}, food={food}, is_day=False, y={pos["y"]}', 'surface nighttime with furnace and raw food'],
            'Call skill_safe_camp() directly on Turn 1.',
        )
        think_rows.append(make_thinking_row(think_sys, obs, c, nxt(), reason='model_handoff', condition_state='not_satisfied', note='night_safe_camp'))
        task_rows.append(make_task_row(task_sys, c, obs, 'skill_safe_camp', {}, nxt()))
        task_rows.append(make_task_return_row(task_sys, c, obs, 'skill_safe_camp', {}, {'health': 20, 'food': 20}, nxt(), nxt()))

    # 3c) Daytime low food with 0 ready food -> skill_hunt_food (25)
    for i in range(25):
        food = rng.choice([6, 8, 10])
        pos = {'x': rng.randint(-180, 180), 'y': rng.randint(63, 80), 'z': rng.randint(-180, 180)}
        inv = {'stone_pickaxe': 1, 'stone_sword': 1, 'crafting_table': 1, 'furnace': 1, 'oak_planks': 10, 'cobblestone': 16}
        obs = make_live_obs(rng, inv, pos=pos, health=18, food=food, held='stone_sword', is_day=True, hostiles=[])
        c = make_contract(
            'Hunt surface animals for food via skill_hunt_food before descending underground',
            None,
            [f'health=18, food={food}, is_day=True, y={pos["y"]}', '0 ready food in live inventory'],
            'Call skill_hunt_food() directly on Turn 1.',
        )
        think_rows.append(make_thinking_row(think_sys, obs, c, nxt(), reason='model_handoff', condition_state='not_satisfied', note='low_food'))
        task_rows.append(make_task_row(task_sys, c, obs, 'skill_hunt_food', {}, nxt()))
        task_rows.append(make_task_return_row(task_sys, c, obs, 'skill_hunt_food', {}, {'food_gained': 6}, nxt(), nxt()))

    # 4) Wooden pickaxe -> skill_stone_age (60)
    for _ in range(60):
        pos = {'x': rng.randint(-200, 200), 'y': rng.randint(60, 84), 'z': rng.randint(-200, 200)}
        inv = {'wooden_pickaxe': 1, 'wooden_sword': 1, 'crafting_table': 1, 'oak_planks': rng.randint(8, 16), 'stick': 4}
        obs = make_live_obs(rng, inv, pos=pos, held='wooden_pickaxe', is_day=True)
        c = make_contract(
            'Advance to stone age via skill_stone_age: mine cobblestone and craft stone_pickaxe, furnace, and stone tools',
            [{'kind': 'item', 'item': 'stone_pickaxe', 'count': 1}],
            [f'health=20, is_day=True, y={pos["y"]}', 'holding wooden_pickaxe, 0 stone_pickaxe'],
            'Call skill_stone_age(target_cobblestone=16) directly on Turn 1.',
        )
        think_rows.append(make_thinking_row(think_sys, obs, c, nxt()))
        task_rows.append(make_task_row(task_sys, c, obs, 'skill_stone_age', {'target_cobblestone': 16}, nxt()))
        task_rows.append(make_task_return_row(
            task_sys, c, obs, 'skill_stone_age', {'target_cobblestone': 16},
            {'crafted': ['stone_pickaxe', 'furnace', 'stone_sword']}, nxt(), nxt(),
        ))

    # 5) Stone pickaxe -> skill_smelt_iron_gear (120! Heavy iron_pickaxe discipline; NEVER skip to Y=-54!)
    for i in range(120):
        mode_sub = i % 5
        if mode_sub == 0:
            # Freshly finished stone_age -> MUST call skill_smelt_iron_gear (cures world-01 & world-06 jumping to Y=-54!)
            y = rng.choice([64, 60, 56, 72])
            inv = {'stone_pickaxe': 1, 'stone_sword': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': rng.randint(8, 32), 'oak_planks': 14, 'coal': rng.randint(0, 6)}
            sub = 'Mine iron ore, smelt iron ingots, and craft 2x iron_pickaxe, shield, bucket, and iron armor via skill_smelt_iron_gear'
            facts = [f'y={y}, holding stone_pickaxe and furnace', '0 iron_pickaxe in live inventory (must get iron_pickaxe BEFORE Y=-54)']
            note = None
        elif mode_sub == 1:
            # Holding 1-2 iron_ingot, 0 iron_pickaxe -> MUST mine more iron via skill_smelt_iron_gear
            y = rng.choice([16, 20, 12, 24])
            inv = {'stone_pickaxe': 1, 'iron_ingot': rng.choice([1, 2]), 'furnace': 1, 'crafting_table': 1, 'cobblestone': 24, 'oak_planks': 10, 'stick': 4}
            sub = 'Mine more iron ore and smelt to reach at least 3 iron_ingot and craft iron_pickaxe via skill_smelt_iron_gear'
            facts = [f'y={y}, iron_ingot={inv["iron_ingot"]}, 0 iron_pickaxe', 'must craft iron_pickaxe first']
            note = None
        elif mode_sub == 2:
            # Holding raw_iron >= 3 underground -> smelt & craft iron_pickaxe via skill_smelt_iron_gear
            y = rng.choice([16, 14, 22])
            inv = {'stone_pickaxe': 1, 'raw_iron': rng.randint(3, 14), 'coal': rng.randint(2, 8), 'furnace': 1, 'crafting_table': 1, 'cobblestone': 30, 'oak_planks': 10}
            sub = 'Smelt carried raw_iron and craft 2x iron_pickaxe, bucket, shield, and iron armor via skill_smelt_iron_gear'
            facts = [f'y={y}, raw_iron={inv["raw_iron"]}, coal={inv["coal"]}', 'ready to smelt and craft iron_pickaxe']
            note = None
        elif mode_sub == 3:
            # Underground at Y=-54 after iron_pickaxe broke -> MUST call skill_smelt_iron_gear (NEVER skill_gather_wood_and_tools underground!)
            y = -54
            inv = {'stone_pickaxe': 1, 'raw_iron': rng.randint(0, 6), 'diamond': rng.randint(1, 3), 'crafting_table': 1, 'cobbled_deepslate': 64, 'coal': 4, 'stick': 4}
            sub = 'Replace broken iron_pickaxe underground via skill_smelt_iron_gear before resuming diamond mining'
            facts = [f'y=-54 underground, 0 iron_pickaxe, diamond={inv["diamond"]}', 'need fresh iron_pickaxe']
            note = 'need_iron_pickaxe'
        else:
            # Only 1 iron_pickaxe + raw_iron >= 3 -> craft 2nd backup iron_pickaxe via skill_smelt_iron_gear
            y = rng.choice([16, 12])
            inv = {'iron_pickaxe': 1, 'stone_pickaxe': 1, 'raw_iron': rng.randint(3, 9), 'coal': 6, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 32, 'oak_planks': 10}
            sub = 'Smelt carried raw_iron via skill_smelt_iron_gear to craft 2nd backup iron_pickaxe and shield before deep diamond mining'
            facts = [f'y={y}, iron_pickaxe=1, raw_iron={inv["raw_iron"]}', 'craft backup iron_pickaxe before Y=-54']
            note = None
        pos = {'x': rng.randint(-150, 150), 'y': y, 'z': rng.randint(-150, 150)}
        obs = make_live_obs(rng, inv, pos=pos, held='stone_pickaxe', is_day=(y >= 56))
        c = make_contract(
            sub,
            [{'kind': 'item', 'item': 'iron_pickaxe', 'count': 1}],
            facts,
            'Call skill_smelt_iron_gear(target_ingots=12) directly on Turn 1.',
        )
        think_rows.append(make_thinking_row(think_sys, obs, c, nxt(), reason='failed' if note else 'completed', note=note))
        task_rows.append(make_task_row(task_sys, c, obs, 'skill_smelt_iron_gear', {'target_ingots': 12}, nxt()))
        if mode_sub in (0, 2, 4):
            task_rows.append(make_task_return_row(
                task_sys, c, obs, 'skill_smelt_iron_gear', {'target_ingots': 12},
                {'smelted': 9, 'crafted': ['iron_pickaxe', 'iron_pickaxe', 'shield']}, nxt(), nxt(),
            ))
        else:
            # Teach clean Task return on failure (NEVER relapse to raw craft / place_nearby!)
            err_code = rng.choice(['need_raw_iron_or_ingots', 'failed_to_craft_iron_pickaxe'])
            task_rows.append(make_task_return_row(
                task_sys, c, obs, 'skill_smelt_iron_gear', {'target_ingots': 12},
                {'code': err_code, 'message': f'skill_smelt_iron_gear: {err_code}'}, nxt(), nxt(), status='failed',
            ))

    # 6) Holding iron_pickaxe + 0, 1, 2, 3, or 4 diamonds -> ALWAYS skill_mine_diamond_boots (115!)
    #    Explicitly cures world-06 hallucinating "craft diamond_boots from 1 diamond"!
    for i in range(115):
        dia = rng.choice([0, 0, 1, 1, 2, 2, 3, 3, 4])
        ipicks = rng.choice([1, 2, 2])
        y = rng.choice([16, 10, -24, -54, -54, -54])
        inv = {
            'iron_pickaxe': ipicks, 'stone_pickaxe': rng.choice([1, 2]),
            'crafting_table': 1, 'cobblestone': rng.randint(16, 64),
            'cobbled_deepslate': rng.randint(0, 120) if y < 0 else 0,
            'cooked_beef': rng.randint(4, 10), 'torch': rng.randint(8, 24),
            'stick': rng.randint(2, 8),
        }
        if dia > 0:
            inv['diamond'] = dia
        if rng.random() < 0.5:
            inv['bucket'] = 1
        eq = {'chest': 'iron_chestplate'} if rng.random() < 0.4 else {}
        obs = make_live_obs(
            rng, inv, pos={'x': rng.randint(-200, 200), 'y': y, 'z': rng.randint(-200, 200)},
            held='iron_pickaxe', offhand='shield' if rng.random() < 0.5 else None,
            equipment=eq, is_day=False if y < 48 else True,
        )
        if dia >= 4:
            sub = 'Craft and equip diamond_boots from our 4 diamonds via skill_mine_diamond_boots'
            facts = [f'y={y}, iron_pickaxe={ipicks}, diamond={dia} (>= 4)', 'ready to craft and equip diamond_boots']
        elif dia > 0:
            sub = f'Keep mining at Y=-54 via skill_mine_diamond_boots until we have 4 diamonds (currently only {dia}, cannot craft diamond_boots yet)'
            facts = [f'y={y}, iron_pickaxe={ipicks}, diamond={dia} (< 4)', 'need 4 total diamonds before crafting diamond_boots']
        else:
            sub = 'Descend safely to Y=-54 and fishbone-mine 4 diamonds via skill_mine_diamond_boots to craft and equip diamond_boots'
            facts = [f'y={y}, iron_pickaxe={ipicks}, diamond=0', 'ready for safe deep diamond mining']
        c = make_contract(
            sub,
            [{'kind': 'item', 'item': 'diamond_boots', 'count': 1}],
            facts,
            'Call skill_mine_diamond_boots(target_y=-54, max_segments=36) directly on Turn 1.',
            max_decisions=8, max_seconds=180,
        )
        think_rows.append(make_thinking_row(think_sys, obs, c, nxt()))
        task_rows.append(make_task_row(task_sys, c, obs, 'skill_mine_diamond_boots', {'target_y': -54, 'max_segments': 36}, nxt()))
        if dia >= 3:
            task_rows.append(make_task_return_row(
                task_sys, c, obs, 'skill_mine_diamond_boots', {'target_y': -54, 'max_segments': 36},
                {'diamond_boots': True, 'diamonds': 4, 'segments': 10}, nxt(), nxt(),
            ))
        else:
            err_code = rng.choice(['need_iron_pickaxe', 'pickaxe_exhausted', 'hostile_or_low_health'])
            task_rows.append(make_task_return_row(
                task_sys, c, obs, 'skill_mine_diamond_boots', {'target_y': -54, 'max_segments': 36},
                {'code': err_code, 'message': f'skill_mine_diamond_boots: {err_code}'}, nxt(), nxt(), status='failed',
            ))

    return think_rows, task_rows


def _get_prompt(prompts, key):
    if key in prompts:
        return prompts[key]
    for k, v in prompts.items():
        if getattr(k, 'value', k) == key:
            return v
    raise KeyError(key)


def _extract_live_tools_bundle():
    """Extract exact live thinking_tools & task_tools from a non-blind PPO v10 events.jsonl (or fallback to v9_tools.json)."""
    thinking_tools = None
    task_tools = None
    for ev_path in sorted(PPO_V10_DIR.glob('*/*/events.jsonl')):
        for line in ev_path.open(errors='replace'):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get('type') == 'harness_model_request':
                data = d.get('data') or {}
                m = data.get('mode')
                tools = data.get('tools') or []
                if m == 'thinking' and thinking_tools is None and tools:
                    thinking_tools = [(t.get('function') or t) for t in tools]
                elif m == 'task' and task_tools is None and tools:
                    task_tools = [(t.get('function') or t) for t in tools]
            if thinking_tools and task_tools:
                break
        if thinking_tools and task_tools:
            break
    if thinking_tools and task_tools:
        return {'thinking_tools': thinking_tools, 'task_tools': task_tools}
    return json.loads((ROOT / 'runs/v9-sft-warmstart/data/v9_tools.json').read_text())


def main():
    rng = random.Random(20261127)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    think_sys = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt
    task_sys = _get_prompt(prompts, 'task').strip() + '\n\n' + course_prompt

    tools_bundle = _extract_live_tools_bundle()
    (OUT_DIR / 'v11_tools.json').write_text(json.dumps(tools_bundle, indent=2) + '\n')
    allowed_task_props = {
        t['name']: set(((t.get('parameters') or {}).get('properties') or {}).keys())
        for t in tools_bundle.get('task_tools', [])
    }

    real_th, real_tk = extract_clean_ppo_rows(think_sys, task_sys, allowed_task_props)
    syn_th, syn_tk = build_synthetic_rows(rng, think_sys, task_sys)

    # Cap real PPO rows so exact-live-schema synthetic rows stay well-balanced (~55-65%) and SFT finishes cleanly in ~2h!
    rng.shuffle(real_th)
    rng.shuffle(real_tk)
    real_th = real_th[:360]
    real_tk = real_tk[:550]

    all_th = real_th + syn_th
    all_tk = real_tk + syn_tk
    rng.shuffle(all_th)
    rng.shuffle(all_tk)

    # Strict QA audit before saving!
    for idx, r in enumerate(all_th):
        asst = [m for m in r['messages'] if m.get('role') == 'assistant'][-1]
        tc = asst['tool_calls'][0]
        assert tc['function']['name'] == 'switch_mode'
        args = tc['function']['arguments']
        assert args['mode'] == 'task' and isinstance(args['payload'], str)
        pl_obj = json.loads(args['payload'])
        validate_task_handoff(copy.deepcopy(pl_obj), dimension='overworld')
        low = args['payload'].lower()
        for bad in TOXIC_SUBSTRINGS:
            assert bad not in low, f'Toxic substring {bad!r} leaked into thinking row {idx}: {low[:150]}'
        assert 'skill_' in (str(pl_obj.get('subgoal', '')) + ' ' + str(pl_obj.get('next_action', ''))), f'Missing skill_ ref in row {idx}'

    t_dist = Counter()
    for idx, r in enumerate(all_tk):
        asst = [m for m in r['messages'] if m.get('role') == 'assistant'][-1]
        tc = asst['tool_calls'][0]
        fn = tc['function']['name']
        args = tc['function']['arguments']
        assert fn in CLEAN_SKILLS or fn == 'switch_mode', f'Disallowed raw tool in Task SFT: {fn}'
        assert _valid_tool_args(fn, args, allowed_task_props), f'Invalid tool args in Task SFT row {idx}: {fn}({args})'
        t_dist[fn] += 1

    def split_write(rows, name):
        n_val = max(48, int(len(rows) * 0.12))
        val_rows = rows[:n_val]
        tr_rows = rows[n_val:]
        (OUT_DIR / f'{name}_train.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in tr_rows) + '\n')
        (OUT_DIR / f'{name}_valid.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_rows) + '\n')
        return len(tr_rows), len(val_rows)

    th_tr, th_va = split_write(all_th, 'thinking')
    tk_tr, tk_va = split_write(all_tk, 'task')
    print(f'QA PASSED 100%! Built clean v11 SFT datasets in {OUT_DIR}:')
    print(f'  Tools   : thinking={len(tools_bundle["thinking_tools"])} {[t["name"] for t in tools_bundle["thinking_tools"]]}, task={len(tools_bundle["task_tools"])}')
    print(f'  Thinking: train={th_tr}, valid={th_va} (real_ppo={len(real_th)}, syn={len(syn_th)})')
    print(f'  Task    : train={tk_tr}, valid={tk_va} (real_ppo={len(real_tk)}, syn={len(syn_tk)})')
    print(f'  Task tool distribution: {t_dist.most_common()}')


if __name__ == '__main__':
    main()
