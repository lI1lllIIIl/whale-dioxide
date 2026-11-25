"""Build comprehensive v10 SFT datasets (Thinking & Task) combining:
1) Clean filtered winning trajectories from v9.3 / v9.4 / v9.5 live runs (diamond_boots & 2x iron_pickaxe runs!)
2) Rich targeted corrective examples fixing every observed v9 failure mode (composite-skill-first, night shelter, <4 diamonds, <3 iron lock, need_iron_pickaxe recovery)
3) v2 retention samples (~25%) to preserve general Minecraft reasoning & formatting.
"""
import copy
import json
import random
from collections import Counter
from pathlib import Path

from harness.config import read_config

ROOT = Path('/workspace/aimc-v9')
OUT_DIR = ROOT / 'runs/v10-sft/data'
V2_THINKING = Path('/workspace/aimc/datasets/thinking_v2_20261120')
V2_TASK = Path('/workspace/aimc/datasets/task_v2_20261120')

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

WINNING_RUNS = [
    ROOT / 'runs/eval-v9.4-45min-4x2-20261125/world-06/events.jsonl',  # 89 pts, 0 deaths, 2x iron_pickaxe, diamond_boots!
    ROOT / 'runs/eval-v9.4-45min-4x2-20261125/world-05/events.jsonl',  # 89 pts, 1 death, diamond_boots!
    ROOT / 'runs/eval-v9.5-clean-45min-4x2-20261125/world-01/events.jsonl',  # 29 pts, 1 death, 3 diamonds!
    ROOT / 'runs/eval-v9.5-clean-45min-4x2-20261125/world-05/events.jsonl',  # 29 pts, 2x iron_pickaxe, 2 diamonds!
    ROOT / 'runs/eval-v9.3-45min-4x2-20261125/world-02/events.jsonl',  # 29 pts, 0 deaths, 2 diamonds!
    ROOT / 'runs/eval-v9.3-45min-4x2-20261125/world-04/events.jsonl',  # 29 pts, 0 deaths, bucket + diamond!
]


def make_obs(rng, inv, *, pos=None, health=20, food=20, held=None, offhand=None, armor=None, hostiles=None, is_day=True, time_of_day=None):
    if pos is None:
        pos = {'x': rng.randint(-200, 200), 'y': rng.choice([64, 68, 72]), 'z': rng.randint(-200, 200)}
    if time_of_day is None:
        time_of_day = rng.randint(1000, 9000) if is_day else rng.randint(13500, 22000)
    return {
        'kind': 'observation',
        'state': {
            'username': 'AIMCDistilled',
            'dimension': 'overworld',
            'gamemode': 'survival',
            'health': health,
            'food': food,
            'saturation': 5 if food >= 16 else 0,
            'position': pos,
            'is_day': is_day,
            'time_of_day': time_of_day,
            'held_item': held,
            'offhand_item': offhand,
            'armor': armor or {},
            'inventory': inv,
            'nearby_entities': hostiles or [],
            'nearby_blocks': {'names': ['stone', 'dirt', 'oak_log', 'deepslate']},
        },
    }


def make_thinking_row(sys_prompt, obs_dict, payload, call_id, *, reason='completed', note=None):
    mode_entry = {
        'kind': 'mode_entry',
        'from': 'task',
        'to': 'thinking',
        'payload': json.dumps({
            'kind': 'task_return',
            'overall_goal': GOAL,
            'reason': reason,
            'note': note,
        }),
    }
    return {
        'messages': [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': json.dumps(mode_entry)},
            {'role': 'user', 'content': json.dumps(obs_dict)},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{
                    'id': call_id,
                    'type': 'function',
                    'function': {
                        'name': 'switch_mode',
                        'arguments': {'mode': 'task', 'payload': payload},
                    },
                }],
            },
        ],
    }


def make_task_row(sys_prompt, payload, obs_dict, tool_name, tool_args, call_id):
    mode_entry = {
        'kind': 'mode_entry',
        'from': 'thinking',
        'to': 'task',
        'payload': json.dumps(payload),
    }
    return {
        'messages': [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': json.dumps(mode_entry)},
            {'role': 'user', 'content': json.dumps(obs_dict)},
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


def make_task_return_row(sys_prompt, payload, obs_dict, tool_name, tool_args, tool_result, call_id1, call_id2, *, status='succeeded'):
    mode_entry = {
        'kind': 'mode_entry',
        'from': 'thinking',
        'to': 'task',
        'payload': json.dumps(payload),
    }
    return {
        'messages': [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': json.dumps(mode_entry)},
            {'role': 'user', 'content': json.dumps(obs_dict)},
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
                'content': json.dumps({'status': status, 'result': tool_result}),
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


def extract_clean_real_rows(think_sys, task_sys):
    """Extract clean high-signal Thinking & Task turns from real winning eval runs."""
    real_thinking = []
    real_task = []
    for path in WINNING_RUNS:
        if not path.exists():
            continue
        last_req = {}
        for line in path.open():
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
                # Keep compact recent messages (system + last 6 msgs) with updated v10 system prompt
                trimmed = copy.deepcopy(msgs)
                if trimmed and trimmed[0].get('role') == 'system':
                    trimmed[0]['content'] = think_sys if m == 'thinking' else task_sys
                if len(trimmed) > 7:
                    trimmed = [trimmed[0]] + trimmed[-6:]
                # Ensure no dangling tool messages at start of slice
                while len(trimmed) > 1 and trimmed[1].get('role') == 'tool':
                    trimmed.pop(1)
                assistant_turn = {
                    'role': 'assistant',
                    'content': '',
                    'tool_calls': [{
                        'id': tc.get('id', 'call_real_1'),
                        'type': 'function',
                        'function': {'name': fn, 'arguments': parsed_args},
                    }],
                }
                if m == 'thinking' and fn == 'switch_mode' and parsed_args.get('mode') == 'task':
                    # Keep clean thinking delegations
                    payload_str = str(parsed_args.get('payload', ''))
                    if any(k in payload_str.lower() for k in ('wood', 'stone', 'iron', 'diamond', 'smelt', 'camp', 'shelter', 'boots', 'pickaxe', 'escape')):
                        real_thinking.append({'messages': trimmed + [assistant_turn]})
                elif m == 'task':
                    # STRICTLY keep ONLY composite skills or clean switch_mode returns (NEVER manual collect_blocks/craft spam!)
                    if fn in CLEAN_SKILLS or (fn == 'switch_mode' and parsed_args.get('mode') == 'thinking'):
                        real_task.append({'messages': trimmed + [assistant_turn]})
    return real_thinking, real_task


def build_synthetic_rows(rng, think_sys, task_sys):
    think_rows = []
    task_rows = []
    cid = 1000

    def nxt():
        nonlocal cid
        cid += 1
        return f'call_v10_{cid}'

    # A) Fresh daytime survival -> skill_gather_wood_and_tools (60)
    for _ in range(60):
        obs = make_obs(rng, {}, is_day=True, pos={'x': rng.randint(-200, 200), 'y': rng.randint(63, 85), 'z': rng.randint(-200, 200)})
        payload = {
            'kind': 'subgoal', 'overall_goal': GOAL,
            'subgoal': 'Gather logs, craft wooden tools and crafting_table, and run daytime surface zero-food patrol if food is zero.',
            'skill_refs': [],
        }
        think_rows.append(make_thinking_row(think_sys, obs, payload, nxt()))
        task_rows.append(make_task_row(task_sys, payload, obs, 'skill_gather_wood_and_tools', {'target_logs': 5}, nxt()))
        task_rows.append(make_task_return_row(
            task_sys, payload, obs, 'skill_gather_wood_and_tools', {'target_logs': 5},
            {'crafted_tools': ['crafting_table', 'wooden_pickaxe', 'wooden_sword'], 'food_patrol': {'triggered': True, 'reason': 'target_reached', 'food_portions': 8}},
            nxt(), nxt(),
        ))

    # B) Nighttime surface unarmed / low gear OR hurt -> skill_safe_camp / skill_escape_and_heal (80!)
    for i in range(80):
        hp = rng.choice([8, 10, 12, 16, 20])
        has_mob = (i % 2 == 0)
        hostiles = [{'id': 900 + i, 'name': rng.choice(['zombie', 'skeleton', 'spider']), 'type': 'hostile', 'position': {'x': 4, 'y': 64, 'z': 0}, 'dist': rng.uniform(3.5, 9.0)}] if has_mob else []
        inv = {} if i % 3 == 0 else {'wooden_pickaxe': 1, 'crafting_table': 1, 'oak_planks': 6}
        obs = make_obs(rng, inv, pos={'x': 0, 'y': rng.randint(63, 78), 'z': 0}, health=hp, food=rng.randint(12, 20), is_day=False, hostiles=hostiles)
        if hp <= 12 and has_mob:
            payload = {
                'kind': 'subgoal', 'overall_goal': GOAL,
                'subgoal': 'Escape immediate nighttime hostile threat and heal safely before resuming progression.',
                'skill_refs': [],
            }
            think_rows.append(make_thinking_row(think_sys, obs, payload, nxt(), reason='interrupted', note='hurt by hostile at night'))
            task_rows.append(make_task_row(task_sys, payload, obs, 'skill_escape_and_heal', {}, nxt()))
        else:
            payload = {
                'kind': 'subgoal', 'overall_goal': GOAL,
                'subgoal': 'Dig a safe sealed shelter with skill_safe_camp to survive nighttime on the surface instead of wandering unarmed.',
                'skill_refs': [],
            }
            think_rows.append(make_thinking_row(think_sys, obs, payload, nxt(), reason='failed', note='nighttime hostiles on surface'))
            task_rows.append(make_task_row(task_sys, payload, obs, 'skill_safe_camp', {}, nxt()))
            task_rows.append(make_task_return_row(
                task_sys, payload, obs, 'skill_safe_camp', {}, {'sheltered': True}, nxt(), nxt(),
            ))

    # C) Wooden pickaxe -> skill_stone_age (55)
    for _ in range(55):
        inv = {'wooden_pickaxe': 1, 'wooden_sword': 1, 'crafting_table': 1, 'oak_planks': rng.randint(6, 14), 'beef': rng.randint(0, 6)}
        obs = make_obs(rng, inv, held='wooden_pickaxe', is_day=True)
        payload = {
            'kind': 'subgoal', 'overall_goal': GOAL,
            'subgoal': 'Mine cobblestone and craft stone_pickaxe, furnace, and stone tools using skill_stone_age.',
            'skill_refs': [],
        }
        think_rows.append(make_thinking_row(think_sys, obs, payload, nxt()))
        task_rows.append(make_task_row(task_sys, payload, obs, 'skill_stone_age', {'target_cobblestone': 16}, nxt()))
        task_rows.append(make_task_return_row(
            task_sys, payload, obs, 'skill_stone_age', {'target_cobblestone': 16},
            {'crafted': ['stone_pickaxe', 'furnace', 'stone_sword']}, nxt(), nxt(),
        ))

    # D) Stone pickaxe (including holding 1-2 iron_ingot or raw_iron, or only 1 iron_pickaxe with raw_iron >= 3) -> skill_smelt_iron_gear (100!)
    for i in range(100):
        mode_sub = i % 4
        if mode_sub == 0:
            inv = {'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': rng.randint(8, 30), 'oak_planks': 10, 'beef': 5}
            y = rng.choice([64, 52, 24, 16])
            sub = 'Mine iron ore, smelt iron ingots, cook raw meat with spare fuel, and craft 2x iron_pickaxe, bucket, shield, and iron armor using skill_smelt_iron_gear.'
        elif mode_sub == 1:
            # Corrective case: holding 1-2 iron_ingot and 0 iron_pickaxe -> MUST call skill_smelt_iron_gear (NEVER craft iron_sword!)
            inv = {'stone_pickaxe': 1, 'iron_ingot': rng.choice([1, 2]), 'crafting_table': 1, 'cobblestone': 20, 'oak_planks': 8, 'stick': 4}
            y = rng.choice([16, 20, 12])
            sub = 'Mine more iron ore and smelt to reach at least 3 iron ingots so we craft iron_pickaxe first using skill_smelt_iron_gear.'
        elif mode_sub == 2:
            # Carrying raw_iron >= 3 underground -> smelt & craft 2x iron_pickaxe!
            inv = {'stone_pickaxe': 1, 'raw_iron': rng.randint(3, 14), 'coal': rng.randint(2, 8), 'crafting_table': 1, 'cobblestone': 25, 'oak_planks': 8}
            y = rng.choice([16, 10, 22])
            sub = 'Smelt carried raw_iron into iron ingots and craft 2x iron_pickaxe, bucket, shield, and progressive iron armor via skill_smelt_iron_gear.'
        else:
            # Iron pickaxe broke at Y=-54 -> recovery via skill_smelt_iron_gear!
            inv = {'stone_pickaxe': 1, 'raw_iron': rng.randint(0, 6), 'diamond': rng.randint(1, 3), 'crafting_table': 1, 'cobbled_deepslate': 64, 'coal': 4, 'stick': 4}
            y = -54
            sub = 'Replace broken iron_pickaxe by smelting/mining iron via skill_smelt_iron_gear before resuming diamond mining.'
        obs = make_obs(rng, inv, pos={'x': rng.randint(-150, 150), 'y': y, 'z': rng.randint(-150, 150)}, held='stone_pickaxe', is_day=(y >= 56))
        payload = {'kind': 'subgoal', 'overall_goal': GOAL, 'subgoal': sub, 'skill_refs': []}
        think_rows.append(make_thinking_row(think_sys, obs, payload, nxt(), reason='failed' if mode_sub == 3 else 'completed', note='need_iron_pickaxe' if mode_sub == 3 else None))
        task_rows.append(make_task_row(task_sys, payload, obs, 'skill_smelt_iron_gear', {'target_ingots': 12}, nxt()))
        task_rows.append(make_task_return_row(
            task_sys, payload, obs, 'skill_smelt_iron_gear', {'target_ingots': 12},
            {'smelted': 9, 'meat_cooked': 4, 'crafted': ['iron_pickaxe', 'iron_pickaxe', 'bucket'], 'equipped': []}, nxt(), nxt(),
        ))

    # E) Holding iron_pickaxe (1 or 2) with 0, 1, 2, 3, or 4 diamonds -> ALWAYS skill_mine_diamond_boots! (110!)
    for i in range(110):
        dia = rng.choice([0, 0, 1, 2, 3, 3, 4])
        ipicks = rng.choice([1, 2, 2])
        y = rng.choice([16, 12, -20, -54, -54, -54])
        inv = {
            'iron_pickaxe': ipicks, 'stone_pickaxe': rng.choice([1, 2]),
            'crafting_table': 1, 'cobblestone': rng.randint(16, 64),
            'cooked_beef': rng.randint(4, 10), 'torch': rng.randint(8, 24),
            'stick': rng.randint(2, 8),
        }
        if dia > 0:
            inv['diamond'] = dia
        if rng.random() < 0.5:
            inv['bucket'] = 1
        obs = make_obs(
            rng, inv, pos={'x': rng.randint(-200, 200), 'y': y, 'z': rng.randint(-200, 200)},
            held='iron_pickaxe', offhand='shield' if rng.random() < 0.4 else None,
            armor={'torso': 'iron_chestplate'} if rng.random() < 0.4 else {},
        )
        if dia >= 4:
            sub = 'Craft and equip diamond_boots immediately from our 4 diamonds using skill_mine_diamond_boots.'
        elif dia > 0:
            sub = f'Continue safe Y=-54 fishbone diamond mining via skill_mine_diamond_boots until we have 4 diamonds (currently {dia}) and craft and equip diamond_boots.'
        else:
            sub = 'Descend safely to Y=-54 via liquid-checked staircase, fishbone-mine 4 diamonds, and craft and equip diamond_boots using skill_mine_diamond_boots.'
        payload = {'kind': 'subgoal', 'overall_goal': GOAL, 'subgoal': sub, 'skill_refs': []}
        think_rows.append(make_thinking_row(think_sys, obs, payload, nxt()))
        task_rows.append(make_task_row(task_sys, payload, obs, 'skill_mine_diamond_boots', {'target_y': -54, 'max_segments': 36}, nxt()))
        if dia >= 3:
            task_rows.append(make_task_return_row(
                task_sys, payload, obs, 'skill_mine_diamond_boots', {'target_y': -54, 'max_segments': 36},
                {'diamond_boots': True, 'diamonds': 4, 'segments': 12}, nxt(), nxt(),
            ))
        else:
            # Also teach clean return on need_iron_pickaxe / hostile_or_low_health without manual craft spam!
            task_rows.append(make_task_return_row(
                task_sys, payload, obs, 'skill_mine_diamond_boots', {'target_y': -54, 'max_segments': 36},
                {'reason': 'need_iron_pickaxe'}, nxt(), nxt(), status='failed',
            ))

    return think_rows, task_rows


def load_v2_retention(dir_path, n_sample, rng, sys_prompt, ban_tools=None):
    rows = []
    for p in sorted(dir_path.glob('*train*.jsonl')):
        for line in p.open():
            try:
                d = json.loads(line)
            except Exception:
                continue
            msgs = d.get('messages') or []
            if not msgs:
                continue
            if ban_tools:
                bad = False
                for m in msgs:
                    if m.get('role') == 'assistant':
                        for tc in m.get('tool_calls') or ():
                            fn = (tc.get('function') or {}).get('name')
                            if fn in ban_tools:
                                bad = True
                                break
                    if bad:
                        break
                if bad:
                    continue
            # Keep clean v2 rows, updating system prompt to v10 so format is unified
            d_copy = copy.deepcopy(d)
            if d_copy['messages'][0].get('role') == 'system':
                d_copy['messages'][0]['content'] = sys_prompt
            rows.append(d_copy)
    rng.shuffle(rows)
    return rows[:n_sample]


def _get_prompt(prompts, key):
    if key in prompts:
        return prompts[key]
    for k, v in prompts.items():
        if getattr(k, 'value', k) == key:
            return v
    raise KeyError(key)


def main():
    rng = random.Random(20261125)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    think_sys = _get_prompt(prompts, 'thinking').strip() + '\n\n' + course_prompt
    task_sys = _get_prompt(prompts, 'task').strip() + '\n\n' + course_prompt

    # Export exact tools bundle for train_hybrid_sft.py (verified v9/v10 composite skills bundle)
    v9_tools = ROOT / 'runs/v9-sft-warmstart/data/v9_tools.json'
    (OUT_DIR / 'v10_tools.json').write_text(v9_tools.read_text())

    real_th, real_tk = extract_clean_real_rows(think_sys, task_sys)
    syn_th, syn_tk = build_synthetic_rows(rng, think_sys, task_sys)
    ret_th = load_v2_retention(V2_THINKING, 160, rng, think_sys)
    ret_tk = load_v2_retention(
        V2_TASK,
        140,
        rng,
        task_sys,
        ban_tools={'collect_blocks', 'find_blocks', 'dig_staircase', 'dig_tunnel', 'place_nearby'},
    )

    # Upsample real winning rows 2x so real live observation structure dominates cleanly
    all_th = real_th * 2 + syn_th + ret_th
    all_tk = real_tk * 2 + syn_tk + ret_tk
    rng.shuffle(all_th)
    rng.shuffle(all_tk)

    def split_write(rows, name):
        n_val = max(40, int(len(rows) * 0.12))
        val_rows = rows[:n_val]
        tr_rows = rows[n_val:]
        (OUT_DIR / f'{name}_train.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in tr_rows) + '\n')
        (OUT_DIR / f'{name}_valid.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_rows) + '\n')
        return len(tr_rows), len(val_rows)

    th_tr, th_va = split_write(all_th, 'thinking')
    tk_tr, tk_va = split_write(all_tk, 'task')

    # Print Task tool distribution to verify composite-skill-first dominance!
    t_dist = Counter()
    for r in all_tk:
        for m in r['messages']:
            if m.get('role') == 'assistant':
                for tc in m.get('tool_calls') or ():
                    t_dist[tc['function']['name']] += 1
    print(f"Built v10 SFT datasets in {OUT_DIR}:")
    print(f"  Thinking: train={th_tr}, valid={th_va} (real={len(real_th)}x2, syn={len(syn_th)}, v2_ret={len(ret_th)})")
    print(f"  Task    : train={tk_tr}, valid={tk_va} (real={len(real_tk)}x2, syn={len(syn_tk)}, v2_ret={len(ret_tk)})")
    print(f"  Task tool distribution (top 12): {t_dist.most_common(12)}")


if __name__ == '__main__':
    main()
