"""Build clean incremental v9 SFT warm-start datasets (Thinking & Task) with v2 retention."""
import json
import random
from pathlib import Path

from harness.config import read_config

ROOT = Path('/workspace/aimc-v9')
OUT_DIR = ROOT / 'runs/v9-sft-warmstart/data'
V2_THINKING = Path('/workspace/aimc/datasets/thinking_v2_20261120')
V2_TASK = Path('/workspace/aimc/datasets/task_v2_20261120')
GOAL = (
    'Survive in this natural world, progress through wood, stone, and iron gear '
    '(iron_pickaxe, lava_bucket, shield, iron armor), descend safely to Y=-54, '
    'mine 4 diamonds, and craft and equip diamond_boots.'
)


def make_obs(rng, inv, *, pos=None, health=20, food=20, held=None, offhand=None, armor=None, hostiles=None, is_day=True):
    if pos is None:
        pos = {'x': rng.randint(-120, 120), 'y': rng.choice([64, 68, 72]), 'z': rng.randint(-120, 120)}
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
            'held_item': held,
            'offhand_item': offhand,
            'armor': armor or {},
            'inventory': inv,
            'nearby_entities': hostiles or [],
            'nearby_blocks': {'names': ['stone', 'dirt', 'oak_log', 'deepslate']},
        },
    }


def make_thinking_row(sys_prompt, obs_dict, payload, call_id):
    mode_entry = {
        'kind': 'mode_entry',
        'from': 'task',
        'to': 'thinking',
        'payload': json.dumps({
            'kind': 'task_return',
            'overall_goal': GOAL,
            'reason': 'completed',
            'note': None,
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


def make_task_return_row(sys_prompt, payload, obs_dict, tool_name, tool_args, tool_result, call_id1, call_id2):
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
                'content': json.dumps({'status': 'succeeded', 'result': tool_result}),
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


def build_synthetic_pairs(rng, sys_thinking, sys_task, n_each=30):
    thinking_rows = []
    task_rows = []
    idx = 0

    def next_id():
        nonlocal idx
        idx += 1
        return f'call_v9_{idx:05d}'

    # 1) Iron pickaxe -> skill_mine_diamond_boots (largest slice so model reliably invokes it!)
    for _ in range(n_each * 3):
        inv = {
            'iron_pickaxe': rng.choice([1, 2]),
            'stone_pickaxe': rng.choice([0, 1]),
            'crafting_table': 1,
            'torch': rng.randint(8, 32),
            'cobblestone': rng.randint(12, 64),
            rng.choice(['cooked_beef', 'bread', 'cooked_porkchop', 'cooked_mutton']): rng.randint(4, 14),
        }
        if rng.random() < 0.7:
            inv['lava_bucket'] = 1
        elif rng.random() < 0.5:
            inv['bucket'] = 1
        if rng.random() < 0.5:
            inv['diamond'] = rng.randint(1, 3)
        armor = {'torso': 'iron_chestplate'} if rng.random() < 0.75 else {}
        offhand = 'shield' if rng.random() < 0.85 else None
        pos = {'x': rng.randint(-150, 150), 'y': rng.choice([16, 12, -20, -40, -54, 64]), 'z': rng.randint(-150, 150)}
        obs = make_obs(rng, inv, pos=pos, health=rng.randint(16, 20), food=rng.randint(14, 20),
                       held='iron_pickaxe', offhand=offhand, armor=armor)
        payload = {
            'overall_goal': GOAL,
            'subgoal': 'Descend safely to Y=-54 and mine 4 diamonds to craft and equip diamond_boots via skill_mine_diamond_boots',
            'dimension': 'overworld',
            'success_conditions': [{'kind': 'item', 'item': 'diamond_boots', 'count': 1}],
            'return_conditions': ['diamond_boots crafted and equipped', 'blocked or hostile threat requires replanning'],
            'confirmed_facts': [f'iron_pickaxe={inv["iron_pickaxe"]}', f'y={pos["y"]}'],
            'next_action': 'Call skill_mine_diamond_boots(target_y=-54) directly.',
            'fallback': "Return to thinking mode with switch_mode(mode='thinking', payload=null) if blocked or pickaxe exhausted.",
            'budget': {'max_decisions': 6, 'max_seconds': 420},
        }
        thinking_rows.append(make_thinking_row(sys_thinking, obs, payload, next_id()))
        task_rows.append(make_task_row(sys_task, payload, obs, 'skill_mine_diamond_boots', {'target_y': -54}, next_id()))
        if rng.random() < 0.4:
            task_rows.append(make_task_return_row(
                sys_task, payload, obs,
                'skill_mine_diamond_boots', {'target_y': -54},
                {'skill': 'skill_mine_diamond_boots', 'ok': True, 'diamond_boots': True, 'diamonds': 0},
                next_id(), next_id(),
            ))

    # 2) Already 4+ diamonds -> immediately craft & equip diamond_boots via skill_mine_diamond_boots
    for _ in range(n_each):
        inv = {
            'iron_pickaxe': 1, 'diamond': rng.randint(4, 7),
            'crafting_table': 1, 'cooked_beef': rng.randint(3, 10),
        }
        pos = {'x': rng.randint(-150, 150), 'y': -54, 'z': rng.randint(-150, 150)}
        obs = make_obs(rng, inv, pos=pos, held='iron_pickaxe', offhand='shield', armor={'torso': 'iron_chestplate'})
        payload = {
            'overall_goal': GOAL,
            'subgoal': 'Craft and equip diamond_boots immediately from 4 diamonds via skill_mine_diamond_boots',
            'dimension': 'overworld',
            'success_conditions': [{'kind': 'item', 'item': 'diamond_boots', 'count': 1}],
            'return_conditions': ['diamond_boots crafted and equipped'],
            'confirmed_facts': [f'diamond={inv["diamond"]}'],
            'next_action': 'Call skill_mine_diamond_boots(target_y=-54) to immediately craft and equip diamond_boots.',
            'fallback': "Return to thinking mode with switch_mode(mode='thinking', payload=null).",
            'budget': {'max_decisions': 4, 'max_seconds': 120},
        }
        thinking_rows.append(make_thinking_row(sys_thinking, obs, payload, next_id()))
        task_rows.append(make_task_row(sys_task, payload, obs, 'skill_mine_diamond_boots', {'target_y': -54}, next_id()))

    # 3) Stone pickaxe / raw_iron -> skill_smelt_iron_gear (mine + smelt + cook meat + bucket/lava + shield + armor)
    for _ in range(n_each * 2):
        inv = {
            'stone_pickaxe': 1, 'stone_sword': 1, 'furnace': 1, 'crafting_table': 1,
            'oak_planks': rng.randint(6, 20), 'coal': rng.randint(2, 10),
            'raw_iron': rng.choice([0, 0, 6, 12, 16]),
            'beef': rng.randint(0, 6),
        }
        pos = {'x': rng.randint(-120, 120), 'y': rng.choice([64, 58, 16]), 'z': rng.randint(-120, 120)}
        obs = make_obs(rng, inv, pos=pos, held='stone_pickaxe')
        payload = {
            'overall_goal': GOAL,
            'subgoal': 'Mine and smelt iron, cook raw meat with spare fuel, and craft iron_pickaxe, bucket/lava_bucket, shield, and iron armor via skill_smelt_iron_gear',
            'dimension': 'overworld',
            'success_conditions': [{'kind': 'item', 'item': 'iron_pickaxe', 'count': 1}],
            'return_conditions': ['iron_pickaxe and progressive iron gear crafted'],
            'confirmed_facts': [f'stone_pickaxe=1, raw_iron={inv["raw_iron"]}'],
            'next_action': 'Call skill_smelt_iron_gear(target_ingots=12) directly.',
            'fallback': "Return to thinking mode with switch_mode(mode='thinking', payload=null).",
            'budget': {'max_decisions': 6, 'max_seconds': 360},
        }
        thinking_rows.append(make_thinking_row(sys_thinking, obs, payload, next_id()))
        task_rows.append(make_task_row(sys_task, payload, obs, 'skill_smelt_iron_gear', {'target_ingots': 12}, next_id()))

    # 4) Bare hands -> skill_gather_wood_and_tools; wooden pickaxe -> skill_stone_age
    for _ in range(n_each):
        obs_w = make_obs(rng, {}, held=None)
        pay_w = {
            'overall_goal': GOAL,
            'subgoal': 'Gather wood logs, craft wooden tools, and forage surface food if empty via skill_gather_wood_and_tools',
            'dimension': 'overworld',
            'success_conditions': [{'kind': 'item', 'item': 'wooden_pickaxe', 'count': 1}],
            'return_conditions': ['wooden_pickaxe crafted'],
            'confirmed_facts': ['bare hands on surface'],
            'next_action': 'Call skill_gather_wood_and_tools(target_logs=5) directly.',
            'fallback': "Return to thinking mode with switch_mode(mode='thinking', payload=null).",
            'budget': {'max_decisions': 4, 'max_seconds': 240},
        }
        thinking_rows.append(make_thinking_row(sys_thinking, obs_w, pay_w, next_id()))
        task_rows.append(make_task_row(sys_task, pay_w, obs_w, 'skill_gather_wood_and_tools', {'target_logs': 5}, next_id()))

        obs_s = make_obs(rng, {'wooden_pickaxe': 1, 'wooden_sword': 1, 'crafting_table': 1, 'oak_planks': 8}, held='wooden_pickaxe')
        pay_s = {
            'overall_goal': GOAL,
            'subgoal': 'Gather cobblestone and craft stone_pickaxe, stone_sword, stone_axe, and furnace via skill_stone_age',
            'dimension': 'overworld',
            'success_conditions': [{'kind': 'item', 'item': 'stone_pickaxe', 'count': 1}],
            'return_conditions': ['stone_pickaxe and furnace crafted'],
            'confirmed_facts': ['wooden_pickaxe=1'],
            'next_action': 'Call skill_stone_age(target_cobblestone=16) directly.',
            'fallback': "Return to thinking mode with switch_mode(mode='thinking', payload=null).",
            'budget': {'max_decisions': 4, 'max_seconds': 240},
        }
        thinking_rows.append(make_thinking_row(sys_thinking, obs_s, pay_s, next_id()))
        task_rows.append(make_task_row(sys_task, pay_s, obs_s, 'skill_stone_age', {'target_cobblestone': 16}, next_id()))

    return thinking_rows, task_rows


def sample_retention(path, sys_prompt, n, rng):
    rows = []
    with path.open() as fh:
        all_lines = fh.readlines()
    rng.shuffle(all_lines)
    for line in all_lines:
        if len(rows) >= n:
            break
        row = json.loads(line)
        asst_txt = json.dumps([m for m in row.get('messages', []) if m.get('role') == 'assistant']).lower()
        if 'diamond' in asst_txt:
            continue  # Avoid conflicting old manual diamond actions!
        msgs = list(row['messages'])
        if msgs and msgs[0].get('role') == 'system':
            msgs[0] = {'role': 'system', 'content': sys_prompt}
        rows.append({'messages': msgs})
    return rows


def main():
    from harness.runner import Mode, switch_tool
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config, _, _, prompts, all_tools = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    by_name = {t['name']: t for t in all_tools}
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    sys_thinking = prompts[Mode.THINKING].rstrip() + '\n\n' + course_prompt
    sys_task = prompts[Mode.TASK].rstrip() + '\n\n' + course_prompt

    # Export exact tools bundle matching runtime hybrid-dual.json (including skill_mine_diamond_boots!)
    bundle = {
        'thinking_tools': [by_name[n] for n in config['modes']['thinking']['tools']] + [switch_tool(Mode.THINKING)],
        'task_tools': [by_name[n] for n in config['modes']['task']['tools']] + [switch_tool(Mode.TASK)],
    }
    (OUT_DIR / 'v9_tools.json').write_text(json.dumps(bundle, indent=2))

    rng = random.Random(20261125)
    tr_th_syn, tr_tk_syn = build_synthetic_pairs(rng, sys_thinking, sys_task, n_each=36)
    va_th_syn, va_tk_syn = build_synthetic_pairs(rng, sys_thinking, sys_task, n_each=6)

    tr_th_ret = sample_retention(V2_THINKING / 'train.jsonl', sys_thinking, 260, rng)
    va_th_ret = sample_retention(V2_THINKING / 'valid.jsonl', sys_thinking, 36, rng)
    tr_tk_ret = sample_retention(V2_TASK / 'train.jsonl', sys_task, 260, rng)
    va_tk_ret = sample_retention(V2_TASK / 'valid.jsonl', sys_task, 36, rng)

    for name, tr, va in (
        ('thinking', tr_th_syn + tr_th_ret, va_th_syn + va_th_ret),
        ('task', tr_tk_syn + tr_tk_ret, va_tk_syn + va_tk_ret),
    ):
        rng.shuffle(tr)
        rng.shuffle(va)
        (OUT_DIR / f'{name}_train.jsonl').write_text('\n'.join(json.dumps(r) for r in tr) + '\n')
        (OUT_DIR / f'{name}_valid.jsonl').write_text('\n'.join(json.dumps(r) for r in va) + '\n')
        print(f'Built {name}: train={len(tr)} valid={len(va)}')


if __name__ == '__main__':
    main()
