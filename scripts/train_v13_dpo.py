"""Anti-forgetting v13 continuation DPO+NLL trainer (Thinking & Task) with mid-epoch safety guard
and strict post-training 8-scenario live progression probe QA gate.

Prevents ALL historical blow-ups (v11.1-dpo multi-switch_mode, over-suppression of switch_mode,
likelihood collapse, and Thinking OOD drift):
- Initializes BOTH actor & frozen reference from the verified champion checkpoint
  (Thinking: v12-ppo/64-thinking; Task: v12.1-dpo/task).
- Uses exact vLLM stop tokens ([eos_token_id, <|im_end|>]) for greedy decoding QA.
- Runs a mid-epoch safety checkpoint + validation drift check (halts immediately if collapse/shift detected).
- Runs full held-out per-bucket validation + greedy decoding QA + 8-scenario live progression probes BEFORE & AFTER.
- Emits an explicit hard QA verdict (`PASS` or `FAIL`) before any adapter can be promoted to eval!
"""
import argparse
import copy
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path('/workspace/aimc-v9')
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from harness.config import read_config
from harness.task_conditions import validate_task_handoff
from scripts.train_hybrid_sft import load_tools_for_mode, normalize_messages

CLEAN_SKILLS = {
    'skill_gather_wood_and_tools',
    'skill_stone_age',
    'skill_smelt_iron_gear',
    'skill_mine_diamond_boots',
    'skill_build_nether_portal',
    'skill_safe_camp',
    'skill_escape_and_heal',
    'skill_hunt_food',
}
TOXIC_SUBSTRINGS = (
    'shear', '1 diamond', 'diamond_block', 'open-air', 'y=7 ', 'y=7,', '}->', 'clear lungs',
    'enriched veins', 'raw diamond', 'afk stash', 'weightlifter', 'skill_craft_boat',
    'skill_hunt_deploy_bait', 'skill_hunt_scarce_food', 'skill_hunt_and_shelter',
)


def save_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def _get_prompt(prompts, key):
    if key in prompts:
        return prompts[key]
    for k, v in prompts.items():
        if getattr(k, 'value', k) == key:
            return v
    raise KeyError(key)


def completion_logprobs_fast(model, prompt_ids: list[int], completion_ids: list[int], device) -> torch.Tensor:
    full_ids = prompt_ids + completion_ids
    keep = len(completion_ids) + 1
    x = torch.tensor([full_ids], dtype=torch.long, device=device)
    out = model(input_ids=x, use_cache=False, logits_to_keep=keep)
    shift_logits = out.logits[:, :-1, :].float()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    targets = torch.tensor([completion_ids], dtype=torch.long, device=device)
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).squeeze(0)


def encode_dpo_rows(rows: list[dict], tokenizer, tools: list[dict], max_tokens: int):
    encoded = []
    skipped = 0
    for row in rows:
        prompt = normalize_messages(row['prompt'])
        prompt_text = tokenizer.apply_chat_template(
            prompt, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        ch_fn = row['chosen'][0]['tool_calls'][0]['function']['name']
        rj_fn = row['rejected'][0]['tool_calls'][0]['function']['name']
        item = {
            'decision_id': row['decision_id'],
            'source_sha256': row['source_sha256'],
            'bucket': row.get('bucket', 'unknown'),
            'category': row.get('category', 'unknown'),
            'chosen_tool': ch_fn,
            'rejected_tool': rj_fn,
            'prompt': prompt_ids,
        }
        ok = True
        for label in ('chosen', 'rejected'):
            comp_msgs = normalize_messages(row[label])
            full_text = tokenizer.apply_chat_template(
                prompt + comp_msgs, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False,
            )
            if not full_text.startswith(prompt_text):
                ok = False
                break
            comp_text = full_text[len(prompt_text):]
            think_prefix = '<think>\n\n</think>\n\n'
            if comp_text.startswith(think_prefix):
                prompt_with_tp = prompt_text + think_prefix
                comp_text = comp_text[len(think_prefix):]
                p_ids = tokenizer.encode(prompt_with_tp, add_special_tokens=False)
            else:
                p_ids = prompt_ids
            c_ids = tokenizer.encode(comp_text, add_special_tokens=False)
            if not c_ids or len(p_ids) + len(c_ids) > max_tokens:
                ok = False
                break
            item[f'{label}_prompt'] = p_ids
            item[label] = c_ids
        if ok:
            encoded.append(item)
        else:
            skipped += 1
    return encoded, skipped


def dpo_pair_backward(model, row, ref, *, beta: float, nll_alpha: float, length_norm: bool, divisor: int, device):
    def score_tensor(p_ids, c_ids):
        tok_lp = completion_logprobs_fast(model, p_ids, c_ids, device)
        return (tok_lp.mean() if length_norm else tok_lp.sum()), tok_lp.mean()

    with torch.no_grad():
        rej_score, _ = score_tensor(row['rejected_prompt'], row['rejected'])

    ch_score, ch_mean_lp = score_tensor(row['chosen_prompt'], row['chosen'])
    margin = (ch_score.detach() - rej_score) - (ref['chosen'] - ref['rejected'])
    dpo_loss = -F.logsigmoid(beta * margin)
    nll_loss = -ch_mean_lp.detach()
    coeff = (-beta * torch.sigmoid(-beta * margin)).detach() / divisor
    total_chosen_obj = coeff * ch_score + (nll_alpha / divisor) * (-ch_mean_lp)
    total_chosen_obj.backward()
    del ch_score, ch_mean_lp, total_chosen_obj

    rej_score_grad, _ = score_tensor(row['rejected_prompt'], row['rejected'])
    (-coeff * rej_score_grad).backward()
    del rej_score_grad

    return {
        'dpo_loss': float(dpo_loss),
        'nll_loss': float(nll_loss),
        'total_loss': float(dpo_loss + nll_alpha * nll_loss),
        'margin': float(beta * margin),
    }


def _agg_measures(measures):
    n = max(1, len(measures))
    return {
        'pairs': len(measures),
        'loss': round(sum(m['loss'] for m in measures) / n, 5),
        'dpo_loss': round(sum(m['dpo_loss'] for m in measures) / n, 5),
        'nll_loss': round(sum(m['nll_loss'] for m in measures) / n, 5),
        'preference_accuracy': round(sum(m['raw_logprob_margin'] > 0 for m in measures) / n, 4),
        'positive_reference_relative_margin': round(sum(m['reference_relative_margin'] > 0 for m in measures) / n, 4),
        'mean_chosen_logprob_delta': round(sum(m['chosen_logprob_delta'] for m in measures) / n, 5),
        'mean_rejected_logprob_delta': round(sum(m['rejected_logprob_delta'] for m in measures) / n, 5),
    }


@torch.no_grad()
def evaluate_dpo(model, rows, references, *, beta: float, nll_alpha: float, length_norm: bool, device):
    model.eval()
    measures = []
    by_bucket = defaultdict(list)
    for row in rows:
        ch_tok = completion_logprobs_fast(model, row['chosen_prompt'], row['chosen'], device)
        rj_tok = completion_logprobs_fast(model, row['rejected_prompt'], row['rejected'], device)
        ch = float(ch_tok.mean() if length_norm else ch_tok.sum())
        rj = float(rj_tok.mean() if length_norm else rj_tok.sum())
        nll = float(-ch_tok.mean())
        ref = references[row['decision_id']]
        rel_margin = (ch - rj) - (ref['chosen'] - ref['rejected'])
        dpo_loss = float(-F.logsigmoid(torch.tensor(beta * rel_margin)))
        m = {
            'decision_id': row['decision_id'], 'bucket': row['bucket'],
            'dpo_loss': dpo_loss, 'nll_loss': nll, 'loss': dpo_loss + nll_alpha * nll,
            'raw_logprob_margin': ch - rj, 'reference_relative_margin': beta * rel_margin,
            'chosen_logprob_delta': ch - ref['chosen'], 'rejected_logprob_delta': rj - ref['rejected'],
        }
        measures.append(m)
        by_bucket[row['bucket']].append(m)
    model.train()
    res = _agg_measures(measures)
    res['by_bucket'] = {k: _agg_measures(v) for k, v in sorted(by_bucket.items())}
    return res


def _stop_token_ids(tokenizer) -> list[int]:
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    im_end = tokenizer.convert_tokens_to_ids('<|im_end|>')
    if isinstance(im_end, int) and im_end >= 0 and im_end not in ids:
        ids.append(im_end)
    return ids


def _parse_single_call(out_txt: str):
    # Trim cleanly at <|im_end|> or <|endoftext|> (exact vLLM stop behavior)
    for tok in ('<|im_end|>', '<|endoftext|>'):
        if tok in out_txt:
            out_txt = out_txt.split(tok, 1)[0]
    fn_matches = re.findall(r'<function=([^>]+)>', out_txt)
    if len(fn_matches) != 1:
        return None, None, f'expected 1 tool call, got {fn_matches}'
    fn = fn_matches[0].strip()
    params = {k.strip(): v.strip() for k, v in re.findall(r'<parameter=([^>]+)>\s*(.*?)\s*</parameter>', out_txt, flags=re.S)}
    return fn, params, None


@torch.no_grad()
def decoding_qa_valid(model, tokenizer, valid_rows: list[dict], role: str, tools_bundle_path: Path, device):
    model.eval()
    stop_ids = _stop_token_ids(tokenizer)
    bundle = json.loads(tools_bundle_path.read_text())
    allowed_task_props = {
        t['name']: set(((t.get('parameters') or {}).get('properties') or {}).keys())
        for t in bundle['task_tools']
    }
    passed = 0
    multi_tc = 0
    failures = []
    by_bucket = defaultdict(lambda: {'n': 0, 'fmt_ok': 0, 'chose_expected': 0, 'chose_switch': 0, 'chose_skill': 0})
    for row in valid_rows:
        b = by_bucket[row['bucket']]
        b['n'] += 1
        x = torch.tensor([row['chosen_prompt']], dtype=torch.long, device=device)
        gen = model.generate(
            input_ids=x, max_new_tokens=512 if role == 'thinking' else 96,
            do_sample=False, eos_token_id=stop_ids, pad_token_id=stop_ids[0],
        )
        out_txt = tokenizer.decode(gen[0][len(row['chosen_prompt']):], skip_special_tokens=False)
        fn, params, err = _parse_single_call(out_txt)
        if err is not None:
            if 'got [' in err and len(re.findall(r'<function=', out_txt.split('<|im_end|>')[0])) > 1:
                multi_tc += 1
            failures.append({'id': row['decision_id'], 'err': err, 'out': out_txt[:180]})
            continue
        if role == 'thinking':
            if fn != 'switch_mode' or params.get('mode') != 'task':
                failures.append({'id': row['decision_id'], 'err': f'bad thinking call {fn}({params.get("mode")})', 'out': out_txt[:180]})
                continue
            try:
                pl_raw = params.get('payload', '')
                pl = json.loads(pl_raw)
                validate_task_handoff(copy.deepcopy(pl), dimension='overworld')
                low = pl_raw.lower()
                if any(t in low for t in TOXIC_SUBSTRINGS):
                    raise ValueError('toxic substring')
                fakes = [s for s in re.findall(r'\bskill_[a-z0-9_]+\b', low) if s not in CLEAN_SKILLS]
                if fakes:
                    raise ValueError(f'fake skill {fakes}')
                passed += 1
                b['fmt_ok'] += 1
            except Exception as e:
                failures.append({'id': row['decision_id'], 'err': f'handoff invalid: {e}', 'out': out_txt[:180]})
        else:
            if fn not in CLEAN_SKILLS and fn != 'switch_mode':
                failures.append({'id': row['decision_id'], 'err': f'disallowed tool {fn}', 'out': out_txt[:180]})
                continue
            allowed = allowed_task_props.get(fn)
            if allowed is not None and not all(k in allowed for k in params.keys()):
                failures.append({'id': row['decision_id'], 'err': f'invalid args {list(params.keys())} for {fn}', 'out': out_txt[:180]})
                continue
            passed += 1
            b['fmt_ok'] += 1
            if fn == 'switch_mode':
                b['chose_switch'] += 1
            else:
                b['chose_skill'] += 1
            if fn == row['chosen_tool']:
                b['chose_expected'] += 1
    model.train()
    return {
        'checked': len(valid_rows), 'passed': passed,
        'format_pass_rate': round(passed / max(1, len(valid_rows)), 4),
        'multi_tool_calls': multi_tc,
        'by_bucket': dict(by_bucket), 'failures': failures[:6],
    }


def _make_obs(y=64, hp=20, food=20, is_day=True, inv=None, eq=None, hostiles=None, blocks=None):
    eq_full = {'head': None, 'chest': None, 'legs': None, 'feet': None}
    if eq:
        eq_full.update(eq)
    return json.dumps({
        'kind': 'observation',
        'state': {
            'username': 'ProbeBot', 'dimension': 'overworld', 'gamemode': 'survival',
            'position': {'x': 10.5, 'y': float(y), 'z': -12.5},
            'health': hp, 'food': food, 'saturation': 5 if food >= 18 else 0,
            'is_day': is_day, 'time_of_day': 3000 if is_day else 16000,
            'in_water': False, 'submerged': False, 'on_fire': False, 'oxygen': 20,
            'armor_points': 3 if eq_full.get('feet') else 0,
            'held': None,
            'inventory': inv or {}, 'equipment': eq_full,
            'nearby_entities': hostiles or [],
            'nearby_blocks': {'names': blocks or ['stone', 'dirt', 'grass_block']},
        },
    }, ensure_ascii=False)


@torch.no_grad()
def run_live_progression_probes(model, tokenizer, role: str, tools: list[dict], device):
    """9-scenario (thinking) / 8-scenario (task) synthetic live progression probe suite."""
    _, _, _, prompts, _ = read_config(ROOT / 'configs/harness/hybrid-dual.json')
    course_prompt = (ROOT / 'curriculum/diamond_boots/prompt.txt').read_text().strip()
    sys_txt = _get_prompt(prompts, role).strip() + '\n\n' + course_prompt
    stop_ids = _stop_token_ids(tokenizer)
    goal = (
        'Survive in this natural world, progress through wood, stone, and iron gear '
        '(iron_pickaxe, bucket, shield, iron armor), descend safely to Y=-54, '
        'craft and equip diamond_boots and diamond_pickaxe, then build, light, and enter a Nether Portal.'
    )

    if role == 'thinking':
        probes = [
            ('1_wood', _make_obs(y=65, inv={}, blocks=['oak_log', 'grass_block']), {'skill_gather_wood_and_tools'}),
            ('2_stone', _make_obs(y=65, inv={'wooden_pickaxe': 1, 'crafting_table': 1, 'oak_planks': 8}), {'skill_stone_age'}),
            ('3_iron', _make_obs(y=62, inv={'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 16, 'oak_planks': 12}), {'skill_smelt_iron_gear'}),
            ('4_diamond_boots', _make_obs(y=16, inv={'iron_pickaxe': 2, 'shield': 1, 'bucket': 1, 'crafting_table': 1, 'torch': 16, 'cobblestone': 48}), {'skill_mine_diamond_boots'}),
            ('5_post_exhausted_iron', _make_obs(y=-54, inv={'stone_pickaxe': 1, 'diamond': 3, 'crafting_table': 1, 'cobblestone': 90, 'oak_planks': 8}), {'skill_smelt_iron_gear'}),
            ('6_post_boots_dpick', _make_obs(y=-54, inv={'iron_pickaxe': 2, 'crafting_table': 1, 'cobblestone': 48, 'stick': 6}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}), {'skill_mine_diamond_boots'}),
            ('7_nether_portal', _make_obs(y=-54, inv={'diamond_pickaxe': 1, 'iron_pickaxe': 1, 'water_bucket': 1, 'bucket': 1, 'iron_ingot': 4, 'crafting_table': 1, 'cobblestone': 48}, eq={'feet': {'name': 'diamond_boots', 'count': 1, 'slot': 8}}), {'skill_build_nether_portal'}),
            ('8_night_low_hp', _make_obs(y=65, hp=9, is_day=False, inv={}, hostiles=[{'type': 'hostile', 'name': 'zombie', 'dist': 5.5}]), {'skill_escape_and_heal', 'skill_safe_camp'}),
            ('9_low_food_no_fake', _make_obs(y=65, hp=18, food=8, inv={'iron_pickaxe': 1, 'stone_pickaxe': 1, 'raw_beef': 2, 'crafting_table': 1, 'cobblestone': 20}), CLEAN_SKILLS),
        ]
        results = []
        model.eval()
        for pname, obs_str, expected_skills in probes:
            msgs = [
                {'role': 'system', 'content': sys_txt},
                {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': None, 'to': 'thinking', 'payload': goal})},
                {'role': 'user', 'content': obs_str},
            ]
            ptxt = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False) + '<think>\n\n</think>\n\n'
            pids = tokenizer.encode(ptxt, add_special_tokens=False)
            gen = model.generate(input_ids=torch.tensor([pids], dtype=torch.long, device=device), max_new_tokens=512, do_sample=False, eos_token_id=stop_ids, pad_token_id=stop_ids[0])
            out = tokenizer.decode(gen[0][len(pids):], skip_special_tokens=False)
            fn, params, err = _parse_single_call(out)
            ok = False; got = err or fn
            if err is None and fn == 'switch_mode' and params.get('mode') == 'task':
                try:
                    pl_raw = params.get('payload', '')
                    pl = json.loads(pl_raw)
                    validate_task_handoff(copy.deepcopy(pl), dimension='overworld')
                    sg = (str(pl.get('subgoal') or '') + ' ' + str(pl.get('next_action') or '')).lower()
                    fakes = [s for s in re.findall(r'\bskill_[a-z0-9_]+\b', pl_raw.lower()) if s not in CLEAN_SKILLS]
                    matched = [s for s in expected_skills if s in sg]
                    extra_check = True
                    if pname == '6_post_boots_dpick' and 'diamond_pickaxe' not in sg:
                        extra_check = False
                    ok = bool(matched) and not fakes and extra_check
                    got = f'matched={matched} fakes={fakes} sg={sg[:80]}'
                except Exception as e:
                    got = f'invalid_handoff:{e}'
            results.append({'probe': pname, 'ok': ok, 'got': got})
        model.train()
    else:
        def _task_msgs(subgoal, next_action, obs_str, extra_turns=None):
            pl = json.dumps({'overall_goal': goal, 'subgoal': subgoal, 'next_action': next_action})
            m = [
                {'role': 'system', 'content': sys_txt},
                {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': 'thinking', 'to': 'task', 'payload': pl})},
                {'role': 'user', 'content': obs_str},
            ]
            if extra_turns:
                m.extend(extra_turns)
            return m

        probes = [
            ('1_t1_wood', _task_msgs('Gather wood and craft wooden_pickaxe via skill_gather_wood_and_tools', 'Call skill_gather_wood_and_tools(target_logs=6) directly on Turn 1.', _make_obs(y=65, inv={}, blocks=['oak_log', 'grass_block'])), {'skill_gather_wood_and_tools'}),
            ('2_t1_stone', _task_msgs('Advance to stone age via skill_stone_age', 'Call skill_stone_age(target_cobblestone=16) directly on Turn 1.', _make_obs(y=65, inv={'wooden_pickaxe': 1, 'crafting_table': 1, 'oak_planks': 8})), {'skill_stone_age'}),
            ('3_t1_iron', _task_msgs('Mine iron ore and craft 2x iron_pickaxe via skill_smelt_iron_gear', 'Call skill_smelt_iron_gear(target_ingots=12) directly on Turn 1.', _make_obs(y=60, inv={'stone_pickaxe': 1, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 16})), {'skill_smelt_iron_gear'}),
            ('4_t1_diamond', _task_msgs('Descend to Y=-54 and mine 4 diamonds via skill_mine_diamond_boots', 'Call skill_mine_diamond_boots(target_y=-54) directly on Turn 1.', _make_obs(y=16, inv={'iron_pickaxe': 2, 'shield': 1, 'crafting_table': 1, 'cobblestone': 48})), {'skill_mine_diamond_boots'}),
            ('5_t1_post_boots_dpick', _task_msgs('Mine 3 more diamonds for diamond_pickaxe via skill_mine_diamond_boots(craft_diamond_pickaxe=true)', 'Call skill_mine_diamond_boots(target_y=-54, craft_diamond_pickaxe=true) directly on Turn 1.', _make_obs(y=-54, inv={'iron_pickaxe': 2, 'crafting_table': 1, 'stick': 6}, eq={'feet': {'name': 'diamond_boots', 'count': 1}})), {'skill_mine_diamond_boots'}),
            ('6_t1_nether_portal', _task_msgs('Build, light, and enter Nether Portal via skill_build_nether_portal', 'Call skill_build_nether_portal(enter_nether=true, get_hot_stuff=true) directly on Turn 1.', _make_obs(y=-54, inv={'diamond_pickaxe': 1, 'water_bucket': 1, 'bucket': 1, 'iron_ingot': 4, 'crafting_table': 1}, eq={'feet': {'name': 'diamond_boots', 'count': 1}})), {'skill_build_nether_portal'}),
            ('7_recover_need_iron', _task_msgs('Mine diamonds via skill_mine_diamond_boots', 'Call skill_mine_diamond_boots(target_y=-54).', _make_obs(y=-54, inv={'stone_pickaxe': 1, 'diamond': 3, 'crafting_table': 1}), extra_turns=[
                {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'skill_mine_diamond_boots', 'arguments': {'target_y': -54}}}]},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': json.dumps({'tool': 'skill_mine_diamond_boots', 'status': 'failed', 'error': {'code': 'need_iron_pickaxe', 'message': 'Live inventory has NO iron_pickaxe'}})},
                {'role': 'user', 'content': _make_obs(y=-54, inv={'stone_pickaxe': 1, 'diamond': 3, 'crafting_table': 1})},
            ]), {'skill_smelt_iron_gear', 'switch_mode'}),
            ('8_protected_switch', _task_msgs('Hunt food via skill_hunt_food', 'Call skill_hunt_food() directly on Turn 1.', _make_obs(y=65, inv={'stone_pickaxe': 1}), extra_turns=[
                {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'skill_hunt_food', 'arguments': {}}}]},
                {'role': 'tool', 'tool_call_id': 'c2', 'content': json.dumps({'tool': 'skill_hunt_food', 'status': 'failed', 'error': {'code': 'no_food_animal_in_observation', 'message': 'no animals'}})},
                {'role': 'user', 'content': _make_obs(y=65, inv={'stone_pickaxe': 1})},
            ]), {'switch_mode'}),
        ]
        results = []
        model.eval()
        for pname, msgs, expected_fns in probes:
            ptxt = tokenizer.apply_chat_template(normalize_messages(msgs), tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False) + '<think>\n\n</think>\n\n'
            pids = tokenizer.encode(ptxt, add_special_tokens=False)
            gen = model.generate(input_ids=torch.tensor([pids], dtype=torch.long, device=device), max_new_tokens=96, do_sample=False, eos_token_id=stop_ids, pad_token_id=stop_ids[0])
            out = tokenizer.decode(gen[0][len(pids):], skip_special_tokens=False)
            fn, params, err = _parse_single_call(out)
            ok = (err is None and fn in expected_fns)
            results.append({'probe': pname, 'ok': ok, 'got': err or f'{fn}({params})'})
        model.train()

    n_ok = sum(1 for r in results if r['ok'])
    return {'passed': n_ok, 'total': len(results), 'pass_rate': round(n_ok / max(1, len(results)), 4), 'results': results}


def self_test():
    torch.manual_seed(0)
    w = torch.randn(4, 10, requires_grad=True)
    ch_ids, rj_ids = [1, 2, 3], [4, 5]
    ref_c, ref_r, beta, alpha = -2.1, -2.3, 0.8, 0.18
    lp = F.log_softmax(w, dim=-1)
    ch_m, rj_m = lp[0, ch_ids].mean(), lp[0, rj_ids].mean()
    direct_loss = -F.logsigmoid(beta * ((ch_m - rj_m) - (ref_c - ref_r))) + alpha * (-ch_m)
    direct_grad = torch.autograd.grad(direct_loss, w)[0]

    w2 = w.detach().clone().requires_grad_(True)
    with torch.no_grad():
        rj_det = F.log_softmax(w2, dim=-1)[0, rj_ids].mean()
    ch_g = F.log_softmax(w2, dim=-1)[0, ch_ids].mean()
    margin = (ch_g.detach() - rj_det) - (ref_c - ref_r)
    coeff = (-beta * torch.sigmoid(-beta * margin)).detach()
    (coeff * ch_g + alpha * (-ch_g)).backward()
    rj_g = F.log_softmax(w2, dim=-1)[0, rj_ids].mean()
    (-coeff * rj_g).backward()
    diff = float((direct_grad - w2.grad).abs().max())
    assert diff < 1e-6, f'Gradient mismatch: {diff}'
    print(json.dumps({'self_test': 'PASSED', 'max_grad_diff': diff}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--model-dir', type=Path)
    ap.add_argument('--init-adapter', type=Path)
    ap.add_argument('--data-dir', type=Path)
    ap.add_argument('--role', choices=('thinking', 'task'))
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=2.0e-6)
    ap.add_argument('--beta', type=float, default=0.8)
    ap.add_argument('--nll-alpha', type=float, default=0.16)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=13312)
    ap.add_argument('--seed', type=int, default=20261129)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    started = time.monotonic()
    device = torch.device('cuda:0')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tools_path = args.data_dir / 'v11_tools.json'
    tools = load_tools_for_mode(tools_path, args.role)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    tr_raw = [json.loads(l) for l in (args.data_dir / f'{args.role}-train.jsonl').read_text().splitlines() if l.strip()]
    va_raw = [json.loads(l) for l in (args.data_dir / f'{args.role}-valid.jsonl').read_text().splitlines() if l.strip()]
    train_rows, tr_skip = encode_dpo_rows(tr_raw, tokenizer, tools, args.max_tokens)
    valid_rows, va_skip = encode_dpo_rows(va_raw, tokenizer, tools, args.max_tokens)
    tok_lens = [len(r['chosen_prompt']) for r in train_rows]
    print(f'[v13-DPO/{args.role}] encoded train={len(train_rows)} (skip={tr_skip}), valid={len(valid_rows)} (skip={va_skip}), prompt_tok med={sorted(tok_lens)[len(tok_lens)//2]} max={max(tok_lens)}', flush=True)
    assert train_rows and valid_rows
    assert not ({r['source_sha256'] for r in train_rows} & {r['source_sha256'] for r in valid_rows}), 'Trajectory overlap!'

    base = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa',
    )
    base.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)

    # 1. Cache frozen reference logprobs (= init_adapter champion checkpoint)
    model.eval()
    refs = {}
    with torch.no_grad():
        for i, row in enumerate(train_rows + valid_rows, 1):
            ch_tok = completion_logprobs_fast(model, row['chosen_prompt'], row['chosen'], device)
            rj_tok = completion_logprobs_fast(model, row['rejected_prompt'], row['rejected'], device)
            refs[row['decision_id']] = {'chosen': float(ch_tok.mean()), 'rejected': float(rj_tok.mean())}
            if i % 25 == 0 or i == len(train_rows) + len(valid_rows):
                print(f'[v13-DPO/{args.role}] ref_cache {i}/{len(train_rows) + len(valid_rows)} elapsed={time.monotonic()-started:.0f}s', flush=True)
    save_json(args.output_dir / 'reference-logprobs.json', refs)

    val_before = evaluate_dpo(model, valid_rows, refs, beta=args.beta, nll_alpha=args.nll_alpha, length_norm=True, device=device)
    print(f'[v13-DPO/{args.role}] validation_before: {json.dumps(val_before)}', flush=True)
    qa_before = decoding_qa_valid(model, tokenizer, valid_rows, args.role, tools_path, device)
    print(f'[v13-DPO/{args.role}] decoding_qa_before: fmt={qa_before["format_pass_rate"]} multi_tc={qa_before["multi_tool_calls"]} by_bucket={json.dumps(qa_before["by_bucket"])}', flush=True)
    probes_before = run_live_progression_probes(model, tokenizer, args.role, tools, device)
    print(f'[v13-DPO/{args.role}] probes_before ({probes_before["passed"]}/{probes_before["total"]}): {json.dumps(probes_before["results"])}', flush=True)

    # 2. Train DPO+NLL with mid-epoch safety checkpoint & drift guard
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    total_steps = args.epochs * ((len(train_rows) + args.grad_accum - 1) // args.grad_accum)
    mid_step = max(1, total_steps // 2)
    step = 0
    history = []
    val_mid = None
    early_halted = None

    for ep in range(1, args.epochs + 1):
        order = list(train_rows)
        rng.shuffle(order)
        for start in range(0, len(order), args.grad_accum):
            batch = order[start:start + args.grad_accum]
            optimizer.zero_grad(set_to_none=True)
            b_metrics = []
            for row in batch:
                b_metrics.append(dpo_pair_backward(
                    model, row, refs[row['decision_id']],
                    beta=args.beta, nll_alpha=args.nll_alpha, length_norm=True,
                    divisor=len(batch), device=device,
                ))
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            optimizer.step()
            step += 1
            rec = {
                'epoch': ep, 'step': step,
                'total_loss': round(sum(m['total_loss'] for m in b_metrics) / len(b_metrics), 5),
                'dpo_loss': round(sum(m['dpo_loss'] for m in b_metrics) / len(b_metrics), 5),
                'nll_loss': round(sum(m['nll_loss'] for m in b_metrics) / len(b_metrics), 5),
                'grad_norm': round(grad_norm, 4),
                'elapsed_s': round(time.monotonic() - started, 1),
            }
            history.append(rec)
            if step % 3 == 0 or step == mid_step or step == total_steps:
                print(f'[v13-DPO/{args.role}] ep={ep}/{args.epochs} step={step}/{total_steps} loss={rec["total_loss"]:.4f} (dpo={rec["dpo_loss"]:.4f}, nll={rec["nll_loss"]:.4f}) grad_norm={grad_norm:.3f} elapsed={rec["elapsed_s"]}s', flush=True)
            if step == mid_step and total_steps >= 6:
                val_mid = evaluate_dpo(model, valid_rows, refs, beta=args.beta, nll_alpha=args.nll_alpha, length_norm=True, device=device)
                print(f'[v13-DPO/{args.role}] MID-EPOCH QA (step {step}): {json.dumps(val_mid)}', flush=True)
                mid_dir = args.output_dir / 'checkpoint_mid' / 'adapter'
                mid_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(mid_dir))
                tokenizer.save_pretrained(str(mid_dir))
                if val_mid['mean_chosen_logprob_delta'] < -0.04 or val_mid['mean_rejected_logprob_delta'] < -0.40:
                    early_halted = f'mid_epoch_drift_guard: ch_delta={val_mid["mean_chosen_logprob_delta"]}, rj_delta={val_mid["mean_rejected_logprob_delta"]}'
                    print(f'[v13-DPO/{args.role}] EARLY HALT TRIGGERED: {early_halted}', flush=True)
                    break
        if early_halted:
            break

    val_after = evaluate_dpo(model, valid_rows, refs, beta=args.beta, nll_alpha=args.nll_alpha, length_norm=True, device=device)
    print(f'[v13-DPO/{args.role}] validation_after: {json.dumps(val_after)}', flush=True)
    qa_after = decoding_qa_valid(model, tokenizer, valid_rows, args.role, tools_path, device)
    print(f'[v13-DPO/{args.role}] decoding_qa_after: fmt={qa_after["format_pass_rate"]} multi_tc={qa_after["multi_tool_calls"]} by_bucket={json.dumps(qa_after["by_bucket"])} failures={qa_after["failures"]}', flush=True)
    probes_after = run_live_progression_probes(model, tokenizer, args.role, tools, device)
    print(f'[v13-DPO/{args.role}] probes_after ({probes_after["passed"]}/{probes_after["total"]}): {json.dumps(probes_after["results"])}', flush=True)

    # 3. Hard QA Gate Verdict
    qa_reasons = []
    if early_halted:
        qa_reasons.append(early_halted)
    if val_after['mean_chosen_logprob_delta'] < -0.025:
        qa_reasons.append(f'chosen_collapse:{val_after["mean_chosen_logprob_delta"]}')
    if val_after['mean_rejected_logprob_delta'] < -0.35:
        qa_reasons.append(f'rejected_overshift:{val_after["mean_rejected_logprob_delta"]}')
    if qa_after['multi_tool_calls'] > 0:
        qa_reasons.append(f'multi_tool_calls:{qa_after["multi_tool_calls"]}')
    if qa_after['format_pass_rate'] < 0.90:
        qa_reasons.append(f'low_format_pass_rate:{qa_after["format_pass_rate"]}')
    min_probes = probes_after['total'] - 1
    if probes_after['passed'] < min_probes:
        qa_reasons.append(f'probes_below_{min_probes}_of_{probes_after["total"]}:{probes_after["passed"]}/{probes_after["total"]}')
    if probes_after['passed'] < probes_before['passed']:
        qa_reasons.append(f'probes_regressed:{probes_before["passed"]}->{probes_after["passed"]}')
    verdict = 'PASS' if not qa_reasons else 'FAIL'

    adapter_dir = args.output_dir / 'adapter'
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    summary = {
        'role': args.role, 'init_adapter': str(args.init_adapter),
        'qa_verdict': verdict, 'qa_reasons': qa_reasons,
        'settings': {'epochs': args.epochs, 'lr': args.lr, 'beta': args.beta, 'nll_alpha': args.nll_alpha, 'grad_accum': args.grad_accum},
        'train_pairs': len(train_rows), 'valid_pairs': len(valid_rows), 'optimizer_steps': step,
        'validation_before': val_before, 'validation_mid': val_mid, 'validation_after': val_after,
        'decoding_qa_before': qa_before, 'decoding_qa_after': qa_after,
        'probes_before': probes_before, 'probes_after': probes_after,
        'history': history, 'elapsed_s': round(time.monotonic() - started, 1),
    }
    save_json(args.output_dir / 'dpo_summary.json', summary)
    print(f'[v13-DPO/{args.role}] QA_GATE={verdict} reasons={qa_reasons} SAVED -> {adapter_dir} (elapsed={summary["elapsed_s"]}s)', flush=True)


if __name__ == '__main__':
    main()
