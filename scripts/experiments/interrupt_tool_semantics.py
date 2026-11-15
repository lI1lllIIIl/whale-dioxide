"""Frozen paired prompt replay on real Interrupt observations; no game actions."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import signal
import time
import traceback

from harness.game_tools import validate
from harness.runner import HarnessError
from scripts.experiments.interrupt_screen import PROMPT
from training.config import ROOT, read_policy
from training.interrupt_grpo import gpu_idle
from training.interrupt_metrics import atomic_json


# Preserve the original evaluation goal, reward and exit conditions. This is
# an experimental prompt, not a replacement for the production mode prompt.
COMPACT_PROMPT = '''Resolve this Minecraft threat using observations, owned items and supplied tools. Meet the entry's exact species/count requirement; fleeing leaves kills unmet. Without a quota, fighting is optional.
Return exactly ONE native function call, without narration. Use observed IDs/coordinates; never attack players or invent tools/items. Use the existing observation before requesting observe again.
Tool rules:
- timeout is MILLISECONDS: 1000 ms=1 second. attack_entity defaults to 20000 ms; normally omit timeout. Melee handles equipping, pursuit and attack timing. Default interruption is death; stop_on=["hurt","death"] also interrupts on damage.
- navigate uses position:{x,z} (optional y), with range/timeout outside position. Choose nearby destinations. range is arrival tolerance: a goal already within range causes no movement.
- equip uses an owned item and slot="hand" etc., never inventory index "36".
- ranged_attack needs an owned bow/crossbow/trident; one shot does not confirm a hit or kill.
Exit only when safe: switch_mode to task/thinking with concise factual payload. THIS evaluation has no next model; the bot stands still for 30 seconds after exit. First death ends the case; respawn is not escape. Text cannot exit.
Reward: death -1, HP lost -0.05 each, server-confirmed monster kill +0.2, monster damage during the 30-second exit check -0.2 once, missing required kill -0.2 each. Clean escape has no bonus. Never claim unobserved success.'''

SELECTION = (
    ('timeout_units', 'interrupt-ppo-grpo-20261111-v1-grpo/group-0003/worker-01/member-01', 1),
    ('navigation_shape', 'interrupt-ppo-grpo-20261111-v1-ppo/group-0002/worker-01/member-03', 2),
    ('equipment_slot', 'interrupt-ppo-grpo-20261111-v1-grpo/group-0003/worker-00/member-02', 0),
    ('unknown_tool', 'interrupt-ppo-grpo-20261111-v1-ppo-eval/group-0002/worker-01/member-03', 0),
    ('far_destination', 'interrupt-ppo-grpo-20261111-v1-ppo/group-0005/worker-01/member-01', 0),
    ('unowned_weapon', 'interrupt-latency-pairs-20261111-v1/kill-0/frozen', 0),
    ('repeated_observation', 'interrupt-latency-pairs-20261111-v1/escape-0/frozen', 0),
    ('premature_exit', 'interrupt-latency-pairs-20261111-v1/escape-1/frozen', 0),
)


def prepare(path):
    cases = []
    for label, relative, turn in SELECTION:
        source = ROOT / 'runs' / relative / 'model-requests.jsonl'
        requests = [json.loads(line) for line in source.read_text().splitlines()]
        request = next(r for r in requests if r['turn'] == turn)
        if request['messages'][0] != dict(role='system', content=PROMPT):
            raise ValueError('Historical baseline prompt differs; do not silently rewrite it')
        cases.append(dict(label=label, source=str(source.relative_to(ROOT)), turn=turn,
                          source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), request=request))
    atomic_json(path, dict(cases=cases, selection='Eight real error/decision snapshots, deliberately selected; not a population sample',
                          baseline_prompt=PROMPT, compact_prompt=COMPACT_PROMPT,
                          seeds=[20261111, 20261112]))


def inspect(message, tools, state, parse_error=None, raw=''):
    calls = message.get('tool_calls', [])
    raw_names = re.findall(r'<tool_call>\s*<function=([^>\s]+)>', raw)
    allowed = {t['name'] for t in tools}
    row = dict(parse_error=parse_error, one_call=len(calls)==1, tool=None, known_tool=False, arguments_valid=False,
               contract_valid=False, precondition_errors=[], diagnostic_flags=[], valid_game_action=False,
               narration_chars=len(message.get('content') or ''), raw_tool_names=raw_names,
               unavailable_raw_tools=sorted(set(raw_names)-allowed))
    if parse_error or len(calls) != 1:
        return row
    function = calls[0]['function']
    name = row['tool'] = function['name']
    schemas = {t['name']: t['parameters'] for t in tools}
    row['known_tool'] = name in schemas
    if name not in schemas:
        return row
    try:
        args = json.loads(function['arguments'])
    except (ValueError, TypeError) as error:
        row['argument_error'] = str(error)
        return row
    try:
        if name == 'switch_mode':
            if (not isinstance(args, dict) or set(args) != {'mode', 'payload'} or args['mode'] not in ('task', 'thinking')
                    or not (args['payload'] is None or isinstance(args['payload'], str) and len(args['payload']) <= 8192)):
                raise HarnessError('invalid_arguments', 'Invalid mode switch')
        else:
            validate(schemas[name], args)
    except HarnessError as error:
        row['argument_error'] = str(error)
        return row
    row['arguments_valid'] = row['contract_valid'] = True
    owned = state['inventory']
    if name == 'equip' and owned.get(args['item'], 0) <= 0:
        row['precondition_errors'].append('item_not_owned')
    if name == 'ranged_attack' and owned.get(args['weapon'], 0) <= 0:
        row['precondition_errors'].append('weapon_not_owned')
    if name in ('attack_entity', 'ranged_attack'):
        entity = next((e for e in state['nearby_entities'] if e['id'] == args['entity_id']), None)
        if entity is None:
            row['diagnostic_flags'].append('target_not_in_current_observation')
        elif entity.get('type') == 'player':
            row['precondition_errors'].append('attacking_player')
    if 'timeout' in args and args['timeout'] < 1000:
        row['diagnostic_flags'].append('timeout_under_one_second')
    if name == 'navigate':
        origin, goal = state['position'], args['position']
        distance = math.hypot(goal['x']-origin['x'], goal['z']-origin['z'])
        row['horizontal_goal_distance'] = distance
        if distance > 128:
            row['diagnostic_flags'].append('destination_over_128_blocks')
        vertical = abs(goal.get('y', origin['y'])-origin['y'])
        if math.hypot(distance, vertical) <= args.get('range', 1):
            row['diagnostic_flags'].append('goal_already_within_arrival_range')
    if name == 'observe':
        row['diagnostic_flags'].append('observe_again')
    if name == 'switch_mode' and any(e.get('type')=='hostile' and e.get('dist', math.inf)<=8 for e in state['nearby_entities']):
        row['diagnostic_flags'].append('exit_with_hostile_within_8_blocks')
    row['valid_game_action'] = name in ('navigate', 'equip', 'attack_entity', 'ranged_attack') and not row['precondition_errors']
    return row


def summarize(rows):
    result = {}
    for condition in ('baseline', 'compact'):
        values = [r for r in rows if r['condition']==condition]
        result[condition] = dict(n=len(values), contract_valid=sum(r['contract_valid'] for r in values),
            format_error_responses=sum(bool(r['parse_error']) or not r['one_call'] for r in values),
            unknown_tool_responses=sum(bool(r.get('unavailable_raw_tools')) or
                r['one_call'] and not r['parse_error'] and not r['known_tool'] for r in values),
            parser_error_responses=sum(bool(r['parse_error']) for r in values),
            argument_error_responses=sum(r['known_tool'] and not r['arguments_valid'] for r in values),
            precondition_error_responses=sum(bool(r['precondition_errors']) for r in values),
            valid_game_actions=sum(r['valid_game_action'] for r in values),
            observes=sum(r['tool']=='observe' for r in values), exits=sum(r['tool']=='switch_mode' for r in values),
            timeout_under_one_second=sum('timeout_under_one_second' in r['diagnostic_flags'] for r in values),
            far_destinations=sum('destination_over_128_blocks' in r['diagnostic_flags'] for r in values),
            already_at_goal=sum('goal_already_within_arrival_range' in r['diagnostic_flags'] for r in values),
            narration_responses=sum(r['narration_chars']>0 for r in values),
            capped_responses=sum(not r['eos_reached'] for r in values),
            mean_tokens=sum(r['completion_tokens'] for r in values)/len(values) if values else None,
            mean_seconds=sum(r['seconds'] for r in values)/len(values) if values else None)
    return result


def run(args, manifest, deadline):
    import torch
    from training.policy import HFPolicy
    torch.set_num_threads(2)
    inputs = json.loads(args.inputs.read_text())
    policy = HFPolicy(read_policy('configs/policy/qwen35-08b-bf16.json'), 20261111, trainable=False)
    atomic_json(args.output/'policy-metadata.json', policy.metadata)
    for index, item in enumerate(inputs['cases']):
        request = item['request']
        tools = [dict(type='function', function=t) for t in request['tools']]
        state = json.loads(request['messages'][-1]['content'])['state']
        for seed_index, seed in enumerate(inputs['seeds']):
            conditions = ('baseline', 'compact') if (index+seed_index)%2==0 else ('compact', 'baseline')
            for condition in conditions:
                if time.monotonic()+25>=deadline:
                    raise TimeoutError('Insufficient original budget; no retry')
                messages = copy.deepcopy(request['messages'])
                messages[0]['content'] = inputs[f'{condition}_prompt']
                prompt = policy.encode(messages, tools)
                started = time.monotonic()
                sample = policy.sample(prompt, tools, seed=seed, max_time=20, defer_scoring=True)
                elapsed = time.monotonic()-started
                filename = f"{index:02d}-{seed}-{condition}.json"
                atomic_json(args.output/filename, dict(label=item['label'], seed=seed, condition=condition,
                                                      messages=messages, tools=tools, sample=sample))
                row = inspect(sample['message'], request['tools'], state, sample['parse_error'], sample['raw'])
                row.update(label=item['label'], seed=seed, condition=condition, seconds=elapsed,
                           prompt_tokens=len(prompt), completion_tokens=len(sample['completion_ids']),
                           eos_reached=sample['eos_reached'], path=filename)
                manifest['responses'].append(row)
                manifest['summary'] = summarize(manifest['responses'])
                atomic_json(args.output/'manifest.json', manifest)
                print(json.dumps(dict(label=item['label'], seed=seed, condition=condition,
                                     tool=row['tool'], contract_valid=row['contract_valid'])), flush=True)
    manifest['status'] = 'complete'


def analyze(directory):
    """Recompute diagnostics, including unavailable names hidden by parse errors."""
    manifest = json.loads((directory/'manifest.json').read_text())
    inputs = json.loads((directory/'inputs.json').read_text())
    rows, seen = [], set()
    for old in manifest['responses']:
        artifact = json.loads((directory/old['path']).read_text())
        item = next(c for c in inputs['cases'] if c['label']==old['label'])
        key = (old['label'], old['seed'], old['condition'])
        if key in seen:
            raise ValueError('Duplicate response in pair')
        seen.add(key)
        expected = copy.deepcopy(item['request']['messages'])
        expected[0]['content'] = inputs[old['condition']+'_prompt']
        if artifact['messages'] != expected or artifact['tools'] != [dict(type='function',function=t) for t in item['request']['tools']]:
            raise ValueError('Observation, history, tool definitions or prompt mismatch')
        sample = artifact['sample']
        if sample['sampling_seed'] != old['seed'] or len(sample['completion_ids']) != old['completion_tokens']:
            raise ValueError('Sampling provenance mismatch')
        state = json.loads(expected[-1]['content'])['state']
        row = dict(old, **inspect(sample['message'],item['request']['tools'],state,sample['parse_error'],sample['raw']))
        rows.append(row)
    expected = {(c['label'],seed,condition) for c in inputs['cases'] for seed in inputs['seeds']
                for condition in ('baseline','compact')}
    if seen != expected:
        raise ValueError('Incomplete paired comparison')
    pairs=[]
    for item in inputs['cases']:
        for seed in inputs['seeds']:
            base, candidate = [next(r for r in rows if r['label']==item['label'] and r['seed']==seed and r['condition']==condition)
                               for condition in ('baseline','compact')]
            pairs.append(dict(label=item['label'],seed=seed,
                baseline_contract_valid=base['contract_valid'],compact_contract_valid=candidate['contract_valid'],
                baseline_tool=base['tool'],compact_tools=candidate['raw_tool_names'] or [candidate['tool']],
                input_token_difference=candidate['prompt_tokens']-base['prompt_tokens']))
    result = dict(status=manifest['status'],summary=summarize(rows),pairs=pairs,rows=rows,
        all_inputs_tools_seeds_verified=True, scoring='Static call-contract and selected precondition diagnostics, not game outcomes',
        note='Unknown names are detected in raw function blocks even when parsing their parameters fails; error counts can overlap',
        latency_scope='Generation/decoding/parsing; excludes tokenization and model loading',
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(directory/'analysis.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('prepare'); make.add_argument('--output', type=Path, required=True)
    report = sub.add_parser('analyze'); report.add_argument('--run', type=Path, required=True)
    replay = sub.add_parser('run'); replay.add_argument('--inputs', type=Path, required=True)
    replay.add_argument('--output', type=Path, required=True); replay.add_argument('--max-seconds', type=int, default=900)
    args = parser.parse_args()
    if args.command == 'analyze':
        result=analyze(args.run.resolve())
        print(json.dumps(result['summary'],indent=2))
        return 0
    if args.command == 'prepare':
        if args.output.exists():
            raise ValueError('Refusing to overwrite inputs')
        prepare(args.output)
        return 0
    args.output = args.output.resolve()
    if args.output.parent != ROOT/'runs' or not 60 <= args.max_seconds <= 900:
        parser.error('Use a fresh child of runs/ and 60..900 seconds')
    preflight = gpu_idle()
    args.output.mkdir(exist_ok=False)
    inputs = json.loads(args.inputs.read_text())
    atomic_json(args.output/'inputs.json', inputs)
    manifest = dict(status='running', training=False, game_actions_executed=0, optimizer_steps=0,
        gpu_preflight=preflight, started_at=datetime.now(timezone.utc).isoformat(),
        deadline_epoch=time.time()+args.max_seconds, planned_responses=len(inputs['cases'])*len(inputs['seeds'])*2,
        responses=[], source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__).resolve(), ROOT/'training/policy.py', ROOT/'harness/game_tools.py', ROOT/'scripts/local_model_server.py')},
        input_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
        scope='Selected historical snapshots, frozen base, prompt-only comparison; no constrained decoding or game execution',
        limitations=['Selection is deliberately error-focused, not representative of gameplay',
                     'Tactical flags are diagnostics, not proof that an action is wrong',
                     'Valid calls and valid_game_actions do not establish effective movement, hits or task success'])
    atomic_json(args.output/'manifest.json', manifest)
    def stop(signum, frame):
        raise TimeoutError('Tool semantics replay deadline or cancellation')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGALRM, stop); signal.alarm(args.max_seconds)
    try:
        run(args, manifest, time.monotonic()+args.max_seconds-10)
    except BaseException:
        manifest.update(status='failed', error=traceback.format_exc())
    finally:
        signal.alarm(0)
        manifest['finished_at']=datetime.now(timezone.utc).isoformat()
        atomic_json(args.output/'manifest.json', manifest)
    return 0 if manifest['status']=='complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
