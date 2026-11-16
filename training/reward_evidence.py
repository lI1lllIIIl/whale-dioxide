"""Deterministic RM evidence projection; training samples remain in raw artifacts."""
import copy
import hashlib
import json
from collections import Counter

from harness.context import clean
from harness.presentation import compact_data
from harness.identifiers import ModelIdentifiers


EVIDENCE_VERSION = 'thinking-task-outcomes-v5'
OBSERVATION_FIELDS = tuple(('username pos position yaw pitch dimension gamemode health food saturation '
    'xp_level xp_progress oxygen held offhand time_of_day is_day on_ground in_water in_lava alive ready '
    'busy armor_points effects on_fire is_sleeping in_vehicle submerged sneaking blocking using_item '
    'raining thundering biome nearest_hostile last_death connected observed_at inventory equipment '
    'inventory_items empty_slots held_item offhand_item local_map entity_scan nearby_entities nearby_blocks '
    '_coordinate_frame _coordinate_dimension').split())
TASK_FIELDS = tuple(('task_id assignment_id contract status started_game_seconds ended_game_seconds '
    'elapsed_game_seconds decisions max_decisions max_seconds assigned_by_turn assigned_by_mode '
    'assigned_by_decision_id origin_thinking_decision_id success_conditions condition_assessment '
    'end_kind end_reason return_reason normal_return budget_limiter progress').split())
DECISION_FIELDS = tuple(('decision_id accepted invalid_reasons harness_turn game_seconds_before '
    'logical_task_id issued_task_id assignment_id handoff_target').split())
RESULT_FIELDS = tuple(('call_id tool status data error started_at ended_at elapsed_ms '
    '_coordinate_frame _coordinate_dimension').split())
TIME_FIELDS = ('observed_at', 'started_at', 'ended_at', 'elapsed_ms', 't', 'seq', 'call_id')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def pick(value, fields):
    return {key: copy.deepcopy(value[key]) for key in fields if key in value}


def observation(value):
    return pick(value, OBSERVATION_FIELDS) if isinstance(value, dict) else None


def _content(value):
    return {key: item for key, item in value.items() if key not in TIME_FIELDS}


def projected_records(episode):
    """Only dispatched function calls, program checks, and environment evidence.

    Observation/tool references add no new contribution claim. They let an
    earlier decision cite its own recorded facts when a later outcome proves
    their value. Ownership checks and shared reward pools remain unchanged.
    """
    tasks, decisions, evidence = [], [], []

    def add_fact(owner, source, fact, slot):
        if not isinstance(fact, dict) or not fact:
            return
        owner_key = 'task_id' if 'task_id' in owner else 'decision_id'
        identifier = owner[owner_key]
        contribution = 'recorded-fact:' + hashlib.sha256(canonical(_content(fact)).encode()).hexdigest()
        reference = dict(evidence_id='recorded:' + identifier + ':' + slot,
            contribution_id=contribution, task_id=identifier if owner_key == 'task_id' else None,
            source=source, fact=copy.deepcopy(fact))
        if owner_key == 'decision_id': reference['decision_id'] = identifier
        owner['environment_evidence'].append(reference)

    for original in episode['logical_tasks']:
        task = pick(original, TASK_FIELDS)
        task['environment_evidence'] = copy.deepcopy(original['environment_evidence'])
        for name in ('initial_observation', 'final_observation'):
            task[name] = observation(original.get(name))
            add_fact(task, 'observation', task[name], name)
        task['environment_results'] = [pick(result, RESULT_FIELDS) for result in original.get('environment_results', [])]
        for index, result in enumerate(task['environment_results']):
            add_fact(task, 'tool_result', result, 'result-' + str(index))
        tasks.append(task); evidence.extend(task['environment_evidence'])
    for original in episode['steps']:
        decision = pick(original, DECISION_FIELDS)
        # Assistant content, raw output, history, tokens, logprobs and critic
        # values are deliberately unreachable from this allowlist.
        message = original.get('sample', {}).get('message', {})
        decision['calls'] = [dict(call_id=call.get('id'), **pick(call.get('function', {}), ('name', 'arguments')))
                             for call in message.get('tool_calls', []) if isinstance(call, dict)]
        decision['environment_evidence'] = [copy.deepcopy(item) for item in episode['decision_evidence']
                                          if item['decision_id'] == decision['decision_id']]
        decision['observation_before'] = observation(original.get('observation_before'))
        transition = original.get('environment_transition', original.get('transition', {}))
        decision['observation_after'] = observation(transition.get('observation'))
        decision['elapsed_game_seconds'] = transition.get('game_seconds')
        for name in ('observation_before', 'observation_after'):
            add_fact(decision, 'observation', decision[name], name)
        decision['environment_results'] = [pick(result, RESULT_FIELDS) for result in original.get('environment_results', [])]
        for index, result in enumerate(decision['environment_results']):
            add_fact(decision, 'tool_result', result, 'result-' + str(index))
        decisions.append(decision); evidence.extend(decision['environment_evidence'])
    return tasks, decisions, evidence


def model_evidence(request, *, identifiers=None):
    """One ordered view of assigned content and environment-confirmed results.

    Raw evidence IDs and contribution identities remain program-owned. Repeated
    views of one contribution within a decision need only one citable result.
    """
    from training.task_rewards import task_decision
    by_task, by_decision = {}, {}
    for item in request['process_evidence']:
        group, key = ((by_task, item['task_id']) if item['task_id'] is not None else
                      (by_decision, item.get('decision_id')))
        group.setdefault(key, []).append(item)

    def outcomes(items, seen):
        results = []
        for item in items:
            content = compact_data(clean(_content(item['fact'])))
            key = (item['contribution_id'], canonical(content))
            if key in seen:
                seen[key]['occurrences'] = seen[key].get('occurrences', 1)+1
                continue
            value = dict(evidence_id=item['evidence_id'], contribution_id=item['contribution_id'],
                         source=item['source'], fact=content)
            results.append(value); seen[key] = value
        return results

    def task_outcome(task, seen):
        contract = task.get('contract')
        if isinstance(contract, str):
            try: contract = json.loads(contract)
            except ValueError: pass
        if isinstance(contract, dict):
            contract = {key: copy.deepcopy(value) for key, value in contract.items()
                        if key not in ('overall_goal', 'budget', 'resources_limit')}
        return dict(content=contract, result=dict(end_reason=task.get('end_reason'),
            condition_state=task.get('condition_assessment', {}).get('state'),
            evidence=outcomes(by_task.get(task['task_id'], []), seen)))

    tasks = {}
    for task in request['tasks']:
        tasks.setdefault(task_decision(task), []).append(task)
    trajectory = []
    for decision in request['thinking_decisions'] or []:
        identifier, seen = decision['decision_id'], {}
        entry = dict(decision_id=identifier)
        if 'game_seconds_before' in decision: entry['at_seconds'] = decision['game_seconds_before']
        assigned = tasks.pop(identifier, [])
        if assigned: entry['tasks'] = [task_outcome(task, seen) for task in assigned]
        actions = []
        for call in decision.get('calls', []):
            arguments = call.get('arguments')
            if isinstance(arguments, str):
                try: arguments = json.loads(arguments)
                except ValueError: pass
            if assigned and call.get('name') == 'switch_mode' and isinstance(arguments, dict) and arguments.get('mode') == 'task':
                continue  # The accepted assignment content is already inline.
            actions.append(dict(name=call.get('name'), arguments=arguments))
        if actions: entry['actions'] = actions
        entry['results'] = outcomes(by_decision.get(identifier, []), seen)
        if decision.get('invalid_reasons'): entry['validation_errors'] = copy.deepcopy(decision['invalid_reasons'])
        trajectory.append(entry)

    result = {key: copy.deepcopy(request[key]) for key in (
        'schema_version', 'episode_id', 'goal', 'available_milestones', 'process_pool')}
    result['trajectory'] = trajectory
    # Tasks without a retained assigning decision are context, never a new
    # score owner. Do not discard their observed outcomes from the collection.
    if tasks:
        result['background_tasks'] = [task_outcome(task, {}) for group in tasks.values() for task in group]
    result.update(evidence_version=EVIDENCE_VERSION, coordinates=copy.deepcopy(request.get('coordinates', dict(version='unrecorded', interpretation='Use the source rollout contract; do not infer the current coordinate version'))),
        map_legend={'.': 'air', '土': 'soil', '木': 'wood', '石': 'stone', '矿': 'ore',
                    '叶': 'leaves', '水': 'water', '熔': 'lava', '火': 'fire', '?': 'unexpressed or unloaded'},
        map_limits='Categories are not exact block IDs, traversability, safety or harvestability; ? is not air.')
    result = compact_data(result)
    _share_observation_sections(result)
    identifiers = identifiers if identifiers is not None else ModelIdentifiers()
    for entry in result['trajectory']: identifiers.data(dict(decision_id=entry['decision_id']))
    return identifiers.data(result)


def _share_observation_sections(result):
    """Inline large repeated sections once; later uses point to that occurrence."""
    fields = {'local_map', 'nearby_entities', 'nearby_blocks', 'inventory_items'}
    counts = Counter()

    def count_sections(value):
        if isinstance(value, list):
            for item in value: count_sections(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key in fields and isinstance(item, (dict, list)):
                    encoded = canonical(item)
                    if len(encoded) >= 256:
                        counts[encoded] += 1
                else:
                    count_sections(item)

    count_sections(result)
    shared = {}

    def rewrite(value):
        if isinstance(value, list): return [rewrite(item) for item in value]
        if not isinstance(value, dict): return value
        result = {}
        for key, item in value.items():
            encoded = canonical(item) if key in fields and isinstance(item, (dict, list)) else None
            if encoded is not None and counts[encoded] > 1:
                if encoded in shared:
                    result[key] = dict(same_as=shared[encoded])
                else:
                    shared[encoded] = 's'+str(len(shared)+1)
                    result[key] = dict(section_id=shared[encoded], value=rewrite(item))
            else:
                result[key] = rewrite(item)
        return result

    rewritten = rewrite(result)
    result.clear(); result.update(rewritten)
