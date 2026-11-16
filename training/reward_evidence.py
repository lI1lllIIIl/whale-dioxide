"""Deterministic RM evidence projection; training samples remain in raw artifacts."""
import copy
import hashlib
import json
from collections import Counter

from harness.context import clean
from harness.presentation import compact_data


EVIDENCE_VERSION = 'thinking-environment-evidence-v3'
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


def model_evidence(request):
    """Store identical fact content once; retain every occurrence and its owner.

    Maps stay attached to their absolute origin/dimension. Display precision and
    entity grouping match live model observations. Raw credit identities and
    every occurrence/owner remain in the request used by program accounting.
    """
    facts = {}

    def reference(value):
        if value is None: return None
        timing = compact_data(pick(value, TIME_FIELDS))
        content = compact_data(clean(_content(value)))
        identifier = 'fact-' + hashlib.sha256(canonical(content).encode()).hexdigest()
        facts.setdefault(identifier, copy.deepcopy(content))
        return dict(fact_id=identifier, **({'timing': timing} if timing else {}))

    result = {key: copy.deepcopy(request[key]) for key in (
        'schema_version', 'episode_id', 'goal', 'milestone_rewards', 'available_milestones', 'process_pool')}
    for name in ('tasks', 'thinking_decisions'):
        result[name] = copy.deepcopy(request[name])
        for owner in result[name]:
            for field in ('initial_observation', 'final_observation', 'observation_before', 'observation_after'):
                if field in owner: owner[field] = reference(owner[field])
            owner['environment_results'] = [reference(value) for value in owner.get('environment_results', [])]
            owner['environment_evidence'] = [item['evidence_id'] for item in owner['environment_evidence']]
    result['process_evidence'] = []
    for original in request['process_evidence']:
        item = copy.deepcopy(original); item['fact'] = reference(item['fact'])
        result['process_evidence'].append(item)
    result['raw_progress_events'] = [reference(value) for value in request['raw_progress_events']]
    result.update(evidence_version=EVIDENCE_VERSION, coordinates=copy.deepcopy(request.get('coordinates', dict(version='unrecorded', interpretation='Use the source rollout contract; do not infer the current coordinate version'))), facts=facts,
        map_legend={'.': 'air', '土': 'soil', '木': 'wood', '石': 'stone', '矿': 'ore',
                    '叶': 'leaves', '水': 'water', '熔': 'lava', '火': 'fire', '?': 'unexpressed or unloaded'},
        map_limits='Categories are not exact block IDs, traversability, safety or harvestability; ? is not air.')
    result = compact_data(result)
    _share_observation_sections(result['facts'])
    return result


def _share_observation_sections(facts):
    """Store repeated large maps/entity summaries once, keeping each snapshot."""
    fields = {'local_map', 'nearby_entities', 'nearby_blocks', 'inventory_items'}
    counts, contents = Counter(), {}

    def count_sections(value):
        if isinstance(value, list):
            for item in value: count_sections(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key in fields and isinstance(item, (dict, list)):
                    encoded = canonical(item)
                    if len(encoded) >= 256:
                        counts[encoded] += 1; contents[encoded] = item
                else:
                    count_sections(item)

    # Traverse each unique fact, not its multiple owner references.
    for value in list(facts.values()): count_sections(value)
    shared = {encoded: 'fact-'+hashlib.sha256(encoded.encode()).hexdigest()
              for encoded, count in counts.items() if count > 1}

    def rewrite(value):
        if isinstance(value, list): return [rewrite(item) for item in value]
        if not isinstance(value, dict): return value
        result = {}
        for key, item in value.items():
            encoded = canonical(item) if key in fields and isinstance(item, (dict, list)) else None
            result[key] = dict(fact_id=shared[encoded]) if encoded in shared else rewrite(item)
        return result

    for identifier in list(facts): facts[identifier] = rewrite(facts[identifier])
    for encoded, identifier in shared.items(): facts.setdefault(identifier, contents[encoded])
