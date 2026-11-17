"""State-only projection at accepted Thinking boundaries; raw logs stay local."""
import copy
import json

from harness.context import clean
from harness.presentation import compact_data

EVIDENCE_VERSION = 'thinking-boundary-states-v2'
OBSERVATION_FIELDS = tuple(('username pos position yaw pitch dimension gamemode health food saturation '
    'xp_level xp_progress oxygen held offhand time_of_day is_day on_ground in_water in_lava alive ready '
    'busy armor_points effects on_fire is_sleeping in_vehicle submerged sneaking blocking using_item '
    'raining thundering biome nearest_hostile last_death connected inventory equipment '
    'inventory_items empty_slots held_item offhand_item local_map entity_scan nearby_entities nearby_blocks '
    '_coordinate_frame _coordinate_dimension').split())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def boundary_progress(value):
    """Only cumulative facts from this boundary, never events or reward internals."""
    value = value if isinstance(value, dict) else {}
    actual = value.get('actual_progress')
    actual = actual if isinstance(actual, dict) else {}
    ready = actual.get('ready')
    return dict(deaths=copy.deepcopy(value.get('deaths')),
        completed_milestones=copy.deepcopy(value.get('completed')),
        completed_advancements=copy.deepcopy(actual.get('completed_advancements')) if ready is True else None,
        advancements_ready=ready)


def recorded_progress(step):
    if 'boundary_progress' in step:
        return step['boundary_progress']
    # Historical samples may have the cumulative facts on the SAME request.
    # Never use later requests, final progress, or reconstructed event totals.
    for message in reversed(step.get('messages', [])):
        if message.get('role') != 'user': continue
        try: value = json.loads(message.get('content') or '')
        except (ValueError, TypeError): continue
        if isinstance(value, dict) and value.get('kind') == 'observation':
            return boundary_progress(value.get('global_progress'))
    return boundary_progress(None)


def boundary_state(observation, seconds, progress):
    observed = isinstance(observation, dict)
    state = {key: copy.deepcopy(observation.get(key)) if observed else None for key in OBSERVATION_FIELDS}
    # Missing scan metadata is unknown; the existing compressor can use the recorded position.
    if not isinstance(state.get('entity_scan'), dict): state.pop('entity_scan', None)
    # clean applies the existing entity projection, not a new text summary.
    if not isinstance(state.get('position'), dict) and isinstance(state.get('nearby_entities'), list):
        entities = state.pop('nearby_entities')
        state = clean(state)
        state['nearby_entities'] = clean(entities)
    else:
        state = clean(state)
    def without_wall_clock(value):
        if isinstance(value,dict):
            return {key:without_wall_clock(item) for key,item in value.items()
                    if key not in {'observed_at','started_at','ended_at','elapsed_ms','t','seq','call_id','tick'}}
        if isinstance(value,list): return [without_wall_clock(item) for item in value]
        return value
    state = without_wall_clock(state)
    state.update(observation_status='recorded' if observed else 'unknown', game_seconds=seconds,
                 **copy.deepcopy(progress or boundary_progress(None)))
    return compact_data(state)


def episode_states(episode):
    states = [boundary_state(step.get('observation_before'), step.get('game_seconds_before'),
                             recorded_progress(step)) for step in episode['steps']]
    states.append(boundary_state(episode.get('final_observation'), episode.get('game_seconds'),
                                 episode.get('final_boundary_progress')))
    return states


def model_evidence(request):
    """The complete API input allowlist. IDs and costs remain program-owned."""
    return copy.deepcopy({key: request[key] for key in
        ('goal', 'available_milestones', 'process_pool', 'states', 'intervals')})
