"""Seeded evaluation cases and evidence-only interrupt scoring; no model loading."""
from collections import Counter
import math
import random


WEIGHTS = dict(death=-1.0, health_loss=-0.05, monster_kill=0.2, failed_escape=-0.2)
REWARD_VERSION = 'interrupt-reward-v2-first-life'
LOADOUTS = ('empty', 'wooden_sword', 'stone_sword', 'iron_sword', 'diamond_sword', 'bow')


def make_cases(seed, count=12):
    if type(seed) is not int or count not in (6, 12):
        raise ValueError('Use an integer seed and a six or twelve case screen')
    rng = random.Random(seed)
    cases = []
    for index, weapon in enumerate(LOADOUTS):
        target = rng.choice(('husk', 'zombie'))
        mobs = rng.randint(1, 2)
        angle = rng.uniform(-math.pi, math.pi)
        positions = [[round(8 * math.cos(angle) + n * 2, 2), 100,
                      round(8 * math.sin(angle) + n * 2, 2)] for n in range(mobs)]
        inventory = {} if weapon == 'empty' else {weapon: 1}
        if weapon == 'bow':
            inventory['arrow'] = 32
        for required in (bool(index % 2), not bool(index % 2)):
            cases.append(dict(id=f'{weapon}-{"required" if required else "optional"}',
                              loadout=weapon, inventory=inventory.copy(), target_type=target,
                              target_count=mobs, required_count=mobs if required else 0,
                              spawn_positions=positions, seed=seed + len(cases)))
    return cases if count == 12 else cases[::2]


def score_case(events, *, exit_ms, end_ms, kills_by_type, target_type, required_count,
               missing_target_penalty, connected=True, event_gap=False, required_kills=None,
               stop_at_first_death=False):
    """Score one episode, including its passive 30 s post-exit observation.

    Kill counts must be deltas of server-owned per-player killed-entity stats.
    A missing damage cause, incomplete observation or disconnect cannot certify
    escape. Deduplicate event sequence IDs; never infer kills from disappearance.
    """
    if not math.isfinite(missing_target_penalty) or missing_target_penalty > 0:
        raise ValueError('Missing-target penalty must be finite and non-positive')
    if type(required_count) is not int or required_count < 0:
        raise ValueError('Required count must be a non-negative integer')
    if any(type(n) is not int or n < 0 for n in kills_by_type.values()):
        raise ValueError('Kill deltas must be non-negative integers')
    unique = {}
    for event in events:
        if event['seq'] in unique and unique[event['seq']] != event:
            raise ValueError('Conflicting event sequence ID')
        unique[event['seq']] = event
    events = list(unique.values())
    if stop_at_first_death:
        events = [e for e in events if e['t']<=end_ms]
        death_seq = min((e['seq'] for e in events if e['type']=='death'), default=None)
        if death_seq is not None:
            events = [e for e in events if e['seq']<=death_seq]
    damage = sum(event['damage'] for event in events if event['type'] == 'hurt')
    if not math.isfinite(damage) or damage < 0:
        raise ValueError('Invalid observed damage')
    deaths = sum(event['type'] == 'death' for event in events)
    followup = [] if exit_ms is None else [event for event in events
        if exit_ms <= event['t'] <= exit_ms + 30_000 and event['type'] == 'hurt']
    attacked = any(event.get('monster_damage') is True for event in followup)
    unknown = any(event.get('monster_damage') is None for event in followup)
    observed = (exit_ms is not None and end_ms >= exit_ms + 30_000 and connected
                and not event_gap and not deaths
                and not any(event['type'] in ('disconnected', 'kicked') for event in events))
    escaped = False if attacked else True if observed and not unknown else None
    quotas = {target_type:required_count} if required_kills is None else dict(required_kills)
    if any(not isinstance(mob, str) or type(n) is not int or n < (0 if required_kills is None else 1)
           for mob,n in quotas.items()):
        raise ValueError('Invalid per-species kill quota')
    missing_by_type = {mob:max(0, n-kills_by_type.get(mob, 0)) for mob,n in quotas.items()}
    missing = sum(missing_by_type.values())
    components = dict(death=deaths * WEIGHTS['death'], health_loss=damage * WEIGHTS['health_loss'],
                      monster_kill=sum(kills_by_type.values()) * WEIGHTS['monster_kill'],
                      failed_escape=WEIGHTS['failed_escape'] if attacked else 0.0,
                      missing_required_targets=missing * missing_target_penalty)
    return dict(reward=sum(components.values()), components=components, deaths=deaths,
                health_lost=damage, kills_by_type=kills_by_type, escaped=escaped,
                escape_window_complete=observed, unknown_followup_damage=unknown,
                required_count=sum(quotas.values()), required_kills=quotas,
                missing_by_type=missing_by_type, missing_required_targets=missing,
                requirement_met=missing == 0,
                success=escaped is True and missing == 0)


def decision_transitions(record):
    """Partition observed reward at actual decision boundaries; no guessed kills.

    Intermediate counters were read before the next model request. Quota
    penalties and the passive exit window belong to the final decision. Initial
    activation-to-first-request damage also belongs to the first decision.
    """
    decisions = record['decisions']
    if not decisions:
        raise ValueError('No model decisions to assign interrupt rewards')
    baseline = record['kill_stats_before']
    previous = dict.fromkeys(record['score']['components'], 0.0)
    previous_counts=dict(baseline)
    transitions = []
    for i, decision in enumerate(decisions):
        last = i == len(decisions)-1
        if last:
            components = record['score']['components']
            end_seq = record['terminal_event_seq']
            end_ms = record['score_end_ms']
        else:
            boundary = decisions[i+1]
            end_seq = boundary['start_event_seq']
            end_ms = boundary['started_ms']
            counters = boundary['kill_stats_at_start']
            if any(counters[mob]<previous_counts[mob] for mob in baseline):
                raise ValueError('Non-monotonic server kill counters')
            previous_counts=dict(counters)
            kills = {mob:counters[mob]-baseline[mob] for mob in baseline}
            if any(n<0 for n in kills.values()):
                raise ValueError('Non-monotonic server kill counters')
            score = score_case([e for e in record['events'] if e['seq']<=end_seq],
                exit_ms=None,end_ms=end_ms,kills_by_type=kills,target_type='',required_count=0,
                required_kills={},missing_target_penalty=-.2,stop_at_first_death=True)
            components = score['components']
        delta = {key:components[key]-previous[key] for key in previous}
        transitions.append(dict(reward=sum(delta.values()),components=delta,
            start_event_seq=decisions[i]['start_event_seq'] if i else record['initial_event_cursor'],
            end_event_seq=end_seq,started_ms=decision['started_ms'],ended_ms=end_ms,
            terminated=last,truncated=False,
            execution_skipped=decision.get('execution_skipped')))
        previous = dict(components)
    if not math.isclose(sum(t['reward'] for t in transitions),record['score']['reward'],abs_tol=1e-8):
        raise ValueError('Decision reward sum differs from episode reward')
    return transitions
