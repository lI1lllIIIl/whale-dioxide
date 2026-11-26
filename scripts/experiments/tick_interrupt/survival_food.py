"""Fixed-window survival and hunting in paired natural Minecraft encounters."""
from collections import Counter
import json
import random

from harness.hybrid_skills import HUNT_MEAT
from training.interrupt_scenarios import MOBS
from .training_reward import relabel_outcome, stamp_variant, stored_variant, is_pure_hunt


PROTOCOL = 'survival_food_v1'
PROTOCOL_V2 = 'survival_food_v2'
PROTOCOL_V3 = 'survival_food_v3'
PROTOCOL_V4 = 'survival_food_v4'
THREE_GEAR_PROTOCOLS = (PROTOCOL_V3, PROTOCOL_V4)
LOOT_PROTOCOLS = (PROTOCOL_V2, PROTOCOL_V3, PROTOCOL_V4)
FIXED_PROTOCOLS = (PROTOCOL, *LOOT_PROTOCOLS)
ABANDON_LOOT_COST = 0.25
ANIMAL_KILL_REWARD = 0.5
DECISION_TICKS_V4 = 4
REWARD_SCHEMA_V2 = 'target_loot_abandonment_v2'
OBJECTIVE_HOSTILE_REWARD_V2 = 'assigned_hostile_penalty_v2'
OBJECTIVE_HOSTILE_REWARD = 'assigned_objective_monotonic_v3'
WINDOW_TICKS = 600
KINDS = ('surface', 'cave', 'structure')


def protocol_decision_ticks(protocol):
    return DECISION_TICKS_V4 if protocol == PROTOCOL_V4 else 1


def loot_target_types(objective, mob_types, requested_types):
    if objective == 'hunt_animal':
        return list(requested_types)
    return [mob for mob in mob_types if mob in MOBS]


def abandoned_target_loot(handoff, *, timeout_snapshot=None):
    """Check source-attributed item counts when control ends."""
    snapshot = handoff['target_loot_at_handoff'] if handoff is not None else timeout_snapshot
    if snapshot is None:
        return False
    deaths, dropped, picked = (snapshot[key] for key in ('target_deaths', 'dropped_units', 'player_picked_units'))
    if (any(type(n) is not int or n < 0 for n in (deaths, dropped, picked))
            or picked > dropped or (dropped and not deaths)):
        raise ValueError(f'Inconsistent target loot ledger: {snapshot}')
    return picked < dropped


def with_objective_hostile_reward(outcome, objective, mode=OBJECTIVE_HOSTILE_REWARD):
    if objective == 'kill_hostile' and 'player_killed_targets' not in outcome:
        raise ValueError('Assigned hostile reward requires target kill attribution')
    credited = outcome['player_killed_targets'] if objective == 'kill_hostile' else 0
    old_credit = outcome.get('hostile_kill_reward', outcome['hostile_kills'])
    result = dict(outcome, hostile_kill_reward=credited, reward=outcome['reward'] + credited - old_credit)
    if mode in (OBJECTIVE_HOSTILE_REWARD_V2, OBJECTIVE_HOSTILE_REWARD) and objective == 'kill_hostile':
        penalty = -float(not outcome['assigned_hostile_success'])
        result['unfinished_hostile_penalty'] = penalty
        result['reward'] += penalty - outcome.get('unfinished_hostile_penalty', 0.)
    if mode == OBJECTIVE_HOSTILE_REWARD and objective == 'hunt_animal':
        killed = outcome.get('player_killed_targets', 0)
        bonus = ANIMAL_KILL_REWARD if outcome['survived'] and killed >= 1 else 0.0
        result['animal_kill_reward'] = bonus
        result['reward'] += bonus - outcome.get('animal_kill_reward', 0.0)
    return result


def score_outcome(objective, requested_types, dead, vanilla_stats, *, protocol=PROTOCOL, abandoned_loot=None, target_loot_final=None, reward_variant=None, mob_types=None, abandoned_at_timeout=None, objective_hostile_reward=False):
    kills = vanilla_stats.get('minecraft:killed', {})
    pickups = vanilla_stats.get('minecraft:picked_up', {})
    hostile_kills = sum(kills.get('minecraft:' + mob, 0) for mob in MOBS)
    animals = [animal for animal in requested_types if animal in HUNT_MEAT]
    animal_kills = sum(kills.get('minecraft:' + animal, 0) for animal in animals)
    meat_picked = sum(pickups.get('minecraft:' + item, 0)
                      for animal in animals for item in HUNT_MEAT[animal])
    food_success = objective == 'hunt_animal' and not dead and any(
        kills.get('minecraft:' + animal, 0) and
        any(pickups.get('minecraft:' + item, 0) for item in HUNT_MEAT[animal])
        for animal in animals)
    survival_reward = -1.0 if dead else 1.0
    result = dict(survived=not dead, survival_reward=survival_reward, hostile_kills=hostile_kills,
                animal_kills=animal_kills, meat_picked=meat_picked, food_success=food_success,
                reward=survival_reward + hostile_kills + int(food_success))
    if protocol in LOOT_PROTOCOLS:
        if type(abandoned_loot) is not bool:
            raise ValueError('V2 requires a verified target-loot handoff outcome')
        penalty = -ABANDON_LOOT_COST if abandoned_loot or abandoned_at_timeout else 0.0
        result.update(abandoned_target_loot_handoffs=int(abandoned_loot), abandoned_target_loot_penalty=penalty)
        if abandoned_at_timeout is not None:
            result['abandoned_target_loot_timeouts'] = int(abandoned_at_timeout)
        if objective == 'hunt_animal':
            if target_loot_final is None:
                if food_success:
                    raise ValueError('V2 successful hunting requires source-attributed meat pickups')
            else:
                # Each hunting encounter designates exactly one animal UUID. The
                # accompanying hostile in a mixed encounter is outside this ledger.
                if len(requested_types) != 1 or requested_types[0] not in HUNT_MEAT:
                    raise ValueError('Expected one assigned V2 prey animal')
                credited = target_loot_final['player_killed_targets']
                if type(credited) is not int or not 0 <= credited <= min(1,animal_kills):
                    raise ValueError('Assigned animal kill differs from vanilla player statistics')
                source_meat = 0
                for meat in HUNT_MEAT[requested_types[0]]:
                    item = 'minecraft:' + meat
                    issued = target_loot_final['dropped_by_item']
                    collected = target_loot_final['player_picked_by_item']
                    count = collected.get(item, collected.get(meat, 0))
                    if not 0 <= count <= min(issued.get(item, issued.get(meat, 0)), pickups.get(item, 0)):
                        raise ValueError('Assigned meat pickup differs from source and vanilla player statistics')
                    source_meat += count
                result['player_killed_targets'] = credited
                result['target_meat_picked'] = source_meat
                result['food_success'] = not dead and credited == 1 and source_meat > 0
                result['reward'] += int(result['food_success']) - int(food_success)
        if objective == 'kill_hostile':
            player_killed_targets = target_loot_final['player_killed_targets'] if target_loot_final else None
            if (not requested_types or not all(m in MOBS for m in requested_types)
                    or type(player_killed_targets) is not int
                    or not 0 <= player_killed_targets <= len(requested_types)
                    or player_killed_targets > sum(kills.get('minecraft:' + mob, 0) for mob in set(requested_types))):
                raise ValueError('Target kill attribution is inconsistent with the requested monsters or vanilla statistics')
            result['assigned_hostile_success'] = player_killed_targets == len(requested_types)
            result['player_killed_targets'] = player_killed_targets
        result['reward'] += penalty
    elif protocol != PROTOCOL:
        raise ValueError(f'Unknown reward protocol {protocol}')
    if objective_hostile_reward:
        result = with_objective_hostile_reward(result, objective, objective_hostile_reward)
    return relabel_outcome(result, objective, mob_types, reward_variant)


def finalize_window(game, stats, case, vanilla_stats, opening):
    """Settle from the saved player statistics after the dedicated world has stopped."""
    from training.interrupt_metrics import atomic_json

    expected_armor = ['iron_' + item for item in ('helmet', 'chestplate', 'leggings', 'boots')]
    if not case['loadout']['armored']:
        expected_armor = [None] * 4
    if opening['survival_food']['armor'] != expected_armor:
        raise RuntimeError(f"Opening armor differs from planned loadout in {game}")
    if bool(opening['equipment']['best_sword']) != bool(case['loadout']['swords']):
        raise RuntimeError(f"Opening sword differs from planned loadout in {game}")
    if vanilla_stats.get('minecraft:custom', {}).get('minecraft:deaths', 0) != int(stats['dead']):
        raise RuntimeError(f"Encounter death differs from the vanilla player statistics in {game}")
    last_tick = stats['ticks'] - 1
    trajectory = game / 'trajectory.jsonl'
    protocol = case.get('protocol', PROTOCOL)
    variant = stored_variant(case)
    version = stamp_variant(variant)
    objective_hostile_reward = case.get('objective_hostile_reward', False)
    temporary = game / 'settled-trajectory.tmp'
    outcome = None
    with trajectory.open() as source, temporary.open('w') as target:
        for line in source:
            frame = json.loads(line)
            frame.update(reward_components={}, reward=0.0, **version)
            if frame['tick'] == last_tick:
                abandoned = abandoned_at_timeout = None
                if protocol in LOOT_PROTOCOLS:
                    handoff = stats['handoff']
                    if handoff is not None and (frame['forced'] or frame['dispatch'] != 'handoff'
                                                or frame['action'] != '<交回>'):
                        raise ValueError(f'Handoff ledger does not match an accepted action in {game}')
                    abandoned = abandoned_target_loot(handoff)
                    if 'target_loot_at_timeout' in stats:
                        abandoned_at_timeout = abandoned_target_loot(None, timeout_snapshot=stats['target_loot_at_timeout'])
                outcome = score_outcome(case['objective'], case['requested_types'], stats['dead'], vanilla_stats,
                                        protocol=protocol, abandoned_loot=abandoned, reward_variant=variant,
                                        abandoned_at_timeout=abandoned_at_timeout,
                                        objective_hostile_reward=objective_hostile_reward,
                                        mob_types=case.get('mob_types'),
                                        target_loot_final=stats['target_loot_final'] if protocol in LOOT_PROTOCOLS else None)
                components = dict(survival=outcome['survival_reward'],
                                  hostile_kill=outcome.get('hostile_kill_reward', outcome['hostile_kills']),
                                  food_obtained=int(outcome['food_success']))
                if protocol in LOOT_PROTOCOLS:
                    components['abandoned_target_loot_penalty'] = outcome['abandoned_target_loot_penalty']
                if 'unfinished_hostile_penalty' in outcome:
                    components['unfinished_hostile_penalty'] = outcome['unfinished_hostile_penalty']
                if 'animal_kill_reward' in outcome:
                    components['animal_kill_reward'] = outcome['animal_kill_reward']
                frame.update(reward_components=components, reward=outcome['reward'])
            target.write(json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n')
    if outcome is None:
        raise ValueError(f'Missing final trajectory frame in {game}')
    temporary.replace(trajectory)
    stats.update(version)
    stats.update(reward=outcome['reward'], food_cost=0.0, fast_kill_reward=0.0, survival_food_outcome=outcome)
    atomic_json(game/'summary.json', stats)


def v2_evaluation_sites(sites):
    """Choose eight new physical openings, excluding both original validation and test decks."""
    reserved = {case['site'] for split in ('validation', 'test') for case in make_cases(sites, split)}
    # Only two unused cave openings remain in the original survey.
    terrains = {'validation': ('surface', 'cave', 'structure', 'surface'),
                'test': ('structure', 'surface', 'cave', 'structure')}
    selected = {}
    for split, kinds in terrains.items():
        for i, kind in enumerate(kinds):
            places = sorted((s for s in sites if s['split'] == 'eval' and s['kind'] == kind
                             and s['id'] not in reserved and len(s['mobs']) >= (2 if i == 3 else 1)),
                            key=lambda s:s['id'])
            if not places:
                raise ValueError(f'No unused {kind} opening for V2 {split} case {i}')
            site = places[0]
            reserved.add(site['id'])
            selected[split, i] = site
    return selected


def make_v4_training_cases(sites, round_id):
    """Assign every training episode its own site, task, equipment and seed."""
    rng = random.Random(7210000 + 32 * round_id)
    animals = ('chicken', 'pig', 'cow', 'sheep')
    ordinary = ('zombie', 'skeleton', 'spider', 'husk')
    gear = ((False, False), (True, False), (True, True))
    specifications = []
    for group in range(2):
        species = [animals[(round_id + 2 * group) % 4]]
        if group:
            species.append(ordinary[(round_id + 1) % 4])
        village = bool(group) != bool(round_id % 2 == 0)
        for sword, armor in gear:
            specifications.append(('hunt_animal', species, species[:1], sword, armor,
                                   'village' if village else 'surface'))
    for species in ([ordinary[round_id % 4]], ['creeper']):
        for sword, armor in gear:
            specifications.append(('survive', species, [], sword, armor, None))
    for group in range(2):
        species = [ordinary[(round_id + group) % 4]]
        for armor in (False, True):
            specifications.append(('kill_hostile', species, species, True, armor, None))
    available = [site for site in sites if site['split'] == 'train']
    rng.shuffle(available)
    cases = []
    for i, (goal, species, requested, sword, armor, terrain) in enumerate(specifications):
        pool = [site for site in available if len(site['mobs']) >= len(species)
                and (terrain is None or (site['feature'] == 'village_plains'
                     if terrain == 'village' else site['kind'] == 'surface'))]
        if not pool:
            raise ValueError(f'Insufficient distinct training sites for {goal} {terrain}')
        site = pool[0]
        available.remove(site)
        cases.append(dict(protocol=PROTOCOL_V4, objective=goal, site=site['id'], kind=site['kind'],
                          feature=site['feature'], player=site['player'], mobs=site['mobs'][:len(species)],
                          mob_types=species, requested_types=requested,
                          loot_target_types=loot_target_types(goal, species, requested),
                          loadout=dict(swords=['stone_sword'] if sword else [], armored=armor,
                                       shield=False, bow=False, arrows=0),
                          seed=7210000+32*round_id+i, greedy_collection=False,
                          segment_ticks=WINDOW_TICKS, handoff_min_tick=0,
                          decision_ticks=DECISION_TICKS_V4))
    rng.shuffle(cases)
    return cases


def make_cases(sites, split, round_id=0, *, protocol=PROTOCOL):
    """Use independent V4 training starts and retain archived evaluation decks."""
    if protocol == PROTOCOL_V4 and split == 'train':
        return make_v4_training_cases(sites, round_id)
    if split not in ('train', 'validation', 'test'):
        raise ValueError('Unknown encounter split')
    training = split == 'train'
    phase = round_id if training else int(split == 'test')
    seed = {'train': 7210000, 'validation': 7220000, 'test': 7230000}[split] + 16 * phase
    animals = ('chicken', 'pig', 'cow', 'sheep')
    ordinary = ('zombie', 'skeleton', 'spider', 'husk')
    encounters = [
        ('survive', [ordinary[phase % len(ordinary)]], []),
        ('survive', ['creeper'], []),
        ('hunt_animal', [animals[phase % 4]], [animals[phase % 4]]),
        ('hunt_animal', [animals[(phase + 2) % 4], ordinary[(phase + 1) % 4]],
         [animals[(phase + 2) % 4]]),
    ]
    new_sites = v2_evaluation_sites(sites) if protocol in LOOT_PROTOCOLS and not training else {}
    cases = []
    for i, (objective, species, requested) in enumerate(encounters):
        if new_sites:
            site = new_sites[split, i]
            kind = site['kind']
        else:
            kind = KINDS[(phase + i) % len(KINDS)]
            pool = sorted((s for s in sites if s['kind'] == kind and
                           s['split'] == ('train' if training else 'eval') and len(s['mobs']) >= len(species)),
                          key=lambda s: s['id'])
            if not training:
                pool = pool[int(split == 'test')::2]
            site = pool[(phase * 3 + i) % len(pool)]
        for sword in (False, True):
            for armored in (False, True):
                equipment = dict(swords=['stone_sword'] if sword else [], armored=armored,
                                 shield=False, bow=False, arrows=0)
                cases.append(dict(protocol=protocol, objective=objective, site=site['id'], kind=kind,
                                  feature=site['feature'], player=site['player'], mobs=site['mobs'][:len(species)],
                                  mob_types=species, requested_types=requested, loadout=equipment, seed=seed + i,
                                  greedy_collection=not training, segment_ticks=WINDOW_TICKS, handoff_min_tick=0))
                if protocol in LOOT_PROTOCOLS:
                    cases[-1]['loot_target_types'] = loot_target_types(objective, species, requested)
    if protocol in LOOT_PROTOCOLS:
        # Pair the explicit kill task with the ordinary and creeper survival
        # encounters, preserving equipment, monster, opening and seed.
        for case in cases[:8]:
            cases.append(dict(case, objective='kill_hostile', requested_types=list(case['mob_types'])))
    if protocol in THREE_GEAR_PROTOCOLS:
        cases = [case for case in cases if (case['loadout']['swords']
                 or (not case['loadout']['armored'] and case['objective'] != 'kill_hostile'))]
    if protocol == PROTOCOL_V4:
        cases = [dict(case, decision_ticks=DECISION_TICKS_V4) for case in cases]
    if training:
        random.Random(seed).shuffle(cases)
    return cases


def summarize_outcomes(rows):
    v2 = any(row.get('protocol') in LOOT_PROTOCOLS for row in rows)
    v3 = any(row.get('protocol') in THREE_GEAR_PROTOCOLS for row in rows)
    v4 = any(row.get('protocol') == PROTOCOL_V4 for row in rows)
    variants = {stored_variant(row) for row in rows}
    if len(variants) > 1:
        raise ValueError('Mixed reward variants in the same encounter deck')
    variant = next(iter(variants), None)
    reward_modes = {row.get('objective_hostile_reward', False) for row in rows}
    if len(reward_modes) > 1:
        raise ValueError('Mixed hostile reward modes in the same encounter deck')
    objective_hostile_reward = next(iter(reward_modes), False)
    def group(subset):
        totals = Counter({key: 0 for key in ('accepted', 'deaths', 'survived', 'hostile_encounters',
                          'hostile_survived', 'hostile_kills', 'hunt_encounters', 'food_success', 'animal_kills',
                          'meat_picked', 'creeper_encounters', 'creeper_survived')})
        if v2:
            totals.update(abandoned_target_loot_handoffs=0, abandoned_target_loot_penalty=0.0,
                          assigned_hostile_encounters=0, assigned_hostile_successes=0, target_meat_picked=0)
        if variant or objective_hostile_reward:
            totals['reward_sum'] = 0.
        if variant:
            totals['pure_hunt_survived'] = 0
        totals['scheduled'] = len(subset)
        for row in subset:
            if not row['ticks']:
                continue
            outcome = row['survival_food_outcome']
            if row['reward'] != outcome['reward']:
                raise ValueError(f'Receipt reward disagrees with settlement in {row.get("name")}')
            if variant:
                if outcome != relabel_outcome(outcome, row['objective'], row['mob_types'], variant):
                    raise ValueError(f'R5 receipt reward disagrees with settlement in {row.get("name")}')
                totals['pure_hunt_survived'] += int(outcome['survived'] and is_pure_hunt(row['objective'], row['mob_types']))
            if variant or objective_hostile_reward:
                totals['reward_sum'] += outcome['reward']
            if v2:
                totals['abandoned_target_loot_handoffs'] += outcome['abandoned_target_loot_handoffs']
                if 'abandoned_target_loot_timeouts' in outcome:
                    totals['abandoned_target_loot_timeouts'] += outcome['abandoned_target_loot_timeouts']
                totals['abandoned_target_loot_penalty'] += outcome['abandoned_target_loot_penalty']
                if row['objective'] == 'hunt_animal':
                    totals['target_meat_picked'] += outcome['target_meat_picked']
                if row['objective'] == 'kill_hostile':
                    totals['assigned_hostile_encounters'] += 1
                    totals['assigned_hostile_successes'] += outcome['assigned_hostile_success']
            hostile = any(m in MOBS for m in row['mob_types'])
            creeper = 'creeper' in row['mob_types']
            alive = outcome['survived']
            totals.update(dict(accepted=1, deaths=int(not alive), survived=int(alive), hostile_encounters=int(hostile),
                               hostile_survived=int(hostile and alive), hostile_kills=outcome['hostile_kills'],
                               hunt_encounters=int(row['objective'] == 'hunt_animal'), food_success=int(outcome['food_success']),
                               animal_kills=outcome['animal_kills'], meat_picked=outcome['meat_picked'],
                               creeper_encounters=int(creeper), creeper_survived=int(creeper and alive)))
        if variant or objective_hostile_reward:
            totals['mean_return'] = totals['reward_sum'] / totals['accepted'] if totals['accepted'] else None
        return dict(totals)
    def with_targets(subset):
        metrics = group(subset)
        if v2:
            survival_tasks = [r for r in subset if r['ticks'] and r['objective'] == 'survive']
            objectives = {
                'survive': (sum(r['survival_food_outcome']['survived'] for r in survival_tasks), len(survival_tasks),
                            'Alive at the end of a designated survival encounter'),
                'kill_hostile': (metrics['assigned_hostile_successes'], metrics['assigned_hostile_encounters'],
                                'Player personally killed the assigned hostile target(s)'),
                'hunt_animal': (metrics['food_success'], metrics['hunt_encounters'],
                                'Survived, personally killed the assigned prey, and picked up meat from that prey'),
            }
            metrics['objective_success'] = {
                name: dict(successes=int(wins), encounters=n, rate=wins/n if n else None, definition=definition)
                for name,(wins,n,definition) in objectives.items()}
            rates = [entry['rate'] for entry in metrics['objective_success'].values()]
            metrics['mean_objective_success'] = sum(rates)/len(rates) if None not in rates else None
            metrics['by_assigned_hostile_type'] = {
                key:group([row for row in subset if row['objective'] == 'kill_hostile'
                           and ('creeper' in row['requested_types']) == is_creeper])
                for key,is_creeper in (('ordinary', False), ('creeper', True))}
        return metrics

    result = with_targets(rows)
    result['by_equipment'] = {
        ('sword' if sword else 'empty') + '_' + ('armored' if armor else 'unarmored'):
            with_targets([r for r in rows if bool(r['loadout']['swords']) == sword and r['loadout']['armored'] == armor])
        for sword in (False, True) for armor in (False, True) if not (v3 and not sword and armor)}
    if v4:
        result['protocol'] = PROTOCOL_V4
    elif v3:
        result['protocol'] = PROTOCOL_V3
    result.update(stamp_variant(variant))
    if objective_hostile_reward:
        result['objective_hostile_reward'] = objective_hostile_reward
    return result
