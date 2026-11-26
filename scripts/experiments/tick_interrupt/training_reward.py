"""The R5 reward ablation keeps R4 observations, targets, action scope and encounter deck."""
from math import dist, floor

from harness.hybrid_skills import HUNT_MEAT
from training.interrupt_scenarios import MOBS

VARIANT = 'pure_hunt_survival_zero_v1'
REWARD_SCHEMA = 'target_loot_abandonment_pure_hunt_zero_v1'


def stamp_variant(variant):
    if variant is None:
        return {}
    if variant != VARIANT:
        raise ValueError(f'Unknown reward variant {variant}')
    return dict(reward_variant=variant, reward_schema=REWARD_SCHEMA)


def stored_variant(saved):
    variant = saved.get('reward_variant')
    if variant is None:
        if saved.get('reward_schema') == REWARD_SCHEMA:
            raise ValueError('R5 reward schema missing its variant')
    elif any(saved.get(key) != value for key, value in stamp_variant(variant).items()):
        raise ValueError('Inconsistent reward variant and schema')
    return variant


def reward_fields(protocol, variant):
    from .retrain_data import version_fields
    if variant is not None and protocol not in ('survival_food_v3', 'survival_food_v4'):
        raise ValueError('The pure-hunt comparison uses the frozen V3/V4 encounters')
    return {**version_fields(protocol), **stamp_variant(variant)}


def is_pure_hunt(objective, mob_types):
    if objective != 'hunt_animal':
        return False
    if not isinstance(mob_types, (list, tuple)) or not mob_types:
        raise ValueError('Need the actual opening encounter species to identify pure hunting')
    return not any(mob in MOBS for mob in mob_types)


def relabel_outcome(outcome, objective, mob_types, variant):
    if variant is None:
        return outcome
    stamp_variant(variant)
    pure = is_pure_hunt(objective, mob_types)
    if not outcome['survived'] or not pure:
        return dict(outcome)
    return dict(outcome, survival_reward=0., reward=outcome['reward'] - outcome['survival_reward'])


def verify_reward_trace(row, frame, index, variant):
    """Check discounted-return inputs against the game's settled terminal reward."""
    if stored_variant(frame) != variant or frame['tick'] != index:
        raise ValueError('Different reward version or game tick in PPO trajectory')
    if index + 1 < row['ticks']:
        if frame['reward'] != 0.:
            raise ValueError('Unexpected nonterminal reward in fixed-window PPO')
        return
    outcome = row['survival_food_outcome']
    settled = relabel_outcome(outcome, row['objective'], row['mob_types'], variant)
    components = dict(survival=outcome['survival_reward'],
                      hostile_kill=outcome.get('hostile_kill_reward', outcome['hostile_kills']),
                      food_obtained=int(outcome['food_success']))
    if 'abandoned_target_loot_penalty' in outcome:
        components['abandoned_target_loot_penalty'] = outcome['abandoned_target_loot_penalty']
    if 'unfinished_hostile_penalty' in outcome:
        components['unfinished_hostile_penalty'] = outcome['unfinished_hostile_penalty']
    if 'animal_kill_reward' in outcome:
        components['animal_kill_reward'] = outcome['animal_kill_reward']
    if (settled != outcome or frame['reward_components'] != components
            or frame['reward'] != sum(components.values()) or row['reward'] != frame['reward']
            or outcome['reward'] != frame['reward']):
        raise ValueError('PPO terminal reward disagrees with game settlement')


class TargetLootApproach:
    """Credit new ground covered toward tracked prey meat, up to a per-episode cap."""

    PER_BLOCK = 0.04
    EPISODE_CAP = 0.20
    SCHEMA = 'target_meat_approach_v1'

    def __init__(self, requested_types):
        self.requested_meat = {item for animal in requested_types for item in HUNT_MEAT[animal]}
        self.previous_position = None
        self.best_distance = float('inf')
        self.total = 0.0

    def credit_previous_action(self, observation, steps):
        food = observation['survival_food']
        picked = food.get('target_picked') or {}
        position = tuple(observation['position'][axis] for axis in 'xyz')
        loot = [
            (floor(position[0]) + drop['dx'] + .5,
             floor(position[1]) + drop['dy'],
             floor(position[2]) + drop['dz'] + .5)
            for drop in food['food_drops']
            if drop.get('target_source') is True and drop['name'] in self.requested_meat
        ]
        if not loot or any(picked.get(name, 0) > 0 for name in self.requested_meat):
            self.previous_position = None
            return
        nearest = min(loot, key=lambda location: dist(position, location))
        distance = dist(position, nearest)
        if self.previous_position is not None:
            previous_distance = dist(self.previous_position, nearest)
            progress = min(previous_distance, self.best_distance) - distance
            reward = min(self.EPISODE_CAP - self.total, self.PER_BLOCK * max(0., progress))
            if reward > 0:
                steps[-1]['reward'] += reward
                steps[-1]['target_loot_approach_reward'] = reward
                self.total += reward
        self.best_distance = min(self.best_distance, distance)
        self.previous_position = position
