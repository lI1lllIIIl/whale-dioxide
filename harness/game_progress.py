"""Rollout reward from standard advancement, inventory and event responses."""
import copy
import math
import time
from .game_tools import point

ADVANCEMENT_MODE = 'minecraft_advancements'
ADVANCEMENT_REWARD = 1.
# Stable public milestone names used by saved worlds and the dragon goal.
ADVANCEMENT_ALIASES = {
    'minecraft:story/root': 'crafting_table', 'minecraft:story/mine_stone': 'cobblestone',
    'minecraft:story/upgrade_tools': 'stone_pickaxe', 'minecraft:story/iron_tools': 'iron_pickaxe',
    'minecraft:story/obtain_armor': 'iron_armor', 'minecraft:story/shiny_gear': 'diamond_armor',
    'minecraft:nether/root': 'enter_nether', 'minecraft:nether/find_fortress': 'find_fortress',
    'minecraft:nether/obtain_blaze_rod': 'blaze_rod', 'minecraft:story/follow_ender_eye': 'find_stronghold',
    'minecraft:end/kill_dragon': 'kill_dragon',
}
PEARL_REWARD = 5.


def is_game_advancement(identifier):
    return identifier.startswith('minecraft:') and not identifier.startswith('minecraft:recipes/')


def reward_settings(value=None):
    value = {} if value is None else value
    if not isinstance(value, dict) or not set(value) <= {'milestone_rewards', 'pearl_reward', 'advancement_reward'}:
        raise ValueError('Invalid progress reward settings')
    if 'advancement_reward' in value and value['advancement_reward'] != ADVANCEMENT_REWARD:
        raise ValueError('Every non-recipe Minecraft advancement awards one point')
    defaults = dict.fromkeys(ADVANCEMENT_ALIASES.values(), ADVANCEMENT_REWARD)
    rewards = value.get('milestone_rewards', defaults)
    if not isinstance(rewards, dict) or set(rewards) != set(defaults):
        raise ValueError('Configure exactly the supported milestone reward IDs')
    pearl = value.get('pearl_reward', PEARL_REWARD)
    if any(type(reward) not in (int, float) or not math.isfinite(reward) or reward <= 0
           for reward in [*rewards.values(), pearl]):
        raise ValueError('Progress rewards must be finite and positive')
    # Older resolved configs contain individual weights. Rescoring uses today's unit reward.
    return dict(advancement_reward=ADVANCEMENT_REWARD, milestone_rewards=defaults, pearl_reward=pearl)


STRATEGIC_VALUE = {
    'blaze_rod': .04, 'blaze_powder': .02, 'ender_pearl': .015, 'ender_eye': .04,
    'diamond': .01, 'diamond_pickaxe': .05, 'iron_pickaxe': .02, 'diamond_helmet': .03,
    'diamond_chestplate': .05, 'diamond_leggings': .04, 'diamond_boots': .03, 'iron_helmet': .01,
    'iron_chestplate': .02, 'iron_leggings': .015, 'iron_boots': .01, 'shield': .015,
    'obsidian': .005, 'flint_and_steel': .01,
}


class GameProgress:
    def __init__(self, rewards=None):
        self.reward_config = reward_settings(rewards)
        self.cursor = 0
        self.started = time.time() * 1000
        self.credited = {}
        self.total = 0
        self.deaths = 0
        self.pending = None
        self.last_inventory = {}
        self.dimension = None
        self.paused_at = None
        self.actual_advancements = None
        self.advancements_ready = False

    def pause(self):
        if self.paused_at is None: self.paused_at = time.time()*1000

    def resume(self):
        if self.paused_at is not None:
            if self.pending: self.pending['deadline'] += time.time()*1000-self.paused_at
            self.paused_at = None

    def snapshot(self):
        return copy.deepcopy(self.__dict__)

    @classmethod
    def restore(cls, value):
        tracker = cls()
        if not isinstance(value, dict):
            raise ValueError('Incompatible game progress snapshot')
        value = copy.deepcopy(value)
        # Old continuations have no unfiltered history: retain unknown until a ready read.
        value.setdefault('actual_advancements', None)
        value.setdefault('advancements_ready', False)
        if not isinstance(value, dict) or set(value) != set(tracker.__dict__):
            raise ValueError('Incompatible game progress snapshot')
        value['reward_config'] = reward_settings(value['reward_config'])
        for identifier in value['actual_advancements'] or []:
            if is_game_advancement(identifier):
                value['credited'].setdefault(ADVANCEMENT_ALIASES.get(identifier, identifier), None)
        tracker.__dict__.update(copy.deepcopy(value))
        return tracker

    def update(self, status, inventory, events, advancements, *, baseline=False, finalize=False, advancements_ready=True):
        changes = []
        self.advancements_ready = advancements_ready
        if advancements_ready:
            self.actual_advancements = sorted(set(self.actual_advancements or []) | {
                a['id'] for a in advancements if isinstance(a.get('id'), str) and
                a.get('status', 'completed') == 'completed'})
        now = self.paused_at if self.paused_at is not None else time.time()*1000

        def credit(item, reward, source, **extra):
            if item in self.credited:
                return
            self.credited[item] = None
            if not baseline:
                changes.append(dict(kind='milestone', source=source, id=item, weight=reward, **extra))

        def settle(reason):
            if self.pending:
                p = self.pending
                lost = {item: count - p['recovered'].get(item, 0) for item, count in p['before'].items()
                        if count > p['recovered'].get(item, 0)}
                loss = min(.25, sum(STRATEGIC_VALUE[item] * count for item, count in lost.items()))
                if loss:
                    changes.append(dict(kind='death', component='unrecovered_items', death=self.deaths,
                                        reason=reason, reward=-loss, lost=lost, death_dimension=p['dimension'],
                                        death_position=p['position'], estimated=True))
                self.pending = None

        for event in events:
            if baseline:
                continue
            if event['type'] == 'death':
                settle('next_death')
                self.deaths += 1
                changes.append(dict(kind='death', component='base', death=self.deaths, reward=-.05,
                                    occurred_at_unix_ms=event.get('t'), event_seq=event.get('seq'),
                                    **({'occurred_local_time_bounds_ms':copy.deepcopy(event['_local_time_bounds_ms'])}
                                       if '_local_time_bounds_ms' in event else {})))
                self.pending = dict(deadline=event['t'] + 300_000, dimension=event.get('dimension') or self.dimension,
                                    position=point(event['pos']), recovered={}, before={
                                        item: self.last_inventory[item] for item in STRATEGIC_VALUE if item in self.last_inventory
                                    })
                self.last_inventory = {}
            if event['type'] == 'pickup':
                if event['item'] == 'ender_pearl':
                    credit('ender_pearl', self.reward_config['pearl_reward'], 'pickup')
                if self.pending and event['t'] <= self.pending['deadline']:
                    item = event['item']
                    previous = self.pending['recovered'].get(item, 0)
                    self.pending['recovered'][item] = min(self.pending['before'].get(item, 0), previous + event['count'])

        for advancement in advancements:
            identifier = advancement['id']
            if advancement.get('status', 'completed') != 'completed' or not is_game_advancement(identifier):
                continue
            item = ADVANCEMENT_ALIASES.get(identifier, identifier)
            completed = advancement.get('completed_at')
            if isinstance(completed, (int, float)) and completed < self.started:
                self.credited.setdefault(item, None)
            else:
                credit(item, ADVANCEMENT_REWARD, 'advancement', advancement=identifier)
        if inventory.get('ender_pearl', 0):
            credit('ender_pearl', self.reward_config['pearl_reward'], 'inventory')
        if status.get('alive'):
            self.last_inventory = inventory
            self.dimension = status['dimension']
        if finalize:
            settle('rollout_end')
        elif self.pending and now >= self.pending['deadline']:
            settle('recovery_budget')
        recovery = None
        if self.pending:
            recovery = dict(death=self.deaths, dimension=self.pending['dimension'], position=self.pending['position'],
                            seconds_remaining=max(0, (self.pending['deadline'] - now) / 1000))
        reward = sum(change.get('reward', change.get('weight', 0)) for change in changes)
        self.total += reward
        return dict(reward=reward, total_reward=self.total, deaths=self.deaths, completed=list(self.credited),
                    events=changes, recovery=recovery, reward_config=copy.deepcopy(self.reward_config),
                    actual_progress=dict(completed_advancements=copy.deepcopy(self.actual_advancements),
                                         ready=self.advancements_ready))
