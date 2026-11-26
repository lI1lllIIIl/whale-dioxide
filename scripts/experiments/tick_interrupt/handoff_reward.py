"""Settle positive combat rewards once per episode, on a voluntary handoff."""


def observed_safe_handoff(handoff, dead):
    if handoff is None or dead or handoff['damage']:
        return False
    # Legacy collector receipts were finalized only on death or after 30 s wall time.
    return 'elapsed_ms' not in handoff or handoff['elapsed_ms'] >= 30_000


def successful_handoff(handoff, dead, assigned, kills):
    return (observed_safe_handoff(handoff, dead) and handoff['unfinished'] == 0
            and kills == assigned)


DEFAULT_HANDOFF_REWARD = dict(clock='entry', half_life_ticks=100, safe_bonus=1.0)


class HandoffRewards:
    """One account for the entire takeover, including all sampling segments."""

    def __init__(self, completion_start=None):
        self.accrued = 0.0
        self.kills = 0
        self.last_kill_tick = 0
        self.completion_start = completion_start

    def record(self, step):
        components = step['reward_components']
        earned = {key: components[key] for key in ('monster_damage', 'kill', 'fast_kill') if key in components}
        step['accrued_combat_rewards'] = earned
        self.accrued += sum(earned.values())
        for key in earned:
            components[key] = 0.0
        step['reward'] = sum(components.values())
        self.observe_kills(step['tick'], step['target_kills'])

    def observe_kills(self, tick, count):
        if count:
            self.kills += count
            self.last_kill_tick = tick

    def start_tick(self, assigned):
        if self.completion_start is None:
            return 0
        return max(self.completion_start, self.last_kill_tick) if assigned and assigned == self.kills else self.completion_start

    def critic_features(self, tick, half_life_ticks, assigned=0):
        # Compute before dispatch: this frame's damage/kill belongs to the next state.
        elapsed = 0 if self.completion_start is not None and self.kills < assigned else max(0, tick - self.start_tick(assigned))
        decay = 2 ** (-elapsed / half_life_ticks)
        return (decay, decay * self.accrued)

    def settle(self, last, final, *, start_tick, half_life_ticks, safe_bonus):
        handoff = final.get('handoff')
        delay = None
        payout = 0.0
        if handoff is not None:
            assert last['action'] == '<交回>' and not last['forced']
            delay = max(0, last['tick'] - start_tick)
            if successful_handoff(handoff, final['dead'], last['assigned_targets'], self.kills):
                payout = (self.accrued + safe_bonus) * 2 ** (-delay / half_life_ticks)
            last['reward_components']['handoff_payout'] = payout
            last['reward'] = sum(last['reward_components'].values())
        return dict(accrued=self.accrued, delay_ticks=delay, payout=payout)


def settle_handoff_reward(steps, final, *, start_tick, half_life_ticks, safe_bonus=0.0):
    rewards = HandoffRewards()
    for step in steps:
        rewards.record(step)
    return rewards.settle(steps[-1], final, start_tick=start_tick, half_life_ticks=half_life_ticks,
                          safe_bonus=safe_bonus)
