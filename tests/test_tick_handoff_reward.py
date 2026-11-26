import unittest

from scripts.experiments.tick_interrupt.handoff_reward import HandoffRewards, settle_handoff_reward


class HandoffRewardTests(unittest.TestCase):
    def settle(self, handoff, *, dead=False, assigned=1, kills=1):
        steps = [
            dict(tick=12, action='<攻击01>', forced=False, assigned_targets=assigned, target_kills=kills,
                 reward_components=dict(kill=1.0, monster_damage=0.25, fast_kill=0.5, damage=-0.1)),
            dict(tick=610, action='<交回>' if handoff else '<nop>', forced=False,
                 assigned_targets=assigned, target_kills=0, reward_components=dict(food=-0.05)),
        ]
        if handoff:
            steps[-1]['reward_components']['unfinished_targets'] = -float(bool(handoff['unfinished']))
            steps[-1]['reward_components']['handoff_damage'] = -0.2 * handoff['damage']
        result = settle_handoff_reward(steps, dict(handoff=handoff, dead=dead),
                                       start_tick=0, half_life_ticks=100, safe_bonus=1)
        self.assertEqual(steps[0]['reward'], -0.1)
        self.assertEqual(result['accrued'], 1.75)
        return result, steps[-1]['reward']

    def test_success_across_sampling_boundary(self):
        for assigned, kills in [(1, 1), (0, 0)]:
            with self.subTest(assigned=assigned):
                result, last = self.settle(dict(unfinished=0, damage=0, elapsed_ms=30001),
                                           assigned=assigned, kills=kills)
                self.assertEqual(result['delay_ticks'], 610)
                self.assertAlmostEqual(result['payout'], 2.75 * 2 ** -6.1)
                self.assertAlmostEqual(last, result['payout'] - 0.05)

    def test_failure_forfeits_all_positive_rewards_and_preserves_penalties(self):
        for handoff, dead, kills, expected in [
            (None, False, 1, -0.05),  # Safe timeout without a voluntary handoff.
            (None, True, 0, -0.05),
            (dict(unfinished=1, damage=0, elapsed_ms=30001), False, 0, -1.05),
            (dict(unfinished=0, damage=3, elapsed_ms=30001), False, 1, -0.65),
            (dict(unfinished=0, damage=0, elapsed_ms=30001), False, 0, -0.05),
            (dict(unfinished=0, damage=0, elapsed_ms=29999), False, 1, -0.05),
            (dict(unfinished=0, damage=0, elapsed_ms=1200), True, 1, -0.05),
        ]:
            with self.subTest(handoff=handoff, dead=dead, kills=kills):
                result, last = self.settle(handoff, dead=dead, kills=kills)
                self.assertEqual(result['payout'], 0)
                self.assertAlmostEqual(last, expected)

    def test_critic_sees_only_pre_action_earnings(self):
        ledger = HandoffRewards()
        self.assertEqual(ledger.critic_features(0, 100), (1, 0))
        ledger.record(dict(tick=0, target_kills=1, reward_components={'kill':1.0}))
        self.assertEqual(ledger.critic_features(100, 100), (.5, .5))

    def test_completion_clock_starts_after_the_last_assigned_kill(self):
        ledger = HandoffRewards(completion_start=120)
        self.assertEqual(ledger.critic_features(150, 100, assigned=1), (1, 0))
        ledger.record(dict(tick=150, target_kills=1, reward_components={'kill':1.0}))
        self.assertEqual(ledger.start_tick(1), 150)
        self.assertEqual(ledger.critic_features(250, 100, assigned=1), (.5, .5))
