import unittest
from training.interrupt_eval import make_cases, score_case


class InterruptEvaluation(unittest.TestCase):
    def score(self, events=(), **kwargs):
        args = dict(exit_ms=1000, end_ms=31000, kills_by_type={}, target_type='husk',
                    required_count=0, missing_target_penalty=-.2)
        return score_case(list(events), **{**args, **kwargs})

    def test_stratified_cases_are_reproducible_and_pair_the_same_threat(self):
        cases = make_cases(20261110)
        self.assertEqual(cases, make_cases(20261110))
        self.assertEqual(len(cases), 12)
        for a, b in zip(cases[::2], cases[1::2]):
            self.assertEqual(a['spawn_positions'], b['spawn_positions'])
            self.assertEqual(a['inventory'], b['inventory'])
            self.assertNotEqual(bool(a['required_count']), bool(b['required_count']))
        self.assertEqual(sum(bool(c['required_count']) for c in make_cases(20261110, 6)), 3)

    def test_clean_full_window_and_partial_window_are_distinct(self):
        self.assertTrue(self.score()['escaped'])
        self.assertIsNone(self.score(end_ms=30999)['escaped'])
        self.assertIsNone(self.score(exit_ms=None)['escaped'])
        self.assertIsNone(self.score(connected=False)['escaped'])
        self.assertIsNone(self.score(event_gap=True)['escaped'])

    def test_monster_damage_gets_hp_and_one_failed_escape_penalty(self):
        events = [dict(seq=i, t=t, type='hurt', damage=2, monster_damage=True)
                  for i, t in enumerate((1000, 31000))]
        result = self.score(events)
        self.assertFalse(result['escaped'])
        self.assertAlmostEqual(result['reward'], -.4)
        self.assertEqual(self.score(events + events)['reward'], result['reward'])

    def test_unknown_or_unrelated_damage_does_not_invent_a_monster_hit(self):
        event = dict(seq=1, t=1200, type='hurt', damage=2, monster_damage=None)
        self.assertIsNone(self.score([event])['escaped'])
        result = self.score([{**event, 'monster_damage': False}])
        self.assertTrue(result['escaped'])
        self.assertEqual(result['components']['failed_escape'], 0)
        self.assertFalse(self.score([{**event, 'monster_damage': True}], end_ms=1200)['escaped'])

    def test_death_and_late_damage_cannot_be_confused_with_clean_escape(self):
        result = self.score([dict(seq=1, t=1200, type='death')])
        self.assertIsNone(result['escaped'])
        self.assertEqual(result['components']['death'], -1)
        late = dict(seq=1, t=31001, type='hurt', damage=2, monster_damage=True)
        self.assertEqual(self.score([late])['components']['failed_escape'], 0)

    def test_only_matching_server_kills_satisfy_the_required_type_and_count(self):
        result = self.score(required_count=2, kills_by_type={'zombie': 2, 'husk': 1})
        self.assertFalse(result['success'])
        self.assertEqual(result['missing_required_targets'], 1)
        self.assertAlmostEqual(result['reward'], .4)
        self.assertTrue(self.score(required_count=2, kills_by_type={'husk': 2})['success'])


if __name__ == '__main__':
    unittest.main()
