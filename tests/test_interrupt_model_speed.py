import unittest
from types import SimpleNamespace
from unittest.mock import patch
from scripts.experiments.interrupt_model_speed import TokenClock,timing


class SpeedTimingContracts(unittest.TestCase):
    def test_prompt_callback_is_excluded_from_decode_timing(self):
        clock=TokenClock()
        with patch('scripts.experiments.interrupt_model_speed.time.monotonic',side_effect=[11.,11.5,12.]):
            clock.put(SimpleNamespace(numel=lambda:2000))
            for _ in range(3):clock.put(SimpleNamespace(numel=lambda:1))
        result=timing(10.,12.1,clock.times,3)
        self.assertEqual(result['first_token_seconds'],1.)
        self.assertEqual(result['decode_tokens_per_second'],2.)
        self.assertEqual(len(clock.times),3)

    def test_partial_outputs_cannot_be_reported_as_fixed_length(self):
        with self.assertRaises(ValueError):timing(10.,12.,[11.,11.5],128)
        with self.assertRaises(ValueError):timing(10.,12.,[11.,11.],2)


if __name__=='__main__':unittest.main()
