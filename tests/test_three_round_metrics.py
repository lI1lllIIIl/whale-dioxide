"""Offline exports retain unknown data and separate limits from model errors."""
import unittest

from scripts.experiments.rl_three_round_metrics import export, percentile


class MetricsTests(unittest.TestCase):
    def test_empty_measurements_are_null_and_failed_evaluation_does_not_erase_training(self):
        world=dict(index=0,seed=7,status='collected',final_progress=dict(deaths=2,completed=[]),
            raw_thinking_steps=3,retained_steps=2,tasks=[],generations=[],model_errors=[],tools=[],
            reward_summary=dict(total=-.1),scorer=dict(status='scored'),final_observation=dict(inventory={}))
        result=export(dict(rounds=[dict(round=1,behavior_version=0,collect_status='completed',
            update=dict(status='completed',policy_version_final=8),worlds=[world])],
            finish=dict(training_exit_code=0,training_status='completed',evaluation_exit_code=1,evaluation_status=None)))
        self.assertEqual(result['evaluation']['status'],'failed')
        self.assertEqual(result['rounds'][0]['states']['update'],'completed')
        self.assertIsNone(result['worlds'][0]['cumulative_obtained'])
        self.assertEqual(result['worlds'][0]['final_holdings'],{})
        self.assertIsNone(result['worlds'][0]['roles']['task']['generation_seconds_p95'])
        self.assertEqual(result['worlds'][0]['task_budget_deadline_rate'],dict(numerator=0,denominator=0,value=None))
        self.assertIsNone(result['worlds'][0]['scoring_input_tokens'])
        self.assertEqual(percentile([1,3],.95),2.9)


if __name__=='__main__':unittest.main()
