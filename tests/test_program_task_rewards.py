import unittest

from training.program_task_rewards import score_world


class ProgramTaskRewardsTest(unittest.TestCase):
    def world(self, initial=0, final=1, conditions=True):
        observation = lambda n: dict(inventory_items=[dict(name='oak_log', count=n, slot=0)] if n else [],
                                     inventory={'oak_log': n} if n else {}, equipment={})
        return [dict(task_id='t', logical_task_id='t', logical_task=dict(
            success_conditions=[dict(kind='item', item='minecraft:oak_log', count=1)] if conditions else None,
            initial_observation=observation(initial), final_observation=observation(final)),
            steps=[dict(harness_turn=1, decision_id='d', invalid_reasons=[], environment_results=[],
                        transition={})])]

    settings = dict(task_success_reward=1., successful_tool_scope=['craft'], successful_tool_reward=.005,
                    model_error_codes=['invalid_arguments'], model_error_penalty=.05, task_death_penalty=.05)
    progress = dict(milestone_rewards={'crafting_table': 1.}, pearl_reward=5.)

    def test_milestone_and_success_share_outcome_and_repeated_events_deduplicate(self):
        event = dict(type='global_reward', time='now', data=dict(events=[
            dict(kind='milestone', id='crafting_table')]))
        events = [dict(type='harness_tool_result', data=dict(mode='task', turn=1)), event, event]
        result, ledger = score_world(self.world(), events, [], self.settings, self.progress)
        self.assertEqual(len(ledger), 1)
        self.assertEqual(result[0]['reward'], 1.)
        self.assertEqual(result[0]['steps'][0]['transition']['components']['task_success_topup'], 0.)

    def test_existing_or_unknown_success_and_environment_failure_do_not_earn_outcome(self):
        for world in (self.world(initial=1), self.world(conditions=False), self.world(final=0)):
            world[0]['steps'][0].update(invalid_reasons=['path_not_found'], environment_results=[
                dict(tool='query_recipe', status='succeeded')])
            result, _ = score_world(world, [], [], self.settings, self.progress)
            self.assertEqual(result[0]['reward'], 0.)

    def test_only_program_error_and_unique_task_death_are_penalized(self):
        world = self.world(final=0)
        world[0]['steps'][0].update(invalid_reasons=['invalid_arguments'], environment_results=[
            dict(tool='craft', status='succeeded')])
        death = dict(death=1, responsibility='task', logical_task_id='t')
        result, _ = score_world(world, [], [death, death, dict(death=2, responsibility='interrupt')],
                                self.settings, self.progress)
        self.assertAlmostEqual(result[0]['reward'], -.095)


if __name__ == '__main__':
    unittest.main()
