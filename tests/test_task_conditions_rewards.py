"""Offline contract/accounting fixtures; no reward model, game, GPU or training."""
import copy
import json
import unittest

from harness.game_progress import GameProgress, MILESTONES
from harness.model_coordinates import DecisionCoordinates
from harness.task_conditions import evaluate_conditions, validate_conditions
from training.fragments import GameClock, TaskLifecycle
from training.task_rewards import REWARD_VERSION, account_scores, budget_cost, reward_input


def state(items=(), **changes):
    return dict(position=dict(x=10., y=64., z=20.), dimension='overworld',
                inventory_items=list(items), equipment={}, offhand_item=None, inventory={}, **changes)


def condition(**predicates):
    return {**dict(kind='item', item='diamond_pickaxe', count=1), **predicates}


class ConditionTests(unittest.TestCase):
    def check(self, conditions, observation):
        return evaluate_conditions(conditions, observation)['state']

    def test_absence_is_unknown_and_unknown_fields_are_rejected(self):
        self.assertEqual(self.check(None, state()), 'unknown')
        self.assertEqual(self.check([], state()), 'unknown')
        for value in ([dict(kind='structure', name='village')], [condition(code='run()')],
                      [condition(count=True)], [condition(durability=dict(min_fraction=1.1))]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_conditions(value)

    def test_all_predicates_apply_to_one_stack_before_counting(self):
        requirements = [condition(enchantments=[dict(id='efficiency', min_level=2)],
                                  durability=dict(min_remaining=100, min_fraction=.5))]
        enchanted = dict(name='diamond_pickaxe', count=1, slot=9,
                         enchantments=[dict(name='efficiency', level=2)], durability=[10, 1000])
        durable = dict(name='diamond_pickaxe', count=1, slot=10, enchantments=[], durability=[800, 1000])
        self.assertEqual(self.check(requirements, state([enchanted, durable])), 'unsatisfied')
        enchanted['durability'] = [700, 1000]
        self.assertEqual(self.check(requirements, state([enchanted, durable])), 'satisfied')
        enchanted['name'] = 'minecraft:diamond_pickaxe'
        self.assertEqual(self.check(requirements, state([enchanted])), 'satisfied')

    def test_slot_aliases_are_counted_once_and_equipment_is_visible(self):
        item = dict(name='diamond_pickaxe', count=1, slot=36)
        observation = state([item]); observation['held_item'] = copy.deepcopy(item)
        observation['equipment'] = dict(hand=copy.deepcopy(item))
        self.assertEqual(self.check([dict(condition(), count=2)], observation), 'unsatisfied')
        observation['offhand_item'] = dict(item, slot=45)
        self.assertEqual(self.check([dict(condition(), count=2)], observation), 'satisfied')
        observation['held_item']['count'] = 2
        self.assertEqual(self.check([dict(condition(), count=2)], observation), 'unknown')

    def test_missing_predicates_differ_from_known_absence(self):
        item = dict(name='diamond_pickaxe', count=1, slot=9)
        enchanted = [condition(enchantments=[dict(id='efficiency', min_level=1)])]
        durable = [condition(durability=dict(min_remaining=1))]
        self.assertEqual(self.check(enchanted, state([item])), 'unknown')
        self.assertEqual(self.check(durable, state([item])), 'unknown')
        item.update(enchantments=[], durability=None)
        self.assertEqual(self.check(enchanted, state([item])), 'unsatisfied')
        self.assertEqual(self.check(durable, state([item])), 'unsatisfied')

    def test_position_and_inventory_are_conjoined_without_claiming_failure(self):
        target = dict(kind='position', position=dict(x=10, y=64, z=20), dimension='overworld', radius=1)
        self.assertEqual(self.check([target], state()), 'satisfied')
        self.assertEqual(self.check([target], dict(position=target['position'])), 'unknown')
        observation = state(); observation['dimension'] = 'the_nether'
        self.assertEqual(self.check([target], observation), 'unsatisfied')
        self.assertEqual(self.check([target, condition()], state()), 'unsatisfied')

    def test_horizontal_position_condition_leaves_height_unspecified(self):
        target = dict(kind='position', position=dict(x=10, z=20), dimension='overworld', radius=1)
        observation = state(); observation['position']['y'] = -60
        self.assertEqual(self.check([target], observation), 'satisfied')
        full = copy.deepcopy(target); full['position']['y'] = 64
        self.assertEqual(self.check([full], observation), 'unsatisfied')
        observation['position']['x'] = 12
        self.assertEqual(self.check([target], observation), 'unsatisfied')
        for point in (dict(x=10), dict(x=10, y=None, z=20), dict(x=True, z=20),
                      dict(x=10, z=float('nan')), [10, 20]):
            with self.subTest(point=point), self.assertRaises(ValueError):
                validate_conditions([dict(target, position=point)])

    def test_world_target_is_fixed_for_all_roles_after_movement(self):
        target = dict(kind='position', position=dict(x=14, y=64, z=20), dimension='overworld', radius=1)
        payload = json.dumps(dict(success_conditions=[target]))
        def messages(x):
            observation = state(); observation['position']['x'] = x
            return [dict(role='user', content=json.dumps(dict(kind='mode_entry', payload=payload))),
                    dict(role='user', content=json.dumps(dict(kind='observation', state=observation)))]
        for x, local in [(10.5, 4), (12.5, 2)]:
            for mode, expected in [('task', 14), ('thinking', 14), ('interrupt', 14)]:
                projected = DecisionCoordinates(messages(x), mode=mode).messages()
                contract = json.loads(json.loads(projected[0]['content'])['payload'])
                self.assertEqual(contract['success_conditions'][0]['position']['x'], expected)
        self.assertEqual(target['position']['x'], 14)


class LifecycleTests(unittest.TestCase):
    def make(self):
        self.now = 0.
        tasks = TaskLifecycle(GameClock(clock=lambda: self.now))
        tasks.observe(state())
        tasks.transition(dict(**{'from': 'thinking', 'to': 'task'}, payload=json.dumps(
            dict(success_conditions=[condition()], budget=dict(max_seconds=60)))))
        return tasks

    def test_return_freezes_final_assessment_and_future_observations_do_not_reassign_evidence(self):
        tasks = self.make()
        observation = state([dict(name='diamond_pickaxe', slot=9, count=1)])
        observation['inventory'] = dict(diamond_pickaxe=1)
        tasks.observe(observation)
        self.now = 20
        tasks.transition(dict(**{'from': 'task', 'to': 'thinking'}, payload='report'))
        ended = copy.deepcopy(tasks.records[0])
        tasks.observe(state())
        tasks.record_evidence('observation', 'later', dict(position=dict(x=30, y=70, z=40)))
        self.assertEqual(tasks.records[0], ended)
        self.assertEqual(tasks.current['condition_assessment']['state'], 'satisfied')
        self.assertEqual(ended['elapsed_game_seconds'], 20)
        self.assertEqual(ended['end_kind'], 'returned')

    def test_death_waits_for_the_fresh_state_before_freezing(self):
        tasks = self.make()
        tasks.observe(state([dict(name='diamond_pickaxe', slot=9, count=1)]))
        tasks.progress_events([dict(kind='death', component='base', reward=-.05)])
        tasks.observe(state())
        self.assertEqual(tasks.records[0]['end_kind'], 'death')
        self.assertEqual(tasks.records[0]['condition_assessment']['state'], 'unsatisfied')
        self.assertFalse(tasks.records[0]['normal_return'])

    def test_inventory_high_water_does_not_recredit_repeated_or_recovered_resources(self):
        tasks = self.make()
        observation = state(); observation['inventory'] = dict(oak_log=2)
        tasks.observe(observation); tasks.observe(observation)
        tasks.observe(state()); tasks.observe(observation)
        self.assertEqual(len(tasks.current['environment_evidence']), 2)
        tasks.record(dict(tool='inspect_block', status='succeeded', data=dict(name='oak_log')))
        self.assertEqual(len(tasks.current['environment_results']), 1)


SCORER_FIXTURE = dict(id='offline-test-fixture', checkpoint_sha256='a'*64, frozen=True)


def task_fixture(identifier, evidence_id, contribution, *, end_kind='returned'):
    evidence = dict(evidence_id=evidence_id, contribution_id=contribution, task_id=identifier,
                    source='observation', fact=dict(item='oak_log', inventory_high_water=1))
    return dict(task_id=identifier, assignment_id='assignment-'+identifier, max_seconds=60,
                elapsed_game_seconds=20, normal_return=end_kind == 'returned', end_kind=end_kind,
                environment_evidence=[evidence])


def request_fixture(*, milestone=False):
    tasks = [task_fixture('t1', 'e1', 'inventory:oak_log:1'), task_fixture('t2', 'e2', 'inventory:oak_log:2')]
    events = [dict(kind='milestone', id='crafting_table', weight=1.)] if milestone else []
    return reward_input('episode-fixture', tasks, events,
                        [t['environment_evidence'][0] for t in tasks], 600, scorer=SCORER_FIXTURE,
                        progress_rewards=GameProgress().reward_config)


def score_fixture():
    return dict(schema_version=REWARD_VERSION, episode_id='episode-fixture', model=SCORER_FIXTURE,
        allocations=[dict(task_id='t1', milestones=[], process=[dict(evidence_id='e1', score=.2)]),
                     dict(task_id='t2', milestones=[], process=[dict(evidence_id='e2', score=.2)])])


class RewardTests(unittest.TestCase):
    def test_zero_allocations_do_not_reserve_contributions_or_conflict_with_positive_credit(self):
        request=request_fixture(milestone=True);scores=score_fixture()
        scores['allocations'][0]['milestones']=[dict(id='crafting_table',score=0.,evidence_ids=['e1'])]
        self.assertEqual(account_scores(request,scores)['role_rewards'][0]['outcome_score'],.2)
        scores['allocations'][0]['milestones'][0]['score']=.1
        with self.assertRaisesRegex(ValueError,'Milestone contributions'):
            account_scores(request,scores)
        scores['allocations'][0]['process'][0]['score']=0.
        self.assertEqual(account_scores(request,scores)['role_rewards'][0]['outcome_score'],.1)

    def test_stone_age_is_a_deduplicated_milestone_and_visible_to_scorer(self):
        tracker=GameProgress()
        status=dict(alive=True,dimension='overworld')
        advancements=[dict(id='minecraft:story/mine_stone')]
        first=tracker.update(status,dict(cobblestone=1),[],advancements)
        self.assertEqual(first['reward'],1.)
        self.assertEqual(first['events'][0]['id'],'cobblestone')
        self.assertIn('minecraft:story/mine_stone',first['actual_progress']['completed_advancements'])
        self.assertEqual(tracker.update(status,dict(cobblestone=2),[],advancements)['reward'],0.)
        fixture=request_fixture()
        request=reward_input(fixture['episode_id'],fixture['tasks'],first['events'],
            fixture['process_evidence'],900,scorer=SCORER_FIXTURE,progress_rewards=tracker.reward_config)
        self.assertEqual(request['available_milestones'],dict(cobblestone=1.))

    def test_scale_and_process_pool_and_pearl_reward(self):
        self.assertEqual(min(value for _, value in MILESTONES.values()), 1)
        tracker = GameProgress()
        progress = tracker.update(dict(alive=True, dimension='overworld'), dict(ender_pearl=1), [],
                                  [dict(id='minecraft:story/root')])
        self.assertEqual(progress['reward'], 6)
        self.assertEqual(request_fixture()['process_pool'], .5)
        self.assertEqual(tracker.update(dict(alive=True, dimension='overworld'), dict(ender_pearl=1), [], [])['reward'], 0)

    def test_actual_config_controls_pool_and_cannot_raise_fraction_above_half(self):
        request = request_fixture()
        rewards = copy.deepcopy(request['progress_rewards'])
        rewards['milestone_rewards'] = {name: 2*value for name, value in rewards['milestone_rewards'].items()}
        actual = reward_input(request['episode_id'], request['tasks'], [], request['process_evidence'], 600,
                              progress_rewards=rewards, scorer=SCORER_FIXTURE)
        self.assertEqual(actual['process_pool'], 1)
        with self.assertRaises(ValueError):
            reward_input(request['episode_id'], request['tasks'], [], request['process_evidence'], 600,
                         progress_rewards=rewards, config=dict(process_pool_fraction=.6))

    def test_role_rewards_share_outcome_and_only_thinking_pays_cost(self):
        result = account_scores(request_fixture(), score_fixture())
        reward = result['role_rewards'][0]
        self.assertEqual(reward['task_terminal_reward'], .2)
        self.assertAlmostEqual(reward['thinking_reward'], .2-.1*60/600-.1*40/600)
        self.assertEqual(result['training_integration'], 'not_connected')

    def test_truncation_and_infrastructure_waive_both_costs_and_no_timeout_penalty(self):
        for kind in ('world_truncated', 'infrastructure_failure', 'budget_exhausted', 'death'):
            task = task_fixture('t', 'e', 'c', end_kind=kind)
            cost = budget_cost(task, 600)
            self.assertEqual(cost['unused_budget_cost'], 0)
            self.assertAlmostEqual(cost['total_cost'], 0 if kind in ('world_truncated', 'infrastructure_failure') else .01)

    def test_no_scorer_no_scores_or_wrong_checkpoint_cannot_silently_be_zero(self):
        request = request_fixture(); request['scorer'] = None
        with self.assertRaises(ValueError): account_scores(request, score_fixture())
        with self.assertRaises(ValueError): account_scores(request_fixture(), None)
        score = score_fixture(); score['allocations'].pop()
        with self.assertRaises(ValueError): account_scores(request_fixture(), score)
        score = copy.deepcopy(score_fixture()); score['model']['checkpoint_sha256'] = 'b'*64
        with self.assertRaises(ValueError): account_scores(request_fixture(), score)

    def test_process_pool_is_shared_and_repeated_resource_evidence_is_not_recredited(self):
        score = score_fixture()
        for item in score['allocations']: item['process'][0]['score'] = .3
        with self.assertRaises(ValueError): account_scores(request_fixture(), score)
        request = request_fixture()
        request['tasks'][1]['environment_evidence'][0]['contribution_id'] = 'inventory:oak_log:1'
        request['process_evidence'][1]['contribution_id'] = 'inventory:oak_log:1'
        with self.assertRaises(ValueError): account_scores(request, score_fixture())

    def test_milestone_allocation_is_not_added_to_raw_progress_or_process_again(self):
        score = score_fixture()
        score['allocations'][0].update(milestones=[dict(id='crafting_table', score=.7, evidence_ids=['e1'])], process=[])
        result = account_scores(request_fixture(milestone=True), score)
        self.assertEqual(result['role_rewards'][0]['outcome_score'], .7)
        score['allocations'][0]['process'] = [dict(evidence_id='e1', score=.1)]
        with self.assertRaises(ValueError): account_scores(request_fixture(milestone=True), score)

    def test_strict_ids_mapping_evidence_amounts_and_pool_limits(self):
        mutations = [lambda s: s['allocations'][0].update(task_id='unknown'),
                     lambda s: s['allocations'][0]['process'][0].update(evidence_id='unknown'),
                     lambda s: s['allocations'][0]['process'][0].update(evidence_id='e2'),
                     lambda s: s['allocations'][0]['process'][0].update(score=-1),
                     lambda s: s['allocations'][0]['process'][0].update(score=True),
                     lambda s: s['allocations'][0]['process'][0].update(score=float('nan')),
                     lambda s: s['allocations'][0].update(milestones=[dict(id='crafting_table', score=1.01, evidence_ids=['e1'])]),
                     lambda s: s['allocations'][0].update(milestones=[dict(id='crafting_table', score=.1, evidence_ids=['e2'])])]
        for mutation in mutations:
            score = copy.deepcopy(score_fixture()); mutation(score)
            with self.subTest(score=score), self.assertRaises(ValueError):
                account_scores(request_fixture(milestone=True), score)


if __name__ == '__main__':
    unittest.main()
