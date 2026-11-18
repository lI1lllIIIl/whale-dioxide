"""Offline contract/accounting fixtures; no reward model, game, GPU or training."""
import copy
import json
import unittest

from harness.game_progress import GameProgress
from harness.model_coordinates import DecisionCoordinates
from harness.task_conditions import evaluate_conditions, validate_conditions, normalize_task_payload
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

    def test_legacy_enchantments_match_native_ids_and_minimum_levels(self):
        observed=state([dict(name='diamond_pickaxe',count=1,slot=9,
            enchantments=[dict(name='efficiency',level=2)],
            components={'minecraft:enchantments':{'minecraft:efficiency':2}})])
        for name in ('efficiency','minecraft:efficiency'):
            for level,expected in ((1,'satisfied'),(2,'satisfied'),(3,'unsatisfied')):
                with self.subTest(name=name,level=level):
                    legacy=condition(enchantments=[dict(id=name,min_level=level)])
                    native=condition(predicate=dict(predicates={'enchantments':[
                        dict(enchantments=name,levels=dict(min=level))]}))
                    original=copy.deepcopy(legacy)
                    self.assertEqual(self.check([legacy],observed),expected)
                    self.assertEqual(self.check([native],observed),expected)
                    self.assertEqual(legacy,original)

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


class NativePredicateTests(unittest.TestCase):
    def test_native_id_tag_components_multistack_and_physical_aliases(self):
        items=[dict(slot=36,name='oak_log',count=2,components={'minecraft:custom_data':{'origin':'forest'}},
                    known_components=['minecraft:custom_data']),
               dict(slot=9,name='birch_log',count=3,components={'minecraft:custom_data':{'origin':'forest'}},
                    known_components=['minecraft:custom_data'])]
        observed=state(items);observed.update(item_tags={'minecraft:logs':['minecraft:oak_log','minecraft:birch_log']},
                                             held_item=copy.deepcopy(items[0]))
        wanted=dict(kind='item',count=5,predicate=dict(items='#minecraft:logs',components={'custom_data':{'origin':'forest'}}))
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'satisfied')
        wanted['count']=6
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'unsatisfied')
        wanted['count']=5;observed['inventory_items'][1]['components']['minecraft:custom_data']['extra']=True
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'unsatisfied') # Equality is exact.
        wanted['predicate']['components']={};wanted['predicate']['predicates']={'custom_data':{'origin':'forest'}}
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'satisfied') # Partial compound match.
        with self.assertRaises(ValueError):
            evaluate_conditions([dict(kind='item',item='log',count=1)],observed)

    def test_legacy_item_uses_native_selector_validation_and_equivalent_counts(self):
        observed=state([dict(slot=9,name='oak_log',count=2),dict(slot=10,name='birch_log',count=3)])
        observed['item_tags']={'minecraft:logs':['minecraft:oak_log','minecraft:birch_log']}
        for selector,count in [('oak_log',2),('minecraft:oak_log',3),('#logs',5),('#minecraft:logs',6)]:
            with self.subTest(selector=selector,count=count):
                legacy=[dict(kind='item',item=selector,count=count)]
                native=[dict(kind='item',predicate=dict(items=selector),count=count)]
                left=evaluate_conditions(legacy,observed);right=evaluate_conditions(native,observed)
                self.assertEqual(left['state'],right['state'])
                self.assertEqual({k:v for k,v in left['conditions'][0].items() if k!='condition'},
                                 {k:v for k,v in right['conditions'][0].items() if k!='condition'})
        for selector in ('log','minecraft:log','minecraft:not_a_real_item','#missing_tag'):
            with self.subTest(selector=selector),self.assertRaises(ValueError):
                validate_conditions([dict(kind='item',item=selector,count=3)],observation=observed)
        # A tag table that has not arrived remains unknown for both input forms.
        del observed['item_tags']
        for field in ('item','predicate'):
            condition=dict(kind='item',count=1,**{field:'#logs' if field=='item' else dict(items='#logs')})
            self.assertEqual(evaluate_conditions([condition],observed)['state'],'unknown')

    def test_native_component_existence_damage_enchantment_and_unknown_sources(self):
        item=dict(slot=9,name='diamond_pickaxe',count=1,components={'minecraft:damage':20,'minecraft:max_damage':1561,
                  'minecraft:enchantments':{'minecraft:efficiency':2}},
                  component_presence=['minecraft:damage','minecraft:max_damage','minecraft:enchantments'],
                  known_components=['minecraft:damage','minecraft:max_damage','minecraft:enchantments'])
        observed=state([item])
        wanted=dict(kind='item',count=1,predicate=dict(items='diamond_pickaxe',predicates={
            'enchantments':[dict(enchantments='efficiency',levels=dict(min=2))],
            'damage':dict(durability=dict(min=1500))}))
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'satisfied')
        item['components']['minecraft:damage']=100
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'unsatisfied')
        del item['components']['minecraft:damage'];item['known_components'].remove('minecraft:damage')
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'unknown')
        wanted['predicate']=dict(predicates={'tool':{}})
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'unsatisfied')
        del item['component_presence']
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'unknown')
        wanted['predicate']=dict(items='#minecraft:logs')
        self.assertEqual(evaluate_conditions([wanted],observed)['state'],'unknown')
        observed['item_tags']={}
        with self.assertRaisesRegex(ValueError,'Unknown registry tag'):evaluate_conditions([wanted],observed)

    def test_invalid_native_predicates_are_errors_and_nullable_handoff_is_preserved(self):
        for predicate in (dict(items='not_a_real_item'),dict(items='#log!'),dict(components={'fake_component':3}),
                          dict(count=dict(min=4,max=1)),dict(predicates={'damage':dict(durability='good')})):
            with self.subTest(predicate=predicate),self.assertRaises(ValueError):
                validate_conditions([dict(kind='item',count=1,predicate=predicate)])
        from harness.task_conditions import validate_task_handoff
        normalized=validate_task_handoff(dict(overall_goal='survive',subgoal='collect',target_position=dict(x=1,z=2),
            success_conditions=None,budget=None,confirmed_facts=None,next_action=None),dimension='overworld')
        self.assertEqual(normalized['target_position'],dict(x=1,z=2));self.assertIsNone(normalized['success_conditions'])
        self.assertEqual(normalized['budget'],{})


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def make(self):
        self.now = 0.
        tasks = TaskLifecycle(GameClock(clock=lambda: self.now))
        await tasks.observe(state())
        tasks.transition(dict(**{'from': 'thinking', 'to': 'task'}, payload=normalize_task_payload(json.dumps(
            dict(success_conditions=[condition()], budget=dict(max_seconds=60))))))
        return tasks

    async def test_return_freezes_final_assessment_and_future_observations_do_not_reassign_evidence(self):
        tasks = await self.make()
        observation = state([dict(name='diamond_pickaxe', slot=9, count=1)])
        observation['inventory'] = dict(diamond_pickaxe=1)
        await tasks.observe(observation)
        self.now = 20
        tasks.transition(dict(**{'from': 'task', 'to': 'thinking'}, payload='report'))
        ended = copy.deepcopy(tasks.records[0])
        await tasks.observe(state())
        tasks.record_evidence('observation', 'later', dict(position=dict(x=30, y=70, z=40)))
        self.assertEqual(tasks.records[0], ended)
        self.assertEqual(tasks.current['condition_assessment']['state'], 'satisfied')
        self.assertEqual(ended['elapsed_game_seconds'], 20)
        self.assertEqual(ended['end_kind'], 'returned')

    async def test_death_waits_for_the_fresh_state_before_freezing(self):
        tasks = await self.make()
        await tasks.observe(state([dict(name='diamond_pickaxe', slot=9, count=1)]))
        tasks.progress_events([dict(kind='death', component='base', reward=-.05, occurred_at_unix_ms=1000)])
        await tasks.observe(state())
        self.assertEqual(tasks.records[0]['end_kind'], 'death')
        self.assertEqual(tasks.records[0]['condition_assessment']['state'], 'unsatisfied')
        self.assertFalse(tasks.records[0]['normal_return'])

    async def test_inventory_high_water_does_not_recredit_repeated_or_recovered_resources(self):
        tasks = await self.make()
        observation = state(); observation['inventory'] = dict(oak_log=2)
        await tasks.observe(observation); await tasks.observe(observation)
        await tasks.observe(state()); await tasks.observe(observation)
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


def request_fixture(*, events=(), config=None):
    tasks = [task_fixture('t1','e1','c1'), task_fixture('t2','e2','c2')]
    decisions = []
    for i, task in enumerate(tasks):
        owner = 'd'+str(i)
        task.update(assigned_by_decision_id=owner, assigned_by_mode='thinking')
        decisions.append(dict(decision_id=owner,accepted=True,invalid_reasons=[],
                              issued_task_id=task['task_id'],assignment_id=task['assignment_id']))
    return reward_input('episode-fixture', tasks, list(events), 900, scorer=SCORER_FIXTURE,
        thinking_decisions=decisions, states=[
            dict(completed_milestones=[],completed_advancements=[],advancements_ready=True),
            dict(completed_milestones=['crafting_table','cobblestone'],completed_advancements=[],advancements_ready=True),
            dict(completed_milestones=['crafting_table','cobblestone'],completed_advancements=[],advancements_ready=True)],
        progress_rewards=GameProgress().reward_config, config=config)


def score_fixture():
    return dict(schema_version=REWARD_VERSION, episode_id='episode-fixture', model=SCORER_FIXTURE,
        allocations=[dict(interval_index=i, milestones=[], process=.2) for i in range(2)])


class RewardTests(unittest.TestCase):
    def test_advancements_are_unit_rewards_across_tabs_and_only_complete_once(self):
        tracker = GameProgress()
        old = dict(id='minecraft:adventure/root')
        tracker.update({}, {}, [], [old], baseline=True)
        sample = [old, dict(id='minecraft:husbandry/breed_an_animal'), dict(id='minecraft:end/kill_dragon'),
                  dict(id='minecraft:recipes/root'), dict(id='minecraft:nether/root', status='in_progress')]
        progress = tracker.update({}, {}, [], sample)
        self.assertEqual(progress['reward'], 2.)
        self.assertEqual([(e['advancement'], e['weight']) for e in progress['events']],
            [('minecraft:husbandry/breed_an_animal', 1.), ('minecraft:end/kill_dragon', 1.)])
        self.assertIn('kill_dragon', progress['completed'])
        saved = tracker.snapshot()
        # A legacy snapshot recorded this ID as completed, but didn't pay for it.
        del saved['credited']['minecraft:husbandry/breed_an_animal']
        self.assertEqual(GameProgress.restore(saved).update({}, {}, [], sample)['reward'], 0.)

    def test_scale_and_process_pool_and_pearl_reward(self):
        tracker = GameProgress()
        progress = tracker.update(dict(alive=True,dimension='overworld'),dict(ender_pearl=1),[],
            [dict(id='minecraft:story/root')])
        self.assertEqual(progress['reward'],6.)
        self.assertEqual(request_fixture()['process_pool'],.5)
        self.assertEqual(request_fixture()['available_milestones']['cobblestone'],1.)
        self.assertEqual(tracker.update(dict(alive=True,dimension='overworld'),dict(ender_pearl=1),[],[])['reward'],0)
        with self.assertRaises(ValueError): request_fixture(config=dict(process_pool_fraction=.6))

    def test_each_death_is_counted_once_and_predecision_events_are_not_assigned_forward(self):
        event = dict(kind='death', component='base', death=1,thinking_decision_id='d0')
        events = [event,event,dict(event,death=2),dict(event,death=3,thinking_decision_id=None),
                  dict(kind='milestone',id='crafting_table',weight=1.)]
        result = account_scores(request_fixture(events=events),score_fixture())
        reward = result['role_rewards'][0]
        self.assertEqual(reward['death_penalty'],.1)
        self.assertEqual(len(reward['deaths']),2)
        self.assertAlmostEqual(reward['thinking_reward'],.2-.01-.01*40/60-.1)
        self.assertEqual(reward['outcome_score'],.2)
        self.assertEqual(result,account_scores(request_fixture(events=events),score_fixture()))

    def test_budget_zero_unused_preserves_seconds_formula_and_waivers(self):
        for kind in ('returned','budget_exhausted','death','world_completed','world_truncated','infrastructure_failure'):
            task = task_fixture('t','e','c',end_kind=kind)
            for coefficient in (0,.01):
                cost = budget_cost(task,900,dict(unused_budget_per_minute=coefficient))
                waived = kind in ('world_truncated','infrastructure_failure')
                unused = 40 if kind=='returned' else 0
                self.assertEqual(cost['unused_budget_seconds'],unused)
                self.assertAlmostEqual(cost['total_cost'],0 if waived else .01+coefficient*unused/60)
        self.assertEqual(__import__('training.task_rewards',fromlist=['settings']).settings()['unused_budget_per_minute'],.01)

    def test_pool_limits_coverage_types_and_no_environment_reward_addition(self):
        score = score_fixture()
        score['allocations'][0].update(milestones=[dict(id='crafting_table',score=.7)],process=0.)
        request = request_fixture(events=[dict(kind='milestone',id='crafting_table',weight=1.)])
        self.assertEqual(account_scores(request,score)['role_rewards'][0]['outcome_score'],.7)
        for change in (dict(interval_index=1),dict(interval_index=-1),dict(interval_index=True),
                       dict(process=-1),dict(process=True),dict(process=float('nan')),dict(process=.51),
                       dict(milestones=[dict(id='crafting_table',score=1.01)]),dict(evidence_ids=['old-protocol'])):
            broken=score_fixture();broken['allocations'][0].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):account_scores(request,broken)
        for broken in (None,dict(score,allocations=[]),dict(score,schema_version='task-role-rewards-v2')):
            with self.assertRaises(ValueError):account_scores(request,broken)



class NativeCodecConformanceTests(unittest.TestCase):
    def test_native_written_book_predicate_is_valid_and_matches_by_author(self):
        condition_=dict(kind='item',count=1,predicate=dict(items='written_book',predicates={
            'written_book_content':dict(author='Ada')}))
        item=dict(name='written_book',slot=9,count=1,_predicate=dict(components_complete=True,unknown_components=[],
            component_presence=['minecraft:written_book_content'],components={'minecraft:written_book_content':
                dict(pages=[],author='Ada',title='Research',generation=0,resolved=False)}))
        self.assertEqual(evaluate_conditions([condition_],state([item]))['state'],'satisfied')
        item['_predicate']['components']['minecraft:written_book_content']['author']='Bob'
        self.assertEqual(evaluate_conditions([condition_],state([item]))['state'],'unsatisfied')
        item['_predicate']['unknown_components']=['minecraft:written_book_content']
        del item['_predicate']['components']['minecraft:written_book_content']
        self.assertEqual(evaluate_conditions([condition_],state([item]))['state'],'unknown')

    def test_native_codec_rejects_invalid_component_values_and_subpredicate_shapes(self):
        for predicate in (dict(components={'max_stack_size':0}),dict(components={'damage':'undamaged'}),
                          dict(predicates={'written_book_content':dict(author=17)}),
                          dict(predicates={'potion_contents':dict(potions=17)})):
            with self.subTest(predicate=predicate),self.assertRaises(ValueError):
                validate_conditions([dict(kind='item',count=1,predicate=predicate)])

    def test_native_damage_reads_max_damage_and_unknown_tag_is_not_false(self):
        item=dict(slot=9,name='diamond_pickaxe',count=1,_predicate=dict(components={'minecraft:damage':10},
            components_complete=False,unknown_components=[],component_presence=['minecraft:damage','minecraft:max_damage']))
        condition_=dict(kind='item',count=1,predicate=dict(predicates={'damage':dict(durability=dict(min=100))}))
        self.assertEqual(evaluate_conditions([condition_],state([item]))['state'],'unknown')
        enchanted=dict(slot=10,name='diamond_pickaxe',count=1,_predicate=dict(components_complete=True,unknown_components=[],
            components={'minecraft:enchantments':{'minecraft:efficiency':2}},component_presence=['minecraft:enchantments']))
        tagged=dict(kind='item',count=1,predicate=dict(predicates={'enchantments':[
            dict(enchantments='#minecraft:mining',levels=dict(min=2))]}))
        observation=state([enchanted]);observation['enchantment_tags']=None
        self.assertEqual(evaluate_conditions([tagged],observation)['state'],'unknown')
        observation['enchantment_tags']={'minecraft:mining':['minecraft:efficiency']}
        self.assertEqual(evaluate_conditions([tagged],observation)['state'],'satisfied')

class AdditionalNativeCodecTests(unittest.TestCase):
    def test_native_potion_selector_and_exact_named_holder_set_equality(self):
        potion=dict(slot=9,name='potion',count=1,_predicate=dict(components_complete=True,unknown_components=[],
            components={'minecraft:potion_contents':{'potion':'minecraft:healing'}},component_presence=['minecraft:potion_contents']))
        wanted=dict(kind='item',count=1,predicate=dict(predicates={'potion_contents':'minecraft:healing'}))
        self.assertEqual(evaluate_conditions([wanted],state([potion]))['state'],'satisfied')
        tool=dict(slot=9,name='diamond_pickaxe',count=1,_predicate=dict(components_complete=True,unknown_components=[],
            components={'minecraft:repairable':{'items':'#minecraft:diamond_tool_materials'}},component_presence=['minecraft:repairable']))
        wanted=dict(kind='item',count=1,predicate=dict(components={'repairable':{'items':'#minecraft:diamond_tool_materials'}}))
        observation=state([tool]);observation['item_tags']={'minecraft:diamond_tool_materials':['minecraft:diamond']}
        self.assertEqual(evaluate_conditions([wanted],observation)['state'],'satisfied')

    def test_unobserved_trim_tag_is_unknown_and_valid_native_count_shapes_are_accepted(self):
        armor=dict(slot=9,name='iron_chestplate',count=1,_predicate=dict(components_complete=True,unknown_components=[],
            components={'minecraft:trim':{'material':'minecraft:iron','pattern':'minecraft:sentry'}},component_presence=['minecraft:trim']))
        wanted=dict(kind='item',count=1,predicate=dict(predicates={'trim':{'material':'#minecraft:custom_materials'}}))
        self.assertEqual(evaluate_conditions([wanted],state([armor]))['state'],'unknown')
        for native in (dict(count={}),dict(count=-1),dict(items=[])):
            validated=validate_conditions([dict(kind='item',count=1,predicate=native)])
            self.assertTrue(validated)

    def test_unrelated_undecoded_component_does_not_hide_a_known_native_count_or_component(self):
        item=dict(slot=9,name='oak_log',count=2,_predicate=dict(components_complete=True,
            components={'minecraft:max_stack_size':64,'minecraft:damage':'malformed observation'},
            unknown_components=[],component_presence=['minecraft:max_stack_size','minecraft:damage']))
        for predicate in (dict(count=dict(min=2)),dict(components={'max_stack_size':64})):
            wanted=dict(kind='item',count=2,predicate=predicate)
            self.assertEqual(evaluate_conditions([wanted],state([item]))['state'],'satisfied')

    def test_native_optional_null_fields_and_resource_ids_use_the_vanilla_codec(self):
        from harness.item_predicates import validate
        self.assertEqual(validate(dict(items=None,count=None,components=None,predicates=None)),{})
        self.assertEqual(validate(dict(items=':oak_log'))['items'],'minecraft:oak_log')
        self.assertEqual(validate(dict(items='#:logs'))['items'],'#minecraft:logs')
        self.assertEqual(validate(dict(components={':damage':0}))['components'],{'minecraft:damage':0})


if __name__=='__main__':unittest.main()
