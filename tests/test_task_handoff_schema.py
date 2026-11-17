"""Structured planning handoffs through native parsing, dispatch and lifecycle."""
import copy
import json
import unittest
from unittest.mock import patch

from harness.model_coordinates import DecisionCoordinates, WorldCoordinateModel
from harness.runner import HarnessOptions, Mode, ModeOptions, run_harness, switch_tool
from harness.task_conditions import evaluate_conditions, validate_task_handoff, normalize_task_payload
from scripts.local_model_server import parse_tools
from training.fragments import GameClock, TaskLifecycle
from training.interface import model_tools


def observation():
    return dict(position=dict(x=7.5, y=96, z=-.5), dimension='overworld', inventory={},
                inventory_items=[], equipment={}, offhand_item=None)


def messages():
    return [dict(role='user', content=json.dumps(dict(kind='observation', state=observation())))]


def native(payload, target='task'):
    return ('<tool_call><function=switch_mode><parameter=mode>' + target +
            '</parameter><parameter=payload>' + json.dumps(payload) +
            '</parameter></function></tool_call>')


def parse(payload, target='task'):
    return parse_tools(native(payload, target), 'qwen35', model_tools([switch_tool(Mode.THINKING)]))


class HandoffTests(unittest.TestCase):
    def test_real_rejected_log_contract_accepts_empty_predicates_without_claiming_success(self):
        payload = dict(overall_goal='Obtain cobblestone', subgoal='Collect 3 spruce logs',
            target_position=None, dimension='overworld', success_conditions=[dict(
                kind='item', item='spruce_log', count=3, enchantments=[], durability={})],
            return_conditions=[], confirmed_facts=[], next_action='', fallback=None,
            budget=dict(max_decisions=12, max_seconds=90))
        original = copy.deepcopy(payload)
        decision = DecisionCoordinates(messages(), 'thinking')
        resolved = decision.resolve_message(parse(payload))
        contract = json.loads(normalize_task_payload(json.loads(resolved['tool_calls'][0]['function']['arguments'])['payload'],
            structured=True,dimension='overworld'))
        self.assertEqual(contract['success_conditions'], [dict(kind='item', item='minecraft:spruce_log', count=3)])
        self.assertEqual(evaluate_conditions(contract['success_conditions'], observation())['state'], 'unsatisfied')
        observed = observation(); observed['inventory_items'] = [dict(slot=9, name='spruce_log', count=3)]
        self.assertEqual(evaluate_conditions(contract['success_conditions'], observed)['state'], 'satisfied')
        self.assertEqual(payload, original)
        self.assertEqual(contract, validate_task_handoff(contract))

    def test_empty_optionals_and_partial_budgets_have_explicit_meaning(self):
        payload = dict(overall_goal='Obtain cobblestone', subgoal='Find wood',
            target_position={}, dimension='', success_conditions=[], confirmed_facts=None,
            return_conditions=[], next_action='', fallback='', hint_ids=None,
            budget=dict(max_decisions=None, max_seconds=30))
        result = validate_task_handoff(payload, dimension='the_nether')
        self.assertEqual(result['dimension'], 'the_nether')
        self.assertIsNone(result['target_position'])
        self.assertEqual(result['budget'], dict(max_seconds=30))
        self.assertEqual(result['confirmed_facts'], [])
        self.assertEqual(result['hint_ids'], [])
        self.assertIsNone(result['next_action'])
        self.assertEqual(evaluate_conditions(result['success_conditions'], observation())['state'], 'unknown')
        for budget in (None, {}, dict(max_decisions=None, max_seconds=None)):
            normalized = validate_task_handoff(dict(payload, budget=budget), dimension='overworld')
            self.assertEqual(normalized['budget'], {})

    def test_null_and_empty_predicates_preserve_nonempty_constraints(self):
        for enchants in (None, []):
            for durability in (None, {}, dict(min_remaining=None, min_fraction=None)):
                condition = dict(kind='item', item='spruce_log', count=1,
                                 enchantments=enchants, durability=durability)
                self.assertEqual(evaluate_conditions([condition], observation())['state'], 'unsatisfied')
        observed = observation(); observed['inventory_items'] = [dict(slot=9, name='wooden_pickaxe', count=1, durability=[1, 59])]
        condition = dict(kind='item', item='wooden_pickaxe', count=1, enchantments=[],
                         durability=dict(min_remaining=10, min_fraction=None))
        self.assertEqual(evaluate_conditions([condition], observed)['state'], 'unsatisfied')

    def test_nonempty_malformed_fields_and_missing_goals_still_fail(self):
        base = dict(overall_goal='Obtain cobblestone', subgoal='Collect wood')
        for change in (dict(overall_goal=''), dict(subgoal=None), dict(target_position=dict(x=1)),
                       dict(return_conditions=[dict(kind='item')]), dict(confirmed_facts={'claim': True}),
                       dict(budget=dict(max_seconds=0)), dict(budget=dict(max_decisions=True)),
                       dict(success_conditions=[dict(kind='item', item='oak_log', count=0)]),
                       dict(returned_conditions=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_task_handoff(dict(base, **change), dimension='overworld')

    def test_object_and_legacy_string_dispatch_match_and_history_uses_objects(self):
        payload = dict(overall_goal='Obtain cobblestone', subgoal='Collect wood',
                       target_position=dict(x=12, z=-8), budget=dict(max_seconds=30))
        decision = DecisionCoordinates(messages(), 'thinking')
        direct = parse(payload)
        legacy = copy.deepcopy(direct)
        args = json.loads(legacy['tool_calls'][0]['function']['arguments']); args['payload'] = json.dumps(payload)
        legacy['tool_calls'][0]['function']['arguments'] = json.dumps(args)
        original = copy.deepcopy(direct)
        resolved = decision.resolve_message(direct)
        self.assertEqual(resolved['tool_calls'][0]['function']['arguments'],
                         decision.resolve_message(legacy)['tool_calls'][0]['function']['arguments'])
        history = DecisionCoordinates([resolved, *messages()], 'thinking').messages()
        rendered = json.loads(history[0]['tool_calls'][0]['function']['arguments'])['payload']
        self.assertIsInstance(rendered, dict)
        self.assertEqual(rendered['target_position'], dict(x=12, z=-8))
        self.assertEqual(direct, original)

    def test_thinking_interrupt_payload_does_not_require_a_task_contract(self):
        payload = dict(encounter='zombie nearby', target_position=dict(x=2, y=96, z=1))
        resolved = DecisionCoordinates(messages(), 'thinking').resolve_message(parse(payload, 'interrupt'))
        delivered = json.loads(json.loads(resolved['tool_calls'][0]['function']['arguments'])['payload'])
        self.assertEqual(delivered['encounter'], payload['encounter'])


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_public_handoff_rejects_invalid_predicates_before_task_and_accepts_correction(self):
        invalid=[dict(item='minecraft:log'),dict(predicate=dict(items='minecraft:log')),
                 dict(item='#minecraft:missing_tag'),dict(predicate=dict(items='#minecraft:missing_tag')),
                 dict(item='minecraft:log',predicate=dict(items='oak_log')),
                 dict(item='diamond_pickaxe',enchantments=[dict(id='minecraft:not_a_real_enchantment',min_level=1)]),
                 dict(predicate=dict(items='diamond_pickaxe'),
                      enchantments=[dict(id='minecraft:not_a_real_enchantment',min_level=1)]),
                 dict(predicate=dict(items='#logs',predicates={'damage':dict(durability='good')}))]
        for wrapped in (False,True):
            for selector in invalid:
                with self.subTest(wrapped=wrapped,selector=selector):
                    tasks=TaskLifecycle(GameClock(clock=lambda:0))
                    transitions=[];turns=0
                    good=dict(overall_goal='Obtain cobblestone',subgoal='Collect wood',
                        success_conditions=[dict(kind='item',item='oak_log',count=3)])
                    bad=dict(good,success_conditions=[dict(kind='item',count=3,**selector)])
                    async def observe():
                        state=observation();state['item_tags']={'minecraft:logs':['minecraft:oak_log']}
                        await tasks.observe(state)
                        return state
                    class Thinking:
                        async def complete(inner,messages,tools):
                            nonlocal turns
                            turns+=1
                            self.assertIsNone(tasks.current)
                            self.assertEqual(transitions,[])
                            if turns==2:
                                feedback=next(json.loads(m['content']) for m in reversed(messages) if m['role']=='tool')
                                self.assertEqual(feedback['status'],'failed')
                                self.assertEqual(feedback['error']['code'],'invalid_task_conditions')
                            return dict(message=parse(bad if turns==1 else good))
                    class Task:
                        async def complete(inner,messages,tools):
                            self.assertEqual(turns,2)
                            self.assertEqual(len(transitions),1)
                            self.assertEqual(tasks.current['success_conditions'],[dict(kind='item',item='minecraft:oak_log',count=3)])
                            return dict(message=dict(role='assistant',content='done'))
                    def log(kind,data):
                        if kind=='harness_transition':
                            transitions.append(data);tasks.transition(data)
                    thinking=WorldCoordinateModel(Thinking(),mode='thinking',log=lambda *_:None) if wrapped else Thinking()
                    options=HarnessOptions(initial_mode=Mode.THINKING,max_turns=3,log=log,
                        prepare_entry=tasks.prepare_entry,modes={mode:ModeOptions(prompt=mode.value,observe=observe,
                            model=thinking if mode==Mode.THINKING else Task()) for mode in Mode})
                    result=await run_harness(options,'Obtain cobblestone')
                    self.assertEqual(result['mode'],'task')
                    self.assertEqual(result['switches'],1)

    async def test_native_infrastructure_failure_propagates_from_public_handoff(self):
        class Thinking:
            async def complete(inner,messages,tools):
                return dict(message=parse(dict(overall_goal='Survive',subgoal='Collect wood',dimension='overworld',
                    success_conditions=[dict(kind='item',item='oak_log',count=3)])))
        transitions=[]
        options=HarnessOptions(initial_mode=Mode.THINKING,max_turns=1,log=lambda kind,data:transitions.append(data)
            if kind=='harness_transition' else None,
            modes={mode:ModeOptions(prompt=mode.value,model=Thinking()) for mode in Mode})
        # Dependency, compiler and bridge failures are infrastructure failures,
        # never invalid_task_conditions feedback or an unknown assessment.
        for error in (FileNotFoundError('native asset missing'),RuntimeError('native bridge failed')):
            with self.subTest(error=type(error).__name__),patch('harness.item_predicates.query',side_effect=error):
                with self.assertRaises(type(error)):
                    await run_harness(options,'Survive')
        self.assertEqual(transitions,[])

    async def test_structured_empty_contract_reaches_task_with_bounded_budget_and_unknown_return(self):
        for wrapped in (False, True):
            for budget in (None, {}, dict(max_decisions=999, max_seconds=999)):
                with self.subTest(coordinate_boundary=wrapped, budget=budget):
                    await self.check_handoff(wrapped, budget)

    async def check_handoff(self, wrapped, budget):
        tasks = TaskLifecycle(GameClock(clock=lambda: 0), max_decisions=7, max_seconds=45,
                              goal='Obtain cobblestone')
        payload = dict(overall_goal='Obtain cobblestone', subgoal='Find wood',
                       success_conditions=[], budget=budget)

        class Thinking:
            async def complete(self, messages, tools):
                return dict(message=parse(payload))

        class Task:
            async def complete(inner, messages, tools):
                self.assertEqual(tasks.current['max_decisions'], 7)
                self.assertEqual(tasks.current['max_seconds'], 45)
                self.assertEqual(tasks.current['condition_assessment']['state'], 'unknown')
                contract = json.loads(tasks.current['contract'])
                self.assertEqual(contract['dimension'], 'overworld')
                self.assertIsNone(contract['target_position'])
                return dict(message=dict(role='assistant', content=None, tool_calls=[dict(id='return',
                    type='function', function=dict(name='switch_mode', arguments=json.dumps(dict(mode='thinking', payload=None))))]))

        async def observe():
            state = observation(); await tasks.observe(state); return state

        def log(kind, data):
            if kind == 'harness_transition': tasks.transition(data)

        thinking = WorldCoordinateModel(Thinking(), mode='thinking', log=lambda *_: None) if wrapped else Thinking()
        options = HarnessOptions(initial_mode=Mode.THINKING, max_turns=2, log=log,
            prepare_entry=tasks.prepare_entry, modes={mode: ModeOptions(prompt=mode.value, observe=observe,
                model=thinking if mode == Mode.THINKING else Task()) for mode in Mode})
        result = await run_harness(options, 'Obtain cobblestone')
        self.assertEqual(result['mode'], 'thinking')
        self.assertEqual(tasks.records[0]['condition_assessment']['state'], 'unknown')
        self.assertEqual(tasks.records[0]['end_kind'], 'returned')


if __name__ == '__main__':
    unittest.main()
