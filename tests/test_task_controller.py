import asyncio
import json
import unittest

from harness.game_tools import validate, TOOLS
from harness.model import validate_model_options
from harness.model_coordinates import WorldCoordinateModel
from harness.runner import HarnessError, HarnessOptions, Mode, ModeOptions, run_harness
from harness.native_item_predicates import prepare
from harness.task_conditions import validate_conditions
from harness.interrupts import combat_manager
from harness.task_controller import InterruptGuardModel, TaskBudgetController, TaskBudgetModel


class TaskControllerTests(unittest.TestCase):
    def test_validate_model_options_allows_openai_client_cancellation(self):
        validate_model_options({
            'endpoint_env': 'E',
            'model_env': 'M',
            'api_key_env': 'K',
            'timeout_ms': 10000,
            'max_completion_tokens': 1024,
            'cancellation': 'client',
        })

    def test_schema_validation_includes_field_path_and_range(self):
        spec = next(t for t in TOOLS if t['name'] == 'find_blocks')
        with self.assertRaises(HarnessError) as caught:
            validate(spec['parameters'], {'block': 'oak_log', 'radius': 128, 'limit': 10})
        self.assertIn('arguments.radius', str(caught.exception))
        self.assertIn('64', str(caught.exception))

    def test_item_condition_error_includes_example(self):
        with self.assertRaises(ValueError) as caught:
            validate_conditions([{'kind': 'item', 'count': 4}])
        self.assertIn('minecraft:oak_log', str(caught.exception))

    def test_task_budget_controller_enforces_max_decisions_and_returns_report(self):
        async def run_case():
            await prepare()
            controller = TaskBudgetController(default_max_decisions=24, default_max_seconds=300)
            seen_thinking_entries = []
            seen_logical_tasks = []
            task_calls = 0

            class ThinkingStub:
                def __init__(self):
                    self.turn = 0

                async def complete(self, messages, tools):
                    self.turn += 1
                    for m in messages:
                        if m['role'] == 'user':
                            try:
                                val = json.loads(m['content'])
                                if val.get('kind') == 'mode_entry':
                                    seen_thinking_entries.append(val)
                            except Exception:
                                pass
                    if self.turn == 1:
                        return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                            'id': 'sw1', 'type': 'function', 'function': {
                                'name': 'switch_mode',
                                'arguments': json.dumps({
                                    'mode': 'task',
                                    'payload': {
                                        'overall_goal': 'Gather logs',
                                        'subgoal': 'Mine 4 oak logs',
                                        'success_conditions': [{'kind': 'item', 'item': 'oak_log', 'count': 4}],
                                        'budget': {'max_decisions': 2, 'max_seconds': 60},
                                    },
                                }),
                            },
                        }]}}
                    return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': 'sw2', 'type': 'function', 'function': {
                            'name': 'switch_mode',
                            'arguments': json.dumps({
                                'mode': 'task',
                                'payload': {'overall_goal': 'Gather logs', 'subgoal': 'Done', 'budget': {'max_decisions': 2}},
                            }),
                        },
                    }]}}

            class TaskStub:
                async def complete(self, messages, tools):
                    nonlocal task_calls
                    task_calls += 1
                    obs = json.loads(messages[-1]['content'])
                    seen_logical_tasks.append(obs.get('logical_task'))
                    return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': f'obs{task_calls}', 'type': 'function',
                        'function': {'name': 'observe', 'arguments': '{}'},
                    }]}}

            class InterruptStub:
                async def complete(self, messages, tools):
                    return {'message': {'role': 'assistant', 'content': 'ok'}}

            async def observe():
                return {
                    'connected': True, 'alive': True, 'ready': True, 'dimension': 'overworld',
                    'position': {'x': 0.5, 'y': 64.0, 'z': 0.5},
                    'inventory': {'oak_log': 1}, 'equipment': {}, 'offhand_item': None,
                    'inventory_items': [{'name': 'oak_log', 'count': 1, 'slot': 36}],
                    'last_death': None,
                }

            async def execute(call, args):
                return {'call_id': call['id'], 'tool': call['function']['name'], 'status': 'succeeded', 'data': {}}

            observe_spec = next(t for t in TOOLS if t['name'] == 'observe')
            modes = {
                Mode.THINKING: ModeOptions(model=WorldCoordinateModel(ThinkingStub(), mode='thinking', log=lambda *_: None),
                                           prompt='thinking', tools=[], execute=execute, observe=observe),
                Mode.TASK: ModeOptions(model=TaskBudgetModel(WorldCoordinateModel(TaskStub(), mode='task', log=lambda *_: None), controller),
                                       prompt='task', tools=[observe_spec], execute=execute, observe=observe),
                Mode.INTERRUPT: ModeOptions(model=WorldCoordinateModel(InterruptStub(), mode='interrupt', log=lambda *_: None),
                                            prompt='interrupt', tools=[], execute=execute, observe=observe),
            }
            options = HarnessOptions(modes=modes, initial_mode=Mode.THINKING, max_turns=5,
                                     coordinate_binding=True, prepare_entry=controller.prepare_entry)
            res = await run_harness(options, 'Gather logs')
            self.assertEqual(task_calls, 2)
            self.assertEqual([lt['decisions_remaining'] for lt in seen_logical_tasks], [2, 1])
            self.assertEqual(seen_logical_tasks[0]['condition_assessment']['state'], 'unsatisfied')
            report = json.loads(seen_thinking_entries[-1]['payload'])
            self.assertEqual(report['kind'], 'task_return')
            self.assertEqual(report['end_reason'], 'task_budget_expired')
            self.assertEqual(report['condition_state'], 'unsatisfied')
            self.assertGreaterEqual(res['switches'], 2)

        asyncio.run(run_case())


    def test_task_budget_controller_returns_on_death(self):
        async def run_death():
            await prepare()
            controller = TaskBudgetController()
            thinking_reports = []

            class ThinkingStub:
                def __init__(self):
                    self.turn = 0

                async def complete(self, messages, tools):
                    self.turn += 1
                    for m in messages:
                        if m['role'] == 'user':
                            try:
                                v = json.loads(m['content'])
                                if v.get('kind') == 'mode_entry':
                                    thinking_reports.append(v)
                            except Exception:
                                pass
                    if self.turn == 1:
                        return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                            'id': 'sw1', 'type': 'function', 'function': {
                                'name': 'switch_mode',
                                'arguments': json.dumps({
                                    'mode': 'task',
                                    'payload': {'overall_goal': 'Survive', 'subgoal': 'Mine', 'budget': {'max_decisions': 5}},
                                }),
                            },
                        }]}}
                    return {'message': {'role': 'assistant', 'content': 'done'}}

            class TaskStub:
                async def complete(self, messages, tools):
                    raise AssertionError('Task model should not run after death')

            class InterruptStub:
                async def complete(self, messages, tools):
                    return {'message': {'role': 'assistant', 'content': 'ok'}}

            calls = 0

            async def observe():
                nonlocal calls
                calls += 1
                death = {'pos': [1, 64, 1], 't': 999} if calls >= 2 else None
                return {
                    'connected': True, 'alive': True, 'ready': True, 'dimension': 'overworld',
                    'position': {'x': 0.5, 'y': 64.0, 'z': 0.5},
                    'inventory': {}, 'equipment': {}, 'offhand_item': None, 'inventory_items': [],
                    'last_death': death,
                }

            async def execute(call, args):
                return {'call_id': call['id'], 'tool': call['function']['name'], 'status': 'succeeded', 'data': {}}

            observe_spec = next(t for t in TOOLS if t['name'] == 'observe')
            modes = {
                Mode.THINKING: ModeOptions(model=WorldCoordinateModel(ThinkingStub(), mode='thinking', log=lambda *_: None),
                                           prompt='thinking', tools=[], execute=execute, observe=observe),
                Mode.TASK: ModeOptions(model=TaskBudgetModel(WorldCoordinateModel(TaskStub(), mode='task', log=lambda *_: None), controller),
                                       prompt='task', tools=[observe_spec], execute=execute, observe=observe),
                Mode.INTERRUPT: ModeOptions(model=WorldCoordinateModel(InterruptStub(), mode='interrupt', log=lambda *_: None),
                                            prompt='interrupt', tools=[], execute=execute, observe=observe),
            }
            options = HarnessOptions(modes=modes, initial_mode=Mode.THINKING, max_turns=4,
                                     coordinate_binding=True, prepare_entry=controller.prepare_entry)
            await run_harness(options, 'Survive')
            report = json.loads(thinking_reports[-1]['payload'])
            self.assertEqual(report['end_reason'], 'task_death')

        asyncio.run(run_death())


    def test_interrupt_guard_exits_after_max_deaths_and_clears_manager_frame(self):
        async def run_guard():
            manager = combat_manager(quiet_seconds=2)
            thinking_payloads = []
            thinking_turns = 0

            class ThinkingStub:
                async def complete(self, messages, tools):
                    nonlocal thinking_turns
                    thinking_turns += 1
                    for m in messages:
                        if m['role'] == 'user':
                            try:
                                v = json.loads(m['content'])
                                if v.get('kind') == 'mode_entry' and v.get('to') == 'thinking':
                                    thinking_payloads.append(v)
                            except Exception:
                                pass
                    if thinking_turns == 1:
                        return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                            'id': 'enter-int', 'type': 'function',
                            'function': {'name': 'switch_mode', 'arguments': json.dumps({'mode': 'interrupt', 'payload': {'reason': 'combat'}})},
                        }]}}
                    return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': 'replan', 'type': 'function',
                        'function': {'name': 'switch_mode', 'arguments': json.dumps({'mode': 'task', 'payload': {'overall_goal': 'Survive', 'subgoal': 'Replan'}})},
                    }]}}

            class TaskDoneStub:
                async def complete(self, messages, tools):
                    return {'message': {'role': 'assistant', 'content': 'done'}}

            class InterruptStub:
                def __init__(self):
                    self.calls = 0
                async def complete(self, messages, tools):
                    self.calls += 1
                    return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': f'obs-{self.calls}', 'type': 'function',
                        'function': {'name': 'observe', 'arguments': '{}'},
                    }]}}

            death_t = 0
            async def observe():
                nonlocal death_t
                death_t += 100
                return {
                    'connected': True, 'alive': True, 'ready': True, 'dimension': 'overworld',
                    'position': {'x': 0.5, 'y': 64.0, 'z': 0.5},
                    'inventory': {}, 'equipment': {}, 'offhand_item': None, 'inventory_items': [],
                    'last_death': {'pos': [0, 64, 0], 't': death_t},
                }

            async def execute(call, args):
                return {'call_id': call['id'], 'tool': call['function']['name'], 'status': 'succeeded', 'data': {}}

            observe_spec = next(t for t in TOOLS if t['name'] == 'observe')
            guard = InterruptGuardModel(WorldCoordinateModel(InterruptStub(), mode='interrupt', log=lambda *_: None),
                                        max_decisions=12, max_deaths=2, max_seconds=60)
            modes = {
                Mode.THINKING: ModeOptions(model=WorldCoordinateModel(ThinkingStub(), mode='thinking', log=lambda *_: None),
                                           prompt='thinking', tools=[], execute=execute, observe=observe),
                Mode.TASK: ModeOptions(model=WorldCoordinateModel(TaskDoneStub(), mode='task', log=lambda *_: None),
                                       prompt='task', tools=[observe_spec], execute=execute, observe=observe),
                Mode.INTERRUPT: ModeOptions(model=guard, prompt='interrupt', tools=[observe_spec], execute=execute, observe=observe),
            }
            options = HarnessOptions(modes=modes, initial_mode=Mode.THINKING, max_turns=6,
                                     coordinate_binding=True, interrupts=manager)
            res = await run_harness(options, 'Survive')
            self.assertEqual(res['reason'], 'model_finished')
            self.assertEqual(thinking_turns, 2)
            self.assertIsNone(manager.frame)
            ret = json.loads(thinking_payloads[-1]['payload'])
            self.assertEqual(ret['reason'], 'interrupt_death_limit')
            self.assertEqual(ret['deaths_in_interrupt'], 2)

        asyncio.run(run_guard())

    def test_interrupt_death_limit_grants_thinking_replan_grace(self):
        async def run_grace():
            manager = combat_manager(quiet_seconds=2)
            thinking_turns = 0

            class ThinkingStub:
                async def complete(self, messages, tools):
                    nonlocal thinking_turns
                    thinking_turns += 1
                    if thinking_turns == 1:
                        return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                            'id': 'enter-int', 'type': 'function',
                            'function': {'name': 'switch_mode', 'arguments': json.dumps({'mode': 'interrupt', 'payload': {'reason': 'combat'}})},
                        }]}}
                    # Simulate a damage tick arriving while thinking is planning after interrupt_death_limit.
                    manager.feed(dict(seq=10 + thinking_turns, type='damage_source', responsible_entity_id=99))
                    return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': 'replan', 'type': 'function',
                        'function': {'name': 'switch_mode', 'arguments': json.dumps({'mode': 'task', 'payload': {'overall_goal': 'Survive', 'subgoal': 'Escape'}})},
                    }]}}

            class TaskDoneStub:
                async def complete(self, messages, tools):
                    return {'message': {'role': 'assistant', 'content': 'escaped'}}

            class InterruptStub:
                def __init__(self):
                    self.c = 0
                async def complete(self, messages, tools):
                    self.c += 1
                    return {'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': f'o-{self.c}', 'type': 'function',
                        'function': {'name': 'observe', 'arguments': '{}'},
                    }]}}

            dt = 0
            async def observe():
                nonlocal dt
                dt += 100
                return {'connected': True, 'alive': True, 'ready': True, 'dimension': 'overworld',
                        'position': {'x': 0.5, 'y': 64.0, 'z': 0.5}, 'inventory': {}, 'equipment': {},
                        'offhand_item': None, 'inventory_items': [], 'last_death': {'pos': [0, 64, 0], 't': dt}}

            async def execute(call, args):
                return {'call_id': call['id'], 'tool': call['function']['name'], 'status': 'succeeded', 'data': {}}

            obs_spec = next(t for t in TOOLS if t['name'] == 'observe')
            guard = InterruptGuardModel(WorldCoordinateModel(InterruptStub(), mode='interrupt', log=lambda *_: None),
                                        max_decisions=12, max_deaths=2, max_seconds=60)
            modes = {
                Mode.THINKING: ModeOptions(model=WorldCoordinateModel(ThinkingStub(), mode='thinking', log=lambda *_: None),
                                           prompt='thinking', tools=[], execute=execute, observe=observe),
                Mode.TASK: ModeOptions(model=WorldCoordinateModel(TaskDoneStub(), mode='task', log=lambda *_: None),
                                       prompt='task', tools=[obs_spec], execute=execute, observe=observe),
                Mode.INTERRUPT: ModeOptions(model=guard, prompt='interrupt', tools=[obs_spec], execute=execute, observe=observe),
            }
            options = HarnessOptions(modes=modes, initial_mode=Mode.THINKING, max_turns=6,
                                     coordinate_binding=True, interrupts=manager)
            res = await run_harness(options, 'Survive')
            self.assertEqual(res['reason'], 'model_finished')
            self.assertEqual(manager.replan_grace_until, 0.0)
            self.assertEqual(manager.pending, [])

        asyncio.run(run_grace())

if __name__ == '__main__':
    unittest.main()
