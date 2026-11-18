"""Offline end-to-end planning handoffs; no model, GPU or Minecraft server."""
import copy
import json
import time
import unittest

from harness.runner import Mode
from harness.native_item_predicates import prepare
from tests.test_survival_eval import FrozenPolicy, rollout
from tests.test_survival_fragments import GameDouble, PolicyDouble, collector


DIAGNOSTIC = 'PRIVATE_PATH_DIAGNOSTIC_' * 100


class ReturnGame(GameDouble):
    def __init__(self, *, death=False, clear_on_return=False, null_return=False):
        super().__init__()
        self.death, self.clear_on_return = death, clear_on_return
        self.null_return = null_return
        self.returned = self.death_sent = False
        self.note = self.note_request = None

    def observation(self):
        value = super().observation()
        count = 0 if self.death or self.clear_on_return and self.returned else self.gathers
        value.update(inventory=dict(oak_log=count), equipment={}, offhand_item=None,
                     inventory_items=[dict(name='oak_log', count=count, slot=9)] if count else [])
        if self.death and self.gathers: value['health'] = 0
        return value

    async def execute(self, call, args):
        result = await super().execute(call, args)
        result['data']['navigation_diagnostic'] = DIAGNOSTIC
        return result

    async def progress(self):
        value = await super().progress()
        if self.death and self.gathers and not self.death_sent:
            value['events'] = [dict(kind='death', component='base', death=1, occurred_at_unix_ms=time.time()*1000)]
            self.death_sent = True
        return value


class ReturnPolicy:
    def sample(self, ids, tools, seed, **kwargs):
        if self.mode == Mode.TASK and not tools and self.game.note:
            self.game.note_request = copy.deepcopy(self.last_messages)
            return dict(message=dict(role='assistant', content=json.dumps(dict(note=self.game.note))),
                        parse_error=None, finish_reason='stop')
        sample = super().sample(ids, tools, seed, **kwargs)
        call = sample['message']['tool_calls'][0]
        arguments = json.loads(call['function']['arguments'])
        if self.mode == Mode.TASK and arguments.get('mode') == 'thinking':
            # Old model-authored reports must remain auditable, but must not
            # override program assessment or enter the planning prompt.
            arguments['payload'] = (dict(note=self.game.note) if self.game.note else None if self.game.null_return
                                    else json.dumps(dict(outcome='success', recent_results=[DIAGNOSTIC])))
            call['function']['arguments'] = json.dumps(arguments)
            self.game.returned = True
        return sample


class FrozenReturnPolicy(ReturnPolicy, FrozenPolicy):
    pass


class TrainingReturnPolicy(ReturnPolicy, PolicyDouble):
    pass


def user_values(messages):
    return [json.loads(message['content']) for message in messages if message['role'] == 'user']


class TaskReturnTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Real worlds prepare the codec before their clock/deadline starts.
        await prepare()

    async def run_session(self, backend, ending, conditions, *, clear_on_return=False, null_return=False, note=None):
        game = ReturnGame(death=ending == 'death', clear_on_return=clear_on_return, null_return=null_return)
        game.note = note
        policy_type = FrozenReturnPolicy if backend == 'evaluation' else TrainingReturnPolicy
        policies = {mode: policy_type(mode, game, finish_after=2 if ending == 'voluntary' else None)
                    for mode in Mode}
        policies[Mode.THINKING].contract['success_conditions'] = conditions
        if backend == 'evaluation':
            session = rollout(game, policies)
            session.tasks.max_decisions = 3 if ending == 'voluntary' else 1
            session.c['max_turns'] = 12
            session.options.max_turns = 13
            session.options.coordinate_binding = True
            await session.evaluate()
        else:
            session, _ = collector(game, mode=Mode.THINKING, limit=3, policies=policies,
                                   task_max_decisions=3 if ending == 'voluntary' else 1)
            session.options.coordinate_binding = True
            await session.collect()
        return game, session, policies

    async def test_both_paths_return_state_and_three_valued_status_without_raw_results(self):
        for backend in ('evaluation', 'training'):
            for ending, count, expected in (
                    ('budget', 1, 'satisfied'), ('budget', 99, 'unsatisfied'),
                    ('budget', None, 'unknown'), ('voluntary', 1, 'satisfied'), ('death', 1, 'unsatisfied')):
                with self.subTest(backend=backend, ending=ending, count=count):
                    conditions = [dict(kind='item', item='oak_log', count=count)] if count else None
                    game, session, policies = await self.run_session(backend, ending, conditions)
                    requests = policies[Mode.THINKING].requests[1:]
                    self.assertTrue(requests)
                    for request in requests:
                        self.assertNotIn(DIAGNOSTIC, json.dumps(request))
                        values = user_values(request)
                        observation = [v for v in values if v.get('kind') == 'observation'][-1]
                        self.assertNotIn('logical_task', observation)
                        self.assertIn('inventory_items', observation['state'])
                        for entry in values:
                            if entry.get('kind') not in ('mode_entry', 'historical_mode_entry'): continue
                            try: report = json.loads(entry['payload'])
                            except (TypeError, ValueError): continue  # Initial overall goal.
                            self.assertEqual(set(report), {'kind', 'overall_goal', 'task_id', 'end_reason', 'condition_state'})
                    report = json.loads(next(v for v in user_values(requests[0]) if v.get('kind') == 'mode_entry')['payload'])
                    self.assertEqual(report['condition_state'], expected)
                    self.assertEqual(report['end_reason'], dict(budget='task_budget_expired',
                                                               voluntary='model_handoff', death='death')[ending])
                    self.assertRegex(report['task_id'], r'^t[1-9][0-9]*$')
                    restored = session.runtime.identifiers.data(report, decode=True, strict=True)
                    self.assertEqual(restored['task_id'], session.tasks.records[0]['task_id'])
                    self.assertIn(DIAGNOSTIC, json.dumps(session.tasks.records[0]['environment_results']))
                    self.assertIn(DIAGNOSTIC, json.dumps(game.events))
                    if ending == 'voluntary':
                        raw = [d for kind, d in game.events if kind == 'harness_model_response' and d['mode'] == 'task']
                        self.assertIn('recent_results', json.dumps(raw))

    async def test_null_model_return_gets_a_program_report_with_unknown_exploration_status(self):
        for backend in ('evaluation', 'training'):
            with self.subTest(backend=backend):
                game, _, policies = await self.run_session(backend, 'voluntary', None, null_return=True)
                values = user_values(policies[Mode.THINKING].requests[1])
                report = json.loads(next(v for v in values if v.get('kind') == 'mode_entry')['payload'])
                self.assertEqual(report['condition_state'], 'unknown')
                self.assertEqual(report['end_reason'], 'model_handoff')
                calls = [call for kind, data in game.events if kind == 'harness_model_response' and data['mode'] == 'task'
                         for call in data['reply']['message']['tool_calls'] if call['function']['name'] == 'switch_mode']
                self.assertIsNone(json.loads(calls[0]['function']['arguments'])['payload'])

    async def test_brief_note_voluntary_and_forced_read_only_round(self):
        note = 'The route ended at a dead end.'
        for backend in ('evaluation', 'training'):
            for ending in ('voluntary', 'budget', 'death'):
                with self.subTest(backend=backend, ending=ending):
                    game, session, policies = await self.run_session(backend, ending, None, note=note)
                    values = user_values(policies[Mode.THINKING].requests[1])
                    report = json.loads(next(v for v in values if v.get('kind') == 'mode_entry')['payload'])
                    self.assertEqual(report.get('note'), None if ending == 'death' else note)
                    self.assertEqual(session.tasks.records[0].get('return_note'), report.get('note'))
                    generated_notes = [data for kind, data in game.events if kind == 'task_return_note'
                                       and data['task_id'] == session.tasks.records[0]['task_id']]
                    if ending == 'budget':
                        self.assertEqual(len(generated_notes), 1)
                        self.assertFalse(generated_notes[0]['eligible_for_update'])
                        self.assertEqual(generated_notes[0]['end_reason'], 'task_budget_expired')
                        self.assertIn('There are no tools.', game.note_request[0]['content'])
                        self.assertIn('observation', {value['kind'] for value in user_values(game.note_request)})
                        self.assertEqual(session.tasks.records[0]['decisions'], 1)
                    else:
                        self.assertEqual(generated_notes, [])

    async def test_status_uses_the_new_thinking_state_without_rewriting_task_evidence(self):
        for backend in ('evaluation', 'training'):
            with self.subTest(backend=backend):
                _, session, policies = await self.run_session(backend, 'voluntary',
                    [dict(kind='item', item='oak_log', count=1)], clear_on_return=True)
                values = user_values(policies[Mode.THINKING].requests[1])
                report = json.loads(next(v for v in values if v.get('kind') == 'mode_entry')['payload'])
                observation = [v for v in values if v.get('kind') == 'observation'][-1]
                self.assertEqual(observation['state']['inventory']['oak_log'], 0)
                self.assertEqual(report['condition_state'], 'unsatisfied')
                ended = copy.deepcopy(session.tasks.records[0])
                self.assertEqual(ended['condition_assessment']['state'], 'satisfied')
                self.assertEqual(ended['final_observation']['inventory']['oak_log'], 1)
                await session.tasks.observe(observation['state'])
                self.assertEqual(session.tasks.records[0], ended)
                later = policies[Mode.THINKING].requests[2]
                prior_reports = [json.loads(v['payload']) for v in user_values(later)
                                 if v.get('kind') == 'historical_mode_entry' and v.get('from') == 'task']
                prior = next(v for v in prior_reports if v['task_id'] == report['task_id'])
                self.assertEqual(prior, report)


if __name__ == '__main__':
    unittest.main()
