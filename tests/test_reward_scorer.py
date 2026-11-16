"""CPU evidence/counter fixtures and loopback HTTP; no real RM or learning."""
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from training.reward_evidence import model_evidence
from harness.identifiers import ModelIdentifiers
from training.reward_scorer import FrozenRewardScorer, RewardScoringError, settings
from training.task_rewards import account_scores
from training.thinking_segments import scoring_request
from tests.test_thinking_segments import collect_fixture, config_fixture, session_fixture
from tests.test_survival_fragments import GameDouble


class CounterFixture:
    identity = dict(mode='explicit-cpu-fixture', tokenizer_sha256='e'*64)
    def __init__(self, tokens=100): self.tokens = tokens
    def count(self, messages):
        return dict(local_template_tokens=self.tokens, extra_input_tokens=10,
                    input_budget_tokens=self.tokens+10, boundary='explicit CPU counter fixture')


def backend_config(endpoint):
    return dict(kind='api', provider='explicit-loopback-fixture', model='cpu-fixture-model',
                endpoint=endpoint, api_key_env='AIMC_RM_TEST_KEY')


def output_for(body):
    payload = json.loads(body['messages'][1]['content'])
    return dict(schema_version=payload['schema_version'], episode_id=payload['episode_id'],
        allocations=[dict(decision_id=item['decision_id'], milestones=[], process=[])
                     for item in payload['trajectory']])


def inline_evidence(entry):
    return [item for task in entry.get('tasks', []) for item in task['result']['evidence']] + entry['results']


class RewardScorerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests, self.responses = [], []
        owner = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['content-length'])))
                owner.requests.append(dict(body=body, authorization=self.headers.get('authorization')))
                response = owner.responses.pop(0) if owner.responses else output_for
                if callable(response): response = response(body)
                status = response.pop('_http_status', 200)
                envelope = response if 'choices' in response or status != 200 else dict(
                    id='explicit-http-fixture-response', model='reported-provider-model',
                    choices=[dict(message=dict(content=json.dumps(response)), finish_reason='stop')],
                    usage=dict(prompt_tokens=111, completion_tokens=50, total_tokens=161))
                self.send_response(status); self.send_header('x-request-id', 'fixture-request-id'); self.end_headers()
                self.wfile.write(json.dumps(envelope).encode())
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=lambda: self.server.serve_forever(poll_interval=.02), daemon=True)
        self.thread.start()
        self.endpoint = 'http://127.0.0.1:' + str(self.server.server_port) + '/chat/completions'
        self.env = patch.dict(os.environ, AIMC_RM_TEST_KEY='explicit-test-secret'); self.env.start()
        game = GameDouble(); session, _ = session_fixture(game)
        await collect_fixture(session)
        from training.thinking_segments import retained_episode
        self.episode = retained_episode(session, collection_reason='world_time_budget')

    async def asyncTearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(); self.env.stop()

    def scorer(self, *, tokens=100):
        return FrozenRewardScorer(backend_config(self.endpoint), counter=CounterFixture(tokens))

    async def test_http_protocol_uses_client_identity_and_records_actual_provenance(self):
        scorer = self.scorer(); request = scoring_request(self.episode, config_fixture(), scorer)
        output = await scorer.score(request)
        self.assertEqual(output['model'], scorer.identity)
        self.assertNotIn('checkpoint_sha256', output['model'])
        self.assertIsNone(output['model']['model_version'])
        call = self.requests[0]
        self.assertEqual(call['authorization'], 'Bearer explicit-test-secret')
        self.assertEqual(call['body']['max_tokens'], 8192)
        self.assertEqual(call['body']['response_format'], dict(type='json_object'))
        audit = scorer.last_audit; attempt = audit['attempts'][0]
        self.assertEqual(attempt['returned_metadata']['model'], 'reported-provider-model')
        self.assertEqual(attempt['response']['request_id'], 'fixture-request-id')
        self.assertEqual(attempt['usage_comparison']['provider_minus_local_template'], 11)
        self.assertNotIn('explicit-test-secret', json.dumps(audit))
        self.assertEqual(audit['status'], 'scored')
        self.assertEqual(account_scores(request, output)['scoring_status'], 'scored')

    async def test_short_reward_references_restore_original_owners_and_positive_credit_after_repair(self):
        scorer = self.scorer(); request = scoring_request(self.episode, config_fixture(), scorer)
        original = copy.deepcopy(request)
        owner = request['tasks'][0]
        raw_decision = owner['assigned_by_decision_id']
        raw_evidence = owner['environment_evidence'][0]['evidence_id']
        def allocate(body):
            payload = json.loads(body['messages'][1]['content'])
            entry = next(item for item in payload['trajectory'] if item.get('tasks'))
            output = output_for(body)
            allocation = next(item for item in output['allocations']
                              if item['decision_id'] == entry['decision_id'])
            allocation['process'] = [dict(evidence_id=entry['tasks'][0]['result']['evidence'][0]['evidence_id'], score=.01)]
            return output
        self.responses = [dict(schema_version='invalid'), allocate]
        output = await scorer.score(request)
        allocation = next(item for item in output['allocations'] if item['decision_id'] == raw_decision)
        self.assertEqual(allocation['process'], [dict(evidence_id=raw_evidence, score=.01)])
        self.assertEqual(output['episode_id'], request['episode_id'])
        self.assertEqual(account_scores(request, output)['scoring_status'], 'scored')
        self.assertEqual(request, original)
        inputs = [json.loads(call['body']['messages'][1]['content']) for call in self.requests]
        self.assertEqual(inputs[0], inputs[1])
        encoded = json.dumps(inputs[0])
        for value in (request['episode_id'], raw_decision, raw_evidence):
            self.assertNotIn(value, encoded)
        self.assertNotIn('facts', inputs[0])
        self.assertNotIn('assignment_id', encoded)

    async def test_short_references_do_not_allow_rewarding_one_contribution_twice(self):
        episode = copy.deepcopy(self.episode)
        evidence = episode['logical_tasks'][0]['environment_evidence']
        duplicate = copy.deepcopy(evidence[0]); duplicate['evidence_id'] = 'another-raw-evidence-id'
        evidence.append(duplicate)
        scorer = self.scorer(); request = scoring_request(episode, config_fixture(), scorer)
        def allocate_twice(body):
            payload = json.loads(body['messages'][1]['content'])
            entry = next(item for item in payload['trajectory'] if item.get('tasks'))
            original = entry['tasks'][0]['result']['evidence'][0]
            self.assertEqual(original['occurrences'], 2)
            output = output_for(body)
            owner = entry['decision_id']
            allocation = next(item for item in output['allocations'] if item['decision_id'] == owner)
            allocation['process'] = [dict(evidence_id=item['evidence_id'], score=.01)
                                     for item in (original, original)]
            return output
        self.responses = [allocate_twice, allocate_twice]
        with self.assertRaisesRegex(RewardScoringError, 'model_output_invalid'):
            await scorer.score(request)
        self.assertTrue(all('Repeated contribution' in attempt['validation_error']
                            for attempt in scorer.last_audit['attempts']))

    async def test_runtime_key_file_and_deepseek_options_do_not_expose_secret(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'key'; path.write_text('  file-only-test-secret\n')
            config = backend_config(self.endpoint)
            config.update(provider='deepseek', api_key_env=None, api_key_file=str(path), thinking='disabled')
            # Dependency-free validation never opens the credential file.
            with patch.object(Path, 'read_text', side_effect=AssertionError('credential read during validation')):
                settings(config)
            scorer = FrozenRewardScorer(config, counter=CounterFixture())
            request = scoring_request(self.episode, config_fixture(), scorer)
            await scorer.score(request)
            self.assertEqual(self.requests[-1]['authorization'], 'Bearer file-only-test-secret')
            self.assertEqual(self.requests[-1]['body']['thinking'], dict(type='disabled'))
            self.assertNotIn('file-only-test-secret', json.dumps(scorer.last_audit))
            self.assertNotIn('file-only-test-secret', json.dumps(scorer.identity))

    async def test_projection_omits_agent_reasoning_and_training_data_and_deduplicates_facts(self):
        episode = copy.deepcopy(self.episode)
        for step in episode['steps']:
            step['sample'].update(raw='forbidden raw reasoning', old_value='forbidden critic',
                token_ids=['forbidden tokens'], old_logprobs=['forbidden likelihoods'])
            step['sample']['message']['content'] = 'forbidden assistant reasoning'
            step['messages'] = [dict(content='forbidden private history')]
        episode['steps'][0]['environment_results'] = [
            dict(tool='inspect_block', status='succeeded', data=dict(name='stone'), call_id='first', started_at='t1'),
            dict(tool='inspect_block', status='succeeded', data=dict(name='stone'), call_id='second', started_at='t2')]
        scorer = self.scorer(); request = scoring_request(episode, config_fixture(), scorer)
        serialized = json.dumps(request)
        self.assertNotIn('forbidden', serialized)
        self.assertIn('calls', request['thinking_decisions'][0])
        identifiers = ModelIdentifiers()
        payload = model_evidence(request, identifiers=identifiers)
        self.assertEqual(payload['map_legend']['?'], 'unexpressed or unloaded')
        results = [item for item in inline_evidence(payload['trajectory'][0])
                   if item['fact'].get('tool') == 'inspect_block']
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['occurrences'], 2)
        self.assertEqual(results[0]['fact']['data'], dict(name='stone'))
        self.assertNotIn('forbidden', json.dumps(payload))
        self.assertNotIn('facts', payload); self.assertNotIn('process_evidence', payload)
        restored = identifiers.data(payload, decode=True, strict=True)
        expected = {(task.get('assigned_by_decision_id') or task.get('origin_thinking_decision_id'), item['contribution_id'])
                    for task in request['tasks'] for item in task['environment_evidence']}
        expected.update((item['decision_id'], item['contribution_id'])
                        for item in request['process_evidence'] if item['task_id'] is None)
        actual = {(entry['decision_id'], item['contribution_id']) for entry in restored['trajectory']
                  for item in inline_evidence(entry)}
        self.assertEqual(actual, expected)
        for entry in payload['trajectory']:
            for task in entry.get('tasks', []):
                self.assertNotIn('budget', task['content'])
                self.assertNotIn('assignment_id', task)

    async def test_shared_sections_are_defined_before_references_in_the_sent_prompt(self):
        episode = copy.deepcopy(self.episode)
        local_map = dict(origin=[0, 64, 0], radius=4,
                         layers=[dict(dy=dy, rows=['石 '*9]*9) for dy in (-1, 0, 1)])
        task = episode['logical_tasks'][0]
        task['initial_observation'] = dict(health=20, local_map=local_map)
        task['final_observation'] = dict(health=19, local_map=local_map)
        scorer = self.scorer(); request = scoring_request(episode, config_fixture(), scorer)
        await scorer.score(request)
        payload = json.loads(self.requests[0]['body']['messages'][1]['content'])
        defined, references = set(), []
        def visit(value):
            if isinstance(value, list):
                for item in value: visit(item)
            elif isinstance(value, dict):
                if 'section_id' in value: defined.add(value['section_id'])
                if 'same_as' in value:
                    self.assertIn(value['same_as'], defined)
                    references.append(value['same_as'])
                for item in value.values(): visit(item)
        visit(payload)
        self.assertTrue(references)

    async def test_map_equal_characters_at_different_world_origins_are_not_merged(self):
        episode = copy.deepcopy(self.episode)
        for i, task in enumerate(episode['logical_tasks']):
            task['initial_observation'] = dict(dimension='overworld', position=dict(x=i, y=64, z=0),
                local_map=dict(origin=[i, 64, 0], radius=0, layers=[dict(dy=0, rows=['木'])]))
        scorer = self.scorer(); request = scoring_request(episode, config_fixture(), scorer)
        payload = model_evidence(request)
        origins = [item['fact']['local_map']['origin'] for entry in payload['trajectory']
                   for item in inline_evidence(entry) if 'local_map' in item['fact']]
        self.assertIn([0, 64, 0], origins); self.assertIn([1, 64, 0], origins)

    async def test_later_milestone_can_credit_earlier_own_evidence_without_relaxing_ownership(self):
        episode = copy.deepcopy(self.episode)
        episode['raw_progress_events'].append(dict(kind='milestone', id='crafting_table', weight=1.))
        scorer = self.scorer(); request = scoring_request(episode, config_fixture(), scorer)
        # The earlier Task has no milestone event. It can cite a recorded world observation.
        earlier = request['tasks'][0]
        evidence = next(item for item in earlier['environment_evidence']
                        if item['evidence_id'].endswith('initial_observation'))
        output = dict(schema_version=request['schema_version'], episode_id=request['episode_id'], model=scorer.identity,
            allocations=[dict(decision_id=d['decision_id'], milestones=[], process=[]) for d in request['thinking_decisions']])
        output['allocations'][0]['milestones'] = [dict(id='crafting_table', score=.5, evidence_ids=[evidence['evidence_id']])]
        self.assertEqual(account_scores(request, output)['role_rewards'][0]['outcome_score'], .5)
        output['allocations'][1]['milestones'] = output['allocations'][0]['milestones']
        with self.assertRaisesRegex(ValueError, 'another decision'): account_scores(request, output)
        duplicate = copy.deepcopy(evidence)
        duplicate.update(evidence_id='duplicate-recorded-fact', task_id=request['tasks'][1]['task_id'])
        request['tasks'][1]['environment_evidence'].append(duplicate)
        request['process_evidence'].append(duplicate)
        output['allocations'][1]['milestones'] = [dict(id='crafting_table', score=.5, evidence_ids=[duplicate['evidence_id']])]
        with self.assertRaisesRegex(ValueError, 'Repeated contribution'): account_scores(request, output)

    async def test_invalid_output_repairs_once_then_stops_and_keeps_both_responses(self):
        self.responses = [lambda body: {**output_for(body), 'model': dict(frozen=True, checkpoint_sha256='f'*64)},
                          dict(schema_version='still-bad')]
        scorer = self.scorer(); request = scoring_request(self.episode, config_fixture(), scorer)
        with self.assertRaisesRegex(RewardScoringError, 'model_output_invalid'):
            await scorer.score(request)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(len(scorer.last_audit['attempts']), 2)
        self.assertTrue(all('validation_error' in item and 'response' in item for item in scorer.last_audit['attempts']))
        self.assertIn('failed program validation', self.requests[1]['body']['messages'][-1]['content'])

    async def test_training_failure_saves_input_both_outputs_errors_and_never_updates(self):
        from training.survival import train_fragments
        self.responses = [dict(schema_version='bad'), dict(schema_version='bad-again')]
        game = GameDouble(); session, policies = session_fixture(game)
        class WorldFixture:
            def __init__(self, config, policies, directory, *args, **kwargs):
                self.directory, self.level, self.collector = directory, 'explicit-rm-failure-fixture', session
                self.final_progress = None
            async def open(self): self.directory.mkdir()
            async def resume(self): self.collector.clock.resume()
            async def close(self): pass
        scorer = self.scorer()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch('training.survival.SurvivalWorld', WorldFixture), \
                 patch('training.survival.update_group') as update:
                with self.assertRaisesRegex(RewardScoringError, 'model_output_invalid'):
                    await train_fragments(config_fixture(), policies, None, directory,
                        dict(groups=[], optimizer_steps=0), dict(sha256='explicit-fixture'),
                        time.monotonic()+1000, scorer=scorer)
                update.assert_not_called()
            group = directory/'group-0000'
            self.assertTrue((directory/'world-0000/raw-segment.json').is_file())
            self.assertTrue((group/'reward-input.json').is_file())
            audit = json.loads((group/'reward-scorer-audit.json').read_text())
            self.assertEqual(len(audit['attempts']), 2)
            self.assertEqual(audit['error_kind'], 'model_output_invalid')
            self.assertEqual(json.loads((group/'reward-error.json').read_text())['error_kind'], 'model_output_invalid')
            self.assertEqual(json.loads((group/'episode.json').read_text())['external_reward_status'], 'pending')

    async def test_valid_repair_is_used_without_selecting_highest_score(self):
        self.responses = [dict(schema_version='bad'), output_for]
        scorer = self.scorer(); request = scoring_request(self.episode, config_fixture(), scorer)
        output = await scorer.score(request)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(scorer.last_audit['status'], 'scored')
        self.assertTrue(all(item['process'] == [] for item in output['allocations']))

    async def test_provider_http_error_is_not_a_model_repair_and_secrets_are_redacted(self):
        self.responses = [dict(_http_status=429, error='explicit-test-secret')]
        scorer = self.scorer(); request = scoring_request(self.episode, config_fixture(), scorer)
        with self.assertRaisesRegex(RewardScoringError, 'provider_http'): await scorer.score(request)
        self.assertEqual(len(self.requests), 1)
        self.assertNotIn('explicit-test-secret', json.dumps(scorer.last_audit))

    async def test_context_overflow_saves_full_earliest_decision_without_request_or_split(self):
        scorer = self.scorer(tokens=131072); request = scoring_request(self.episode, config_fixture(), scorer)
        with self.assertRaisesRegex(RewardScoringError, 'context_overflow'): await scorer.score(request)
        self.assertEqual(self.requests, [])
        self.assertEqual(scorer.last_audit['input']['trajectory'][0]['decision_id'], 'd1')
        self.assertEqual(len(scorer.last_audit['input']['trajectory']), len(self.episode['steps']))

    async def test_reported_actual_usage_overflow_is_provider_failure_without_retry(self):
        def too_large(body):
            return dict(model='fixture', choices=[dict(message=dict(content=json.dumps(output_for(body))))],
                usage=dict(prompt_tokens=131000, completion_tokens=100, total_tokens=131100))
        self.responses = [too_large]
        scorer = self.scorer(); request = scoring_request(self.episode, config_fixture(), scorer)
        with self.assertRaisesRegex(RewardScoringError, 'provider_usage_overflow'): await scorer.score(request)
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(scorer.last_audit['attempts'][0]['usage_comparison']['provider_exceeds_input_reserve'])

    async def test_api_estimation_needs_no_tokenizer_and_counts_repair_separately(self):
        self.responses = [dict(schema_version='bad'), output_for]
        scorer = FrozenRewardScorer(backend_config(self.endpoint))
        request = scoring_request(self.episode, config_fixture(), scorer)
        await scorer.score(request)
        self.assertEqual(scorer.identity['token_counting']['mode'], 'utf8_bytes_estimate')
        first, repair = [attempt['token_count'] for attempt in scorer.last_audit['attempts']]
        self.assertTrue(first['is_estimate'])
        serialized = json.dumps(self.requests[0]['body']['messages'], ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        self.assertEqual(first['estimated_input_tokens'], len(serialized.encode('utf-8')))
        self.assertEqual(first['input_budget_tokens'], first['estimated_input_tokens']+1024)
        self.assertGreater(repair['estimated_input_tokens'], first['estimated_input_tokens'])
        self.assertIn('not exact', first['boundary'])
        self.assertIn('provider_minus_estimate', scorer.last_audit['attempts'][0]['usage_comparison'])

    async def test_api_estimate_provider_context_rejection_stops_without_repair_or_splitting(self):
        self.responses = [dict(_http_status=400, error='provider fixture: maximum context length exceeded')]
        scorer = FrozenRewardScorer(backend_config(self.endpoint))
        request = scoring_request(self.episode, config_fixture(), scorer)
        with self.assertRaisesRegex(RewardScoringError, 'provider_http'): await scorer.score(request)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(len(scorer.last_audit['input']['trajectory']), len(self.episode['steps']))
        self.assertIn('maximum context length', scorer.last_audit['attempts'][0]['response']['body'])
        self.assertEqual(scorer.last_audit['error_kind'], 'provider_http')


class PreflightTests(unittest.TestCase):
    def test_api_context_is_explicit_and_independent_of_local_128k_window(self):
        self.assertEqual(settings(dict(kind='api',max_context_tokens=1048576))['max_context_tokens'],1048576)
        with self.assertRaises(ValueError):settings(dict(kind='local_service',max_context_tokens=1048576))

    def test_missing_configuration_and_secret_fail_without_requests_or_policy_loading(self):
        with self.assertRaisesRegex(ValueError, 'Configure Step 3'): FrozenRewardScorer(None)
        config = backend_config('http://127.0.0.1:1/chat/completions')
        local_counter = {**config, 'token_counting': dict(mode='local_tokenizer')}
        with self.assertRaisesRegex(ValueError, 'matching local tokenizer'): FrozenRewardScorer(local_counter)
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, 'environment variable'):
            FrozenRewardScorer(config, counter=CounterFixture())

    def test_api_cannot_claim_checkpoint_or_credentials_in_url(self):
        with self.assertRaises(ValueError): settings(dict(kind='api', checkpoint_sha256='f'*64))
        with self.assertRaises(ValueError): settings(dict(endpoint='https://key:secret@example.com/chat/completions'))
        self.assertEqual(settings()['max_context_tokens'], 131072)


if __name__ == '__main__': unittest.main()
