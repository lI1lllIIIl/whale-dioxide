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
    return dict(schema_version='thinking-boundary-rewards-v3',
        allocations=[dict(interval_index=item['index'], milestones=[], process=0.)
                     for item in payload['intervals']])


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

    async def test_full_inventory_machine_metadata_never_reaches_final_api_messages(self):
        from tests.test_rl_followup import serialized_items, observed_inventory
        raw=await observed_inventory(serialized_items())
        episode=copy.deepcopy(self.episode)
        for step in episode['steps']:step['observation_before']=copy.deepcopy(raw)
        episode['final_observation']=raw
        scorer=self.scorer();await scorer.score(scoring_request(episode,config_fixture(),scorer))
        sent=self.requests[-1]['body']['messages']
        text=json.dumps(sent)
        for key in ('known_components','components_complete','_predicate','item_tags'):
            self.assertNotIn(key,text)
        payload=json.loads(sent[1]['content'])
        for state in payload['states']:self.assertLess(len(json.dumps(state)),16000)
        self.assertEqual(raw['inventory_items'][0]['_predicate']['components_complete'],True)

    async def test_final_api_messages_depend_only_on_boundary_states_and_scoring_config(self):
        scorer = self.scorer()
        request = scoring_request(self.episode, config_fixture(), scorer)
        await scorer.score(request)
        original = copy.deepcopy(self.requests[-1]['body']['messages'])
        episode = copy.deepcopy(self.episode)
        for task in episode['logical_tasks']:
            task.update(contract='UNTRUSTED_TASK_TEXT', environment_results=[dict(error='UNTRUSTED_TOOL')],
                        environment_evidence=[], initial_observation=dict(health=1), final_observation=dict(health=2))
        for step in episode['steps']:
            step.update(environment_results=[dict(error='UNTRUSTED_LOG')], messages=[],
                        environment_transition=dict(observation=dict(health=3)))
            step['sample'].update(raw='UNTRUSTED_OUTPUT')
        episode['decision_evidence'] = []
        await scorer.score(scoring_request(episode, config_fixture(), scorer))
        self.assertEqual(original, self.requests[-1]['body']['messages'])
        payload = json.loads(original[1]['content'])
        self.assertEqual(set(payload), {'goal','available_milestones','process_pool','states','intervals'})
        self.assertEqual(len(payload['states']), len(episode['steps'])+1)
        self.assertEqual(payload['intervals'], [dict(index=i,before=i,after=i+1) for i in range(len(episode['steps']))])
        self.assertNotIn('UNTRUSTED', json.dumps(original))
        for step in episode['steps']:
            self.assertNotIn(step['decision_id'], json.dumps(original))

    async def test_unknown_and_terminal_states_do_not_backfill_history(self):
        episode = copy.deepcopy(self.episode)
        episode['steps'][0].update(observation_before=None, boundary_progress=None)
        episode['steps'][1].update(observation_before=dict(health=19.12345),
            boundary_progress=dict(deaths=None, completed_milestones=None, completed_advancements=None, advancements_ready=False))
        episode.update(final_observation=dict(health=0, alive=False),
            final_boundary_progress=dict(deaths=2, completed_milestones=['cobblestone'],
                completed_advancements=['minecraft:story/mine_stone'], advancements_ready=True))
        scorer = self.scorer(); await scorer.score(scoring_request(episode, config_fixture(), scorer))
        states = json.loads(self.requests[-1]['body']['messages'][1]['content'])['states']
        self.assertEqual(states[0]['observation_status'], 'unknown')
        self.assertIsNone(states[0]['inventory']); self.assertIsNone(states[0]['deaths'])
        self.assertEqual(states[1]['health'], 19.12); self.assertIsNone(states[1]['deaths'])
        self.assertIsNone(states[1]['inventory'])
        self.assertFalse(states[-1]['alive']); self.assertEqual(states[-1]['deaths'], 2)
        self.assertNotIn('observed_at', states[-1])

    async def test_death_details_never_change_model_messages(self):
        scorer = self.scorer(); request = scoring_request(self.episode, config_fixture(), scorer)
        await scorer.score(request); before = self.requests[-1]['body']['messages']
        episode = copy.deepcopy(self.episode)
        episode['raw_progress_events'] = [dict(kind='death', component='base', death=1,
            thinking_decision_id=episode['steps'][0]['decision_id'], reward=-.05, diagnostic='private death detail')]
        changed = scoring_request(episode, config_fixture(), scorer)
        await scorer.score(changed)
        self.assertEqual(before, self.requests[-1]['body']['messages'])
        self.assertEqual(len(changed['deaths']), 1)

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
        self.assertTrue(all(item['process'] == 0 for item in output['allocations']))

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
        self.assertEqual(scorer.last_audit['input']['intervals'][0], dict(index=0,before=0,after=1))
        self.assertEqual(len(scorer.last_audit['input']['intervals']), len(self.episode['steps']))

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
        self.assertEqual(len(scorer.last_audit['input']['intervals']), len(self.episode['steps']))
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
