"""Pair integrity and first-decision-only delay, without loading a model."""
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from scripts.experiments.interrupt_latency_pairs import (
    FirstDecisionDelay, QuotaScript, measurements, planned_cases,
)
from scripts.experiments.interrupt_scripted_baseline import ImmediateScript, fixtures
from training.config import ROOT
from training.interrupt_scenarios import generate, validate
from training.interrupt_eval import score_case
from scripts.experiments.interrupt_latency_report import analyze


class PairContracts(unittest.IsolatedAsyncioTestCase):
    def test_fixtures_preserve_original_scenes_and_paired_rng(self):
        simple = list(fixtures())
        settings = json.loads((ROOT / 'configs/interrupt/scenarios-v2.json').read_text())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(2):
                group = root / 'runs/interrupt-ppo-grpo-20261111-v1-base-eval' / f'group-{index+1:04d}'
                (group / 'worker-00').mkdir(parents=True)
                (group / 'worker-00/payload.json').write_text(json.dumps(dict(settings=settings)))
                (group / 'scene.private.json').write_text(json.dumps(generate(settings, 20261110, index, 'eval')))
            with patch('scripts.experiments.interrupt_latency_pairs.ROOT', root), \
                    patch('scripts.experiments.interrupt_latency_pairs.fixtures', return_value=iter(simple)):
                items = list(planned_cases())
        self.assertEqual(len(items), 8)
        for item in items:
            validate(item['spec'], item['settings'])
        for offset in (4, 6):
            self.assertEqual(items[offset]['spec'], items[offset + 1]['spec'])
            self.assertNotEqual(items[offset]['sampling_seed'], items[offset + 1]['sampling_seed'])

    async def test_delay_occurs_only_once_and_reset_restarts_it(self):
        inner = ImmediateScript('escape', 'creeper')
        delayed = FirstDecisionDelay(inner, 2.75)
        messages = [dict(role='user', content=json.dumps(dict(state=dict(
            position=dict(x=.5, z=.5), nearby_entities=[dict(name='creeper', id=7,
            position=dict(x=8.5, z=.5))]))))]
        with patch('scripts.experiments.interrupt_latency_pairs.asyncio.sleep', new_callable=AsyncMock) as sleep:
            delayed.reset_case(1)
            first = await delayed.complete(messages, [])
            second = await delayed.complete(messages, [])
            self.assertEqual(first['message']['tool_calls'][0]['function']['name'], 'navigate')
            self.assertEqual(second['message']['tool_calls'][0]['function']['name'], 'switch_mode')
            sleep.assert_awaited_once_with(2.75)
            delayed.reset_case(1)
            await delayed.complete(messages, [])
            self.assertEqual(sleep.await_count, 2)

    def test_invalid_latency_rejected(self):
        for value in (-1, float('nan'), float('inf'), 121):
            with self.assertRaises(ValueError):
                FirstDecisionDelay(None, value)

    async def test_quota_script_uses_visible_target_and_confirmed_kill(self):
        client = QuotaScript({'zombie': 1})
        client.reset_case(1)
        state = dict(position=dict(x=.5, z=.5), nearby_entities=[
            dict(name='zombie', id=42, type='hostile', position=dict(x=4.5, z=.5)),
            dict(name='stray', id=43, type='hostile', position=dict(x=.5, z=8.5))])
        observe = dict(role='user', content=json.dumps(dict(state=state)))
        response = await client.complete([observe], [])
        function = response['message']['tool_calls'][0]['function']
        self.assertEqual(json.loads(function['arguments'])['entity_id'], 42)
        failed = dict(role='tool', content=json.dumps(dict(status='failed')))
        response = await client.complete([failed, observe], [])
        self.assertEqual(response['message']['tool_calls'][0]['function']['name'], 'attack_entity')
        success = dict(role='tool', content=json.dumps(dict(data=dict(result=dict(killed=True)))))
        response = await client.complete([success, observe], [])
        self.assertEqual(response['message']['tool_calls'][0]['function']['name'], 'navigate')

    def test_death_and_damage_without_executed_action(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / 'game-events.jsonl').write_text('runtime diagnostic\n')
            request = dict(messages=[dict(content=json.dumps(dict(state=dict(observed_at='2026-11-11T00:00:00Z'))))])
            (directory / 'model-requests.jsonl').write_text(json.dumps(request)+'\n')
            record = dict(threat_observation=dict(position=dict(x=0, z=0)), final_observation=dict(connected=False),
                          actions=[], decisions=[dict(started_ms=1000, seconds=2)],
                          events=[dict(seq=1, type='hurt', t=1500, damage=4), dict(seq=3, type='hurt', t=3500, damage=1),
                                  dict(seq=2, type='death', t=2000)])
            result = measurements(record, directory)
            self.assertEqual(result['damage_during_decisions'], 4)
            self.assertTrue(result['died_before_effective_action'])
            self.assertIsNone(result['displacement'])
            self.assertIsNone(result['observation_to_first_dispatch_ms'])

    def test_observation_after_knockback_is_not_an_effective_action(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / 'game-events.jsonl').write_text('')
            (directory / 'model-requests.jsonl').write_text('')
            record = dict(threat_observation=dict(position=dict(x=0, z=0)),
                          final_observation=dict(position=dict(x=-2, z=0)),
                          decisions=[], events=[], actions=[dict(result=dict(
                              tool='observe', status='succeeded',
                              started_at='2026-11-11T00:00:00Z', elapsed_ms=3,
                              data=dict(result=dict(position=dict(x=-2, z=0)))))])
            result = measurements(record, directory)
            self.assertEqual(result['displacement'], 2)
            self.assertIsNone(result['first_effective_ms'])

    def test_report_excludes_respawn_damage_and_checks_server_score(self):
        events = [dict(seq=1, type='hurt', t=1500, damage=2), dict(seq=2, type='death', t=2000),
                  dict(seq=3, type='hurt', t=2500, damage=99)]
        score = score_case(events, exit_ms=None, end_ms=2000, kills_by_type={}, target_type='',
                           required_count=0, missing_target_penalty=-.2, required_kills={}, stop_at_first_death=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            episodes = []
            for mode in ('frozen', 'immediate', 'delayed'):
                directory = root / 'kill-0' / mode
                directory.mkdir(parents=True)
                record = dict(status='finished', cleanup_errors=[], case=dict(mission=dict(required_kills={})),
                              kill_stats_before={}, kill_stats_after={}, events=events, score=score,
                              score_end_ms=2000, terminal_event_seq=2, exit_ms=None, event_gap=False,
                              threat_observation=dict(position=dict(x=0, z=0)), final_observation=dict(connected=True),
                              actions=[], decisions=[dict(started_ms=1000, seconds=2,
                                                         execution_skipped='death_before_dispatch')])
                (directory / 'result.json').write_text(json.dumps(record))
                (directory / 'game-events.jsonl').write_text('')
                request = dict(messages=[dict(content=json.dumps(dict(state=dict(observed_at='2026-11-11T00:00:00Z'))))])
                (directory / 'model-requests.jsonl').write_text(json.dumps(request)+'\n')
                episodes.append(dict(scene='kill', replicate=0, mode=mode, score=score,
                                     fixture_sha256='same', sampling_seed=1))
            (root / 'manifest.json').write_text(json.dumps(dict(status='complete', episodes=episodes)))
            report = analyze(root)
            self.assertEqual([r['damage_during_decisions'] for r in report['rows']], [2, 2, 2])
            self.assertEqual(report['groups'][0]['health_lost'], 2)
            record['score']['reward'] = 999
            (directory / 'result.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'score differs'):
                analyze(root)


if __name__ == '__main__':
    unittest.main()
