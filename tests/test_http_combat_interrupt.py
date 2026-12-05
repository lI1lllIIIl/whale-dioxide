"""Unit tests for HTTP-API combat interrupt (HybridInterruptModel) and escape/shield hardening."""
import json
import unittest
from unittest.mock import AsyncMock, patch

from harness.distilled_models import HybridInterruptModel
from harness.hybrid_skills import HybridSkillExecutor


def _tools(*names):
    return [{'name': n} for n in names]


class HttpCombatInterruptTests(unittest.IsolatedAsyncioTestCase):
    async def test_pinned_mode_entry_does_not_hide_interrupt_not_quiet(self):
        inner = AsyncMock()
        model = HybridInterruptModel(inner, quiet_sleep_seconds=2.15)
        # Exact real Harness message layout: prior assistant/tool BEFORE pinned mode_entry at [-2]!
        messages = [
            {'role': 'system', 'content': 'interrupt'},
            {'role': 'user', 'content': json.dumps({'kind': 'observation', 'superseded_by_current_state': True})},
            {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'reflex_1', 'type': 'function', 'function': {'name': 'switch_mode', 'arguments': '{}'}}]},
            {'role': 'tool', 'content': json.dumps({'tool': 'switch_mode', 'status': 'failed', 'error': {'code': 'interrupt_not_quiet'}})},
            {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': 'thinking', 'to': 'interrupt', 'payload': json.dumps({'kind': 'interrupt_entry', 'id': 5, 'source': 'thinking'})})},
            {'role': 'user', 'content': json.dumps({'kind': 'observation', 'state': {'position': {'x': 0, 'y': 70, 'z': 0}, 'health': 20, 'food': 20, 'inventory': {}, 'nearby_entities': []}})},
        ]
        reflex_turns, errors, not_quiet = model._recent_session_stats(messages)
        self.assertEqual(reflex_turns, 1)
        self.assertEqual(errors, 0)
        self.assertEqual(not_quiet, 1)

        with patch('harness.distilled_models.asyncio.sleep', new_callable=AsyncMock) as mock_sleep:
            reply = await model.complete(messages, _tools('skill_escape_and_heal', 'switch_mode'))
        mock_sleep.assert_awaited_once_with(2.15)
        self.assertEqual(reply['reflex'], 'l0_clear_return')
        inner.complete.assert_not_awaited()

    async def test_skeleton_retreats_instead_of_melee_attack_entity(self):
        inner = AsyncMock()
        model = HybridInterruptModel(inner)
        messages = [
            {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': 'task', 'to': 'interrupt', 'payload': json.dumps({'kind': 'interrupt_entry', 'id': 7, 'source': 'task'})})},
            {'role': 'user', 'content': json.dumps({'kind': 'observation', 'state': {
                'position': {'x': 0, 'y': 40, 'z': 0}, 'health': 16, 'food': 18,
                'inventory': {'stone_sword': 1}, 'held_item': 'stone_sword',
                'nearby_entities': [{'id': 99, 'type': 'hostile', 'name': 'skeleton', 'position': {'x': 6, 'y': 40, 'z': 0}}],
            }})},
        ]
        reply = await model.complete(messages, _tools('attack_entity', 'skill_escape_and_heal', 'switch_mode'))
        tc = reply['message']['tool_calls'][0]['function']
        self.assertEqual(tc['name'], 'skill_escape_and_heal')
        self.assertEqual(json.loads(tc['arguments'])['min_safe_distance'], 16)
        self.assertEqual(reply['reflex'], 'l0_evade_ranged')

    async def test_soft_melee_1v1_healthy_uses_bounded_6s_timeout(self):
        inner = AsyncMock()
        model = HybridInterruptModel(inner)
        messages = [
            {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': 'task', 'to': 'interrupt', 'payload': json.dumps({'kind': 'interrupt_entry', 'id': 8, 'source': 'task'})})},
            {'role': 'user', 'content': json.dumps({'kind': 'observation', 'state': {
                'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 16, 'food': 18,
                'inventory': {'iron_sword': 1}, 'held_item': 'iron_sword',
                'nearby_entities': [{'id': 42, 'type': 'hostile', 'name': 'zombie', 'position': {'x': 3, 'y': 64, 'z': 0}}],
            }})},
        ]
        reply = await model.complete(messages, _tools('attack_entity', 'skill_escape_and_heal', 'switch_mode'))
        tc = reply['message']['tool_calls'][0]['function']
        self.assertEqual(tc['name'], 'attack_entity')
        self.assertEqual(json.loads(tc['arguments']), {'entity_id': 42, 'timeout': 6000})

    async def test_escape_passes_stop_on_death_and_rotates_angles_underground(self):
        nav_calls = []
        posture_calls = []

        class FakeGame:
            async def _post(self, path, **kwargs):
                if path == '/posture':
                    posture_calls.append(kwargs)
                    return {'blocking': bool(kwargs.get('shield'))}
                return {}
            async def execute(self, call, args):
                return await fake_execute(call, args)

        obs = {
            'position': {'x': 10.0, 'y': 40.0, 'z': 10.0},
            'health': 14.0, 'food': 18.0, 'inventory': {'shield': 1, 'stone_sword': 1},
            'held_item': 'stone_sword', 'offhand_item': {'name': 'shield'}, 'blocking': False,
            'in_water': False, 'submerged': False,
            'nearby_entities': [{'id': 5, 'type': 'hostile', 'name': 'skeleton', 'position': {'x': 15.0, 'y': 40.0, 'z': 10.0}}],
        }

        async def fake_execute(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': dict(obs)}}
            if name == 'navigate_1321':
                nav_calls.append(dict(args))
                # First angle blocked (path_not_found), second angle succeeds!
                if len(nav_calls) == 1:
                    return {'status': 'failed', 'error': {'code': 'path_not_found', 'message': 'No path'}}
                obs['position'] = {'x': 6.0, 'y': 40.0, 'z': 14.0}
                return {'status': 'succeeded', 'data': {'result': {'pos': [6.0, 40.0, 14.0]}}}
            return {'status': 'succeeded', 'data': {'result': {}}}

        executor = HybridSkillExecutor(FakeGame(), fake_execute)
        res = await executor({'id': 'c1', 'function': {'name': 'skill_escape_and_heal'}}, {'min_safe_distance': 16})
        self.assertEqual(res['status'], 'succeeded')
        self.assertGreaterEqual(len(nav_calls), 2)
        for nc in nav_calls:
            self.assertEqual(nc.get('stop_on'), ['death'])
        self.assertTrue(res['data']['result']['retreated'])

    async def test_dead_end_underground_raises_shield_and_always_resets_posture(self):
        posture_calls = []

        class FakeGame:
            async def _post(self, path, **kwargs):
                if path == '/posture':
                    posture_calls.append(kwargs)
                    return {'blocking': bool(kwargs.get('shield'))}
                return {}
            async def execute(self, call, args):
                return await fake_execute(call, args)

        obs = {
            'position': {'x': 10.0, 'y': 40.0, 'z': 10.0},
            'health': 12.0, 'food': 18.0, 'inventory': {'shield': 1},
            'held_item': None, 'offhand_item': {'name': 'shield'}, 'blocking': False,
            'in_water': False, 'submerged': False,
            'nearby_entities': [{'id': 5, 'type': 'hostile', 'name': 'skeleton', 'position': {'x': 15.0, 'y': 40.0, 'z': 10.0}}],
        }

        async def fake_execute(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'status': 'succeeded', 'data': {'result': dict(obs)}}
            if name == 'navigate_1321':
                return {'status': 'failed', 'error': {'code': 'path_not_found', 'message': 'dead end'}}
            return {'status': 'failed', 'error': {'code': 'place_failed', 'message': 'no blocks'}}

        executor = HybridSkillExecutor(FakeGame(), fake_execute)
        with patch('harness.hybrid_skills.asyncio.sleep', new_callable=AsyncMock):
            await executor({'id': 'c2', 'function': {'name': 'skill_escape_and_heal'}}, {'min_safe_distance': 16})
        self.assertEqual(posture_calls, [{'shield': True}, {}])


if __name__ == '__main__':
    unittest.main()
