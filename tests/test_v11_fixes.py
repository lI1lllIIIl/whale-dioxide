"""Regression tests for v11 Stage 1-3 fixes (runner context order, skills, game not_ready, DPO builder)."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from harness.game import GameClient
from harness.hybrid_skills import HybridSkillExecutor
from harness.runner import HarnessError, Mode, run_harness
from tests.test_harness import ModelDouble, options, reply, switch
from scripts import build_v11_dpo_dataset as dpo_builder


class RunnerContextOrderTests(unittest.IsolatedAsyncioTestCase):
    async def test_task_mode_entry_is_chronological_and_collapses_switch_bounces(self):
        seen_task_messages = []
        task_turns = 0

        async def task(messages, _):
            nonlocal task_turns
            task_turns += 1
            seen_task_messages.append(messages)
            if task_turns <= 3:
                return switch(f'bounce-{task_turns}', 'thinking', None)
            return reply()

        think_turns = 0

        async def thinking(*_):
            nonlocal think_turns
            think_turns += 1
            return switch(f'assign-{think_turns}', 'task', f'subgoal-{think_turns}')

        opts = options(task=ModelDouble(task), thinking=ModelDouble(thinking))
        opts.modes[Mode.TASK].observe = lambda: asyncio.sleep(0, result={'health': 20})
        opts.modes[Mode.TASK].history_turns = 4
        await run_harness(opts, 'subgoal-0')

        # On turn 4 (after 3 bounces), active mode_entry must come AFTER retained history and right before observation.
        msgs = seen_task_messages[-1]
        user_kinds = []
        for idx, m in enumerate(msgs):
            if m.get('role') == 'user':
                try:
                    k = json.loads(m['content']).get('kind')
                except Exception:
                    k = None
                user_kinds.append((idx, k))
        mode_entry_idxs = [idx for idx, k in user_kinds if k == 'mode_entry']
        hist_entry_idxs = [idx for idx, k in user_kinds if k == 'historical_mode_entry']
        obs_idxs = [idx for idx, k in user_kinds if k == 'observation']
        self.assertEqual(len(mode_entry_idxs), 1)
        self.assertTrue(hist_entry_idxs)
        self.assertGreater(mode_entry_idxs[0], max(hist_entry_idxs))
        self.assertEqual(mode_entry_idxs[0] + 1, obs_idxs[-1])

        # Repeated consecutive switch_mode-only batches in Task history must collapse to at most 1.
        switch_tool_msgs = [
            m for m in msgs
            if m.get('role') == 'assistant'
            and any((tc.get('function') or {}).get('name') == 'switch_mode' for tc in (m.get('tool_calls') or []))
        ]
        self.assertLessEqual(len(switch_tool_msgs), 1)


class HybridSkillsV11FixTests(unittest.IsolatedAsyncioTestCase):
    async def test_gather_wood_find_blocks_radius_within_64(self):
        find_radii = []
        inv = {}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'food': 20, 'is_day': True,
                    'inventory': dict(inv), 'held_item': None, 'nearby_entities': [], 'nearby_blocks': {'names': []},
                }}}
            if name == 'find_blocks':
                find_radii.append(args.get('radius'))
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'collect_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'no_candidates', 'message': 'none'}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        await ex({'id': 'w1', 'function': {'name': 'skill_gather_wood_and_tools'}}, {'target_logs': 6})
        self.assertTrue(find_radii)
        self.assertTrue(all(isinstance(r, int) and 1 <= r <= 64 for r in find_radii), f'bad radii: {find_radii}')

    async def test_craft_diamond_boots_crafts_missing_table_from_planks(self):
        inv = {'diamond': 4, 'oak_planks': 4}
        armor = {}
        crafted = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'iron_pickaxe', 'armor': dict(armor),
                    'nearby_entities': [], 'nearby_blocks': {'names': ['deepslate']},
                }}}
            if name == 'craft':
                item = args['item']
                crafted.append(item)
                if item == 'crafting_table':
                    inv['oak_planks'] -= 4
                    inv['crafting_table'] = 1
                elif item == 'diamond_boots':
                    if inv.get('crafting_table', 0) <= 0:
                        return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_crafting_table', 'message': 'need table'}}
                    inv['diamond'] -= 4
                    inv['diamond_boots'] = 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            if name == 'equip' and args.get('item') == 'diamond_boots':
                armor['feet'] = 'diamond_boots'
                inv.pop('diamond_boots', None)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'b1', 'function': {'name': 'skill_mine_diamond_boots'}}, {})
        self.assertEqual(res['status'], 'succeeded')
        self.assertIn('crafting_table', crafted)
        self.assertIn('diamond_boots', crafted)
        self.assertEqual(armor.get('feet'), 'diamond_boots')

    async def test_mine_diamond_boots_does_not_fake_succeed_on_pickaxe_exhausted_with_zero_diamonds(self):
        inv = {'iron_pickaxe': 1, 'crafting_table': 1, 'torch': 8}

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'iron_pickaxe', 'armor': {},
                    'nearby_entities': [], 'nearby_blocks': {'names': ['deepslate']},
                }}}
            if name == 'mine_diamonds_step':
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_pickaxe', 'message': 'broken'}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'm1', 'function': {'name': 'skill_mine_diamond_boots'}}, {'target_y': -54, 'max_segments': 2})
        self.assertEqual(res['status'], 'failed')
        self.assertEqual(res['error']['code'], 'pickaxe_exhausted')


class GameClientNotReadyRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_observe_and_progress_retry_transient_not_ready(self):
        g = GameClient(None, None, None, 'http://127.0.0.1:9999/api/v1', timeout=5)
        calls = {'entities': 0, 'adv': 0, 'ready': 0}

        async def fake_ready():
            calls['ready'] += 1
            return {'ready': True, 'alive': True, 'pos': [0, 64, 0], 'dimension': 'overworld'}

        async def fake_req(method, path, body=None):
            if path == '/status':
                return {'ready': True, 'alive': True, 'pos': [0, 64, 0], 'dimension': 'overworld'}
            if path == '/inventory':
                return {'items': [], 'armor': {}, 'empty_slots': 36, 'held': None, 'offhand': None}
            if path == '/events':
                return {'events': [], 'last_seq': 1, 'has_more': False}
            if path == '/get_entities':
                calls['entities'] += 1
                if calls['entities'] == 1:
                    raise HarnessError('not_ready', 'world is still loading; retry in a moment')
                return {'entities': []}
            if path == '/find_blocks':
                return {'blocks': ['stone']}
            if path == '/get_block':
                return {'name': 'air'}
            if path == '/advancements':
                calls['adv'] += 1
                if calls['adv'] == 1:
                    raise HarnessError('not_ready', 'advancement data has not arrived yet')
                return {'ready': True, 'advancements': [{'id': 'minecraft:story/root', 'done': True}]}
            raise AssertionError(f'unexpected {method} {path}')

        g._ready = fake_ready
        g._request = fake_req
        obs = await g._observe()
        self.assertTrue(obs['connected'])
        self.assertEqual(calls['entities'], 2)
        self.assertEqual(calls['ready'], 1)

        prog = await g._progress()
        self.assertTrue(prog['actual_progress']['ready'])
        self.assertIn('minecraft:story/root', prog['actual_progress']['completed_advancements'])
        self.assertEqual(calls['adv'], 2)


class DpoDatasetBuilderV11FixTests(unittest.TestCase):
    def test_trim_history_places_active_mode_entry_chronologically(self):
        msgs = [
            {'role': 'system', 'content': 'old sys'},
            {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'payload': 'NEW'})},
            {'role': 'user', 'content': json.dumps({'kind': 'historical_mode_entry', 'payload': 'OLD1'})},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': '1', 'type': 'function', 'function': {'name': 'switch_mode', 'arguments': {'mode': 'thinking'}}}]},
            {'role': 'tool', 'tool_call_id': '1', 'content': '{"tool":"switch_mode","status":"succeeded"}'},
            {'role': 'user', 'content': json.dumps({'kind': 'observation', 'state': {'health': 20}})},
        ]
        trimmed = dpo_builder.trim_history(msgs, 'NEW SYS', max_tail=4)
        self.assertEqual(trimmed[0]['content'], 'NEW SYS')
        self.assertEqual(json.loads(trimmed[-2]['content'])['kind'], 'mode_entry')
        self.assertEqual(json.loads(trimmed[-2]['content'])['payload'], 'NEW')
        self.assertEqual(json.loads(trimmed[-1]['content'])['kind'], 'observation')

        # Mid-task turn: current task's assistant+tool must stay AFTER active mode_entry!
        mid_msgs = [
            {'role': 'system', 'content': 'old sys'},
            {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'payload': 'ACTIVE'})},
            {'role': 'user', 'content': json.dumps({'kind': 'historical_mode_entry', 'payload': 'OLD1'})},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': '0', 'type': 'function', 'function': {'name': 'switch_mode', 'arguments': {'mode': 'thinking'}}}]},
            {'role': 'tool', 'tool_call_id': '0', 'content': '{"tool":"switch_mode","status":"succeeded"}'},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': '2', 'type': 'function', 'function': {'name': 'skill_stone_age', 'arguments': {}}}]},
            {'role': 'tool', 'tool_call_id': '2', 'content': '{"tool":"skill_stone_age","status":"failed"}'},
            {'role': 'user', 'content': json.dumps({'kind': 'observation', 'state': {'health': 20}})},
        ]
        mid_trimmed = dpo_builder.trim_history(mid_msgs, 'NEW SYS', max_tail=6)
        kinds_roles = [
            (m['role'], json.loads(m['content']).get('kind') if m['role'] == 'user' else None)
            for m in mid_trimmed
        ]
        me_idx = next(i for i, (r, k) in enumerate(kinds_roles) if k == 'mode_entry')
        self.assertEqual(mid_trimmed[me_idx + 1]['role'], 'assistant')
        self.assertEqual(mid_trimmed[me_idx + 2]['role'], 'tool')
        self.assertEqual(kinds_roles[-1], ('user', 'observation'))

    def test_extract_filters_hindsight_runtime_errors_and_adds_zero_action_bounce(self):
        obs_iron = {
            'kind': 'observation',
            'state': {
                'position': {'x': 0, 'y': 64, 'z': 0}, 'health': 20, 'is_day': True,
                'armor_points': 0, 'inventory': {'iron_pickaxe': 1}, 'nearby_entities': [],
            },
        }
        events = [
            {'type': 'harness_transition', 'data': {'from': 'thinking', 'to': 'task', 'payload': json.dumps({'subgoal': 'Mine 4 diamonds via skill_mine_diamond_boots'})}},
            {'type': 'harness_model_request', 'data': {'mode': 'task', 'messages': [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': json.dumps(obs_iron)}]}},
            # 1) Zero-action bounce when iron_pickaxe is held -> MUST become task_zero_action_bounce (rejected=switch_mode)
            {'type': 'harness_model_response', 'data': {'mode': 'task', 'reply': {'message': {'tool_calls': [{'id': 'b1', 'function': {'name': 'switch_mode', 'arguments': '{"mode":"thinking","payload":null}'}}]}}}},
            # 2) New task visit -> calls skill_mine_diamond_boots -> 1st attempt fails unsafe_route -> MUST NOT hindsight-reject!
            {'type': 'harness_transition', 'data': {'from': 'thinking', 'to': 'task', 'payload': json.dumps({'subgoal': 'Mine 4 diamonds via skill_mine_diamond_boots'})}},
            {'type': 'harness_model_request', 'data': {'mode': 'task', 'messages': [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': json.dumps(obs_iron)}]}},
            {'type': 'harness_model_response', 'data': {'mode': 'task', 'reply': {'message': {'tool_calls': [{'id': 'd1', 'function': {'name': 'skill_mine_diamond_boots', 'arguments': '{"target_y":-54}'}}]}}}},
            {'type': 'harness_tool_result', 'data': {'mode': 'task', 'result': {'tool': 'skill_mine_diamond_boots', 'status': 'failed', 'error': {'code': 'unsafe_route'}}}},
            # 3) Hallucinated tool -> MUST map to composite skill (skill_mine_diamond_boots), NOT switch_mode!
            {'type': 'harness_model_request', 'data': {'mode': 'task', 'messages': [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': json.dumps(obs_iron)}]}},
            {'type': 'harness_model_response', 'data': {'mode': 'task', 'reply': {'message': {'tool_calls': [{'id': 'h1', 'function': {'name': 'navigate', 'arguments': '{}'}}]}}}},
        ]
        with tempfile.TemporaryDirectory() as td:
            ev_p = Path(td) / 'events.jsonl'
            ev_p.write_text('\n'.join(json.dumps(e) for e in events) + '\n')
            _, tk = dpo_builder.extract_from_events(ev_p, 'th', 'tk', {}, 'test')
        cats = [r['category'] for r in tk]
        self.assertIn('task_zero_action_bounce', cats)
        self.assertIn('task_hallucinated_tool', cats)
        self.assertNotIn('task_err_unsafe_route', cats)
        for r in tk:
            chosen = dpo_builder.deterministic_task_chosen(r['obs'], r['fn'], r['err_code'], r['category'])
            self.assertEqual(chosen['tool_calls'][0]['function']['name'], 'skill_mine_diamond_boots')


if __name__ == '__main__':
    unittest.main()
