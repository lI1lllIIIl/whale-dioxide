import json
import unittest
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.distilled_models import HybridInterruptModel, HybridTaskModel
from harness.hybrid_skills import HYBRID_TOOLS, HybridSkillExecutor
from harness.model_coordinates import world_model_interface_sha256
from harness.runner import HarnessError


def _obs_messages(state, *, entry=None, tool_results=None):
    msgs = []
    if entry is not None:
        msgs.append({'role': 'user', 'content': json.dumps(entry)})
    for idx, res in enumerate(tool_results or []):
        msgs.append({
            'role': 'assistant', 'content': None,
            'tool_calls': [{'id': f'reflex_{idx+1}', 'type': 'function', 'function': {'name': 'switch_mode', 'arguments': '{}'}}],
        })
        msgs.append({'role': 'tool', 'tool_call_id': f'reflex_{idx+1}', 'content': json.dumps(res)})
    msgs.append({'role': 'user', 'content': json.dumps({'kind': 'observation', 'state': state})})
    return msgs


class _FallbackModel:
    def __init__(self, reply_name='observe'):
        self.calls = []
        self.reply_name = reply_name

    async def complete(self, messages, tools):
        self.calls.append((messages, tools))
        return {
            'message': {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{'id': 'llm_1', 'type': 'function', 'function': {'name': self.reply_name, 'arguments': '{}'}}],
            },
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15},
        }


INTERRUPT_TOOLS = [
    {'name': 'observe'},
    {'name': 'navigate'},
    {'name': 'equip'},
    {'name': 'use_item'},
    {'name': 'attack_entity'},
    {'name': 'ranged_attack'},
    {'name': 'skill_escape_and_heal'},
    {'name': 'switch_mode'},
]


class HybridInterruptModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_l0_eat_when_damaged_and_hungry_not_in_melee(self):
        fallback = _FallbackModel()
        model = HybridInterruptModel(fallback)
        state = {
            'health': 11, 'food': 15, 'position': {'x': 0, 'y': 64, 'z': 0},
            'inventory': {'bread': 3, 'wooden_sword': 1}, 'held_item': 'wooden_sword',
            'nearby_entities': [{'id': 11, 'name': 'zombie', 'type': 'hostile', 'position': {'x': 8, 'y': 64, 'z': 0}}],
        }
        reply = await model.complete(_obs_messages(state), INTERRUPT_TOOLS)
        call = reply['message']['tool_calls'][0]['function']
        self.assertEqual(call['name'], 'use_item')
        self.assertEqual(json.loads(call['arguments']), {'item': 'bread'})
        self.assertEqual(reply['reflex'], 'l0_eat_food')
        self.assertEqual(fallback.calls, [])

    async def test_l0_skips_eat_when_food_full_and_attacks_1v1(self):
        model = HybridInterruptModel(_FallbackModel())
        state = {
            'health': 12, 'food': 20, 'position': {'x': 0, 'y': 64, 'z': 0},
            'inventory': {'bread': 3, 'stone_sword': 1}, 'held_item': 'stone_sword',
            'nearby_entities': [{'id': 77, 'name': 'zombie', 'type': 'hostile', 'position': {'x': 4, 'y': 64, 'z': 0}}],
        }
        reply = await model.complete(_obs_messages(state), INTERRUPT_TOOLS)
        call = reply['message']['tool_calls'][0]['function']
        self.assertEqual(call['name'], 'attack_entity')
        self.assertEqual(json.loads(call['arguments']), {'entity_id': 77})
        self.assertEqual(reply['reflex'], 'l0_melee_1v1')

    async def test_l0_evades_close_creeper(self):
        model = HybridInterruptModel(_FallbackModel())
        state = {
            'health': 20, 'food': 20, 'position': {'x': 0, 'y': 64, 'z': 0},
            'inventory': {'iron_sword': 1}, 'held_item': 'iron_sword',
            'nearby_entities': [{'id': 5, 'name': 'creeper', 'type': 'hostile', 'position': {'x': 3, 'y': 64, 'z': 0}}],
        }
        reply = await model.complete(_obs_messages(state), INTERRUPT_TOOLS)
        self.assertEqual(reply['message']['tool_calls'][0]['function']['name'], 'skill_escape_and_heal')
        self.assertEqual(reply['reflex'], 'l0_evade_creeper')

    async def test_l0_retreats_when_unarmed_or_outnumbered(self):
        model = HybridInterruptModel(_FallbackModel())
        unarmed = {
            'health': 20, 'food': 20, 'position': {'x': 0, 'y': 64, 'z': 0},
            'inventory': {'oak_log': 2}, 'held_item': None,
            'nearby_entities': [{'id': 8, 'name': 'zombie', 'type': 'hostile', 'position': {'x': 5, 'y': 64, 'z': 0}}],
        }
        r1 = await model.complete(_obs_messages(unarmed), INTERRUPT_TOOLS)
        self.assertEqual(r1['reflex'], 'l0_tactical_retreat')

        outnumbered = {
            'health': 18, 'food': 20, 'position': {'x': 0, 'y': 64, 'z': 0},
            'inventory': {'iron_sword': 1}, 'held_item': 'iron_sword',
            'nearby_entities': [
                {'id': 8, 'name': 'zombie', 'type': 'hostile', 'position': {'x': 4, 'y': 64, 'z': 0}},
                {'id': 9, 'name': 'skeleton', 'type': 'hostile', 'position': {'x': 6, 'y': 64, 'z': 2}},
            ],
        }
        r2 = await model.complete(_obs_messages(outnumbered), INTERRUPT_TOOLS)
        self.assertEqual(r2['reflex'], 'l0_tactical_retreat')

    async def test_l0_returns_task_or_thinking_when_clear(self):
        model = HybridInterruptModel(_FallbackModel())
        clear_state = {
            'health': 18, 'food': 20, 'position': {'x': 0, 'y': 64, 'z': 0},
            'inventory': {}, 'nearby_entities': [], 'last_death': None,
        }
        from_task = {'kind': 'interrupt_entry', 'source': 'task', 'entry_observation': {'last_death': None}}
        r_task = await model.complete(_obs_messages(clear_state, entry=from_task), INTERRUPT_TOOLS)
        self.assertEqual(r_task['message']['tool_calls'][0]['function']['name'], 'switch_mode')
        self.assertEqual(json.loads(r_task['message']['tool_calls'][0]['function']['arguments']), {'mode': 'task', 'payload': None})

        died_state = {**clear_state, 'last_death': {'t': 12345}}
        r_died = await model.complete(_obs_messages(died_state, entry=from_task), INTERRUPT_TOOLS)
        self.assertEqual(json.loads(r_died['message']['tool_calls'][0]['function']['arguments']), {'mode': 'thinking', 'payload': None})

    async def test_l0_falls_back_after_error_budget(self):
        fallback = _FallbackModel('observe')
        model = HybridInterruptModel(fallback, max_reflex_errors=2)
        clear_state = {'health': 18, 'food': 20, 'position': {'x': 0, 'y': 64, 'z': 0}, 'inventory': {}, 'nearby_entities': []}
        msgs = _obs_messages(
            clear_state,
            entry={'kind': 'interrupt_entry', 'source': 'task', 'entry_observation': {}},
            tool_results=[{'status': 'failed', 'error': {'code': 'bad'}}, {'status': 'failed', 'error': {'code': 'bad'}}],
        )
        reply = await model.complete(msgs, INTERRUPT_TOOLS)
        self.assertEqual(reply['message']['tool_calls'][0]['id'], 'llm_1')
        self.assertEqual(len(fallback.calls), 1)

    async def test_l0_handles_sectored_nearby_entities_dict_and_mode_entry_payload(self):
        model = HybridInterruptModel(_FallbackModel())
        sectored = {
            'radius': 32,
            'count': 2,
            'sectors': {
                'NE': {
                    'zombie': {
                        'type': 'hostile', 'count': 1,
                        'nearest': [{'id': 1581, 'position': {'x': 7.0, 'y': 75, 'z': 15.5}, 'dist': 1.4}],
                    }
                },
                'N': {
                    'item': {
                        'type': 'item', 'count': 1,
                        'nearest': [{'id': 1308, 'item': 'oak_logx1', 'position': {'x': 5.2, 'y': 77, 'z': 11.7}, 'dist': 5.6}],
                    }
                },
            },
        }
        entry_wrap = {
            'kind': 'mode_entry',
            'from': 'task',
            'to': 'interrupt',
            'payload': json.dumps({
                'kind': 'interrupt_entry',
                'source': 'task',
                'entry_observation': {'last_death': None},
            }),
        }
        state = {
            'health': 17.3, 'food': 20, 'position': {'x': 6.4, 'y': 74, 'z': 16.3},
            'inventory': {'wooden_sword': 1}, 'held_item': 'wooden_sword',
            'nearby_entities': sectored, 'last_death': None,
        }
        reply = await model.complete(_obs_messages(state, entry=entry_wrap), INTERRUPT_TOOLS)
        call = reply['message']['tool_calls'][0]['function']
        self.assertEqual(call['name'], 'attack_entity')
        self.assertEqual(json.loads(call['arguments']), {'entity_id': 1581})
        self.assertEqual(reply['reflex'], 'l0_melee_1v1')

        # Now clear area after dying once during interrupt -> must return to thinking (reading entry_observation inside mode_entry.payload)
        died_clear = {
            'health': 20, 'food': 20, 'position': {'x': 6.4, 'y': 74, 'z': 16.3},
            'inventory': {}, 'nearby_entities': {'sectors': {}},
            'last_death': {'t': 999},
        }
        clear_reply = await model.complete(_obs_messages(died_clear, entry=entry_wrap), INTERRUPT_TOOLS)
        self.assertEqual(clear_reply['message']['tool_calls'][0]['function']['name'], 'switch_mode')
        self.assertEqual(json.loads(clear_reply['message']['tool_calls'][0]['function']['arguments']), {'mode': 'thinking', 'payload': None})


class _FakeWorldGame:
    def __init__(self, *, cancel_on_step=None, stale_frame=False):
        self.inv = {'oak_log': 0}
        self.pos = {'x': 0.0, 'y': 64.0, 'z': 0.0}
        self.health = 20
        self.food = 20
        self.held = None
        self.table_placed = False
        self.furnace_pos = None
        self.cancel_on_step = cancel_on_step
        self.stale_frame = stale_frame
        self.calls = []
        self.hostiles = []

    def snapshot_obs(self):
        return {
            'position': dict(self.pos), 'health': self.health, 'food': self.food,
            'inventory': dict(self.inv), 'held_item': self.held,
            'nearby_blocks': {'names': ['oak_log', 'stone']},
            'nearby_entities': list(self.hostiles),
        }

    async def execute(self, call, args):
        name = call['function']['name']
        self.calls.append((name, dict(args), '_coordinate_frame' in call))
        if self.stale_frame and name == 'observe' and '_coordinate_frame' in call:
            return {'call_id': call['id'], 'tool': name, 'status': 'failed',
                    'error': {'code': 'stale_coordinate_frame', 'message': 'dimension changed'}}
        if self.cancel_on_step and len(self.calls) >= self.cancel_on_step:
            return {'call_id': call['id'], 'tool': name, 'status': 'cancelled',
                    'error': {'code': 'interrupted', 'message': 'Interrupted'}}
        if name == 'observe':
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': self.snapshot_obs()}}
        if name == 'find_blocks':
            if args['block'] == 'crafting_table':
                res = [{'position': {'x': 1, 'y': 64, 'z': 1}}] if self.table_placed else []
            elif args['block'] == 'furnace':
                res = [{'position': self.furnace_pos}] if self.furnace_pos else []
            else:
                res = []
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': res}}
        if name == 'collect_blocks':
            block, cnt = args['block'], args['count']
            if block == 'oak_log':
                self.inv['oak_log'] = self.inv.get('oak_log', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'gained': {'oak_log': cnt}}}}
            if block == 'stone':
                self.inv['cobblestone'] = self.inv.get('cobblestone', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'gained': {'cobblestone': cnt}}}}
            if block == 'iron_ore':
                self.inv['raw_iron'] = self.inv.get('raw_iron', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'gained': {'raw_iron': cnt}}}}
            if block == 'coal_ore':
                self.inv['coal'] = self.inv.get('coal', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'gained': {'coal': cnt}}}}
        if name == 'place_nearby':
            if args['item'] == 'crafting_table':
                self.table_placed = True
                self.inv['crafting_table'] = max(0, self.inv.get('crafting_table', 0) - 1)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 1, 'y': 64, 'z': 1}}}}
            if args['item'] == 'furnace':
                self.furnace_pos = {'x': 2, 'y': 64, 'z': 1}
                self.inv['furnace'] = max(0, self.inv.get('furnace', 0) - 1)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': dict(self.furnace_pos)}}}
        if name == 'craft':
            item, cnt = args['item'], args['count']
            if item in ('wooden_pickaxe', 'wooden_sword', 'wooden_axe', 'stone_pickaxe', 'stone_sword', 'stone_axe', 'iron_pickaxe', 'iron_sword', 'shield') and not self.table_placed:
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_crafting_table', 'message': 'No table'}}
            if item == 'oak_planks':
                logs_used = max(1, (cnt + 3) // 4)
                self.inv['oak_log'] -= logs_used
                self.inv['oak_planks'] = self.inv.get('oak_planks', 0) + logs_used * 4
            elif item == 'stick':
                self.inv['oak_planks'] -= 2
                self.inv['stick'] = self.inv.get('stick', 0) + 4
            elif item == 'crafting_table':
                self.inv['oak_planks'] -= 4
                self.inv['crafting_table'] = self.inv.get('crafting_table', 0) + 1
            elif item == 'furnace':
                self.inv['cobblestone'] -= 8
                self.inv['furnace'] = self.inv.get('furnace', 0) + 1
            else:
                self.inv[item] = self.inv.get(item, 0) + cnt
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': item, 'inventory': dict(self.inv)}}}
        if name == 'equip':
            self.held = args['item']
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'equipped': args['item']}}}
        if name == 'navigate':
            p = args['position']
            self.pos = {'x': float(p['x']), 'y': float(p.get('y', self.pos['y'])), 'z': float(p['z'])}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': dict(self.pos)}}}
        if name == 'smelt':
            batch = args['count']
            self.inv['raw_iron'] -= batch
            self.inv['iron_ingot'] = self.inv.get('iron_ingot', 0) + batch
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'smelted': batch}}}
        if name == 'use_item':
            self.food = min(20, self.food + 5)
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'used': args['item']}}}
        return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'unsupported', 'message': name}}


class HybridSkillExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def test_gather_wood_stone_and_iron_skills(self):
        game = _FakeWorldGame()
        async def base_exec(call, args):
            return await game.execute(call, args)
        executor = HybridSkillExecutor(game, base_exec)

        wood_res = await executor({'id': 'c1', 'function': {'name': 'skill_gather_wood_and_tools'}, '_coordinate_frame': {'v': 1}}, {'target_logs': 4})
        self.assertEqual(wood_res['status'], 'succeeded')
        self.assertGreaterEqual(game.inv.get('wooden_pickaxe', 0), 1)
        self.assertGreaterEqual(game.inv.get('wooden_sword', 0), 1)
        self.assertTrue(game.table_placed)
        # First call carries _coordinate_frame; subsequent internal substeps do not
        self.assertTrue(game.calls[0][2])
        self.assertTrue(all(not used_frame for _, _, used_frame in game.calls[1:]))

        stone_res = await executor({'id': 'c2', 'function': {'name': 'skill_stone_age'}}, {'target_cobblestone': 12})
        self.assertEqual(stone_res['status'], 'succeeded')
        self.assertGreaterEqual(game.inv.get('stone_pickaxe', 0), 1)
        self.assertGreaterEqual(game.inv.get('stone_sword', 0), 1)
        self.assertGreaterEqual(game.inv.get('furnace', 0), 1)

        iron_res = await executor({'id': 'c3', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 6})
        self.assertEqual(iron_res['status'], 'succeeded')
        self.assertGreaterEqual(game.inv.get('iron_pickaxe', 0), 1)
        self.assertGreaterEqual(game.inv.get('iron_sword', 0), 1)

    async def test_long_navigate_is_chunked_into_bounded_hops(self):
        game = _FakeWorldGame()
        async def base_exec(call, args):
            return await game.execute(call, args)
        executor = HybridSkillExecutor(game, base_exec, chunk_navigation=True)
        res = await executor({'id': 'c_nav', 'function': {'name': 'navigate'}}, {'position': {'x': 50, 'y': 64, 'z': 0}})
        self.assertEqual(res['status'], 'succeeded')
        nav_hops = [args['position'] for name, args, _ in game.calls if name == 'navigate']
        self.assertGreaterEqual(len(nav_hops), 3)
        self.assertNotIn('y', nav_hops[0])
        self.assertEqual(nav_hops[-1], {'x': 50, 'y': 64, 'z': 0})

    async def test_skill_stops_cleanly_on_cancellation_and_stale_frame(self):
        cancelled_game = _FakeWorldGame(cancel_on_step=3)
        async def base_exec1(call, args):
            return await cancelled_game.execute(call, args)
        executor1 = HybridSkillExecutor(cancelled_game, base_exec1)
        res = await executor1({'id': 'c_can', 'function': {'name': 'skill_gather_wood_and_tools'}}, {'target_logs': 4})
        self.assertEqual(res['status'], 'cancelled')
        self.assertEqual(len(cancelled_game.calls), 3)

        stale_game = _FakeWorldGame(stale_frame=True)
        async def base_exec2(call, args):
            return await stale_game.execute(call, args)
        executor2 = HybridSkillExecutor(stale_game, base_exec2)
        with self.assertRaises(HarnessError) as ctx:
            await executor2({'id': 'c_stale', 'function': {'name': 'skill_escape_and_heal'}, '_coordinate_frame': {'v': 1}}, {})
        self.assertEqual(ctx.exception.code, 'stale_coordinate_frame')

    def test_interface_hash_and_config_validation_unchanged(self):
        # Hybrid tools live outside game_tools.TOOLS so world_model_interface_sha256() stays compatible.
        self.assertEqual(len(HYBRID_TOOLS), 5)
        self.assertTrue(world_model_interface_sha256())
        proc = subprocess.run(
            [sys.executable, '-m', 'harness.cli', 'validate', '--config', 'configs/harness/hybrid-dual.json'],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


    async def test_safe_craft_retries_once_on_effect_unconfirmed(self):
        game = _FakeWorldGame()
        game.table_placed = True
        game.inv = {'oak_planks': 4, 'stick': 2}
        real_exec = game.execute
        craft_attempts = 0
        async def flaky_exec(call, args):
            nonlocal craft_attempts
            if call['function']['name'] == 'craft' and args.get('item') == 'wooden_pickaxe':
                craft_attempts += 1
                if craft_attempts == 1:
                    game.calls.append(('craft', dict(args), False))
                    return {'call_id': call['id'], 'tool': 'craft', 'status': 'failed',
                            'error': {'code': 'effect_unconfirmed', 'message': 'window click race'}}
            return await real_exec(call, args)
        game.execute = flaky_exec
        executor = HybridSkillExecutor(game, flaky_exec)
        res = await executor({'id': 'c_craft', 'function': {'name': 'skill_gather_wood_and_tools'}}, {'target_logs': 1})
        self.assertEqual(res['status'], 'succeeded')
        self.assertGreaterEqual(craft_attempts, 2)
        self.assertGreaterEqual(game.inv.get('wooden_pickaxe', 0), 1)

    async def test_hybrid_task_model_converts_empty_text_reply_to_thinking_handoff(self):
        class _TextOnlyTaskModel:
            async def complete(self, messages, tools):
                return {'message': {'role': 'assistant', 'content': 'Subgoal complete.'}, 'usage': {'total_tokens': 5}}
        wrapped = HybridTaskModel(_TextOnlyTaskModel())
        reply = await wrapped.complete([], [{'name': 'observe'}, {'name': 'switch_mode'}])
        calls = reply['message']['tool_calls']
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['function']['name'], 'switch_mode')
        self.assertEqual(json.loads(calls[0]['function']['arguments']), {'mode': 'thinking', 'payload': None})


    async def test_stone_age_skips_deep_cave_and_quarries_surface_stone(self):
        game = _FakeWorldGame()
        game.inv = {'wooden_pickaxe': 1, 'oak_planks': 4, 'stick': 4}
        game.table_placed = True
        real_exec = game.execute
        stone_y = 61
        async def quarry_exec(call, args):
            name = call['function']['name']
            if name == 'find_blocks' and args.get('block') == 'stone':
                # Only deep y=45 cave blocks visible; should be filtered out (not dug at y=45)
                game.calls.append((name, dict(args), False))
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded',
                        'data': {'result': [{'position': {'x': 5, 'y': 45, 'z': 5}}]}}
            if name == 'inspect_block':
                p = args['position']
                game.calls.append((name, dict(args), False))
                if p['y'] >= 64:
                    bname = 'air'
                elif p['y'] >= 62:
                    bname = 'dirt'
                else:
                    bname = 'stone'
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': bname}}}
            if name == 'dig_block':
                p = args['position']
                game.calls.append((name, dict(args), False))
                assert p['y'] > 50, f'should not waste time digging deep cave y={p["y"]}'
                if p['y'] <= stone_y:
                    game.inv['cobblestone'] = game.inv.get('cobblestone', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            return await real_exec(call, args)
        game.execute = quarry_exec
        executor = HybridSkillExecutor(game, quarry_exec)
        res = await executor({'id': 'c_quarry', 'function': {'name': 'skill_stone_age'}}, {'target_cobblestone': 4})
        self.assertEqual(res['status'], 'succeeded')
        self.assertGreaterEqual(game.inv.get('cobblestone', 0), 4)
        self.assertGreaterEqual(game.inv.get('stone_pickaxe', 0), 1)

    async def test_stone_age_quarry_prioritizes_furnace_and_recovers_local_table(self):
        game = _FakeWorldGame()
        game.pos = {'x': 22.0, 'y': 62.0, 'z': -15.0}
        game.inv = {'wooden_pickaxe': 1, 'oak_log': 2, 'stick': 4, 'cobblestone': 12}
        real_exec = game.execute
        placed_local = False

        async def quarry_craft_exec(call, args):
            nonlocal placed_local
            name = call['function']['name']
            if name == 'find_blocks' and args.get('block') == 'crafting_table':
                game.calls.append((name, dict(args), False))
                tables = [{'position': {'x': 18, 'y': 68, 'z': -14}}]
                if placed_local:
                    tables.insert(0, {'position': {'x': 22, 'y': 62, 'z': -14}})
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': tables}}
            if name == 'place_nearby' and args.get('item') == 'crafting_table':
                placed_local = True
            if name == 'craft':
                item = args.get('item')
                if item in ('stone_pickaxe', 'furnace', 'stone_sword', 'stone_axe'):
                    if not placed_local:
                        game.calls.append((name, dict(args), False))
                        return {'call_id': call['id'], 'tool': name, 'status': 'failed',
                                'error': {'code': 'path_not_found', 'message': 'Path ended outside the goal'}}
                    cost = {'stone_pickaxe': 3, 'furnace': 8, 'stone_sword': 2, 'stone_axe': 3}[item]
                    game.calls.append((name, dict(args), False))
                    if game.inv.get('cobblestone', 0) < cost:
                        return {'call_id': call['id'], 'tool': name, 'status': 'failed',
                                'error': {'code': 'missing_ingredients', 'message': 'Not enough cobble'}}
                    game.inv['cobblestone'] -= cost
                    game.inv[item] = game.inv.get(item, 0) + 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded',
                            'data': {'result': {'crafted': item, 'inventory': dict(game.inv)}}}
            return await real_exec(call, args)

        game.execute = quarry_craft_exec
        executor = HybridSkillExecutor(game, quarry_craft_exec)
        res = await executor({'id': 'c_stone_local', 'function': {'name': 'skill_stone_age'}}, {'target_cobblestone': 12})
        self.assertEqual(res['status'], 'succeeded')
        self.assertTrue(placed_local)
        self.assertEqual(game.inv.get('stone_pickaxe', 0), 1)
        self.assertEqual(game.inv.get('furnace', 0), 1)

    async def test_quarry_staircase_stays_walkable_and_returns_to_surface(self):
        game = _FakeWorldGame()
        game.inv = {'wooden_pickaxe': 1, 'oak_planks': 6, 'stick': 4}
        game.table_placed = True
        real_exec = game.execute
        dug_by_col = {}
        nav_targets = []

        async def stair_exec(call, args):
            name = call['function']['name']
            if name == 'find_blocks' and args.get('block') in ('stone', 'cobblestone'):
                game.calls.append((name, dict(args), False))
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                p = args['position']
                game.calls.append((name, dict(args), False))
                bname = 'air' if p['y'] >= 64 else ('dirt' if p['y'] >= 62 else 'stone')
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': bname}}}
            if name == 'dig_block':
                p = args['position']
                game.calls.append((name, dict(args), False))
                game.pos = {'x': float(p['x']), 'y': float(p['y']), 'z': float(p['z'])}
                col = (p['x'], p['z'])
                dug_by_col.setdefault(col, []).append(p['y'])
                if p['y'] <= 61:
                    game.inv['cobblestone'] = game.inv.get('cobblestone', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            if name == 'navigate':
                nav_targets.append(dict(args['position']))
            return await real_exec(call, args)

        game.execute = stair_exec
        executor = HybridSkillExecutor(game, stair_exec)
        res = await executor({'id': 'c_stair', 'function': {'name': 'skill_stone_age'}}, {'target_cobblestone': 12})
        self.assertEqual(res['status'], 'succeeded')
        # Check staircase steps 1..4 never drop >1 block per step
        floors = [min(ys) for _, ys in sorted(dug_by_col.items())]
        for prev_f, next_f in zip(floors, floors[1:]):
            self.assertGreaterEqual(next_f, prev_f - 1)
        self.assertEqual(nav_targets[-1], {'x': 0, 'y': 64, 'z': 0})

    async def test_stepwise_move_stops_after_consecutive_stalls(self):
        game = _FakeWorldGame()
        real_exec = game.execute
        nav_calls = 0

        async def wall_exec(call, args):
            nonlocal nav_calls
            if call['function']['name'] == 'navigate':
                nav_calls += 1
                p_arg = args['position']
                # Main path west (-x) always stalls; sidestep north/south (+-z) succeeds
                if p_arg['x'] < -5:
                    return {'call_id': call['id'], 'tool': 'navigate', 'status': 'failed',
                            'error': {'code': 'path_not_found', 'message': 'Navigation stalled without progress'}}
                game.pos = {'x': float(p_arg['x']), 'y': 64.0, 'z': float(p_arg['z'])}
                return {'call_id': call['id'], 'tool': 'navigate', 'status': 'succeeded',
                        'data': {'result': {'position': dict(game.pos)}}}
            return await real_exec(call, args)

        game.execute = wall_exec
        executor = HybridSkillExecutor(game, wall_exec)
        res = await executor({'id': 'c_wall', 'function': {'name': 'navigate'}}, {'position': {'x': -40, 'y': 64, 'z': 0}})
        self.assertEqual(res['status'], 'failed')
        # 2 stalled forward attempts + 1 sidestep = 3 navigate calls (not 20!)
        self.assertLessEqual(nav_calls, 4)

    async def test_gather_wood_walks_to_alternate_trunk_when_first_collect_fails(self):
        game = _FakeWorldGame()
        real_exec = game.execute
        visited_second = False

        async def trunk_exec(call, args):
            nonlocal visited_second
            name = call['function']['name']
            if name == 'find_blocks' and args.get('block') == 'oak_log':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                    {'position': {'x': -30, 'y': 67, 'z': -20}},
                    {'position': {'x': -30, 'y': 68, 'z': -20}},
                    {'position': {'x': 40, 'y': 65, 'z': 10}},
                ]}}
            if name == 'collect_blocks' and args.get('block') == 'oak_log':
                if not visited_second:
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed',
                            'error': {'code': 'insufficient_drops', 'message': 'blocked'}}
                cnt = args['count']
                game.inv['oak_log'] = game.inv.get('oak_log', 0) + cnt
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'gained': {'oak_log': cnt}}}}
            if name == 'navigate':
                p_arg = args['position']
                if p_arg['x'] < -5:
                    return {'call_id': call['id'], 'tool': 'navigate', 'status': 'failed',
                            'error': {'code': 'path_not_found', 'message': 'blocked'}}
                if p_arg['x'] >= 15:
                    visited_second = True
            return await real_exec(call, args)

        game.execute = trunk_exec
        executor = HybridSkillExecutor(game, trunk_exec)
        res = await executor({'id': 'c_trunks', 'function': {'name': 'skill_gather_wood_and_tools'}}, {'target_logs': 4})
        self.assertEqual(res['status'], 'succeeded')
        self.assertTrue(visited_second)
        self.assertGreaterEqual(game.inv.get('wooden_pickaxe', 0), 1)


if __name__ == '__main__':
    unittest.main()
