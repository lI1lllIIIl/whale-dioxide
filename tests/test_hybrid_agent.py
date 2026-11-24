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
            elif args['block'] == 'iron_ore':
                res = [{'position': {'x': x, 'y': 64, 'z': 2}} for x in range(1, 14, 2)]
            elif args['block'] == 'furnace':
                res = [{'position': self.furnace_pos}] if self.furnace_pos else []
            else:
                res = []
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': res}}
        if name == 'inspect_block':
            pos = args['position']
            name_at_pos = 'water' if pos == {'x': 1, 'y': 65, 'z': 2} else 'air'
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded',
                    'data': {'result': {'name': name_at_pos}}}
        if name == 'dig_block':
            self.inv['raw_iron'] = self.inv.get('raw_iron', 0) + 1
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded',
                    'data': {'result': {'gained': {'raw_iron': 1}}}}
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
        self.assertNotIn(
            {'x': 1, 'y': 64, 'z': 2},
            [args['position'] for name, args, _ in game.calls if name == 'dig_block'],
        )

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

    async def test_chunked_navigation_reports_a_hazard_without_retrying(self):
        class HazardWorld(_FakeWorldGame):
            async def execute(self, call, args):
                name = call['function']['name']
                if name == 'navigate':
                    self.calls.append((name, args, False))
                    return {'tool': name, 'status': 'failed',
                            'error': {'code': 'unsafe_route', 'message': 'Unsafe route: lava.'}}
                return await super().execute(call, args)

        game = HazardWorld()
        executor = HybridSkillExecutor(game, game.execute, chunk_navigation=True)
        result = await executor({'id': 'nav', 'function': {'name': 'navigate'}},
                                {'position': {'x': 50, 'y': 64, 'z': 0}})
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['error'], {'code': 'unsafe_route', 'message': 'Unsafe route: lava.'})
        self.assertEqual([name for name, _, _ in game.calls].count('navigate'), 1)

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


    async def test_collect_blocks_skips_underwater_riverbed_and_crust_and_recovers_dig_unconfirmed(self):
        from harness.game_tools import collect
        from harness.runner import HarnessError

        dug_positions = []
        world = {
            (0, 58, 0): {'name': 'water'},          # riverbed stone directly under water
            (2, 58, 0): {'name': 'gravel'},         # 1-block riverbed crust
            (2, 59, 0): {'name': 'water'},          # water 2 blocks above!
            (4, 65, 0): {'name': 'snow'},           # dry snowy surface stone (will return dig_unconfirmed)
            (6, 65, 0): {'name': 'short_grass'},    # dry grassy surface stone (succeeds)
        }

        async def fake_post(path, **body):
            if path == '/find_blocks':
                return {'blocks': [
                    {'pos': [0, 57, 0]},
                    {'pos': [2, 57, 0]},
                    {'pos': [4, 64, 0]},
                    {'pos': [6, 64, 0]},
                ]}
            if path == '/get_block':
                pos = tuple(body['pos'])
                if pos in world:
                    return world[pos]
                return {'name': 'stone'}
            if path == '/dig':
                pos = tuple(body['pos'])
                dug_positions.append(pos)
                if pos == (4, 64, 0):
                    raise HarnessError('dig_unconfirmed', 'server did not confirm')
                return {'dug': 'stone', 'gained': {'cobblestone': 1}}
            raise AssertionError(f'unexpected path {path}')

        result = await collect(fake_post, {'block': 'stone', 'count': 1, 'radius': 16})
        self.assertEqual(result['gained'], {'cobblestone': 1})
        self.assertNotIn((0, 57, 0), dug_positions)
        self.assertNotIn((2, 57, 0), dug_positions)
        self.assertEqual(dug_positions, [(4, 64, 0), (6, 64, 0)])

    async def test_stone_age_skips_riverbed_stone_and_refuses_underwater_quarry(self):
        game = _FakeWorldGame()
        game.inv = {'wooden_pickaxe': 1, 'oak_planks': 6, 'stick': 4}
        game.table_placed = True
        game.pos = {'x': 0.0, 'y': 62.0, 'z': 0.0}
        real_exec = game.execute
        dug = []

        async def river_exec(call, args):
            name = call['function']['name']
            if name == 'find_blocks' and args.get('block') == 'stone':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [
                    {'position': {'x': 2, 'y': 58, 'z': 0}},
                    {'position': {'x': 6, 'y': 63, 'z': 0}},
                ]}}
            if name == 'inspect_block':
                pos = args['position']
                if pos == {'x': 2, 'y': 59, 'z': 0}:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'water'}}}
                if pos == {'x': 6, 'y': 64, 'z': 0}:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'dig_block':
                dug.append(dict(args['position']))
                game.inv['cobblestone'] = game.inv.get('cobblestone', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            return await real_exec(call, args)

        game.execute = river_exec
        executor = HybridSkillExecutor(game, river_exec)
        res = await executor({'id': 'c_river', 'function': {'name': 'skill_stone_age'}}, {'target_cobblestone': 12})
        self.assertEqual(res['status'], 'succeeded')
        self.assertNotIn({'x': 2, 'y': 58, 'z': 0}, dug)
        self.assertIn({'x': 6, 'y': 63, 'z': 0}, dug)

        # Also verify _quarry_for_stone refuses when submerged/in_water
        class _SubmergedCtx:
            obs = {'position': {'x': 0, 'y': 58, 'z': 0}, 'in_water': True, 'submerged': True}
        self.assertFalse(await executor._quarry_for_stone(_SubmergedCtx(), 12))

    async def test_iron_staircase_steers_to_vein_skips_water_and_crafts_iron_pickaxe(self):
        game = _FakeWorldGame()
        game.inv = {'stone_pickaxe': 1, 'coal': 2, 'stick': 4, 'furnace': 1, 'cobblestone': 8}
        game.held = 'stone_pickaxe'
        game.table_placed = True
        game.pos = {'x': 0.0, 'y': 64.0, 'z': 0.0}
        real_exec = game.execute
        iron_blocks = {(0, 60, -5), (0, 61, -5), (0, 60, -6)}
        dug_with_collect = []

        async def stair_iron_exec(call, args):
            name = call['function']['name']
            if name == 'find_blocks' and args.get('block') == 'iron_ore':
                res = [{'position': {'x': x, 'y': y, 'z': z}} for (x, y, z) in sorted(iron_blocks)]
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': res}}
            if name == 'find_blocks' and args.get('block') in ('deepslate_iron_ore', 'coal_ore', 'deepslate_coal_ore'):
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                pos = args['position']
                xyz = (pos['x'], pos['y'], pos['z'])
                if xyz in iron_blocks:
                    bname = 'iron_ore'
                elif xyz == (1, 63, 0):
                    bname = 'water'
                elif xyz == (0, 62, -2):
                    bname = 'copper_ore'
                elif xyz[1] >= 64:
                    bname = 'air'
                else:
                    bname = 'stone'
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': bname, 'diggable': bname != 'air'}}}
            if name == 'dig_block':
                pos = args['position']
                xyz = (pos['x'], pos['y'], pos['z'])
                if xyz in iron_blocks:
                    iron_blocks.remove(xyz)
                    dug_with_collect.append((xyz, bool(args.get('collect'))))
                    game.inv['raw_iron'] = game.inv.get('raw_iron', 0) + 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'iron_ore', 'gained': {'raw_iron': 1}}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone', 'gained': {'cobblestone': 1}}}}
            if name == 'navigate':
                p = args['position']
                cur = (int(game.pos['x']), int(game.pos['y']), int(game.pos['z']))
                dst = (int(p['x']), int(p.get('y', cur[1])), int(p['z']))
                # Simulate GoalNear(range=1) staying put if already horizontally adjacent on same Y,
                # and stepping onto the midpoint when aimed 1 block beyond.
                if dst[1] == cur[1] and abs(dst[0] - cur[0]) + abs(dst[2] - cur[2]) == 1:
                    pass
                elif dst[1] == cur[1] and abs(dst[0] - cur[0]) + abs(dst[2] - cur[2]) == 2:
                    mid = ((cur[0] + dst[0]) // 2, cur[1], (cur[2] + dst[2]) // 2)
                    game.pos = {'x': float(mid[0]), 'y': float(mid[1]), 'z': float(mid[2])}
                else:
                    game.pos = {'x': float(dst[0]), 'y': float(dst[1]), 'z': float(dst[2])}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': dict(game.pos)}}}
            return await real_exec(call, args)

        game.execute = stair_iron_exec
        executor = HybridSkillExecutor(game, stair_iron_exec)
        res = await executor({'id': 'c_iron_stair', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 3})
        self.assertEqual(res['status'], 'succeeded')
        self.assertEqual(game.inv.get('iron_pickaxe', 0), 1)
        self.assertGreaterEqual(res['data']['result']['staircase_depth'], 4)
        self.assertEqual((int(game.pos['x']), int(game.pos['y']), int(game.pos['z'])), (0, 64, 0))
        self.assertTrue(all(collected for _, collected in dug_with_collect))

    async def test_stone_age_recovers_from_no_window_by_harvesting_log_and_placing_local_table(self):
        game = _FakeWorldGame()
        game.inv = {'wooden_pickaxe': 1, 'cobblestone': 16, 'stick': 3}
        game.table_placed = False
        real_exec = game.execute
        placed_local = False

        async def nowin_exec(call, args):
            nonlocal placed_local
            name = call['function']['name']
            if name == 'find_blocks' and args.get('block') == 'oak_log':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 2, 'y': 64, 'z': 0}}]}}
            if name == 'dig_block' and args.get('position') == {'x': 2, 'y': 64, 'z': 0}:
                game.inv['oak_log'] = game.inv.get('oak_log', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'oak_log', 'gained': {'oak_log': 1}}}}
            if name == 'place_nearby' and args.get('item') == 'crafting_table':
                placed_local = True
                game.table_placed = True
                game.inv['crafting_table'] = max(0, game.inv.get('crafting_table', 0) - 1)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 1, 'y': 64, 'z': 0}}}}
            if name == 'craft' and args.get('item') in ('stone_pickaxe', 'furnace', 'stone_sword', 'stone_axe') and not placed_local:
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'no_window', 'message': 'Could not open distant crafting table'}}
            return await real_exec(call, args)

        game.execute = nowin_exec
        executor = HybridSkillExecutor(game, nowin_exec)
        res = await executor({'id': 'c_nowin', 'function': {'name': 'skill_stone_age'}}, {'target_cobblestone': 12})
        self.assertEqual(res['status'], 'succeeded')
        self.assertTrue(placed_local)
        self.assertEqual(game.inv.get('stone_pickaxe', 0), 1)
        self.assertEqual(game.inv.get('furnace', 0), 1)

    async def test_iron_staircase_turns_around_obstacle_and_branch_mines_at_y16(self):
        game = _FakeWorldGame()
        game.inv = {'stone_pickaxe': 1, 'coal': 2, 'stick': 4, 'furnace': 1, 'crafting_table': 1, 'cobblestone': 8}
        game.held = 'stone_pickaxe'
        game.pos = {'x': 0.0, 'y': 20.0, 'z': 0.0}
        real_exec = game.execute
        # No initial lead (ore hidden until branch mining at Y=18), gravel blocks +X straight ahead at (2, 18, 0)
        iron_blocks = {(1, 18, 3), (1, 19, 3), (1, 18, 4)}
        visited = []

        async def branch_exec(call, args):
            name = call['function']['name']
            if name == 'find_blocks' and args.get('block') == 'iron_ore':
                cur = (int(game.pos['x']), int(game.pos['y']), int(game.pos['z']))
                # Only expose iron once player reaches radius<=4 of the vein
                res = [{'position': {'x': x, 'y': y, 'z': z}} for (x, y, z) in sorted(iron_blocks)
                       if abs(x - cur[0]) + abs(y - cur[1]) + abs(z - cur[2]) <= 4]
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': res}}
            if name == 'find_blocks' and args.get('block') in ('deepslate_iron_ore', 'coal_ore', 'deepslate_coal_ore'):
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                pos = args['position']
                xyz = (pos['x'], pos['y'], pos['z'])
                if xyz in iron_blocks:
                    bname = 'iron_ore'
                elif xyz[0] == 2 and xyz[2] == 0:
                    bname = 'gravel'
                else:
                    bname = 'stone'
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': bname, 'diggable': True}}}
            if name == 'dig_block':
                pos = args['position']
                xyz = (pos['x'], pos['y'], pos['z'])
                if xyz in iron_blocks:
                    iron_blocks.remove(xyz)
                    game.inv['raw_iron'] = game.inv.get('raw_iron', 0) + 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'iron_ore', 'gained': {'raw_iron': 1}}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone', 'gained': {'cobblestone': 1}}}}
            if name == 'navigate':
                p_arg = args['position']
                dst = (int(p_arg['x']), int(p_arg.get('y', game.pos['y'])), int(p_arg['z']))
                game.pos = {'x': float(dst[0]), 'y': float(dst[1]), 'z': float(dst[2])}
                visited.append(dst)
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': dict(game.pos)}}}
            return await real_exec(call, args)

        game.execute = branch_exec
        executor = HybridSkillExecutor(game, branch_exec)
        res = await executor({'id': 'c_branch', 'function': {'name': 'skill_smelt_iron_gear'}}, {'target_ingots': 3})
        self.assertEqual(res['status'], 'succeeded')
        self.assertEqual(game.inv.get('iron_pickaxe', 0), 1)
        # Confirmed it turned around gravel at x=2,z=0 and branch-mined horizontally at Y=18!
        self.assertTrue(any(y == 18 and z >= 2 for (_, y, z) in visited))

    async def test_mining_block_cache_deduplicates_and_invalidates_on_dig(self):
        game = _FakeWorldGame()
        inspect_calls = 0
        block_name = 'stone'

        async def cache_exec(call, args):
            nonlocal inspect_calls, block_name
            name = call['function']['name']
            if name == 'inspect_block':
                inspect_calls += 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': block_name}}}
            if name == 'dig_block':
                block_name = 'air'
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'stone'}}}
            return await game.execute(call, args)

        game.execute = cache_exec
        executor = HybridSkillExecutor(game, cache_exec)
        from harness.hybrid_skills import _SkillContext
        ctx = _SkillContext({'id': 'c_cache'}, game.snapshot_obs(), dict(game.inv))
        b1 = await executor._inspect_mining_block(ctx, (3, 60, 3))
        b2 = await executor._inspect_mining_block(ctx, (3, 60, 3))
        self.assertEqual(b1['name'], 'stone')
        self.assertEqual(b2['name'], 'stone')
        self.assertEqual(inspect_calls, 1)
        await executor._substep(ctx, 'dig_block', {'position': {'x': 3, 'y': 60, 'z': 3}, 'collect': False})
        b3 = await executor._inspect_mining_block(ctx, (3, 60, 3))
        self.assertEqual(b3['name'], 'air')
        self.assertEqual(inspect_calls, 2)

    async def test_iron_allocation_prioritizes_pickaxe_boots_bucket_and_blocks_2_ingots(self):
        game2 = _FakeWorldGame()
        game2.inv = {'stone_pickaxe': 1, 'iron_ingot': 2, 'stick': 4, 'crafting_table': 1}
        game2.held = 'stone_pickaxe'
        game2.pos = {'x': 0, 'y': 16, 'z': 0}

        async def exec2(call, args):
            name = call['function']['name']
            if name in ('find_blocks', 'collect_blocks'):
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'water'}}}
            return await orig2(call, args)

        orig2 = game2.execute
        game2.execute = exec2
        ex2 = HybridSkillExecutor(game2, exec2)
        from harness.hybrid_skills import _SkillContext
        ctx2 = _SkillContext({'id': 'c_2ing'}, game2.snapshot_obs(), dict(game2.inv))
        ok2, det2 = await ex2._run_smelt_iron_gear(ctx2, {'target_ingots': 3})
        self.assertFalse(ok2)
        self.assertEqual(det2['crafted'], [])
        self.assertEqual(det2['shortfall_for_iron_pickaxe'], 1)

        game10 = _FakeWorldGame()
        game10.inv = {'stone_pickaxe': 1, 'iron_ingot': 10, 'stick': 4, 'crafting_table': 1}
        game10.held = 'stone_pickaxe'
        game10.pos = {'x': 0, 'y': 16, 'z': 0}
        equipped_calls = []

        async def exec10(call, args):
            name = call['function']['name']
            if name == 'equip':
                equipped_calls.append((args.get('item'), args.get('slot')))
                if args.get('slot') == 'hand':
                    game10.held = args.get('item')
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'equipped': args.get('item')}}}
            if name == 'craft':
                item = args['item']
                costs = {'iron_pickaxe': 3, 'iron_boots': 4, 'bucket': 3, 'shield': 1, 'iron_sword': 2}
                cost = costs.get(item, 99)
                if game10.inv.get('iron_ingot', 0) >= cost:
                    game10.inv['iron_ingot'] -= cost
                    game10.inv[item] = game10.inv.get(item, 0) + 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'crafted': item}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'missing_ingredients'}}
            if name == 'find_blocks':
                if args.get('block') == 'crafting_table':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 1, 'y': 16, 'z': 0}}]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            return await orig10(call, args)

        orig10 = game10.execute
        game10.execute = exec10
        ex10 = HybridSkillExecutor(game10, exec10)
        ctx10 = _SkillContext({'id': 'c_10ing'}, game10.snapshot_obs(), dict(game10.inv))
        ok10, det10 = await ex10._run_smelt_iron_gear(ctx10, {'target_ingots': 3})
        self.assertTrue(ok10)
        self.assertEqual(det10['crafted'], ['iron_pickaxe', 'iron_boots', 'bucket'])
        self.assertIn(('iron_boots', 'feet'), equipped_calls)

    async def test_diamond_mining_hard_locks_iron_pickaxe_over_stone_pickaxe(self):
        g_no = _FakeWorldGame()
        g_no.inv = {'stone_pickaxe': 1}
        g_no.held = 'stone_pickaxe'
        ex_no = HybridSkillExecutor(g_no, g_no.execute)
        from harness.hybrid_skills import _SkillContext
        ctx_no = _SkillContext({'id': 'c_nodiam'}, g_no.snapshot_obs(), dict(g_no.inv))
        ok_no, det_no = await ex_no._run_mine_diamonds(ctx_no, {'target_diamonds': 1})
        self.assertFalse(ok_no)
        self.assertEqual(det_no['reason'], 'need_iron_pickaxe')

        g_yes = _FakeWorldGame()
        g_yes.inv = {'stone_pickaxe': 1, 'iron_pickaxe': 1, 'stick': 2}
        g_yes.held = 'stone_pickaxe'
        g_yes.pos = {'x': 0, 'y': -54, 'z': 0}
        dig_held_log = []

        async def exec_diam(call, args):
            name = call['function']['name']
            if name == 'equip':
                g_yes.held = args['item']
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'equipped': args['item']}}}
            if name == 'find_blocks':
                if args.get('block') == 'deepslate_diamond_ore' and g_yes.inv.get('diamond', 0) == 0:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 1, 'y': -54, 'z': 0}}]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                pos = args['position']
                if (pos['x'], pos['y'], pos['z']) == (1, -54, 0) and g_yes.inv.get('diamond', 0) == 0:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'deepslate_diamond_ore', 'diggable': True}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'deepslate', 'diggable': True}}}
            if name == 'dig_block':
                pos = args['position']
                dig_held_log.append(((pos['x'], pos['y'], pos['z']), g_yes.held))
                if (pos['x'], pos['y'], pos['z']) == (1, -54, 0):
                    g_yes.inv['diamond'] = g_yes.inv.get('diamond', 0) + 1
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'dug': 'deepslate_diamond_ore'}}}
            if name == 'navigate':
                pos = args['position']
                g_yes.pos = {'x': pos['x'], 'y': pos.get('y', -54), 'z': pos['z']}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'arrived': True}}}
            return await orig_yes(call, args)

        orig_yes = g_yes.execute
        g_yes.execute = exec_diam
        ex_yes = HybridSkillExecutor(g_yes, exec_diam)
        ctx_yes = _SkillContext({'id': 'c_diam'}, g_yes.snapshot_obs(), dict(g_yes.inv))
        ok_yes, det_yes = await ex_yes._run_mine_diamonds(ctx_yes, {'target_diamonds': 1})
        self.assertTrue(ok_yes)
        self.assertEqual(det_yes['diamonds_gained'], 1)
        diam_digs = [held for pt, held in dig_held_log if pt == (1, -54, 0)]
        self.assertEqual(diam_digs, ['iron_pickaxe'])

    async def test_escape_water_relocates_to_dry_surface_ground(self):
        g = _FakeWorldGame()
        g.pos = {'x': 10, 'y': 62, 'z': 10}
        in_water = True
        nav_targets = []
        orig_snap = g.snapshot_obs
        def snap():
            ob = orig_snap()
            ob['in_water'] = in_water
            ob['oxygen'] = 8 if in_water else 20
            return ob
        g.snapshot_obs = snap

        async def exec_w(call, args):
            nonlocal in_water
            name = call['function']['name']
            if name == 'find_blocks':
                if args.get('block') == 'grass_block':
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 14, 'y': 64, 'z': 10}}]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
            if name == 'navigate':
                nav_targets.append(args['position'])
                if args['position'] == {'x': 14, 'y': 65, 'z': 10}:
                    in_water = False
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'arrived': True}}}
            return await orig_w(call, args)

        orig_w = g.execute
        g.execute = exec_w
        ex = HybridSkillExecutor(g, exec_w)
        from harness.hybrid_skills import _SkillContext
        ctx = _SkillContext({'id': 'c_water'}, g.snapshot_obs(), dict(g.inv))
        ok, det = await ex._run_escape_and_heal(ctx, {'min_safe_distance': 12})
        self.assertTrue(ok)
        self.assertTrue(det['escaped_water'])
        self.assertIn({'x': 14, 'y': 65, 'z': 10}, nav_targets)

    async def test_wood_gather_retreats_when_hostile_nearby_at_night(self):
        g = _FakeWorldGame()
        g.pos = {'x': 0, 'y': 64, 'z': 0}
        orig_snap = g.snapshot_obs
        def snap():
            ob = orig_snap()
            ob['is_day'] = False
            ob['health'] = 12
            ob['nearby_entities'] = [{'type': 'hostile', 'name': 'zombie', 'position': {'x': 4, 'y': 64, 'z': 0}}]
            return ob
        g.snapshot_obs = snap
        ex = HybridSkillExecutor(g, g.execute)
        from harness.hybrid_skills import _SkillContext
        ctx = _SkillContext({'id': 'c_night'}, g.snapshot_obs(), dict(g.inv))
        ok, det = await ex._run_gather_wood_and_tools(ctx, {'target_logs': 5})
        self.assertFalse(ok)
        self.assertEqual(det['reason'], 'hostile_retreat')

    async def test_place_with_alcove_uses_staircase_step_behind_at_py_plus_1(self):
        g = _FakeWorldGame()
        g.pos = {'x': 0, 'y': 20, 'z': 0}
        g.inv = {'crafting_table': 1, 'cobblestone': 20}
        placed_refs = []
        orig = g.execute

        async def exec_st(call, args):
            name = call['function']['name']
            if name == 'place_nearby':
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'no_support'}}
            if name == 'dig_block':
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'blocked'}}
            if name == 'inspect_block':
                pos = args['position']
                pt = (pos['x'], pos['y'], pos['z'])
                # All y=20 neighbors are solid stone walls, while staircase step behind at (-1, 21, 0) is air on solid (-1, 20, 0)!
                if pt == (-1, 21, 0):
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone'}}}
            if name == 'place_block':
                placed_refs.append((args['item'], args['reference_position'], args['face']))
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': -1, 'y': 21, 'z': 0}}}}
            return await orig(call, args)

        g.execute = exec_st
        ex = HybridSkillExecutor(g, exec_st)
        from harness.hybrid_skills import _SkillContext
        ctx = _SkillContext({'id': 'c_stair_place'}, g.snapshot_obs(), dict(g.inv))
        ok, _ = await ex._place_with_alcove(ctx, 'crafting_table')
        self.assertTrue(ok)
        self.assertIn(('crafting_table', {'x': -1, 'y': 20, 'z': 0}, 'up'), placed_refs)

    async def test_m8_emergency_wooden_tool_multifuel_smelts_world02_iron_pickaxe(self):
        """Exact world-02 state: 3 raw_iron, 0 coal/planks, 3 obsolete wooden tools + 4 sticks -> crafts iron_pickaxe!"""
        g = _FakeWorldGame()
        g.pos = {'x': 46, 'y': 19, 'z': 22}
        g.inv = {
            'cobblestone': 92, 'raw_iron': 3, 'stone_pickaxe': 2, 'stone_sword': 1,
            'stone_axe': 1, 'wooden_sword': 1, 'wooden_pickaxe': 1, 'wooden_axe': 1,
            'stick': 4, 'crafting_table': 1,
        }
        g.held = 'stone_pickaxe'
        smelt_fuels = []
        orig = g.execute

        async def exec_w2(call, args):
            name = call['function']['name']
            if name == 'find_blocks':
                if args.get('block') == 'furnace' and getattr(g, '_furnace_placed', False):
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 47, 'y': 19, 'z': 22}}]}}
                if args.get('block') == 'crafting_table' and getattr(g, '_table_placed', False):
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 45, 'y': 19, 'z': 22}}]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'place_nearby':
                item = args['item']
                if g.inv.get(item, 0) > 0:
                    g.inv[item] -= 1
                    if item == 'furnace':
                        g._furnace_placed = True
                        return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 47, 'y': 19, 'z': 22}}}}
                    if item == 'crafting_table':
                        g._table_placed = True
                        return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'position': {'x': 45, 'y': 19, 'z': 22}}}}
            if name == 'craft':
                item = args['item']
                if not getattr(g, '_table_placed', False):
                    return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'need_crafting_table'}}
                if item == 'furnace' and g.inv.get('cobblestone', 0) >= 8:
                    g.inv['cobblestone'] -= 8
                    g.inv['furnace'] = g.inv.get('furnace', 0) + 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'item': 'furnace'}}}
                if item == 'iron_pickaxe' and g.inv.get('iron_ingot', 0) >= 3 and g.inv.get('stick', 0) >= 2:
                    g.inv['iron_ingot'] -= 3
                    g.inv['stick'] -= 2
                    g.inv['iron_pickaxe'] = 1
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'item': 'iron_pickaxe'}}}
            if name == 'smelt':
                fuel = args['fuel']
                cnt = args['count']
                fcnt = args['fuel_count']
                self.assertGreaterEqual(g.inv.get(fuel, 0), fcnt)
                self.assertGreaterEqual(g.inv.get('raw_iron', 0), cnt)
                g.inv[fuel] -= fcnt
                g.inv['raw_iron'] -= cnt
                g.inv['iron_ingot'] = g.inv.get('iron_ingot', 0) + cnt
                smelt_fuels.append((fuel, cnt, fcnt))
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'produced': cnt}}}
            return await orig(call, args)

        g.execute = exec_w2
        ex = HybridSkillExecutor(g, exec_w2)
        from harness.hybrid_skills import _SkillContext
        ctx = _SkillContext({'id': 'c_w2_fuel'}, g.snapshot_obs(), dict(g.inv))
        ok, det = await ex._run_smelt_iron_gear(ctx, {'target_ingots': 3})
        self.assertTrue(ok)
        self.assertEqual(det['smelted'], 3)
        self.assertIn('iron_pickaxe', det['crafted'])
        self.assertEqual(g.inv.get('iron_pickaxe'), 1)
        self.assertEqual(len(smelt_fuels), 3)

    async def test_m7_ensure_crafting_table_navigates_to_radius32_table_when_out_of_wood(self):
        """Exact world-04 state: underground with 0 planks & 0 table in inv -> finds placed table within 32 blocks!"""
        g = _FakeWorldGame()
        g.pos = {'x': 0, 'y': 30, 'z': 0}
        g.inv = {'cobblestone': 90, 'stick': 6, 'iron_ingot': 2}
        nav_targets = []
        orig = g.execute

        async def exec_w4(call, args):
            name = call['function']['name']
            if name == 'find_blocks' and args.get('block') == 'crafting_table':
                if args.get('radius', 0) >= 32:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 15, 'y': 30, 'z': 0}}]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'navigate':
                nav_targets.append(args['position'])
                g.pos = dict(args['position'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'arrived': True}}}
            return await orig(call, args)

        g.execute = exec_w4
        ex = HybridSkillExecutor(g, exec_w4)
        from harness.hybrid_skills import _SkillContext
        ctx = _SkillContext({'id': 'c_w4_tbl'}, g.snapshot_obs(), dict(g.inv))
        ok = await ex._ensure_crafting_table(ctx)
        self.assertTrue(ok)
        self.assertEqual(nav_targets, [{'x': 15, 'y': 30, 'z': 0}])

    async def test_m5_cul_de_sac_backtracks_along_tunnel_history_to_open_side_branch(self):
        """Exact world-03 state: Call #2 starts at dead-end tip where back is visited & 3 walls are lava -> backtracks & mines iron!"""
        g = _FakeWorldGame()
        g.pos = {'x': 6, 'y': 16, 'z': 0}
        g.inv = {'stone_pickaxe': 2, 'cobblestone': 40, 'crafting_table': 1, 'stick': 4, 'oak_planks': 6}
        g.held = 'stone_pickaxe'
        dug_pts = []
        orig = g.execute

        async def exec_w3(call, args):
            name = call['function']['name']
            if name == 'find_blocks':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                pos = args['position']
                pt = (pos['x'], pos['y'], pos['z'])
                # Dead end around x=6: (7,16,0), (6,16,1), (6,16,-1) are lava!
                if pt in ((7, 16, 0), (6, 16, 1), (6, 16, -1), (7, 17, 0), (6, 17, 1), (6, 17, -1)):
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'lava'}}}
                # Tunnel cells (0..6, 16..17, 0) are air
                if 0 <= pt[0] <= 6 and pt[2] == 0 and pt[1] in (16, 17):
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'air'}}}
                # Fresh perpendicular branch at x=2, z=1 has iron_ore!
                if pt == (2, 16, 1):
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'iron_ore', 'diggable': True}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone', 'diggable': True}}}
            if name == 'dig_block':
                pos = args['position']
                pt = (pos['x'], pos['y'], pos['z'])
                dug_pts.append(pt)
                if pt == (2, 16, 1):
                    g.inv['raw_iron'] = g.inv.get('raw_iron', 0) + 3
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            if name == 'navigate':
                g.pos = dict(args['position'])
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'arrived': True}}}
            return await orig(call, args)

        g.execute = exec_w3
        ex = HybridSkillExecutor(g, exec_w3)
        # Simulate prior Call #1 tunnel along x=0..6 at y=16, z=0
        ex._mining_route_history = [(x, 16, 0) for x in range(7)]
        ex._mined_visited_cells = set(ex._mining_route_history)
        from harness.hybrid_skills import _SkillContext
        ctx = _SkillContext({'id': 'c_w3_bt'}, g.snapshot_obs(), dict(g.inv))
        await ex._mine_iron_staircase(
            ctx, ('iron_ore', 'deepslate_iron_ore'),
            lambda: max(0, 3 - int(ctx.inventory().get('raw_iron', 0))),
            timeout_sec=10.0,
        )
        self.assertGreaterEqual(g.inv.get('raw_iron', 0), 3)
        self.assertIn((2, 16, 1), dug_pts)

    async def test_m10_descends_below_target_y_to_reach_spotted_iron_lead(self):
        """Exact world-08 scenario: at Y=16, iron_ore spotted at Y=11 below -> descends to Y=11 and mines it!"""
        g = _FakeWorldGame()
        g.pos = {'x': 0, 'y': 16, 'z': 0}
        g.inv = {'stone_pickaxe': 2, 'cobblestone': 20, 'crafting_table': 1, 'stick': 4, 'oak_planks': 6}
        g.held = 'stone_pickaxe'
        min_y_visited = [16]
        orig = g.execute

        async def exec_w8(call, args):
            name = call['function']['name']
            if name == 'find_blocks':
                if args.get('block') == 'iron_ore' and g.inv.get('raw_iron', 0) < 3:
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': [{'position': {'x': 6, 'y': 11, 'z': 0}}]}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': []}}
            if name == 'inspect_block':
                pos = args['position']
                pt = (pos['x'], pos['y'], pos['z'])
                if pt == (6, 11, 0):
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'iron_ore', 'diggable': True}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'name': 'stone', 'diggable': True}}}
            if name == 'dig_block':
                pos = args['position']
                if (pos['x'], pos['y'], pos['z']) == (6, 11, 0):
                    g.inv['raw_iron'] = g.inv.get('raw_iron', 0) + 3
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            if name == 'navigate':
                g.pos = dict(args['position'])
                min_y_visited[0] = min(min_y_visited[0], int(g.pos['y']))
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {'arrived': True}}}
            return await orig(call, args)

        g.execute = exec_w8
        ex = HybridSkillExecutor(g, exec_w8)
        from harness.hybrid_skills import _SkillContext
        ctx = _SkillContext({'id': 'c_w8_lead'}, g.snapshot_obs(), dict(g.inv))
        await ex._mine_iron_staircase(
            ctx, ('iron_ore', 'deepslate_iron_ore'),
            lambda: max(0, 3 - int(ctx.inventory().get('raw_iron', 0))),
            timeout_sec=10.0,
        )
        self.assertLessEqual(min_y_visited[0], 12)
        self.assertGreaterEqual(g.inv.get('raw_iron', 0), 3)

    async def test_m9_empty_handed_smelt_iron_auto_bootstraps_wood_and_stone(self):
        """Exact world-07 post-respawn scenario: empty inventory calling skill_smelt_iron_gear auto-bootstraps wood & stone!"""
        g = _FakeWorldGame()
        g.pos = {'x': 0, 'y': 70, 'z': 0}
        g.inv = {}
        g.held = None
        called = []
        ex = HybridSkillExecutor(g, g.execute)

        async def fake_wood(ctx, args):
            called.append('wood')
            g.inv['wooden_pickaxe'] = 1
            ctx.obs['inventory'] = dict(g.inv)
            return True, {}

        async def fake_stone(ctx, args):
            called.append('stone')
            g.inv['stone_pickaxe'] = 1
            g.inv['iron_pickaxe'] = 1
            ctx.obs['inventory'] = dict(g.inv)
            return True, {}

        ex._run_gather_wood_and_tools = fake_wood
        ex._run_stone_age = fake_stone
        from harness.hybrid_skills import _SkillContext
        ctx = _SkillContext({'id': 'c_w7_boot'}, g.snapshot_obs(), dict(g.inv))
        # Also have iron_ingot=3 ready after stone so mining isn't needed in this unit test
        async def fake_stone2(ctx, args):
            called.append('stone')
            g.inv['stone_pickaxe'] = 1
            g.inv['iron_pickaxe'] = 1
            g.inv['iron_ingot'] = 3
            ctx.obs['inventory'] = dict(g.inv)
            return True, {}
        ex._run_stone_age = fake_stone2
        ok, det = await ex._run_smelt_iron_gear(ctx, {'target_ingots': 3})
        self.assertEqual(called, ['wood', 'stone'])
        self.assertTrue(ok)

if __name__ == '__main__':
    unittest.main()
