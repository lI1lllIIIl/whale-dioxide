"""Unit tests for v12 PPO finite-horizon fix and fail-fast QA circuit breakers."""
import json
import unittest
from pathlib import Path

from curriculum.engine.learn import FINITE_HORIZON_REASONS
from curriculum.engine.qa_gate import run_post_update_qa, run_pre_update_qa


class V12PPOQAGateTests(unittest.TestCase):
    def test_finite_horizon_reasons_include_budgets(self):
        for r in ('model_finished', 'run_budget', 'turn_budget', 'context_budget'):
            self.assertIn(r, FINITE_HORIZON_REASONS)

    def test_pre_update_rejects_v11_bootstrap_inversion_and_drifted_critic(self):
        # Exact reproduction of toxic 50-thinking bug (V~17.3, win adv=-13.33, fail boot=16.75)
        eps = [
            {'fixture_id': 'db01', 'course_success': False, 'terminal_for_learning': False, 'bootstrap_value': 16.22, 'reward': 0.0, 'steps': []},
            {'fixture_id': 'db02', 'course_success': True, 'terminal_for_learning': True, 'bootstrap_value': 0.0, 'reward': 4.78, 'steps': []},
            {'fixture_id': 'db03', 'course_success': False, 'terminal_for_learning': False, 'bootstrap_value': 16.75, 'reward': 0.0, 'steps': []},
        ]
        tgs = [
            {'old_values': [17.0], 'returns': [16.2], 'advantages': [-0.8]},
            {'old_values': [17.3], 'returns': [4.0], 'advantages': [-13.3]},
            {'old_values': [16.0], 'returns': [16.8], 'advantages': [0.8]},
        ]
        rep = run_pre_update_qa('50-thinking', 'thinking', eps, tgs)
        self.assertFalse(rep['passed'])
        joined = ' | '.join(rep['violations'])
        self.assertIn('bootstrap leakage', joined)
        self.assertIn('critic scale out of range', joined)
        self.assertIn('return inversion', joined)
        self.assertIn('advantage inversion', joined)

    def test_pre_update_passes_clean_finite_horizon_thinking(self):
        eps = [
            {'fixture_id': 'db01', 'course_success': False, 'terminal_for_learning': True, 'bootstrap_value': 0.0, 'reward': 0.8, 'steps': []},
            {'fixture_id': 'db02', 'course_success': True, 'terminal_for_learning': True, 'bootstrap_value': 0.0, 'reward': 4.2, 'steps': []},
        ]
        tgs = [
            {'old_values': [0.05, 0.02], 'returns': [0.8, 0.3], 'advantages': [0.75, 0.28]},
            {'old_values': [0.04, 0.01], 'returns': [4.2, 2.5], 'advantages': [4.16, 2.49]},
        ]
        rep = run_pre_update_qa('60-thinking', 'thinking', eps, tgs, critic_warmup_only=True)
        self.assertTrue(rep['passed'], rep['violations'])

    def test_pre_update_rejects_task_v10_critic_inversion(self):
        # Reproduction of 51-task bug where V=1.48 > max R=1.0 penalized successful tasks
        eps = [
            {'fixture_id': 't1', 'course_success': False, 'terminal_for_learning': True, 'bootstrap_value': 0.0, 'reward': 1.0, 'steps': []},
            {'fixture_id': 't2', 'course_success': False, 'terminal_for_learning': True, 'bootstrap_value': 0.0, 'reward': 0.0, 'steps': []},
        ]
        tgs = [
            {'old_values': [1.48], 'returns': [1.0], 'advantages': [-0.48]},
            {'old_values': [0.50], 'returns': [0.0], 'advantages': [-0.50]},
        ]
        rep = run_pre_update_qa('63-task', 'task', eps, tgs, critic_warmup_only=False)
        self.assertFalse(rep['passed'])
        self.assertTrue(any('non-positive advantage' in v for v in rep['violations']))

    def test_post_update_rejects_runaway_kl_or_negative_ev(self):
        bad = {'updates': [{'value_loss': 0.8, 'explained_variance': -1.11, 'approx_kl': 0.001, 'ref_kl': 0.001, 'clip_fraction': 0.01, 'grad_norm': 1.0}]}
        rep = run_post_update_qa('62-thinking', 'thinking', bad, critic_warmup_only=False)
        self.assertFalse(rep['passed'])
        self.assertTrue(any('explained_variance' in v for v in rep['violations']))

        bad_kl = {'updates': [{'value_loss': 0.2, 'explained_variance': 0.4, 'approx_kl': 0.05, 'ref_kl': 0.12, 'clip_fraction': 0.30, 'grad_norm': 1.0}]}
        rep2 = run_post_update_qa('63-task', 'task', bad_kl, critic_warmup_only=False)
        self.assertFalse(rep2['passed'])
        self.assertGreaterEqual(len(rep2['violations']), 3)

        good = {'updates': [{'value_loss': 0.35, 'explained_variance': 0.28, 'approx_kl': 0.0012, 'ref_kl': 0.004, 'clip_fraction': 0.01, 'grad_norm': 0.9}]}
        rep3 = run_post_update_qa('62-thinking', 'thinking', good, critic_warmup_only=False)
        self.assertTrue(rep3['passed'], rep3['violations'])

    def test_live_replay_against_real_50_thinking_artifact_blocks_it(self):
        base = Path('/workspace/aimc-v9/runs/diamond-boots-ppo-v11.1-20261127/50-thinking')
        if (base / 'targets.json').is_file() and (base / 'episodes.json').is_file():
            eps = json.loads((base / 'episodes.json').read_text())
            tgs = json.loads((base / 'targets.json').read_text())
            rep = run_pre_update_qa('50-thinking', 'thinking', eps, tgs, critic_warmup_only=True)
            self.assertFalse(rep['passed'], 'QA gate MUST catch the real toxic 50-thinking stage!')


if __name__ == '__main__':
    unittest.main()


class V12SurplusDiamondBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_surplus_diamonds_craft_boots_then_pickaxe_then_sword_then_armor(self):
        from unittest.mock import AsyncMock
        from harness.hybrid_skills import HybridSkillExecutor

        # 4 (boots) + 3 (pickaxe) + 2 (sword) + 5 (helmet) = 14 diamonds, plus sticks & crafting table
        inv = {'diamond': 14, 'stick': 4, 'crafting_table': 1}
        armor = {}
        crafted_order = []

        async def fake_exec(call, args):
            name = call['function']['name']
            if name == 'observe':
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {
                    'position': {'x': 0, 'y': -54, 'z': 0}, 'health': 20, 'food': 20,
                    'inventory': dict(inv), 'held_item': 'iron_pickaxe', 'armor': dict(armor),
                    'nearby_entities': [], 'nearby_blocks': {'names': ['crafting_table']},
                }}}
            if name == 'craft':
                item = args['item']
                costs = {
                    'diamond_boots': (4, 0), 'diamond_pickaxe': (3, 2),
                    'diamond_sword': (2, 1), 'diamond_helmet': (5, 0),
                    'diamond_leggings': (7, 0), 'diamond_chestplate': (8, 0),
                }
                dc, sc = costs[item]
                if inv.get('diamond', 0) >= dc and inv.get('stick', 0) >= sc:
                    inv['diamond'] -= dc
                    inv['stick'] -= sc
                    inv[item] = inv.get(item, 0) + 1
                    crafted_order.append(item)
                    return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
                return {'call_id': call['id'], 'tool': name, 'status': 'failed', 'error': {'code': 'missing_ingredients', 'message': 'no'}}
            if name == 'equip':
                item = args['item']
                slot = args['slot']
                if inv.get(item, 0) > 0:
                    inv[item] -= 1
                    if inv[item] == 0:
                        del inv[item]
                    armor[slot] = item
                return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}
            return {'call_id': call['id'], 'tool': name, 'status': 'succeeded', 'data': {'result': {}}}

        g = AsyncMock(); g.execute = fake_exec
        ex = HybridSkillExecutor(g, fake_exec)
        res = await ex({'id': 'd1', 'function': {'name': 'skill_mine_diamond_boots'}}, {'target_y': -54})
        self.assertEqual(res['status'], 'succeeded')
        self.assertEqual(crafted_order, ['diamond_boots', 'diamond_pickaxe', 'diamond_sword', 'diamond_helmet'])
        self.assertEqual(armor.get('feet'), 'diamond_boots')
        self.assertEqual(armor.get('head'), 'diamond_helmet')
