import contextlib
import importlib
import sys
import types
import unittest


class _FakeTensor:
    def __init__(self, val):
        self.val = val

    def copy_(self, other):
        self.val = other.val
        return self


def _load_serve_module():
    if 'torch' in sys.modules:
        import scripts.experiments.tick_interrupt.serve as serve_mod
        return serve_mod
    fake_torch = types.ModuleType('torch')
    fake_torch.no_grad = contextlib.nullcontext
    fake_policy = types.ModuleType('scripts.experiments.tick_interrupt.policy')
    fake_policy.COLLECTION_WIDTHS = ()
    fake_policy.REV = 1
    fake_policy.TickPolicy = object
    sys.modules['torch'] = fake_torch
    sys.modules['scripts.experiments.tick_interrupt.policy'] = fake_policy
    try:
        return importlib.import_module('scripts.experiments.tick_interrupt.serve')
    finally:
        sys.modules.pop('scripts.experiments.tick_interrupt.policy', None)
        sys.modules.pop('torch', None)


class InterruptRouterTests(unittest.TestCase):
    def test_has_sword_and_shield_requires_both(self):
        serve_mod = _load_serve_module()
        fn = serve_mod.has_sword_and_shield
        self.assertFalse(fn({}))
        self.assertFalse(fn({'equipment': {'best_sword': None, 'has_shield': False}}))
        self.assertFalse(fn({'equipment': {'best_sword': 'iron_sword', 'has_shield': False}}))
        self.assertFalse(fn({'equipment': {'best_sword': None, 'has_shield': True}}))
        self.assertTrue(fn({'equipment': {'best_sword': 'stone_sword', 'has_shield': True}}))
        self.assertTrue(fn({
            'equipment': {'best_sword': 'iron_sword', 'has_shield': False},
            'shield_state': {'equipped': True},
        }))

    def test_router_swaps_params_only_on_state_change(self):
        serve_mod = _load_serve_module()

        class _FakePolicy:
            def __init__(self):
                self._p = {'w': _FakeTensor('old')}

            def learned(self):
                return self._p

        pol = _FakePolicy()
        router = serve_mod.CheckpointRouter(
            pol,
            base_params={'w': _FakeTensor('old')},
            combat_params={'w': _FakeTensor('new')},
        )
        # Unarmed -> stays base ('old')
        self.assertEqual(router.select_for({'equipment': {'best_sword': None, 'has_shield': False}}), 'base')
        self.assertEqual(pol.learned()['w'].val, 'old')
        # Sword only -> stays base ('old')
        self.assertEqual(router.select_for({'equipment': {'best_sword': 'iron_sword', 'has_shield': False}}), 'base')
        self.assertEqual(pol.learned()['w'].val, 'old')
        # Sword + Shield -> switches to combat ('new')
        self.assertEqual(router.select_for({'equipment': {'best_sword': 'iron_sword', 'has_shield': True}}), 'combat')
        self.assertEqual(pol.learned()['w'].val, 'new')
        # Death / loses gear -> switches back to base ('old')
        self.assertEqual(router.select_for({'equipment': {'best_sword': None, 'has_shield': False}}), 'base')
        self.assertEqual(pol.learned()['w'].val, 'old')
