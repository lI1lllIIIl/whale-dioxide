import unittest

from harness.hybrid_skills import HybridSkillExecutor, _SkillContext


class _FakeGame:
    def __init__(self, obs):
        self.obs = obs
        self.calls = []
        self.waits = 0

    async def execute(self, call, args):
        tool = call['function']['name']
        self.calls.append((tool, args))
        if tool == 'observe':
            return {'status': 'succeeded', 'data': {'result': self.obs}}
        if tool == 'use_item':
            self.obs['food'] = min(20, int(self.obs.get('food', 14)) + 6)
            return {'status': 'succeeded', 'data': {'result': self.obs}}
        if tool == 'dig_tunnel':
            self.obs['position'] = {**self.obs['position'], 'x': self.obs['position']['x'] + 5}
            return {'status': 'succeeded', 'data': {'result': self.obs}}
        return {'status': 'succeeded', 'data': {'result': self.obs}}

    async def wait_action(self, _sec):
        self.waits += 1
        if float(self.obs.get('food', 0)) >= 18.0:
            self.obs['health'] = min(20.0, float(self.obs.get('health', 6.0)) + 2.5)


class SurvivalAndUnstickTests(unittest.IsolatedAsyncioTestCase):
    async def test_low_hp_heals_when_food_available(self):
        obs = {
            'position': {'x': 0, 'y': -54, 'z': 0},
            'health': 5.0,
            'food': 15,
            'inventory': {'cooked_beef': 3},
            'nearby_entities': [],
        }
        game = _FakeGame(obs)
        ex = HybridSkillExecutor(game, None)
        ctx = _SkillContext({'id': 'c1'}, obs, obs['inventory'])
        healed = await ex._try_heal_if_low_hp(ctx, target_hp=10.0)
        self.assertTrue(healed)
        self.assertGreaterEqual(obs['health'], 10.0)
        self.assertTrue(any(t == 'use_item' for t, _ in game.calls))

    async def test_low_hp_without_food_does_not_wait_forever(self):
        obs = {
            'position': {'x': 156, 'y': -55, 'z': -59},
            'health': 2.2,
            'food': 17,
            'inventory': {},
            'nearby_entities': [],
        }
        game = _FakeGame(obs)
        ex = HybridSkillExecutor(game, None)
        ctx = _SkillContext({'id': 'c2'}, obs, {})
        healed = await ex._try_heal_if_low_hp(ctx, target_hp=10.0)
        self.assertFalse(healed)
        self.assertEqual(game.waits, 0)
        self.assertFalse(ex._has_edible_food(obs['inventory']))

    async def test_hazard_memory_steers_into_solid_rock_away_from_cave(self):
        obs = {
            'position': {'x': 0, 'y': -54, 'z': 0},
            'health': 14.0,
            'food': 20,
            'inventory': {},
            'nearby_entities': [{'type': 'hostile', 'name': 'skeleton', 'position': {'x': 8, 'y': -54, 'z': 0}}],
        }
        game = _FakeGame(obs)
        ex = HybridSkillExecutor(game, None)
        ctx = _SkillContext({'id': 'c3'}, obs, {})
        ex._record_hostile_zones(ctx)
        # Clear live entities to simulate boxed-in state where mob is no longer visible
        obs['nearby_entities'] = []

        # East is open cave (air), West is solid deepslate, North/South are air
        async def fake_inspect(pt):
            x, y, z = pt
            if x == -1:
                return 'deepslate'
            return 'air'

        heading, is_solid = await ex._choose_safe_heading_away_from_hazards(
            ctx, ['north', 'south', 'east', 'west'], inspect_fn=fake_inspect
        )
        self.assertEqual(heading, 'west')
        self.assertTrue(is_solid)

    async def test_intentional_night_wait_is_exempt_from_deadlock(self):
        obs = {'position': {'x': 0, 'y': 64, 'z': 0}, 'is_day': False, 'time_of_day': 15000}
        ex = HybridSkillExecutor(_FakeGame(obs), None)
        self.assertTrue(ex._is_intentional_night_wait(obs, 'skill_safe_camp'))
        self.assertFalse(ex._is_intentional_night_wait(obs, 'skill_mine_diamond_boots'))
        obs_under = {'position': {'x': 0, 'y': -54, 'z': 0}, 'is_day': False, 'time_of_day': 15000}
        self.assertFalse(ex._is_intentional_night_wait(obs_under, 'skill_safe_camp'))

    async def test_deadlock_triggers_unstick_after_4_zero_progress_failures(self):
        obs = {
            'dimension': 'overworld',
            'position': {'x': 10, 'y': -54, 'z': 10},
            'health': 14.0,
            'food': 20,
            'is_day': True,
            'inventory': {},
            'nearby_entities': [],
        }
        game = _FakeGame(obs)
        ex = HybridSkillExecutor(game, None)

        async def always_fail(_ctx, _args):
            return False, {'reason': 'hostile_or_low_health'}

        ex._run_mine_diamond_boots = always_fail
        unstick_calls = []

        async def fake_unstick(ctx, *, hard=False):
            unstick_calls.append(hard)
            return {'mode': 'underground_unstick', 'hard': hard}

        ex._force_unstick_relocate = fake_unstick
        for i in range(4):
            res = await ex._execute_skill({'id': f's{i}'}, 'skill_mine_diamond_boots', {})
            self.assertEqual(res['status'], 'failed')
        self.assertEqual(unstick_calls, [False])
        self.assertTrue(ex._allow_low_hp_once)
