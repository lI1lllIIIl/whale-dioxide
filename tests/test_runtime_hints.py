"""Behavioral CPU checks of hint facts, lifecycle and both adapters; not gameplay evidence."""
import copy
import itertools
import json
import subprocess
import unittest

from harness.game_progress import GameProgress, MILESTONES
from harness.game import GameClient
from harness.runner import HarnessError
from harness.runner import HarnessOptions, Mode, ModeOptions
from harness.runtime_hints import (CONTEXT_CHARS, ENTRIES, PICKS, RuntimeHints, candidates,
                                   contract, facts, settings)
from harness.task_conditions import validate_task_handoff
from training.fragments import FragmentCollector, GameClock, TaskLifecycle
from training.config import ROOT
from training.survival_eval import FrozenRollout, evaluation_config
from tests.test_survival_fragments import GameDouble, PolicyDouble, TOOLS
from tests.test_survival_eval import FrozenPolicy


def state(inventory=None, *, durability=40, **extra):
    inventory = {} if inventory is None else inventory
    return dict(inventory=inventory, inventory_items=[dict(name=n, count=c, slot=i+9,
        **(dict(durability=[durability, 250]) if n.endswith('_pickaxe') and durability is not None else {}))
        for i, (n, c) in enumerate(inventory.items()) if c], equipment={}, offhand_item=None,
        dimension='overworld', health=20, food=20, time_of_day=6000,
        position=dict(x=0, y=64, z=0), nearby_blocks=dict(names=['stone', 'oak_log']), **extra)


def envelope(observation, progress=None):
    return [dict(role='user', content=json.dumps(dict(kind='observation', state=observation,
                                                     global_progress=progress or {})))]


def observation_message(messages):
    return next(value for message in reversed(messages) if message['role'] == 'user'
                and (value := json.loads(message['content'])).get('kind') == 'observation' and 'state' in value)


def assignment(ids=None):
    value = copy.deepcopy(PolicyDouble(Mode.THINKING, GameDouble()).contract)
    if ids is not None: value['hint_ids'] = ids
    return value


class HintFactsTests(unittest.TestCase):
    def test_empty_start_pickaxe_and_higher_tools_select_different_capabilities(self):
        cases = [({}, 'wood'), ({'wooden_pickaxe': 1}, 'stone'), ({'stone_pickaxe': 1}, 'iron'),
                 ({'iron_pickaxe': 1}, 'portal'), ({'diamond_pickaxe': 1}, 'portal'),
                 ({'iron_ingot': 3, 'stick': 2}, 'iron'), ({'diamond': 3, 'stick': 2}, 'repair'),
                 ({'stone_pickaxe': 1, 'diamond': 3, 'stick': 2}, 'repair'),
                 ({'copper_pickaxe': 1}, 'iron'), ({'copper_ingot': 3, 'stick': 2}, 'copper'),
                 ({'raw_copper': 3, 'furnace': 1}, 'copper'),
                 ({'cobblestone': 3, 'stick': 2}, 'stone')]
        for inventory, first in cases:
            with self.subTest(inventory=inventory):
                offered = candidates(facts(state(inventory)))
                self.assertEqual(offered[0], first)
                self.assertLessEqual(len(offered), 3)
                if first != 'wood': self.assertNotIn('wood', offered)
        self.assertIn('stone', candidates(facts(state({'diamond_pickaxe': 1}))))

    def test_copper_has_stone_harvesting_capability_and_known_materials_skip_bootstrap(self):
        basis = facts(state({'copper_pickaxe': 1}))
        self.assertTrue(basis['pick_available'])
        self.assertEqual(basis['pick_tier'], PICKS['stone_pickaxe'])
        self.assertLess(basis['pick_tier'], PICKS['iron_pickaxe'])
        offered = candidates(basis)
        self.assertIn('iron', offered)
        self.assertIn('stone', offered)
        self.assertNotIn('wood', offered)
        self.assertNotIn('portal', offered)
        unknown = facts(state({'copper_pickaxe': 1}, durability=None))
        self.assertIsNone(unknown['pick_available'])
        self.assertEqual(unknown['possible_pick_tier'], PICKS['stone_pickaxe'])
        self.assertNotIn('wood', candidates(unknown))
        self.assertEqual(candidates(facts(state({'copper_pickaxe': 1}, durability=0)))[0], 'repair')
        self.assertNotIn('copper', candidates(facts(state({'iron_pickaxe': 1, 'copper_ingot': 9}))))

    def test_target_recipes_and_harvesting_match_1_21_11_registry(self):
        self.assertEqual(contract()['minecraft_version'], '1.21.11')
        script = r'''
const assert = require('node:assert/strict');
const fs = require('node:fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const d = require('minecraft-data')(input.version);
assert.equal(d.version.minecraftVersion, input.version);
for (const [name, tier] of Object.entries(input.picks)) {
  const id = d.itemsByName[name].id;
  assert.equal(Boolean(d.blocksByName.iron_ore.harvestTools[id]), tier >= 2, name + ' iron');
  assert.equal(Boolean(d.blocksByName.obsidian.harvestTools[id]), tier >= 4, name + ' obsidian');
}
for (const [output, [count, ingredients]] of Object.entries(input.recipes)) {
  const matches = d.recipes[d.itemsByName[output].id].some(recipe => {
    if (recipe.result.count !== count) return false;
    const ids = recipe.inShape ? recipe.inShape.flat() : recipe.ingredients;
    const actual = {};
    for (const id of ids.filter(id => id != null)) {
      const name = d.items[id].name;
      actual[name] = (actual[name] || 0) + 1;
    }
    return Object.keys(actual).length === Object.keys(ingredients).length &&
      Object.entries(ingredients).every(([name, amount]) => actual[name] === amount);
  });
  assert.ok(matches, output + ' recipe');
}
'''
        recipes = dict(oak_planks=[4, dict(oak_log=1)], stick=[4, dict(oak_planks=2)],
            crafting_table=[1, dict(oak_planks=4)], wooden_pickaxe=[1, dict(oak_planks=3, stick=2)],
            stone_pickaxe=[1, dict(cobblestone=3, stick=2)], copper_pickaxe=[1, dict(copper_ingot=3, stick=2)],
            iron_pickaxe=[1, dict(iron_ingot=3, stick=2)], furnace=[1, dict(cobblestone=8)],
            bucket=[1, dict(iron_ingot=3)], shield=[1, dict(iron_ingot=1, oak_planks=6)],
            flint_and_steel=[1, dict(iron_ingot=1, flint=1)], blaze_powder=[2, dict(blaze_rod=1)],
            ender_eye=[1, dict(ender_pearl=1, blaze_powder=1)], bread=[1, dict(wheat=3)],
            white_bed=[1, dict(white_wool=3, oak_planks=3)])
        result = subprocess.run(['node', '-e', script], cwd=ROOT, text=True, capture_output=True,
            input=json.dumps(dict(version=contract()['minecraft_version'], picks=PICKS, recipes=recipes)), timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_gold_is_not_an_iron_ore_harvesting_tool(self):
        self.assertEqual(candidates(facts(state({'golden_pickaxe': 1})))[0], 'stone')

    def test_missing_observation_and_durability_remain_unknown(self):
        unknown = facts({})
        self.assertIsNone(unknown['inventory'])
        self.assertIsNone(unknown['pick_available'])
        self.assertIsNone(unknown['completed_advancements'])
        self.assertIsNone(unknown['observed_blocks'])
        self.assertEqual(candidates(unknown)[0], 'observe')
        possible = facts(state({'wooden_pickaxe': 1}, durability=None))
        self.assertIsNone(possible['pick_available'])
        self.assertEqual(possible['pick_tier'], 0)
        self.assertEqual(candidates(possible)[0], 'stone')
        broken = facts(state({'wooden_pickaxe': 1}, durability=0))
        self.assertFalse(broken['pick_available'])
        self.assertEqual(candidates(broken)[0], 'repair')
        worn = facts(state({'iron_pickaxe': 1}, durability=2))
        self.assertEqual(candidates(worn)[0], 'repair')

    def test_historical_advancement_is_not_present_capability(self):
        tracker = GameProgress()
        mine_stone = dict(id='minecraft:story/mine_stone', status='completed', completed_at=0)
        progress = tracker.update(dict(alive=True, dimension='overworld'), {}, [], [mine_stone], baseline=True)
        self.assertEqual(progress['reward'], 0)
        self.assertIn('cobblestone', progress['completed'])
        self.assertIn(mine_stone['id'], progress['actual_progress']['completed_advancements'])
        basis = facts(state(), progress)
        self.assertFalse(basis['pick_available'])
        self.assertEqual(candidates(basis)[0], 'repair')
        # Delayed/not-ready reads preserve observed history and report their readiness separately.
        tracker = GameProgress.restore(json.loads(json.dumps(tracker.snapshot())))
        progress = tracker.update({}, {}, [], [], advancements_ready=False)
        self.assertFalse(progress['actual_progress']['ready'])
        self.assertEqual(progress['actual_progress']['completed_advancements'], [mine_stone['id']])
        fresh = GameProgress().update({}, {}, [], [], advancements_ready=False)
        self.assertIsNone(fresh['actual_progress']['completed_advancements'])

    def test_dimensions_resources_hunger_and_recovery_affect_candidates(self):
        for dimension, first in (('the_nether', 'blaze'), ('the_end', 'end')):
            observed = state({'diamond_pickaxe': 1}); observed['dimension'] = dimension
            self.assertEqual(candidates(facts(observed))[0], first)
        observed = state({'iron_pickaxe': 1}); observed['food'] = 5
        self.assertEqual(candidates(facts(observed))[0], 'supplies')
        self.assertEqual(candidates(facts(state({'ender_eye': 2})))[0], 'stronghold')
        self.assertEqual(candidates(facts(state({'blaze_rod': 6})))[0], 'pearls')
        self.assertEqual(candidates(facts(state()), reason='death')[0], 'recovery')
        self.assertEqual(candidates(facts(state()), reason='blocked')[0], 'explore')
        self.assertEqual(candidates(facts(state()), reason='task_stagnation')[0], 'explore')

    def test_strict_optional_selection_and_configuration(self):
        validate_task_handoff(assignment(['stone', 'repair']))
        validate_task_handoff(assignment([]))
        self.assertEqual(validate_task_handoff(dict(assignment(), hint_ids=None))['hint_ids'], [])
        for ids in ('stone', ['unknown'], ['stone', 'stone'], list(ENTRIES)[:4], [1]):
            value = assignment(); value['hint_ids'] = ids
            with self.subTest(ids=ids), self.assertRaises(ValueError): validate_task_handoff(value)
        value = assignment(); value['stage'] = 'stone'
        with self.assertRaises(ValueError): validate_task_handoff(value)
        for config in ({'enabled': 1}, {'max_candidates': 4}, {'stagnation_decisions': True}, {'foo': 1}):
            with self.assertRaises(ValueError): settings(config)


class HintLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def tasks(self, config=None):
        self.audit = []
        return TaskLifecycle(GameClock(clock=lambda: 0), runtime_hints=config,
                             log=lambda kind, data: self.audit.append((kind, copy.deepcopy(data))))

    async def start(self, tasks, observation, ids):
        await tasks.context(envelope(observation), Mode.THINKING)
        tasks.transition({'from': 'thinking', 'to': 'task', 'payload': json.dumps(assignment(ids))})

    async def test_model_can_select_unoffered_hint_and_task_keeps_only_it(self):
        tasks = self.tasks(); observed = state({'wooden_pickaxe': 1})
        context = observation_message(await tasks.context(envelope(observed), Mode.THINKING))['runtime_hints']
        self.assertIn('stone', context['candidate_ids'])
        self.assertNotIn('shelter', context['candidate_ids'])
        self.assertIn('shelter', context['directory'])
        tasks.transition({'from': 'thinking', 'to': 'task', 'payload': json.dumps(assignment(['shelter']))})
        for inventory in ({'wooden_pickaxe': 1}, {'iron_pickaxe': 1}):
            context = observation_message(await tasks.context(envelope(state(inventory)), Mode.TASK))['runtime_hints']
            self.assertEqual([e['id'] for e in context['entries']], ['shelter'])
            self.assertNotIn('directory', context)
        self.assertEqual(tasks.current['runtime_hints']['selected_ids'], ['shelter'])
        selected = next(d for k, d in self.audit if k == 'runtime_hint_selection')
        self.assertEqual(selected['selection_basis']['inventory'], {'wooden_pickaxe': 1})
        self.assertEqual(selected['library_sha256'], contract()['library_sha256'])
        shown = [d for k, d in self.audit if k == 'runtime_hint_context'][-1]
        self.assertEqual(shown['entry_versions'], {'shelter': ENTRIES['shelter']['version']})

    async def test_missing_facts_never_satisfy_success_and_history_does_not_supply_tools(self):
        tasks = self.tasks()
        value = assignment(['stone']); value['success_conditions'] = [dict(kind='item', item='cobblestone', count=1)]
        tasks.transition({'from': 'thinking', 'to': 'task', 'payload': json.dumps(value)})
        await tasks.observe({})
        self.assertEqual(tasks.current['condition_assessment']['state'], 'unknown')

    async def test_omitted_selection_uses_first_candidate_and_explicit_empty_selects_none(self):
        for ids, expected in ((None, ['stone']), ([], [])):
            tasks = self.tasks()
            await self.start(tasks, state({'wooden_pickaxe': 1}), ids)
            shown = observation_message(await tasks.context(envelope(state({'wooden_pickaxe': 1})), Mode.TASK))
            self.assertEqual(shown['runtime_hints']['selected_ids'], expected)
            self.assertEqual([entry['id'] for entry in shown['runtime_hints']['entries']], expected)

    async def test_tool_loss_replans_but_missing_observation_and_normal_progress_do_not(self):
        tasks = self.tasks(); original = state({'wooden_pickaxe': 1})
        await self.start(tasks, original, ['stone'])
        await tasks.observe(original)
        tasks.current['decisions'] += 1
        await tasks.observe(state({'wooden_pickaxe': 1, 'cobblestone': 1}))
        self.assertIsNone(tasks.hints.invalidated)
        await tasks.observe({})
        self.assertIsNone(tasks.hints.invalidated)
        await tasks.observe(state())
        self.assertEqual(tasks.hints.invalidated, 'task_prerequisite_changed')

    async def test_stagnation_counts_accepted_decisions_and_return_uses_compact_error(self):
        tasks = self.tasks(dict(stagnation_decisions=3)); original = state({'wooden_pickaxe': 1})
        await self.start(tasks, original, ['stone'])
        await tasks.observe(original)
        for _ in range(20): await tasks.observe(original)
        self.assertIsNone(tasks.hints.invalidated)
        for i in range(1, 4):
            tasks.current['decisions'] = i
            await tasks.observe(original)
        self.assertEqual(tasks.hints.invalidated, 'task_stagnation')
        tasks.record(dict(status='failed', error=dict(code='no_candidates', details='RAW_DO_NOT_COPY')))
        tasks.finish('returned', 'model_handoff', normal_return=True)
        context = observation_message(await tasks.context(envelope(original), Mode.THINKING))['runtime_hints']
        self.assertEqual(context['candidate_ids'][0], 'explore')
        self.assertEqual(context['last_task']['last_error'], 'no_candidates')
        self.assertNotIn('RAW_DO_NOT_COPY', json.dumps(context))

    async def test_death_reselects_and_snapshot_keeps_selection(self):
        tasks = self.tasks(); await self.start(tasks, state({'stone_pickaxe': 1}), ['iron'])
        tasks.progress_events([dict(kind='death', component='base', occurred_at_unix_ms=1000)])
        await tasks.observe(state())
        self.assertEqual(tasks.current['end_kind'], 'death')
        context = observation_message(await tasks.context(envelope(state()), Mode.THINKING))['runtime_hints']
        self.assertEqual(context['candidate_ids'][0], 'recovery')
        restored = RuntimeHints()
        restored.restore(json.loads(json.dumps(tasks.hints.snapshot())))
        self.assertEqual(restored.snapshot(), tasks.hints.snapshot())

    async def test_context_is_bounded_idempotent_and_disabled_has_no_effect(self):
        tasks = self.tasks(); observed = state({'wooden_pickaxe': 1})
        await self.start(tasks, observed, ['stone'])
        once = await tasks.context(envelope(observed), Mode.TASK)
        self.assertEqual(await tasks.context(once, Mode.TASK), once)
        # Check all legal compositions, including entries chosen outside the shortlist.
        tasks.hints.render('thinking', observed, {}, tasks.current)
        for ids in itertools.combinations(ENTRIES, 3):
            tasks.hints.offered = list(ids)
            tasks.hints.active = list(ids)
            for mode in ('task', 'thinking'):
                payload = tasks.hints.render(mode, observed, {}, tasks.current)
                self.assertLessEqual(len(json.dumps(json.dumps(payload, separators=(',', ':')))) + 24, CONTEXT_CHARS)
        disabled = self.tasks(dict(enabled=False))
        messages = envelope(observed)
        self.assertEqual(await disabled.context(messages, Mode.THINKING), messages)
        await self.start(disabled, observed, ['stone'])
        await disabled.observe(observed)
        disabled.current['decisions'] = 50
        await disabled.observe(observed)
        self.assertIsNone(disabled.hints.invalidated)
        self.assertNotIn('runtime_hints', disabled.current)
        self.assertNotIn('runtime_hints', observation_message(await disabled.context(messages, Mode.TASK)))
        self.assertEqual(self.audit, [])


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_game_client_keeps_unrewarded_history_and_not_ready_is_unknown(self):
        from unittest.mock import AsyncMock
        client = object.__new__(GameClient)
        client.tracker = GameProgress()
        client._request = AsyncMock(side_effect=[dict(alive=True, dimension='overworld'),
            dict(items=[], armor={}, offhand=None, held=None)])
        client._post = AsyncMock(side_effect=[dict(events=[], last_seq=0), dict(ready=True, advancements=[
            dict(id='minecraft:story/mine_stone', status='completed', completed_at=0)])])
        progress = await client._progress()
        self.assertEqual(progress['actual_progress']['completed_advancements'], ['minecraft:story/mine_stone'])
        self.assertEqual(progress['reward'], 0)
        self.assertEqual(progress['events'], [])
        client.tracker = GameProgress()
        client._request = AsyncMock(side_effect=[{}, dict(items=[], armor={}, offhand=None, held=None)])
        client._post = AsyncMock(side_effect=[dict(events=[], last_seq=0), HarnessError('not_ready', 'No packets')])
        progress = await client._progress()
        self.assertIsNone(progress['actual_progress']['completed_advancements'])
        self.assertFalse(progress['actual_progress']['ready'])

    async def session(self, backend, *, enabled=True, stagnant=False, lose_tool=False):
        class Game(GameDouble):
            def observation(self):
                return state({**({} if lose_tool and self.gathers else {'wooden_pickaxe': 1}),
                              'cobblestone': self.gathers if not stagnant else 0})
            async def execute(self, call, args):
                result = await super().execute(call, args)
                if stagnant: self.gathers = 0; self.reward = 0
                return result
        game = Game()
        cls = FrozenPolicy if backend == 'evaluation' else PolicyDouble
        class Chooser(cls):
            def sample(self, *args, **kwargs):
                if self.mode == Mode.THINKING:
                    self.contract['hint_ids'] = ['stone'] if self.n == 0 else ['supplies']
                return super().sample(*args, **kwargs)
        policies = {mode: Chooser(mode, game, finish_after=None if stagnant or lose_tool else 2) for mode in Mode}
        config = dict(enabled=enabled, stagnation_decisions=3)
        options = HarnessOptions(modes={mode: ModeOptions(model=None, prompt=mode.value,
            tools=[] if mode == Mode.THINKING else TOOLS, execute=game.execute, observe=game.observe) for mode in Mode},
            initial_mode=Mode.THINKING, max_turns=40, progress=game.progress,
            log=lambda kind, data: game.events.append((kind, copy.deepcopy(data))),
            coordinate_binding=True, runtime_hints=config)
        clock = GameClock(clock=lambda: game.t)
        if backend == 'evaluation':
            session = FrozenRollout(options, policies, dict(task_max_decisions=4, task_max_seconds=600,
                goal='survive', max_turns=18, seed=0, episode_seconds=600, runtime_hints=config), clock=clock)
            await session.evaluate()
        else:
            session = FragmentCollector(options, policies, Mode.THINKING, 'survive', 'hints-test',
                                        decisions=2, clock=clock, task_max_decisions=4)
            await session.collect()
        return session, policies, game

    async def test_training_and_evaluation_show_same_candidates_and_model_selection(self):
        firsts = []
        for backend in ('training', 'evaluation'):
            session, policies, game = await self.session(backend)
            thinking = [observation_message(r)['runtime_hints'] for r in policies[Mode.THINKING].requests]
            task = [observation_message(r)['runtime_hints'] for r in policies[Mode.TASK].requests]
            self.assertEqual(thinking[0]['candidate_ids'][0], 'stone')
            self.assertEqual(task[0]['selected_ids'], ['stone'])
            self.assertTrue(any(r['selected_ids'] == ['supplies'] for r in task))
            self.assertTrue(all(len(r['entries']) == 1 for r in task))
            firsts.append(thinking[0])
            self.assertTrue(any(k == 'runtime_hint_selection' for k, _ in game.events))
        self.assertEqual(*firsts)

    async def test_both_paths_return_on_stagnation_or_tool_loss(self):
        for backend in ('training', 'evaluation'):
            for changes, reason in ((dict(stagnant=True), 'task_stagnation'),
                                    (dict(lose_tool=True), 'task_prerequisite_changed')):
                with self.subTest(backend=backend, reason=reason):
                    session, policies, game = await self.session(backend, **changes)
                    self.assertIn(reason, [d.get('reason') for k, d in game.events if k == 'harness_transition'])
                    returns = [observation_message(r)['runtime_hints'] for r in policies[Mode.THINKING].requests[1:]]
                    self.assertEqual(returns[0]['reason'], reason)
                    returned = next(t for t in session.tasks.records if t['end_reason'] == reason)
                    self.assertFalse(returned['normal_return'])

    async def test_disabled_paths_retain_task_return_behavior_without_hint_events(self):
        for backend in ('training', 'evaluation'):
            session, policies, game = await self.session(backend, enabled=False)
            for policy in policies.values():
                for request in policy.requests:
                    self.assertNotIn('runtime_hints', observation_message(request))
            self.assertFalse(any(k.startswith('runtime_hint_') for k, _ in game.events))
            self.assertTrue(any(k == 'harness_transition' and d['to'] == 'thinking' for k, d in game.events))
            self.assertEqual(session.options.context_reserve_chars, 0)

    def test_evaluation_inherits_training_toggle_and_library_identity(self):
        from training.survival import interface
        shared = dict(training=dict(runtime_hints=dict(enabled=False)), evaluation={},
                      roles={r: dict(policy={}) for r in ('task', 'thinking', 'interrupt')})
        evaluated = evaluation_config(shared, {r: None for r in shared['roles']})
        self.assertFalse(evaluated['runtime_hints']['enabled'])
        from tests.world_contract_fixtures import load_fresh_survival
        from training.config import ROOT
        c = load_fresh_survival(ROOT/'configs/rl/train-survival-thinking-ppo-qwen35.json')
        self.assertEqual(interface(c)['runtime_hints'], contract())
        from tests.world_contract_fixtures import load_fresh_alternating
        from training.alternating import stage_config
        shared = load_fresh_alternating(ROOT/'configs/rl/survival-alternating-9b.json',
                                        ['training.runtime_hints.enabled=false'])
        peers = {r: None for r in shared['roles']}
        self.assertFalse(evaluation_config(shared, peers)['runtime_hints']['enabled'])
        self.assertFalse(stage_config(shared, 'task', peers, 0, 0)['runtime_hints']['enabled'])


if __name__ == '__main__':
    unittest.main()
