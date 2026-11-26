from collections import Counter
import json
import tempfile
import unittest
from pathlib import Path

from scripts.experiments.tick_interrupt.survival_food import (
    ANIMAL_KILL_REWARD, DECISION_TICKS_V4, OBJECTIVE_HOSTILE_REWARD, PROTOCOL_V2, PROTOCOL_V3, PROTOCOL_V4,
    finalize_window, make_cases, score_outcome, summarize_outcomes, with_objective_hostile_reward,
)
from scripts.experiments.tick_interrupt.retrain_data import version_fields


from scripts.experiments.tick_interrupt.replay_buffer import (
    build_sil_samples, is_sil_success, load_critic_window,
)
from scripts.experiments.tick_interrupt.retrain_selection import score
from scripts.experiments.tick_interrupt.survival_critic import fixed_episode
from scripts.experiments.tick_interrupt.training_reward import VARIANT, stamp_variant, verify_reward_trace


class SurvivalFoodTest(unittest.TestCase):
    def test_kill_credit_is_independent_of_survival_and_handoff(self):
        for dead, base in [(False, 1), (True, -1)]:
            self.assertEqual(score_outcome('survive', [], dead, {})['reward'], base)
            killed = {'minecraft:killed': {'minecraft:creeper': 1}}
            self.assertEqual(score_outcome('survive', [], dead, killed)['reward'], base + 1)
        self.assertEqual(score_outcome('survive', [], False,
                         {'minecraft:custom': {'minecraft:mob_kills': 1}})['hostile_kills'], 0)

    def test_hunt_requires_matching_food_kill_and_survival(self):
        stats = {'minecraft:killed': {'minecraft:pig': 1, 'minecraft:zombie': 1},
                 'minecraft:picked_up': {'minecraft:beef': 2}}
        self.assertEqual(score_outcome('hunt_animal', ['pig'], False, stats)['reward'], 2)
        stats['minecraft:picked_up']['minecraft:porkchop'] = 2
        result = score_outcome('hunt_animal', ['pig'], False, stats)
        self.assertEqual((result['reward'], result['meat_picked'], result['food_success']), (3, 2, True))
        self.assertFalse(score_outcome('hunt_animal', ['pig'], True, stats)['food_success'])
        del stats['minecraft:killed']['minecraft:pig']
        self.assertFalse(score_outcome('hunt_animal', ['pig'], False, stats)['food_success'])

    def test_objective_reward_only_credits_assigned_hostile_kills(self):
        stats = {'minecraft:killed': {'minecraft:zombie': 2, 'minecraft:creeper': 1}}
        settings = dict(protocol=PROTOCOL_V3, abandoned_loot=False, objective_hostile_reward=True,
                        target_loot_final={'player_killed_targets': 0})
        self.assertEqual(score_outcome('survive', [], False, stats, **settings)['reward'], 1.)
        self.assertEqual(score_outcome('kill_hostile', ['zombie'], False, stats, **settings)['reward'], 1.)
        old = score_outcome('kill_hostile', ['zombie'], False, stats, **settings)
        settings['objective_hostile_reward'] = OBJECTIVE_HOSTILE_REWARD
        unfinished = score_outcome('kill_hostile', ['zombie'], False, stats, **settings)
        self.assertEqual((unfinished['survival_reward'], unfinished['unfinished_hostile_penalty'], unfinished['reward']),
                         (1., -1., 0.))
        self.assertEqual(with_objective_hostile_reward(old, 'kill_hostile'), unfinished)
        self.assertEqual(with_objective_hostile_reward(unfinished, 'kill_hostile'), unfinished)
        settings['target_loot_final']['player_killed_targets'] = 1
        killed = score_outcome('kill_hostile', ['zombie'], False, stats, **settings)
        self.assertEqual((killed['reward'], killed['hostile_kills']), (2., 3))
        with self.assertRaisesRegex(ValueError, 'requires target kill attribution'):
            score_outcome('kill_hostile', ['zombie'], False, stats, objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD)

    def test_matched_loadouts_and_distinct_heldout_sites(self):
        sites = [dict(id=f'{split}-{kind}-{i}', split=split, kind=kind, feature=kind,
                      player='0 0 0', mobs=['2 0 0', '4 0 0'])
                 for split in ('train', 'eval') for kind in ('surface','cave','structure') for i in range(6)]
        splits = {s:make_cases(sites,s) for s in ('train','validation','test')}
        for cases in splits.values():
            self.assertEqual(len(cases), 16)
            for seed in {c['seed'] for c in cases}:
                matched = [c for c in cases if c['seed'] == seed]
                self.assertEqual({(bool(c['loadout']['swords']), c['loadout']['armored']) for c in matched},
                                 {(False,False),(True,False),(False,True),(True,True)})
                self.assertEqual(len({(c['site'],tuple(c['mob_types'])) for c in matched}), 1)
        for a,b in [('train','validation'),('train','test'),('test','validation')]:
            self.assertFalse({r['site'] for r in splits[a]} & {r['site'] for r in splits[b]})

    def test_v3_armed_assignment_and_equal_weight_for_unequal_objective_sizes(self):
        sites = [dict(id=f'{split}-{kind}-{i}', split=split, kind=kind, feature=kind,
                      player=f'{i} 64 0', mobs=['2 64 0', '4 64 0'])
                 for split in ('train', 'eval') for kind in ('surface','cave','structure') for i in range(12)]
        cases = make_cases(sites,'validation',protocol=PROTOCOL_V3)
        old = make_cases(sites,'validation',protocol=PROTOCOL_V2)
        self.assertEqual(len(old),24)
        self.assertEqual(Counter(c['objective'] for c in cases),dict(survive=6,hunt_animal=6,kill_hostile=4))
        rows = []
        assigned_kills = 0
        for c in cases:
            self.assertIn(dict(c,protocol=PROTOCOL_V2),old)
            if not c['loadout']['swords']:
                self.assertFalse(c['loadout']['armored'])
                self.assertNotEqual(c['objective'],'kill_hostile')
            kill = c['objective']=='kill_hostile' and not assigned_kills
            assigned_kills += int(kill)
            outcome = dict(survived=True, food_success=False, hostile_kills=int(kill), animal_kills=0, meat_picked=0,
                           abandoned_target_loot_handoffs=0, abandoned_target_loot_penalty=0,
                           target_meat_picked=0, assigned_hostile_success=kill, reward=1. + int(kill))
            rows.append(dict(c,ticks=1,reward=outcome['reward'],survival_food_outcome=outcome))
        result = summarize_outcomes(rows)
        self.assertEqual(set(result['by_equipment']), {'sword_armored','sword_unarmored','empty_unarmored'})
        self.assertEqual(score(result)[:2], (1., (1.+1/4+0.)/3))
        self.assertEqual(result['objective_success']['kill_hostile']['successes'], 1)

    def test_native_results_reach_ppo_trace_once(self):
        with tempfile.TemporaryDirectory() as path:
            game = Path(path)
            trace = game/'trajectory.jsonl'
            trace.write_text(''.join(json.dumps(dict(tick=i, reward=99))+'\n' for i in range(2)))
            stats = dict(ticks=2,dead=False)
            case = dict(objective='survive',requested_types=[], loadout=dict(swords=[],armored=False))
            opening = dict(survival_food=dict(armor=[None]*4),equipment=dict(best_sword=None))
            finalize_window(game,stats,case,{'minecraft:killed':{'minecraft:creeper':1}},opening)
            frames = list(map(json.loads,trace.read_text().splitlines()))
            self.assertEqual([r['reward'] for r in frames], [0,2])
            self.assertEqual(stats['reward'], 2)
            receipts = [dict(case,ticks=2,mob_types=['creeper'],reward=stats['reward'],survival_food_outcome=stats['survival_food_outcome']),
                        dict(case,ticks=0,mob_types=['creeper'])]
            groups = summarize_outcomes(receipts)
            self.assertEqual((groups['scheduled'],groups['accepted'],groups['creeper_survived']), (2,1,1))
            self.assertEqual(groups['by_equipment']['empty_unarmored']['hostile_kills'],1)
            with self.assertRaisesRegex(ValueError, 'Mixed hostile reward modes'):
                summarize_outcomes([receipts[0], dict(receipts[1], objective_hostile_reward=True)])
            with self.assertRaisesRegex(ValueError, 'Receipt reward disagrees'):
                summarize_outcomes([dict(receipts[0], reward=1.)])

    def test_unpicked_target_loot_is_charged_at_the_end_of_control(self):
        opening = dict(survival_food=dict(armor=[None]*4, item_drops=[], target_picked={}),
                       equipment=dict(best_sword=None, has_shield=False, has_bow=False, arrows=0))
        case = dict(protocol=PROTOCOL_V3, objective='hunt_animal', mob_types=['chicken'],
                    requested_types=['chicken'], site='train_test',
                    loadout=dict(swords=[], armored=False))
        dropped = dict(target_deaths=1, player_killed_targets=1, dropped_units=1, player_picked_units=0,
                       dropped_by_item={'chicken':1}, player_picked_by_item={})
        collected = dict(dropped, player_picked_units=1, player_picked_by_item={'chicken':1})
        outcomes = (
            ('historical', {}, dropped, 0.0, 0, None),
            ('active_handoff', {'handoff':{'target_loot_at_handoff':dropped}}, dropped, -0.25, 1, None),
            ('timeout', {'target_loot_at_timeout':dropped}, dropped, -0.25, 0, 1),
            ('completed_timeout', {'target_loot_at_timeout':collected}, collected, 1.0, 0, 0),
        )
        for variant in (None, VARIANT):
            for label, pending, final, reward, handoff_count, timeout_count in outcomes:
                with self.subTest(label=label, variant=variant), tempfile.TemporaryDirectory() as path:
                    directory = Path(path)
                    game = directory/'attempt-1/game'
                    game.mkdir(parents=True)
                    trace = game/'trajectory.jsonl'
                    action = '<交回>' if pending.get('handoff') else '<nop>'
                    trace.write_text(json.dumps(dict(tick=0, reward=0., forced=False,
                        dispatch='handoff' if pending.get('handoff') else 'nop', action=action,
                        observation=opening, history=['<nop>']*10))+'\n')
                    vanilla = {'minecraft:killed':{'minecraft:chicken':1}}
                    if final['player_picked_units']:
                        vanilla['minecraft:picked_up'] = {'minecraft:chicken':1}
                    (game.parent/'vanilla-stats.json').write_text(json.dumps({'stats':vanilla}))
                    stats = dict(dict(ticks=1, observed_ticks=600, dead=False, handoff=None,
                        trace=str(trace.relative_to(directory)), target_loot_final=final), **pending)
                    finalize_window(game, stats, case | stamp_variant(variant), vanilla, opening)
                    outcome = stats['survival_food_outcome']
                    expected = reward + (variant is None)
                    frame = json.loads(trace.read_text())
                    self.assertEqual(outcome['abandoned_target_loot_handoffs'], handoff_count)
                    self.assertEqual(outcome.get('abandoned_target_loot_timeouts'), timeout_count)
                    self.assertEqual(frame['reward'], expected)
                    row = case | stats
                    if variant is not None:
                        verify_reward_trace(row, frame, 0, variant)
                    receipt = directory/'receipt.json'
                    receipt.write_text(json.dumps(row))
                    archived, error = fixed_episode(directory, receipt, PROTOCOL_V3)
                    self.assertIsNone(error)
                    self.assertEqual(archived['labels']['reward'], expected)

    def test_v4_protocol_and_monotonic_hunt_rewards(self):
        sites = [dict(id=f'{split}-{kind}-{i}', split=split, kind=kind, feature=kind,
                      player=f'{i} 64 0', mobs=['2 64 0', '4 64 0'])
                 for split in ('train', 'eval') for kind in ('surface', 'cave', 'structure') for i in range(12)]
        cases = make_cases(sites, 'validation', protocol=PROTOCOL_V4)
        self.assertEqual(len(cases), 16)
        self.assertTrue(all(c['decision_ticks'] == DECISION_TICKS_V4 for c in cases))
        self.assertEqual(version_fields(PROTOCOL_V4)['decision_ticks'], DECISION_TICKS_V4)

        # Pure hunt monotonic ladder: die (-1) < nothing (0) < kill without pickup (+0.25) < kill + pickup (+1.5)
        none_loot = dict(target_deaths=0, player_killed_targets=0, dropped_units=0, player_picked_units=0,
                         dropped_by_item={}, player_picked_by_item={})
        dropped = dict(target_deaths=1, player_killed_targets=1, dropped_units=1, player_picked_units=0,
                       dropped_by_item={'chicken': 1}, player_picked_by_item={})
        collected = dict(dropped, player_picked_units=1, player_picked_by_item={'chicken': 1})
        common = dict(protocol=PROTOCOL_V4, reward_variant=VARIANT, mob_types=['chicken'],
                      objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD)
        r_die = score_outcome('hunt_animal', ['chicken'], True, {}, abandoned_loot=False, target_loot_final=none_loot, **common)['reward']
        r_idle = score_outcome('hunt_animal', ['chicken'], False, {}, abandoned_loot=False, target_loot_final=none_loot, **common)['reward']
        r_kill_only = score_outcome('hunt_animal', ['chicken'], False, {'minecraft:killed': {'minecraft:chicken': 1}},
                                    abandoned_loot=True, target_loot_final=dropped, **common)['reward']
        r_full = score_outcome('hunt_animal', ['chicken'], False,
                               {'minecraft:killed': {'minecraft:chicken': 1}, 'minecraft:picked_up': {'minecraft:chicken': 1}},
                               abandoned_loot=False, target_loot_final=collected, **common)['reward']
        self.assertEqual((r_die, r_idle, r_kill_only, r_full), (-1.0, 0.0, ANIMAL_KILL_REWARD - 0.25, ANIMAL_KILL_REWARD + 1.0))
        self.assertLess(r_die, r_idle)
        self.assertLess(r_idle, r_kill_only)
        self.assertLess(r_kill_only, r_full)

        # Mixed hunt monotonic ladder: die (-1) < survive only (+1.0) < kill without pickup (+1.25) < kill + pickup (+2.5)
        mixed = dict(common, mob_types=['chicken', 'zombie'])
        m_idle = score_outcome('hunt_animal', ['chicken'], False, {}, abandoned_loot=False, target_loot_final=none_loot, **mixed)['reward']
        m_kill_only = score_outcome('hunt_animal', ['chicken'], False, {'minecraft:killed': {'minecraft:chicken': 1}},
                                    abandoned_loot=True, target_loot_final=dropped, **mixed)['reward']
        m_full = score_outcome('hunt_animal', ['chicken'], False,
                               {'minecraft:killed': {'minecraft:chicken': 1}, 'minecraft:picked_up': {'minecraft:chicken': 1}},
                               abandoned_loot=False, target_loot_final=collected, **mixed)['reward']
        self.assertEqual((m_idle, m_kill_only, m_full), (1.0, 1.0 + ANIMAL_KILL_REWARD - 0.25, 1.0 + ANIMAL_KILL_REWARD + 1.0))

        # Round-trip finalize_window -> verify_reward_trace -> fixed_episode for PROTOCOL_V4
        opening = dict(survival_food=dict(armor=[None]*4, item_drops=[], target_picked={}),
                       equipment=dict(best_sword=None, has_shield=False, has_bow=False, arrows=0),
                       melee_state=dict(ticks_since_attack=20, cooldown_ticks=5, ready=True))
        case = dict(protocol=PROTOCOL_V4, objective='hunt_animal', mob_types=['chicken'],
                    requested_types=['chicken'], site='train_test', decision_ticks=DECISION_TICKS_V4,
                    loadout=dict(swords=[], armored=False), objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD,
                    **stamp_variant(VARIANT))
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            game = directory / 'attempt-1/game'
            game.mkdir(parents=True)
            trace = game / 'trajectory.jsonl'
            trace.write_text(json.dumps(dict(tick=0, reward=0., forced=False, dispatch='handoff', action='<交回>',
                observation=opening, history=['<nop>']*10)) + '\n')
            vanilla = {'minecraft:killed': {'minecraft:chicken': 1}}
            (game.parent / 'vanilla-stats.json').write_text(json.dumps({'stats': vanilla}))
            stats = dict(ticks=1, observed_ticks=600, dead=False, handoff={'target_loot_at_handoff': dropped},
                         trace=str(trace.relative_to(directory)), target_loot_final=dropped)
            finalize_window(game, stats, case, vanilla, opening)
            frame = json.loads(trace.read_text())
            self.assertEqual(frame['reward'], 0.25)
            self.assertEqual(frame['reward_components']['animal_kill_reward'], 0.5)
            row = case | stats
            verify_reward_trace(row, frame, 0, VARIANT)
            receipt = directory / 'receipt.json'
            receipt.write_text(json.dumps(row))
            archived, error = fixed_episode(directory, receipt, PROTOCOL_V4)
            self.assertIsNone(error)
            self.assertEqual(archived['labels']['reward'], 0.25)


class ReplayBufferTest(unittest.TestCase):
    def _write_episode(self, root, round_id, idx, *, objective, outcome, dead=False, frames=None, bootstrap=0.0):
        ep_dir = root / f'train-{round_id}-{idx:02d}'
        game = ep_dir / 'attempt-1/game'
        game.mkdir(parents=True)
        trace = game / 'trajectory.jsonl'
        if frames is None:
            frames = [dict(ids=[1, 2, 3], slots=[1, 0], a=0, lp=-0.5, v=0.1, reward=0.0, forced=False)]
        trace.write_text(''.join(json.dumps(f) + '\n' for f in frames))
        receipt = dict(
            objective=objective,
            ticks=len(frames),
            dead=dead,
            bootstrap=bootstrap,
            trace=str(trace.relative_to(root)),
            survival_food_outcome=outcome,
        )
        (ep_dir / 'receipt.json').write_text(json.dumps(receipt))

    def test_is_sil_success_per_objective(self):
        self.assertTrue(is_sil_success(dict(
            ticks=5, dead=False, objective='hunt_animal', survival_food_outcome=dict(food_success=True, survived=True))))
        self.assertFalse(is_sil_success(dict(
            ticks=5, dead=False, objective='hunt_animal', survival_food_outcome=dict(food_success=False, survived=True))))
        self.assertTrue(is_sil_success(dict(
            ticks=5, dead=False, objective='kill_hostile',
            survival_food_outcome=dict(assigned_hostile_success=True, survived=True))))
        self.assertFalse(is_sil_success(dict(
            ticks=5, dead=False, objective='kill_hostile',
            survival_food_outcome=dict(assigned_hostile_success=True, survived=False))))
        self.assertTrue(is_sil_success(dict(
            ticks=5, dead=False, objective='survive', survival_food_outcome=dict(survived=True))))
        self.assertFalse(is_sil_success(dict(
            ticks=5, dead=True, objective='survive', survival_food_outcome=dict(survived=True))))
        self.assertFalse(is_sil_success(dict(
            ticks=0, dead=False, objective='survive', survival_food_outcome=dict(survived=True))))

    def test_load_critic_window_bounds_and_forced_null_v(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for r in range(1, 6):
                self._write_episode(
                    root, r, 0, objective='survive', outcome=dict(survived=True), bootstrap=float(r),
                    frames=[
                        dict(ids=[r, 1], slots=[1, 0], a=0, lp=-0.2, v=None, reward=0.0, forced=True),
                        dict(ids=[r, 2], slots=[1, 0], a=1, lp=-0.3, v=0.5, reward=1.0, forced=False),
                    ],
                )
            # Zero-tick receipt in round 3 should be skipped.
            self._write_episode(root, 3, 1, objective='survive', outcome=dict(survived=False), frames=[])
            self.assertEqual(load_critic_window(root, 1, 4), [])
            self.assertEqual(load_critic_window(root, 5, 1), [])
            rollouts = load_critic_window(root, current_round=5, window=4)
            self.assertEqual([ep[0][0]['ids'][0] for ep in rollouts], [2, 3, 4])
            self.assertEqual([ep[1] for ep in rollouts], [2.0, 3.0, 4.0])
            self.assertEqual(rollouts[0][0][0]['v'], 0.0)

    def test_build_sil_samples_stratified_weighting_recency_and_caps(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            # Round 1: old hunt_animal success (should be evicted when cap=2 and rounds 2,3 also succeed)
            self._write_episode(
                root, 1, 0, objective='hunt_animal', outcome=dict(food_success=True, survived=True),
                frames=[dict(ids=[100], slots=[1, 0], a=0, lp=-0.1, v=0.0, reward=1.5, forced=False)],
            )
            # Round 2: short hunt_animal (2 eligible + 1 forced) and kill_hostile failure (ignored)
            self._write_episode(
                root, 2, 0, objective='hunt_animal', outcome=dict(food_success=True, survived=True),
                frames=[
                    dict(ids=[200, 1], slots=[1, 0], a=1, lp=-0.1, v=0.0, reward=0.0, forced=False),
                    dict(ids=[200, 2], slots=[1, 0], a=2, lp=-0.1, v=0.0, reward=0.0, forced=True),
                    dict(ids=[200, 3], slots=[1, 0], a=3, lp=-0.1, v=0.0, reward=1.5, forced=False),
                ],
            )
            self._write_episode(
                root, 2, 1, objective='kill_hostile', outcome=dict(assigned_hostile_success=False, survived=True),
                frames=[dict(ids=[201], slots=[1, 0], a=0, lp=-0.1, v=0.0, reward=0.0, forced=False)],
            )
            # Round 3: longer hunt_animal (6 eligible), kill_hostile success (4 eligible), survive success (20 eligible)
            self._write_episode(
                root, 3, 0, objective='hunt_animal', outcome=dict(food_success=True, survived=True),
                frames=[dict(ids=[300, i], slots=[1, 0], a=i % 4, lp=-0.1, v=0.0, reward=0.0, forced=False) for i in range(6)],
            )
            self._write_episode(
                root, 3, 1, objective='kill_hostile', outcome=dict(assigned_hostile_success=True, survived=True),
                frames=[dict(ids=[301, i], slots=[1, 0], a=i % 4, lp=-0.1, v=0.0, reward=0.0, forced=False) for i in range(4)],
            )
            self._write_episode(
                root, 3, 2, objective='survive', outcome=dict(survived=True),
                frames=[dict(ids=[302, i], slots=[1, 0], a=0, lp=-0.1, v=0.0, reward=0.0, forced=False) for i in range(20)],
            )

            samples, summary = build_sil_samples(
                root, current_round=3, max_per_objective=2, max_survive=1, max_frames_per_objective=10, seed=19122)
            self.assertEqual(summary['hunt_animal_episodes'], 2)
            self.assertEqual(summary['hunt_animal_frames'], 8)
            self.assertEqual(summary['kill_hostile_episodes'], 1)
            self.assertEqual(summary['kill_hostile_frames'], 4)
            self.assertEqual(summary['survive_episodes'], 1)
            self.assertEqual(summary['survive_frames'], 10)

            # Old round-1 episode (ids=[100]) must be evicted by recency cap=2.
            hunt_frames = [s for s in samples if s['objective'] == 'hunt_animal']
            self.assertFalse(any(s['ids'][0] == 100 for s in hunt_frames))
            # Forced frame (ids=[200, 2]) must be excluded.
            self.assertFalse(any(s['ids'] == [200, 2] for s in hunt_frames))

            # Equal per-episode total weight within hunt_animal: ep200 (2 frames) == ep300 (6 frames) == 0.5 each.
            w_200 = sum(s['weight'] for s in hunt_frames if s['ids'][0] == 200)
            w_300 = sum(s['weight'] for s in hunt_frames if s['ids'][0] == 300)
            self.assertAlmostEqual(w_200, 0.5, places=9)
            self.assertAlmostEqual(w_300, 0.5, places=9)

            # Each active objective stratum sums to 1.0 total weight.
            for obj in ('hunt_animal', 'kill_hostile', 'survive'):
                self.assertAlmostEqual(sum(s['weight'] for s in samples if s['objective'] == obj), 1.0, places=9)


if __name__ == '__main__':
    unittest.main()
