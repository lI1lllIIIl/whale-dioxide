"""Explicit CPU game/policy/scorer fixtures; no real RM or learning acceptance."""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from harness.game_progress import GameProgress
from harness.runner import Mode, TransportError
from training.algorithms import ppo_targets
from training.survival import train_fragments
from training.task_rewards import REWARD_VERSION, budget_cost, settings
from training.thinking_segments import (NoTrainablePrefix, apply_scores, configured_scorer,
    retained_episode, score_behavior_samples, scoring_request)
from tests.test_survival_fragments import GameDouble, PolicyDouble, PPO, collector


IDENTITY_FIXTURE = dict(id='explicit-cpu-scorer-fixture', checkpoint_sha256='f'*64, frozen=True)


class ScorerFixture:
    identity = IDENTITY_FIXTURE

    def __init__(self): self.requests = []

    async def score(self, request):
        self.requests.append(copy.deepcopy(request))
        return dict(schema_version=REWARD_VERSION, episode_id=request['episode_id'], model=self.identity,
            allocations=[dict(interval_index=i, milestones=[], process=0.)
                         for i in range(len(request['thinking_decisions']))])


def config_fixture():
    return dict(role='survival-thinking', max_worlds=2, max_groups=1, optimizer={}, algorithm=PPO,
        seed=0, episode_seconds=600, progress_rewards=GameProgress().reward_config,
        task_reward_accounting=settings())


def session_fixture(game, *, invalid=False, fault=False):
    class ThinkingPolicyFixture(PolicyDouble):
        def sample(self, *args, **kwargs):
            sample = super().sample(*args, **kwargs)
            if invalid and self.n == 1:
                if invalid == 'handoff':
                    sample['message']['tool_calls'][0]['function']['arguments'] = json.dumps(dict(mode='thinking', payload='invalid fixture'))
                else:
                    sample.update(parse_error='explicit invalid-output fixture', raw='invalid fixture')
                    sample['message'] = dict(role='assistant', content='invalid fixture')
            return sample
    policies = {m:(ThinkingPolicyFixture if m == Mode.THINKING else PolicyDouble)(m, game,
        finish_after=2 if m == Mode.TASK else None) for m in Mode}
    if fault:
        async def execute(call, args):
            if game.gathers >= 3: raise TransportError('game_transport', 'explicit disconnected game fixture')
            return await GameDouble.execute(game, call, args)
        game.execute = execute
    session, policies = collector(game, mode=Mode.THINKING, limit=1, policies=policies,
        task_max_decisions=2, stop=(lambda: 'world_time_budget' if game.gathers >= 4 else None))
    return session, policies


async def collect_fixture(session):
    from training.fragments import WorldBoundary
    fragments = []
    while True:
        session.clock.resume()
        try: fragments.append(await session.collect())
        except WorldBoundary:
            session.retain_thinking_tail()
            break
    return fragments


class ThinkingSegmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_advancement_scoring_pays_exact_interval_before_gae(self):
        from training.thinking_segments import ADVANCEMENT_MODE, score_retained_episode
        config = dict(config_fixture(), thinking_reward_source=ADVANCEMENT_MODE)
        self.assertIsNone(configured_scorer(config))
        old, dragon, adventure = 'minecraft:story/root', 'minecraft:end/kill_dragon', 'minecraft:adventure/root'
        def boundary(ids):
            return dict(advancements_ready=True, completed_advancements=ids, completed_milestones=['ender_pearl'])
        steps = [dict(decision_id=str(i), accepted=True, invalid_reasons=[], boundary_progress=boundary(ids),
                      sample=dict(old_value=0.), transition={}) for i, ids in enumerate([
            [old], [old, dragon, adventure, 'minecraft:recipes/root'], [old]])]
        episode = dict(role='survival-thinking', episode_id='world', steps=steps, logical_tasks=[],
            raw_progress_events=[], final_boundary_progress=boundary([old, dragon, adventure]), terminal_for_learning=True)
        await score_retained_episode(episode, config, None, Path('/tmp'), lambda *_: None)
        self.assertEqual([s['transition']['reward'] for s in steps], [2., 0., 0.])
        self.assertEqual(episode['reward_accounting']['role_rewards'][0]['earned_advancements'], [adventure, dragon])
        self.assertEqual(ppo_targets(episode, PPO)['advantages'], [2., 0., 0.])
        episode['final_boundary_progress'] = dict(advancements_ready=False, completed_advancements=None)
        with self.assertRaisesRegex(ValueError, 'boundary 3'):
            await score_retained_episode(episode, config, None, Path('/tmp'), lambda *_: None)

    async def test_generation_time_limit_is_not_an_invalid_decision(self):
        game = GameDouble(); session, policies = session_fixture(game, invalid=True)
        sample = policies[Mode.THINKING].sample
        def timed_sample(*args, **kwargs):
            value = sample(*args, **kwargs)
            if policies[Mode.THINKING].n == 1:
                value.update(finish_reason='time_limit', engine_finish_reason='abort', eos_reached=False)
            return value
        policies[Mode.THINKING].sample = timed_sample
        await collect_fixture(session)
        episode = retained_episode(session, collection_reason='world_time_budget')
        first = episode['steps'][0]
        self.assertTrue(first['accepted'])
        self.assertEqual(first['sample']['finish_reason'], 'time_limit')
        self.assertEqual(first['invalid_reasons'], [])
        scorer = ScorerFixture(); request = scoring_request(episode, config_fixture(), scorer)
        apply_scores(episode, request, await scorer.score(request))
        self.assertEqual(first['transition']['reward'], 0.)

    async def test_zero_token_generation_limit_remains_raw_and_is_not_a_trainable_decision(self):
        game=GameDouble();session,policies=session_fixture(game,invalid=True)
        original=policies[Mode.THINKING].sample
        def sample(*args,**kwargs):
            value=original(*args,**kwargs)
            if policies[Mode.THINKING].n==1:
                value.update(finish_reason='time_limit',completion_ids=[],completion_mask=[],old_logprobs=[])
            return value
        policies[Mode.THINKING].sample=sample
        await collect_fixture(session)
        episode=retained_episode(session,collection_reason='world_time_budget')
        self.assertTrue(all(step['sample']['completion_ids'] for step in episode['steps']))
        self.assertTrue(all(not step['invalid_reasons'] for step in episode['steps']))
        raw=[data for kind,data in game.events if kind=='generation' and data['mode']=='thinking']
        self.assertEqual(raw[0]['sample']['completion_ids'],[])
        self.assertEqual(raw[0]['sample']['normalized_finish_reason'],'time_limit')

    async def test_world_budget_during_generation_excludes_output_and_preserves_valid_tail(self):
        for first_task in (False, True):
            for truncated in (False, True):
                with self.subTest(first_task=first_task, truncated=truncated):
                    game = GameDouble()
                    cutoff = 3 if first_task else 2
                    class DeadlinePolicy(PolicyDouble):
                        def sample(self, *args, **kwargs):
                            sample = super().sample(*args, **kwargs)
                            if (not first_task or self.n > 1) and (self.n < cutoff or truncated):
                                sample.update(parse_error='incomplete fixture', raw='raw deadline evidence')
                                sample['message'] = dict(role='assistant', content='incomplete fixture')
                            if self.n == cutoff:
                                sample['raw'] = 'raw deadline evidence'
                            if self.n == cutoff and truncated:
                                sample.update(finish_reason='time_limit', engine_finish_reason='abort', eos_reached=False)
                            return sample
                    policies = {m:(DeadlinePolicy if m == Mode.THINKING else PolicyDouble)(m, game,
                        finish_after=2 if m == Mode.TASK else None) for m in Mode}
                    session, _ = collector(game, mode=Mode.THINKING, limit=1, policies=policies,
                        stop=lambda: 'world_time_budget' if policies[Mode.THINKING].n >= cutoff else None)
                    await collect_fixture(session)
                    episode = retained_episode(session, collection_reason='world_time_budget')
                    self.assertEqual(len(episode['steps']), cutoff - 1)
                    self.assertEqual(len(episode['logical_tasks']), int(first_task))
                    self.assertTrue(all(s['accepted'] for s in episode['steps']))
                    generations = [d for kind, d in game.events if kind == 'generation' and d['mode'] == 'thinking']
                    self.assertEqual(len(generations), cutoff)
                    self.assertEqual(generations[-1]['sample']['raw'], 'raw deadline evidence')
                    discarded = [d for kind, d in game.events if kind == 'generation_discarded']
                    self.assertEqual(discarded[-1]['reason'], 'world_time_budget')
                    self.assertFalse(discarded[-1]['eligible_for_update'])

    async def test_one_behavior_version_multiple_fragments_prefix_only_scoring_and_continuous_gae(self):
        game = GameDouble(); session, policies = session_fixture(game, invalid=True)
        fragments = await collect_fixture(session)
        self.assertGreaterEqual(len(fragments), 3)
        self.assertEqual({fragment['policy_version'] for fragment in fragments}, {0})
        self.assertEqual(policies[Mode.THINKING].version, 0)
        # Tail-only evidence and close(finalize=True) events must never enter RM.
        session.tasks.progress_events([dict(kind='milestone', id='crafting_table', weight=1.)])
        score_behavior_samples(session)
        episode = retained_episode(session, collection_reason='world_time_budget')
        self.assertEqual(len(episode['logical_tasks']), 2)
        self.assertEqual(len(episode['steps']), 3)  # invalid + two completed assignments
        self.assertEqual(len(episode['selection']['excluded_decision_ids']), 1)
        # Multiple program validation reasons on one accepted decision still
        # incur one penalty. Freeze both reasons into the actual scorer input.
        episode['steps'][0]['invalid_reasons'].append('invalid_arguments')
        scorer = ScorerFixture(); request = scoring_request(episode, config_fixture(), scorer)
        self.assertEqual(request['available_milestones'], {})
        self.assertEqual(request['deaths'], [])
        self.assertNotIn(session.tasks.current['task_id'], {t['task_id'] for t in request['task_costs']})
        self.assertTrue(all(s['accepted'] for s in episode['steps']))
        self.assertEqual(episode['steps'][0]['sample']['raw'], 'invalid fixture')
        self.assertEqual(episode['steps'][0]['sample']['old_logprobs'], [-1.])
        self.assertEqual(episode['steps'][0]['sample']['old_value'], 7.)
        with self.assertRaisesRegex(ValueError, 'external scores'): ppo_targets(episode, PPO)
        scores = await scorer.score(request)
        apply_scores(episode, request, scores)
        self.assertEqual(episode['steps'][0]['transition']['reward'], -.1)
        self.assertEqual(episode['reward'], sum(s['transition']['reward'] for s in episode['steps']))
        self.assertEqual(episode['bootstrap_value'], 0.)
        targets = ppo_targets(episode, PPO)
        rewards = [s['transition']['reward'] for s in episode['steps']]
        expected_last = rewards[-1]-7.
        expected_previous = rewards[-2]+.95*expected_last
        self.assertAlmostEqual(targets['advantages'][-2], expected_previous)
        self.assertTrue(all(not s['transition']['truncated'] for s in episode['steps']))
        self.assertLess(episode['reward'], 0.)  # raw positive gather rewards are evidence only
        broken = copy.deepcopy(scores); broken['allocations'].pop()
        pending = retained_episode(session, collection_reason='world_time_budget')
        with self.assertRaisesRegex(ValueError, 'explicit external score'): apply_scores(pending, request, broken)

    async def test_behavior_version_change_and_no_finished_task_are_explicit_errors(self):
        game = GameDouble(); session, policies = collector(game, mode=Mode.THINKING,
            stop=lambda: 'run_budget' if game.gathers else None)
        await collect_fixture(session)
        self.assertEqual(session.tasks.current['end_kind'], 'world_truncated')
        self.assertEqual(session.tasks.current['status'], 'returned')
        with self.assertRaisesRegex(NoTrainablePrefix, 'no eligible accepted decisions'):
            retained_episode(session, collection_reason='run_budget')
        policies[Mode.THINKING].version += 1
        with self.assertRaisesRegex(ValueError, 'versions changed'): score_behavior_samples(session)

    async def test_pure_thinking_invalid_decisions_and_tail_after_finished_task_are_retained(self):
        for first_task in (False, True):
            with self.subTest(first_task=first_task):
                game = GameDouble()
                class PureThinkingFixture(PolicyDouble):
                    def sample(self, *args, **kwargs):
                        sample = super().sample(*args, **kwargs)
                        if not first_task or self.n > 1:
                            sample.update(parse_error='explicit pure-Thinking invalid fixture', raw='original invalid fixture')
                            sample['message'] = dict(role='assistant', content='invalid fixture')
                        return sample
                policies = {m:(PureThinkingFixture if m == Mode.THINKING else PolicyDouble)(m, game,
                    finish_after=2 if m == Mode.TASK else None) for m in Mode}
                count = 3 if first_task else 2
                session, _ = collector(game, mode=Mode.THINKING, limit=1, policies=policies,
                    stop=lambda: 'run_budget' if sum(s.get('accepted', False) for s in session.thinking_steps) >= count else None)
                await collect_fixture(session)
                # A close-only milestone stays raw after the selected evidence
                # snapshot, including the zero-Task scoring case.
                session.tasks.progress_events([dict(kind='milestone', id='crafting_table', weight=1.)])
                episode = retained_episode(session, collection_reason='run_budget')
                self.assertEqual(len(episode['steps']), count)
                self.assertEqual(len(episode['logical_tasks']), int(first_task))
                self.assertEqual(episode['selection']['excluded_decision_ids'], [])
                self.assertEqual(episode['reason'], 'retained_thinking_prefix')
                self.assertEqual(episode['bootstrap_value'], 0.)
                scorer = ScorerFixture(); request = scoring_request(episode, config_fixture(), scorer)
                self.assertEqual(request['available_milestones'], {})
                apply_scores(episode, request, await scorer.score(request))
                rewards = episode['reward_accounting']['role_rewards']
                for step, reward in zip(episode['steps'][-2:], rewards[-2:]):
                    self.assertEqual(step['sample']['raw'], 'original invalid fixture')
                    self.assertEqual(step['sample']['old_logprobs'], [-1.])
                    self.assertEqual(step['sample']['old_value'], 7.)
                    self.assertEqual(reward['budget_costs'], [])
                    self.assertEqual(reward['invalid_decision_penalty'], .1)
                    self.assertEqual(step['transition']['reward'], -.1)
                self.assertEqual(len(ppo_targets(episode, PPO)['returns']), count)

    async def test_legal_thinking_interrupt_without_task_gets_explicit_contribution_score(self):
        game = GameDouble()
        class NoTaskHandoffFixture(PolicyDouble):
            def sample(self, *args, **kwargs):
                sample = super().sample(*args, **kwargs)
                target = 'interrupt' if self.mode == Mode.THINKING else 'thinking'
                sample['message']['tool_calls'][0]['function']['arguments'] = json.dumps(dict(mode=target, payload='explicit no-Task fixture'))
                if self.mode == Mode.INTERRUPT: game.gathers += 1
                return sample
        policies = {m:(NoTaskHandoffFixture if m != Mode.TASK else PolicyDouble)(m, game) for m in Mode}
        session, _ = collector(game, mode=Mode.THINKING, policies=policies,
            stop=lambda: 'world_time_budget' if game.gathers and session.runtime.mode == Mode.THINKING else None)
        await collect_fixture(session)
        episode = retained_episode(session, collection_reason='world_time_budget')
        self.assertEqual(episode['logical_tasks'], [])
        self.assertEqual(len(episode['steps']), 1)
        scorer = ScorerFixture(); request = scoring_request(episode, config_fixture(), scorer)
        scores = await scorer.score(request)
        scores['allocations'][0]['process'] = .2
        apply_scores(episode, request, scores)
        self.assertEqual(episode['reward'], .2)
        self.assertEqual(episode['reward_accounting']['role_rewards'][0]['budget_costs'], [])

    async def test_invalid_handoff_penalty_once_and_interrupt_created_task_has_no_budget_charge(self):
        game = GameDouble(); session, _ = session_fixture(game, invalid='handoff')
        await collect_fixture(session)
        episode = retained_episode(session, collection_reason='world_time_budget')
        self.assertEqual(episode['steps'][0]['invalid_reasons'], ['same_mode'])
        scorer = ScorerFixture(); request = scoring_request(episode, config_fixture(), scorer)
        apply_scores(episode, request, await scorer.score(request))
        self.assertEqual(episode['steps'][0]['transition']['reward'], -.1)
        game = GameDouble()
        class InterruptHandoffFixture(PolicyDouble):
            def sample(self, *args, **kwargs):
                sample = super().sample(*args, **kwargs)
                if self.n == 1:
                    sample['message']['tool_calls'][0]['function']['arguments'] = json.dumps(dict(mode='interrupt', payload='combat fixture'))
                return sample
        policies = {m:(InterruptHandoffFixture if m == Mode.THINKING else PolicyDouble)(m, game,
            finish_after=2 if m == Mode.TASK else None) for m in Mode}
        session, _ = collector(game, mode=Mode.THINKING, limit=1, policies=policies,
            stop=lambda: 'run_budget' if game.gathers >= 2 else None)
        await collect_fixture(session)
        episode = retained_episode(session, collection_reason='run_budget')
        task = episode['logical_tasks'][0]
        self.assertEqual(task['assigned_by_mode'], 'interrupt')
        self.assertNotIn('assigned_by_decision_id', task)
        self.assertNotIn('issued_task_id', episode['steps'][0])
        request = scoring_request(episode, config_fixture(), scorer)
        scores = await scorer.score(request)
        scores['allocations'][0]['process'] = .2
        apply_scores(episode, request, scores)
        self.assertEqual(episode['reward'], .2)
        self.assertEqual(episode['reward_accounting']['role_rewards'][0]['budget_costs'], [])

    async def test_program_error_does_not_become_a_game_fault(self):
        game = GameDouble(); session, policies = collector(game, mode=Mode.THINKING)
        def broken_policy(*args, **kwargs): raise ValueError('explicit program-error fixture')
        policies[Mode.TASK].sample = broken_policy
        with self.assertRaisesRegex(ValueError, 'program-error'): await session.collect()
        self.assertEqual(session.tasks.records, [])
        self.assertNotIn('end_kind', session.tasks.current)

    async def test_training_saves_all_fragments_before_score_and_only_updates_the_prefix(self):
        for fault in (False, True):
            with self.subTest(fault=fault):
                game = GameDouble(); worlds, updates, checkpoints = [], [], []
                session, policies = session_fixture(game, fault=fault)
                class WorldFixture:
                    def __init__(self, config, policies, directory, *args, **kwargs):
                        self.directory, self.level, self.closed = directory, 'explicit-world-fixture', False
                        self.collector = session
                        self.final_progress = None; worlds.append(self)
                    async def open(self): self.directory.mkdir()
                    async def resume(self): self.collector.clock.resume()
                    async def close(self):
                        self.closed = True
                        self.final_progress = dict(reward=1., events=[dict(kind='milestone', id='crafting_table', weight=1.)])
                scorer = ScorerFixture()
                original_score = scorer.score
                async def score(request):
                    self.assertTrue(worlds[-1].closed)
                    self.assertEqual(policies[Mode.THINKING].version, 0)
                    self.assertGreaterEqual(len(list(worlds[-1].directory.glob('fragment-*.json'))), 2)
                    return await original_score(request)
                scorer.score = score
                def update(policy, optimizer, episodes, *args, **kwargs):
                    self.assertIs(policy, policies[Mode.THINKING])
                    self.assertTrue(worlds[-1].closed)
                    ppo_targets(episodes[0], PPO)
                    updates.append(copy.deepcopy(episodes[0])); policy.version += 1
                    return dict(optimizer_steps=1)
                def checkpoint(*args, **kwargs): checkpoints.append(kwargs)
                manifest = dict(groups=[], optimizer_steps=0)
                with tempfile.TemporaryDirectory() as directory:
                    with patch('training.survival.SurvivalWorld', WorldFixture), \
                         patch('training.survival.update_group', update), \
                         patch('training.survival.save_checkpoint', checkpoint):
                        call = train_fragments(config_fixture(), policies, None, Path(directory), manifest,
                                               dict(sha256='test'), time.monotonic()+1000, scorer=scorer)
                        if fault:
                            with self.assertRaisesRegex(TransportError, 'disconnected'): await call
                        else: await call
                    raw = json.loads((Path(directory)/'world-0000/raw-segment.json').read_text())
                    self.assertTrue(raw['final_progress']['events'])
                    self.assertGreater(len(raw['steps']), len(updates[0]['steps']))
                    self.assertEqual(scorer.requests[0]['available_milestones'], {})
                self.assertEqual(len(updates), 1); self.assertEqual(len(worlds), 1)
                self.assertEqual(manifest['optimizer_steps'], 1)
                self.assertEqual(checkpoints, [{}])  # finished world: no fake continuation

    async def test_collected_deaths_reach_ppo_once_without_positive_environment_rewards(self):
        game=GameDouble();session,_=session_fixture(game)
        original=game.progress;emitted=False
        async def progress():
            nonlocal emitted
            result=await original()
            if game.gathers==1 and not emitted:
                emitted=True
                result.update(reward=.9,events=[dict(kind='death',component='base',death=1,reward=-.05,occurred_at_unix_ms=time.time()*1000),
                    dict(kind='death',component='base',death=1,reward=-.05,occurred_at_unix_ms=time.time()*1000),
                    dict(kind='death',component='base',death=2,reward=-.05,occurred_at_unix_ms=time.time()*1000),
                    dict(kind='milestone',id='crafting_table',weight=1.)])
            return result
        session.base_progress=progress
        await collect_fixture(session)
        episode=retained_episode(session,collection_reason='world_time_budget')
        scorer=ScorerFixture();request=scoring_request(episode,config_fixture(),scorer)
        self.assertEqual(len(request['deaths']),2)
        apply_scores(episode,request,await scorer.score(request))
        self.assertAlmostEqual(sum(s['transition']['components']['death_penalty'] for s in episode['steps']),.1)
        for step,account in zip(episode['steps'],episode['reward_accounting']['role_rewards']):
            self.assertEqual(step['transition']['reward'],account['thinking_reward'])
            self.assertEqual(step['transition']['components']['external_outcome'],0.)
        self.assertEqual(len(ppo_targets(episode,PPO)['returns']),len(episode['steps']))
        with self.assertRaisesRegex(ValueError,'only be applied once'):apply_scores(episode,request,await scorer.score(request))

    async def test_missing_scorer_fails_before_any_world(self):
        with patch('training.survival.SurvivalWorld') as world:
            with self.assertRaisesRegex(ValueError, 'Step 3'):
                await train_fragments(config_fixture(), {}, None, Path('/tmp'), {}, {}, time.monotonic()+1000)
            world.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'Step 3'):
            configured_scorer(config_fixture())


class FixedCostTests(unittest.TestCase):
    def test_cost_does_not_depend_on_collection_or_formal_world_horizon(self):
        task = dict(max_seconds=120, elapsed_game_seconds=30, normal_return=True, end_kind='returned')
        for horizon in (60, 600, 28800):
            self.assertAlmostEqual(budget_cost(task, horizon)['total_cost'], .02+.015)


if __name__ == '__main__': unittest.main()
