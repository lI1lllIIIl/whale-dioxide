"""Offline seeded generator and real collector contracts; no model/server launch."""
import copy
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage1.generator import FAMILIES, generate, validate, catalogue, digest
from training.config import read_config
from training.interface import interface_manifest, instructions
from training.trainer import run
from training.rollout import validate_group


class GeneratorTests(unittest.TestCase):
    def test_six_family_catalogue_is_regenerated_exactly(self):
        self.assertEqual(catalogue(), json.loads((ROOT/'configs/rl/tasks-stage1.json').read_text()))
        self.assertEqual(len(catalogue()['tasks']), 6)

    def test_seeded_replay_is_order_independent_and_rejects_modified_specs(self):
        for family in FAMILIES:
            before = generate(family, 'train', 3)
            random.seed(999); generate('inventory', 'eval', 8)
            self.assertEqual(before, generate(family, 'train', 3))
            bad = copy.deepcopy(before); bad['commands'].append('give AIMCRL diamond 64')
            bad['instance_id'] = 's1-'+family+'-'+digest({k:v for k,v in bad.items() if k!='instance_id'})[:20]
            with self.assertRaisesRegex(ValueError, 'versioned generator'):
                validate(bad)

    def test_randomization_produces_diverse_setups_and_distinct_eval_distribution(self):
        for family in FAMILIES:
            train = [generate(family, 'train', seed) for seed in range(32)]
            evaluation = [generate(family, 'eval', seed) for seed in range(32)]
            if family not in ['combat','interaction']:
                # Navigation now varies the goal coordinate rather than a placed
                # landmark, so the variant is part of the sampled setup.
                setups = {digest([s['commands'], s['variant']]) for s in train}
                self.assertGreater(len(setups), 4)
            self.assertTrue(any(s['outcome']=='blocked' for s in train))
            self.assertTrue(any(s['outcome']=='solvable' for s in train))
            self.assertTrue(all(t['instance_id'] != e['instance_id'] and t['spawn'] != e['spawn'] for t,e in zip(train,evaluation)))

    def test_blockers_are_explicit_and_hazards_remain_disabled(self):
        for family in FAMILIES:
            for split in ['train','eval']:
                for seed in range(16):
                    for outcome in ['solvable','blocked']:
                        s = generate(family, split, seed, outcome)
                        self.assertEqual(bool(s['blocker_proof']), outcome=='blocked')
                        self.assertEqual(bool(s['variant']['handoff_rule']), outcome=='blocked')
                        self.assertEqual(s['hazard_events'], [])
                        self.assertTrue(s['witness_plan'])
                        self.assertLessEqual(len(s['variant']['goal']), 500)
                        for p in s['player']: self.assertTrue(9 <= p['slot'] <= 44 and 1 <= p['count'] <= 64)

    def test_navigation_construction_really_separates_blocked_and_solvable_regions(self):
        from collections import deque
        for outcome in ['solvable','blocked']:
            s = generate('navigation','train',4,outcome)
            wall = next(c for c in s['commands'] if c.startswith('fill -28 100'))
            p = wall.split(); z1,z2 = int(p[3]),int(p[6])
            blocked = {(4,z) for z in range(min(z1,z2),max(z1,z2)+1)}
            seen={(0,0)}; q=deque(seen)
            while q:
                x,z=q.popleft()
                for dx,dz in [(1,0),(-1,0),(0,1),(0,-1)]:
                    nxt=(x+dx,z+dz)
                    if -14<=nxt[0]<=14 and -14<=nxt[1]<=14 and nxt not in blocked and nxt not in seen:
                        seen.add(nxt);q.append(nxt)
            goal=s['variant']['conditions'][0]['position']; target=(goal['x']+32,goal['z'])
            self.assertEqual(target in seen,outcome=='solvable')

    def test_navigation_and_combat_targets_are_coordinates_without_visible_landmarks(self):
        for split in ['train','eval']:
            for seed in [0,4,7]:
                for family in ['navigation','combat']:
                    s = generate(family,split,seed,'solvable')
                    self.assertFalse([c for c in s['commands'] if 'gold_block' in c], family)
                    self.assertNotIn('marker', s['variant']['goal'], family)
                    if family == 'navigation':
                        goal = s['variant']['conditions'][0]['position']
                        self.assertIn(f"({goal['x']}, {goal['y']}, {goal['z']})", s['variant']['goal'])

    def test_existing_profile_but_new_prompt_is_fingerprinted(self):
        config = read_config(ROOT/'configs/rl/train-stage1-qwen35.json')
        tool = {'name':'switch_mode','parameters':{}}
        new = interface_manifest(config['policy'], [tool]); old = interface_manifest(config['policy'], [])
        self.assertNotEqual(new['sha256'],old['sha256'])
        self.assertIn('thinking model is not executed',instructions([tool]))
        self.assertNotIn('blocker_proof',instructions([tool]))

    def test_group_sampler_keeps_instance_seed_fixed_and_changes_policy_seed(self):
        config = read_config(ROOT/'configs/rl/train-stage1-qwen35.json')
        config.update(max_groups=2,group_size=2,task_ids=['stage1-navigation','stage1-gathering'])
        received=[]
        initial=dict(version='1.20.4',dimension='overworld',position={'x':0,'y':100,'z':0},health=20,food=20,
            inventory={},known_blocks=[],time_of_day=6000,nearby_entities=[],inventory_slots=[],hotbar_slots=[],held_slot=36,cursor_item=None)
        def collect(env,policy,task_id,split,seed,deadline,**kwargs):
            received.append((task_id,seed,kwargs['scenario_seed']))
            instance=str(kwargs['scenario_seed'])
            return dict(task_id=task_id,fixture_sha256=instance,fixture_id='test',split=split,policy_version=0,instance_id=instance,
                initial_observation=initial,steps=[dict(sample=dict(policy_version=0,prompt_ids=[1],completion_ids=[2],completion_mask=[1],old_logprobs=[-.1],reference_logprobs=None))],
                reward=0.,success=False,terminated=True,truncated=False,reason='policy_finished')
        with tempfile.TemporaryDirectory() as directory, patch('training.trainer.collect_episode',collect):
            run(config,SimpleNamespace(version=0),None,Path(directory),train=False)
        self.assertEqual(received[0][2],received[1][2]);self.assertNotEqual(received[0][1],received[1][1])
        self.assertNotEqual(received[0][2],received[2][2])


if __name__=='__main__': unittest.main()
