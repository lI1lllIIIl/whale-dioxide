from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
import unittest

from training.interrupt_eval import score_case
from training.interrupt_scenarios import generate, model_entry, read_settings, terrain, validate, MOBS, ENVIRONMENTS
from scripts.experiments.interrupt_collect import prepare, read_plan, shards

ROOT=Path(__file__).resolve().parents[1]


class GeneratedInterruptScenarios(unittest.TestCase):
    def setUp(self):
        self.settings=read_settings(ROOT/'configs/interrupt/scenarios-v2.json')

    def test_seeded_unique_namespaces_and_all_default_species_and_terrains(self):
        scenes=[generate(self.settings,123,i) for i in range(500)]
        self.assertEqual(scenes,[generate(self.settings,123,i) for i in range(500)])
        self.assertEqual(len({s['id'] for s in scenes}),500)
        self.assertEqual({s['environment'] for s in scenes},set(ENVIRONMENTS))
        self.assertEqual({e['type'] for s in scenes for e in s['entities']},set(MOBS))
        self.assertTrue({s['id'] for s in scenes}.isdisjoint(generate(self.settings,123,i,'eval')['id'] for i in range(500)))
        for s in scenes:
            self.assertEqual(dict(Counter(e['type'] for e in s['entities'])),s['spawn_counts'])
            self.assertTrue(1<=len(s['entities'])<=8)
            _,blocked,reachable=terrain(s['environment'])
            for entity in s['entities']:
                p=entity['position'];cell=(int(p['x']-.5),int(p['z']-.5))
                self.assertIn(cell,reachable);self.assertNotIn(cell,blocked)
            for mob,count in s['mission']['required_kills'].items():
                self.assertLessEqual(count,s['spawn_counts'][mob])

    def test_fixed_weighted_and_boundary_counts_are_exact(self):
        for count in (1,16):
            settings={**self.settings,'mob_count':dict(mode='fixed',value=count)}
            for index in range(30):
                self.assertEqual(len(generate(settings,9,index)['entities']),count)
        settings={**self.settings,'mob_count':dict(mode='weighted',weights={'2':1,'5':3})}
        self.assertEqual({len(generate(settings,9,i)['entities']) for i in range(100)},{2,5})
        with self.assertRaises(ValueError):
            read_settings({**self.settings,'mob_count':dict(mode='fixed',value=17)})

    def test_model_gets_only_mission_never_population_or_hidden_setup(self):
        scene=generate(self.settings,456,2)
        entry=model_entry(scene)
        self.assertEqual(set(entry),{'overall_goal','required_kills','requirement'})
        changed=copy.deepcopy(scene)
        for key in ('entities','spawn_counts','environment','seed','initial','id'):
            changed[key]='PRIVATE_SENTINEL_NOT_FOR_MODEL'
        self.assertEqual(model_entry(changed),entry)
        self.assertNotIn('PRIVATE_SENTINEL',json.dumps(model_entry(changed)))
        entry['required_kills']['fake_mob']=99
        self.assertNotIn('fake_mob',scene['mission']['required_kills'])

    def test_tampering_and_split_or_sequence_changes_are_rejected(self):
        scene=generate(self.settings,123,0)
        changed=copy.deepcopy(scene);changed['entities'][0]['type']='cow'
        with self.assertRaises(ValueError):
            validate(changed,self.settings)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'plan';prepare(path,self.settings,123,12,'eval')
            _,scenes=read_plan(path)
            self.assertEqual(len(scenes),12)
            scenes[1]['index']=0
            (path/'scenes.jsonl').write_text('\n'.join(json.dumps(s) for s in scenes))
            with self.assertRaises(ValueError):
                read_plan(path)

    def test_worker_sharding_preserves_all_ids_without_shared_ports(self):
        scenes=[generate(self.settings,888,i) for i in range(25)]
        batches=shards(scenes,4,25620,18120)
        self.assertEqual(Counter(s['id'] for b in batches for s in b['scenes']),Counter(s['id'] for s in scenes))
        self.assertEqual(len({b[k] for b in batches for k in ('game_port','model_port')}),8)
        with self.assertRaises(ValueError):
            shards(scenes,4,25620,25622)

    def test_mixed_species_quotas_cannot_substitute_other_kills(self):
        args=dict(events=[],exit_ms=0,end_ms=30000,kills_by_type={'zombie':5,'skeleton':1},
                  target_type='',required_count=0,required_kills={'zombie':1,'skeleton':2},missing_target_penalty=-.2)
        result=score_case(**args)
        self.assertEqual(result['missing_by_type'],{'zombie':0,'skeleton':1})
        self.assertFalse(result['success'])
        self.assertTrue(score_case(**{**args,'kills_by_type':{'zombie':1,'skeleton':2}})['success'])


if __name__=='__main__':
    unittest.main()
