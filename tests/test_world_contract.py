"""Offline compatibility and generated-data checks; no policy/model/game loaded."""
import contextlib
import copy
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

from harness.coordinates import COORDINATE_VERSION, coordinate_contract
from training.config import ROOT
from training.reward_evidence import model_evidence
from scripts.experiments import local_map_sft as sft


class WorldContractTests(unittest.TestCase):


    def test_reward_evidence_preserves_recorded_old_contract_instead_of_relabelling_it(self):
        request=dict(schema_version='fixture',episode_id='old-rollout',goal='survive',milestone_rewards={},
                     available_milestones=[],process_pool=0,tasks=[],thinking_decisions=[],
                     process_evidence=[],raw_progress_events=[])
        self.assertEqual(model_evidence(request)['coordinates']['version'],'unrecorded')
        old=dict(version='role-world-local-xyz-v4',role_coordinates=dict(thinking='world',task='observation-local'))
        request['coordinates']=old
        original=copy.deepcopy(request)
        self.assertEqual(model_evidence(request)['coordinates'],old)
        self.assertEqual(request,original)
        request['coordinates']=coordinate_contract()
        self.assertEqual(model_evidence(request)['coordinates'],coordinate_contract())


class WorldDatasetTests(unittest.TestCase):
    def test_all_coordinate_answers_copy_observed_world_targets_after_movement_and_outside_map(self):
        cases=[sft.make_case(random.Random(20+i),family,'dev',i) for i,family in enumerate(sft.FAMILIES)]
        for case in cases:
            self.assertEqual(case['coordinate_version'],COORDINATE_VERSION)
            if 'position' not in case['expected']['arguments']:continue
            target=case['expected']['arguments']['position']
            result=next(json.loads(m['content']) for m in case['messages'] if m['role']=='tool' and m.get('tool_call_id')=='find')
            self.assertEqual(target,result['data']['result'][0]['position'])
            self.assertEqual(result['dimension'],'overworld')
            self.assertEqual(case['answer']['tool_calls'][0]['function']['arguments']['position'],target)
            observation=json.loads(case['messages'][-1]['content'])['state']
            origin=observation['local_map']['origin']
            self.assertTrue(abs(target['x']-origin[0])>4 or abs(target['z']-origin[2])>4 or target['y']-origin[1] not in [-1,0,1]
                            or case['family']!='navigate')
            self.assertNotIn('global_position',observation)

    def test_generate_validates_world_data_and_rejects_unversioned_local_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'data'
            with contextlib.redirect_stdout(io.StringIO()):sft.generate(out)
            manifest=json.loads((out/'dataset.json').read_text())
            self.assertEqual(manifest['coordinates'],coordinate_contract())
            train=sft.load_cases(out/'train.jsonl');dev=sft.load_cases(out/'dev.jsonl')
            sft.check_eval_split(train,dev)
            self.assertEqual(len(train),160*len(sft.FAMILIES))
            for group in (train,dev):
                for case in group:
                    if case['family'] not in sft.FAMILIES[:7]:continue
                    p=case['metadata']['offset'];heldout=(p['x']+2*p['z']+p['y'])%5==0
                    self.assertEqual(heldout,case['split']!='train')
            old=copy.deepcopy(train[0]);old.pop('coordinate_version')
            path=Path(folder)/'old.jsonl';path.write_text(json.dumps(old)+'\n')
            with self.assertRaisesRegex(ValueError,'coordinate contract differs'):sft.load_cases(path)
