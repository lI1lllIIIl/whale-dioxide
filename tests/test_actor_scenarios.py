"""Offline generator and initialization contract checks; no server or model."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from scripts.actor_scenarios import IDS, catalogue, scene, scene_hash
from scripts.actor_control import verify_initial


class ScenarioTests(unittest.TestCase):
    def test_generated_catalogue_matches_committed_file(self):
        self.assertEqual(catalogue(),json.loads((ROOT/'configs/rl/tasks-actor.json').read_text()))
        self.assertEqual(len(IDS),14)

    def test_split_changes_layout_and_materials_with_stable_setup_hash(self):
        for identifier in IDS:
            train=scene(identifier,'train'); evaluation=scene(identifier,'eval')
            self.assertNotEqual(scene_hash(train),scene_hash(evaluation))
            self.assertEqual(scene_hash(train),scene_hash(scene(identifier,'train')))
            self.assertNotEqual(train['spawn'],evaluation['spawn'])
            self.assertTrue(train['witness_plan'])

    def test_real_peer_and_sealed_impossible_scenarios_are_explicit(self):
        self.assertEqual(scene('navigation-peer','train')['peer']['username'],'AIMCPeer')
        self.assertIsNone(scene('navigation-detour','train')['peer'])
        for identifier in IDS:
            spec=scene(identifier,'train')
            self.assertEqual(spec['variant']['handoff_rule'] is not None,identifier.startswith('handoff-'))
            self.assertTrue(any(' 106 ' in command and 'bedrock' in command for command in spec['commands']))

    def test_initial_verification_checks_exact_slots_and_damage(self):
        spec=scene('inventory-sort','eval')
        state=dict(connected=True,health=20,food=20,position=spec['spawn'],held_slot=36,cursor_item=None,nearby_entities=[],
                   inventory_slots=[dict(slot=entry['slot'],item=dict(name=entry['item'],count=entry['count'],durability=dict(used=entry['damage']))) for entry in spec['player']])
        verify_initial(spec,state)
        bad=copy.deepcopy(state);bad['inventory_slots'][0]['item']['durability']['used']=0
        with self.assertRaisesRegex(RuntimeError,'durability'): verify_initial(spec,bad)


if __name__=='__main__': unittest.main()
