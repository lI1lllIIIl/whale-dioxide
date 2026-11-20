"""Pin the live AMD v2 rollout interface used to initialize the alternate PPO run."""
import hashlib
import json
import unittest
from pathlib import Path

from harness.config import read_config
from harness.runner import Mode, switch_tool


class DistilledRolloutContractTest(unittest.TestCase):
    def test_model_visible_prompts_and_tools(self):
        root = Path(__file__).resolve().parents[1]
        config, _, environment, prompts, registry = read_config(root / 'configs/harness/hybrid-dual.json')
        self.assertTrue(config['distilled_hybrid'])
        self.assertEqual(environment['server']['version'], '1.21.11')
        self.assertEqual(environment['runtime']['run_timeout_ms'], 900_000)
        peers = json.loads((root / 'configs/harness/distilled-peer-switches.json').read_text())
        expected = {
            Mode.THINKING: ('f73432ab7084358deeadef41240721e6b37dea708ba69f1a89d60ec8a4950d95',
                            'c6fa7a1e5ff80a748e48d02f923cef46c32fde90874c24b4dca8a2f86a4c89cd'),
            Mode.TASK: ('193435dd80119009e3d8679d112666ac492dd0bd18d9d0c16e14144eb4ddca72',
                        'ec2f9bc89305b8f5f0ee2908c827ddab4f1191b80cc34c3b48d696d3191dbbac'),
            Mode.INTERRUPT: ('623fad08f78a6fe69d1c6f019a2aa5ba6a31971c108b0f8776f1cad0c1f18558',
                             '44a4ba526dfdd0024f7aef45b3f83bb092bccbcc4cbbec8d45538eed2eb94acb'),
        }
        for mode, (prompt_digest, tools_digest) in expected.items():
            with self.subTest(mode=mode):
                names = config['modes'][mode.value]['tools']
                tools = [tool for tool in registry if tool['name'] in names]
                tools.append(peers.get(mode.value) or switch_tool(mode))
                self.assertEqual(hashlib.sha256(prompts[mode].encode()).hexdigest(), prompt_digest)
                encoded = json.dumps(tools, sort_keys=True).encode()
                self.assertEqual(hashlib.sha256(encoded).hexdigest(), tools_digest)
