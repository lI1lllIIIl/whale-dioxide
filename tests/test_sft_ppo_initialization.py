"""Offline SFT-to-PPO contract checks; dependency fixtures never load a model."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from training.alternating import stage_config
from tests.world_contract_fixtures import load_fresh_alternating as load_config
from training.checkpoint import (ACTOR_INITIALIZATION_VERSION, COORDINATE_SFT_CREDIT_VERSION, digest, restore_checkpoint,
                                 sft_actor_checkpoint, world_model_interface_sha256)
from harness.coordinates import coordinate_contract
from training.config import ROOT
from training.objective import PPO_CREDIT_VERSION
from training.policy import HFPolicy
from scripts.experiments.local_map_sft import sft_interface, compact
from training.survival import initialize_actor, initialize_stage, interface, stage_checkpoint, validate_config


PRESET = ROOT/'configs/rl/survival-alternating-9b.json'


class SftInitializationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT/'runs', prefix='offline-sft-ppo-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.c = load_config(PRESET)
        self.stage = validate_config(stage_config(self.c, 'task', {r:None for r in self.c['roles']}, 0, 100))
        self.source = self.root/'sft'; (self.source/'adapter').mkdir(parents=True)
        (self.source/'adapter/adapter_model.safetensors').write_text('offline tensor fixture')
        (self.source/'adapter/adapter_config.json').write_text('{"fixture": true}')
        # These files deliberately cannot be deserialized. Actor initialization
        # must neither read nor validate the old SFT optimizer/RNG contents.
        (self.source/'optimizer.pt').write_bytes(b'not a PPO optimizer')
        (self.source/'rng.pt').write_bytes(b'not a PPO RNG stream')
        source_policy = dict(self.stage['policy'], max_new_tokens=2048)
        self.base = {key:source_policy[key] for key in
                     ('model','revision','quantization','lora_r','lora_alpha')}
        self.base['lora_targets'] = ['fixture.layer']
        self.record = dict(coordinates=coordinate_contract(),model_interface_sha256=world_model_interface_sha256(),schema_version=2, experiment='local-map-sft', credit_assignment='supervised-completion-v1',
            policy_version=34, config=dict(role='survival-task',policy=source_policy,algorithm=dict(name='sft')),
            base=self.base, interface=sft_interface(),
            interface_sha256=hashlib.sha256(compact(sft_interface()).encode()).hexdigest(),
            artifacts_sha256={p.relative_to(self.source).as_posix():digest(p)
                              for p in self.source.rglob('*') if p.is_file()})
        self.write_record()

    def write_record(self):
        (self.source/'checkpoint.json').write_text(json.dumps(self.record))

    def dependency_fixtures(self, *, shape=(1,1), unexpected_keys=()):
        tensor = SimpleNamespace(shape=shape)
        model = SimpleNamespace(eval=Mock())
        policy = HFPolicy.__new__(HFPolicy)
        policy.config = copy.deepcopy(self.stage['policy'])
        policy.trainable = True; policy.version = 0; policy.metadata = copy.deepcopy(self.base)
        policy.model = model
        head = SimpleNamespace(weight={'value':9}, bias={'value':7}, requires_grad_=Mock(), eval=Mock())
        policy.value_head = head
        peft = ModuleType('peft')
        peft.get_peft_model_state_dict = lambda model: {'actor':SimpleNamespace(shape=(1,1))}
        peft.set_peft_model_state_dict = Mock(return_value=SimpleNamespace(unexpected_keys=list(unexpected_keys)))
        safetensors = ModuleType('safetensors'); safetensors.__path__ = []
        safetensors_torch = ModuleType('safetensors.torch')
        safetensors_torch.load_file = Mock(return_value={'actor':tensor})
        torch = ModuleType('torch')
        torch.nn = SimpleNamespace(init=SimpleNamespace(zeros_=lambda value:value.update(value=0)))
        torch.load = Mock(side_effect=AssertionError('SFT optimizer/RNG/critic must never be loaded'))
        return policy, head, peft, safetensors_torch, torch, {
            'peft':peft,'safetensors':safetensors,'safetensors.torch':safetensors_torch,'torch':torch}

    def test_actor_only_import_uses_adapter_path_resets_critic_and_records_distinct_policy_versions(self):
        policy, head, peft, weights, torch, modules = self.dependency_fixtures()
        optimizer = SimpleNamespace(state={}, load_state_dict=Mock())
        self.stage['initial_actor_checkpoint'] = str(self.source.relative_to(ROOT))
        with patch.dict(sys.modules, modules):
            result = initialize_actor(self.source, policy, optimizer, self.stage)
        weights.load_file.assert_called_once_with(str(self.source/'adapter/adapter_model.safetensors'), device='cpu')
        self.assertEqual(peft.set_peft_model_state_dict.call_count, 1)
        self.assertEqual((head.weight['value'],head.bias['value']), (0,0))
        self.assertEqual(policy.version, 0)
        self.assertEqual(result['source_policy_version'], 34)
        self.assertEqual(result['mode'], ACTOR_INITIALIZATION_VERSION)
        self.assertEqual(result['source_policy']['max_new_tokens'], 2048)
        self.assertEqual(result['target_policy']['max_new_tokens'], 512)
        self.assertEqual(result['checkpoint_manifest_sha256'], digest(self.source/'checkpoint.json'))
        self.assertEqual(policy.metadata['training_initialization'], result)
        self.assertNotIn('checkpoint_interface_sha256', policy.metadata)
        torch.load.assert_not_called(); optimizer.load_state_dict.assert_not_called()
        self.assertEqual(optimizer.state, {})

    def test_coordinate_checkpoint_keeps_source_supervision_distinct_from_legacy(self):
        for credit,supervision in [('supervised-completion-v1',None),
                                  (COORDINATE_SFT_CREDIT_VERSION,dict(version=COORDINATE_SFT_CREDIT_VERSION))]:
            with self.subTest(credit=credit):
                self.record['credit_assignment']=credit
                if supervision is None:self.record.pop('supervision',None)
                else:self.record['supervision']=supervision
                self.write_record()
                self.assertEqual(sft_actor_checkpoint(self.source,self.stage['policy'])['credit_assignment'],credit)
                policy,_,_,_,_,modules=self.dependency_fixtures()
                with patch.dict(sys.modules,modules):
                    provenance=initialize_actor(self.source,policy,SimpleNamespace(state={}),self.stage)
                self.assertEqual(provenance['source_credit_assignment'],credit)
                self.assertEqual(provenance['source_supervision'],supervision)

    def test_import_rejects_used_optimizer_and_tensor_shape_mismatch(self):
        policy, _, _, _, _, modules = self.dependency_fixtures(shape=(2,1))
        with self.assertRaisesRegex(ValueError, 'fresh PPO optimizer'):
            initialize_actor(self.source, policy, SimpleNamespace(state={'used':1}), self.stage)
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(ValueError, 'keys or shapes'):
            initialize_actor(self.source, policy, SimpleNamespace(state={}), self.stage)

    def test_format_role_model_and_actor_hash_are_checked_without_loading_sft_state(self):
        self.assertEqual(sft_actor_checkpoint(self.source,self.stage['policy']), self.record)
        for section, key, value in [(self.record,'credit_assignment',PPO_CREDIT_VERSION),
                                    (self.record['config'],'role','survival-thinking'),
                                    (self.record['config']['policy'],'revision','f'*40),
                                    (self.record['artifacts_sha256'],'adapter/adapter_model.safetensors','bad')]:
            with self.subTest(key=key):
                old = section[key]; section[key] = value; self.write_record()
                with self.assertRaises(ValueError): sft_actor_checkpoint(self.source,self.stage['policy'])
                section[key] = old; self.write_record()
        # Optimizer hashes are deliberately irrelevant to actor-only import.
        self.record['artifacts_sha256']['optimizer.pt'] = 'irrelevant'
        self.write_record()
        sft_actor_checkpoint(self.source,self.stage['policy'])

    def test_old_coordinate_actor_is_rejected_by_import_and_hf_before_loading_weights(self):
        self.record.pop('coordinates')
        self.record.pop('model_interface_sha256')
        self.write_record()
        policy, _, _, weights, _, modules = self.dependency_fixtures()
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(ValueError, 'world-coordinate model interface'):
                policy.load_sft_actor(self.source)
            with self.assertRaisesRegex(ValueError, 'world-coordinate model interface'):
                policy._load_adapter(self.source/'adapter', evaluation=True)
        weights.load_file.assert_not_called()

    def test_source_sft_interface_cannot_be_bypassed_by_current_outer_coordinate_labels(self):
        self.record['interface']['coordinates']['version'] = 'role-world-local-xyz-v4'
        self.record['interface_sha256'] = hashlib.sha256(compact(self.record['interface']).encode()).hexdigest()
        self.write_record()
        with self.assertRaisesRegex(ValueError, 'SFT source prompt/tool/coordinate interface'):
            sft_actor_checkpoint(self.source, self.stage['policy'])

    def test_actor_source_does_not_pass_full_ppo_paths(self):
        with self.assertRaisesRegex(ValueError, 'complete decision-PPO'):
            stage_checkpoint(self.source,self.stage,interface(self.stage))
        policy, _, _, _, _, modules = self.dependency_fixtures()
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(ValueError, 'credit assignment'):
            policy.load_training_adapter(self.source/'adapter')
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(ValueError, 'credit assignment'):
            restore_checkpoint(self.source, policy, SimpleNamespace(), self.stage, interface(self.stage)['sha256'])

    def test_explicit_sources_are_exclusive_and_sft_source_is_used_only_before_own_ppo_checkpoint(self):
        source = str(self.source.relative_to(ROOT))
        config = load_config(PRESET, ['roles.task.initial_actor_checkpoint='+json.dumps(source)])
        with self.assertRaisesRegex(ValueError, 'training-only'):
            load_config(PRESET, ['roles.task.initial_actor_checkpoint='+json.dumps(source)], for_evaluation=True)
        checkpoints = {r:None for r in config['roles']}
        first = stage_config(config,'task',checkpoints,0,100)
        self.assertEqual(first['initial_actor_checkpoint'], source)
        checkpoints['task'] = 'runs/own-task-ppo'
        second = stage_config(config,'task',checkpoints,3,102)
        self.assertIsNone(second['initial_actor_checkpoint'])
        self.assertEqual(second['initial_checkpoint'], 'runs/own-task-ppo')
        # A later PPO stage never resolves the old SFT source.
        (self.source/'checkpoint.json').unlink()
        validate_config(second)
        bad = dict(first, initial_checkpoint='runs/own-task-ppo')
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'): validate_config(bad)
        bad = dict(first, role='survival-thinking')
        with self.assertRaisesRegex(ValueError, 'Only Task'): validate_config(bad)
        path = self.root/'conflict.json'
        config['roles']['task']['checkpoint'] = 'runs/own-task-ppo'
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'): load_config(path)

    def test_role_contract_tracks_protocol_and_rewards_but_not_one_time_actor_source(self):
        contract = interface(self.stage)
        initialized = dict(self.stage, initial_actor_checkpoint='runs/deleted-sft')
        self.assertEqual(interface(initialized)['role_sha256'], contract['role_sha256'])
        self.assertEqual(contract['actor_initialization'], ACTOR_INITIALIZATION_VERSION)
        changed = copy.deepcopy(self.stage)
        changed['task_reward_accounting']['invalid_decision_penalty'] = .2
        self.assertNotEqual(interface(changed)['role_sha256'], contract['role_sha256'])
        with patch('training.survival.CONDITION_VERSION', 'new-condition-protocol'):
            self.assertNotEqual(interface(self.stage)['role_sha256'], contract['role_sha256'])
        with patch('training.survival.THINKING_SEGMENT_VERSION', 'new-tail-protocol'):
            thinking = validate_config(stage_config(self.c,'thinking',{r:None for r in self.c['roles']},0,100))
            changed_contract = interface(thinking)
        self.assertNotEqual(interface(thinking)['role_sha256'], changed_contract['role_sha256'])

    def test_ppo_continuation_retains_sft_origin_without_reading_sft_directory(self):
        contract = interface(self.stage)
        checkpoint = self.root/'ppo'; (checkpoint/'adapter').mkdir(parents=True)
        for name in ['adapter/adapter_model.safetensors','adapter/value_head.pt','optimizer.pt']:
            (checkpoint/name).write_text('explicit PPO continuation fixture')
        source = dict(mode=ACTOR_INITIALIZATION_VERSION, checkpoint='runs/no-longer-present-sft',
                      source_policy_version=34, actor_sha256='sft-actor-hash')
        record = dict(coordinates=coordinate_contract(),model_interface_sha256=world_model_interface_sha256(),schema_version=2, credit_assignment=PPO_CREDIT_VERSION,
            config=dict(self.stage,role_interface_sha256=contract['role_sha256']),
            policy_version=7, initialization=source,
            artifacts_sha256={name:digest(checkpoint/name) for name in
                              ['adapter/adapter_model.safetensors','adapter/value_head.pt','optimizer.pt']})
        (checkpoint/'checkpoint.json').write_text(json.dumps(record))
        policy = SimpleNamespace(version=7,metadata={},load_training_adapter=Mock())
        optimizer = SimpleNamespace(load_state_dict=Mock())
        torch = ModuleType('torch'); torch.load = Mock(return_value={'ppo':'state'})
        for expected_origin in [source, source]:
            with patch.dict(sys.modules, {'torch':torch}):
                result = initialize_stage(checkpoint,policy,optimizer,self.stage,contract)
            self.assertEqual(result['actor_origin'], expected_origin)
            self.assertEqual(result['mode'], 'ppo_stage_continuation')
            # Simulate a subsequent own-role PPO checkpoint's provenance.
            record['initialization'] = result
            (checkpoint/'checkpoint.json').write_text(json.dumps(record))
        self.assertEqual(policy.metadata['training_initialization']['actor_origin'], source)
        changed = copy.deepcopy(self.stage); changed['task_reward_accounting']['invalid_decision_penalty'] = .2
        with self.assertRaisesRegex(ValueError,'role interface'):
            stage_checkpoint(checkpoint,changed,interface(changed))


if __name__ == '__main__': unittest.main()
