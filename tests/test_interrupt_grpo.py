import copy
import json
from pathlib import Path
import tempfile
import unittest

from training.config import ROOT
from training.interrupt_grpo import read_config, interface
from training.interrupt_metrics import write_metrics, write_training_progress
from training.rollout import validate_group


class InterruptGRPOContracts(unittest.TestCase):
    def group(self):
        observation=dict(username='AIMCI00',dimension='overworld',position=dict(x=.5,y=100,z=.5),yaw=3.141592653589793,pitch=0,health=12,food=14,saturation=0,xp_level=0,xp_progress=0,inventory=dict(iron_sword=1),inventory_items=[dict(name='iron_sword',count=1,slot=36,durability=[250,250])],equipment=dict(head=None,chest=None,legs=None,feet=None),held=dict(name='iron_sword',count=1,slot=36,durability=[250,250]),effects=[],time_of_day=18000)
        sample=dict(policy_version=0,prompt_ids=[1,2],completion_ids=[3],completion_mask=[1],old_logprobs=[-1.])
        episode=dict(role='interrupt',interface_sha256='test-only-interface',initial_state_verified=True,scenario_sha256='scene',task_id='interrupt-scene',fixture_id='scene',fixture_sha256='scene',
                     split='train',policy_version=0,initial_observation=observation,reward=0.,steps=[dict(sample=sample)],terminated=True,truncated=False)
        return [episode,copy.deepcopy(episode)]

    def test_offline_config_and_private_interface(self):
        config=read_config(ROOT/'configs/interrupt/grpo-08b.json')
        self.assertEqual(config['policy']['model'],'Qwen/Qwen3.5-0.8B')
        self.assertEqual((config['policy']['temperature'],config['policy']['top_p'],config['policy']['top_k']),(1,1,0))
        contract=interface(config)
        self.assertNotIn('spawn_counts',contract)
        self.assertEqual(contract['followup_seconds'],30)
        self.assertEqual(contract['likelihood_scoring']['when'],'after_all_collectors_finish_gameplay')

    def test_group_accepts_independent_usernames_but_rejects_reset_or_scene_drift(self):
        episodes=self.group();episodes[1]['initial_observation']['username']='AIMCI01'
        validate_group(episodes,2)
        for key,value in [('scenario_sha256','another-scene'),('initial_state_verified',False)]:
            bad=copy.deepcopy(episodes);bad[1][key]=value
            with self.assertRaises(ValueError): validate_group(bad,2)
        bad=copy.deepcopy(episodes);bad[1]['initial_observation']['held']['durability'][0]-=1
        with self.assertRaisesRegex(ValueError,'initial states'): validate_group(bad,2)

    def test_metrics_preserve_missing_loss_and_real_negative_reward(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            rows=[dict(group=1,reward_mean=-2.,reward_min=-3.,reward_max=-1.,loss=None),dict(group=2,reward_mean=-1.5,reward_min=-2.,reward_max=-1.,loss=-.125)]
            write_metrics(directory,rows)
            self.assertIn('group 2: -0.125',(directory/'loss.svg').read_text())
            self.assertNotIn('group 1:',(directory/'loss.svg').read_text())
            self.assertIn('-2.0',(directory/'metrics.csv').read_text())

    def test_pending_scores_cannot_enter_training(self):
        for pending,old in [(True,[-1.]),(False,None)]:
            episodes=self.group()
            episodes[0]['steps'][0]['sample'].update(scoring_pending=pending,old_logprobs=old)
            with self.assertRaisesRegex(ValueError,'Unscored'):
                validate_group(episodes,2)

    def test_progress_keeps_opposite_step_losses_and_sampling_policy_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            group=directory/'group-0001';group.mkdir()
            updates=[dict(epoch=0,actor_loss=loss,gradient_norm=2.,approx_kl=.01,reference_kl=.01,clip_fraction=0.) for loss in (-.5,.5)]
            (group/'update.json').write_text(json.dumps(dict(optimizer_steps=2,updates=updates)))
            rows=[dict(group=1,policy_version_before=0,policy_version_after=2,optimizer_steps=2,reward_mean=-1.,reward_min=-2.,reward_max=0.,reward_std=1.,success_rate=.5,elapsed_seconds=100.)]
            steps,reward=write_training_progress(directory,rows)
            self.assertEqual([(s['global_step'],s['loss']) for s in steps],[(1,-.5),(2,.5)])
            self.assertEqual(reward[0]['sampling_policy_step'],0)
            self.assertIn('global_step 1: -0.5',(directory/'loss-steps.svg').read_text())
            self.assertIn('global_step 2: 0.5',(directory/'loss-steps.svg').read_text())
            rows[0]['policy_version_after']=3
            with self.assertRaisesRegex(ValueError,'boundaries'):
                write_training_progress(directory,rows)

    def test_ppo_progress_exports_critic_loss_separately(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);group=directory/'group-0001';group.mkdir()
            update=dict(epoch=0,actor_loss=-.1,value_loss=.25,gradient_norm=1.,approx_kl=0.,reference_kl=0.,clip_fraction=0.)
            (group/'update.json').write_text(json.dumps(dict(optimizer_steps=1,updates=[update])))
            rows=[dict(algorithm='ppo',group=1,policy_version_before=0,policy_version_after=1,optimizer_steps=1,
                reward_mean=-1.,reward_min=-2.,reward_max=0.,reward_std=1.,success_rate=.5,elapsed_seconds=100.)]
            steps,_=write_training_progress(directory,rows)
            self.assertEqual(steps[0]['value_loss'],.25)
            self.assertIn('global_step 1: 0.25',(directory/'value-loss-steps.svg').read_text())
            self.assertIn('PPO training progress',(directory/'curves.html').read_text())


if __name__=='__main__': unittest.main()
