import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.experiments.interrupt_simple_learning import fixtures, evaluation, learning_config, critic_diagnostics
from scripts.experiments.interrupt_tool_semantics import COMPACT_PROMPT
from training.interrupt_grpo import interface,read_config
from training.interrupt_scenarios import validate
from training.config import ROOT


class SimpleLearningContracts(unittest.TestCase):
    def test_2b_comparison_keeps_scene_prompt_sampling_and_ppo_parameters(self):
        small=learning_config('ppo',32,9000)
        medium=learning_config('ppo',32,14400,'2b')
        for key in small:
            if key not in ('policy','max_run_seconds'):
                self.assertEqual(small[key],medium[key],key)
        for key in small['policy']:
            if key not in ('model','revision','model_dir'):
                self.assertEqual(small['policy'][key],medium['policy'][key],key)
        self.assertEqual(medium['policy']['model'],'Qwen/Qwen3.5-2B')
        catalogue=json.loads((ROOT/'environments/training-models.json').read_text())['models']
        registered=next(m for m in catalogue if m['id']==medium['policy']['model'])
        self.assertEqual(medium['policy']['revision'],registered['revision'])
        self.assertEqual(Path(medium['policy']['model_dir']).name,registered['revision'])

    def test_4b_comparison_changes_only_registered_model_identity(self):
        small=learning_config('ppo',32,9000)
        large=learning_config('ppo',32,14400,'4b')
        for key in small:
            if key not in ('policy','max_run_seconds'):
                self.assertEqual(small[key],large[key],key)
        for key in small['policy']:
            if key not in ('model','revision','model_dir'):
                self.assertEqual(small['policy'][key],large['policy'][key],key)
        self.assertEqual(large['policy']['model'],'Qwen/Qwen3.5-4B')
        self.assertEqual(large['policy']['quantization'],'none')
        self.assertEqual(large['policy']['max_new_tokens'],256)

    def test_ppo_changes_algorithm_without_changing_scene_prompt_or_optimizer(self):
        grpo=learning_config('grpo',8,2700)
        ppo=learning_config('ppo',32,9000)
        self.assertEqual(ppo['algorithm']['name'],'ppo')
        for key in grpo:
            if key not in ('algorithm','max_groups','max_run_seconds'):
                self.assertEqual(ppo[key],grpo[key],key)
        self.assertEqual(ppo['policy']['temperature'],1)
        self.assertEqual(ppo['policy']['top_k'],0)

    def test_critic_diagnostics_use_finite_decision_targets(self):
        algorithm=learning_config('ppo',32,9000)['algorithm']
        episodes=[dict(reward=-2.,terminal_for_learning=True,bootstrap_value=0.,steps=[
            dict(sample=dict(old_value=0.),transition=dict(reward=-2.))]),
            dict(reward=0.,terminal_for_learning=True,bootstrap_value=0.,steps=[
            dict(sample=dict(old_value=0.),transition=dict(reward=0.))])]
        result=critic_diagnostics(episodes,algorithm)
        self.assertEqual(result['target_mean'],-1.)
        self.assertEqual(result['target_mean_baseline_rmse'],1.)
        self.assertAlmostEqual(result['rmse'],2**.5)
        self.assertEqual(result['negative_advantages'],1)

    def test_heldout_layout_is_physically_distinct_not_only_renamed(self):
        items=fixtures()
        self.assertEqual([i['name'] for i in items],['combat','escape'])
        for item in items:
            for key in ('train','heldout'):
                validate(item[key],item['settings'])
                self.assertEqual(item[key]['initial']['health'],20)
                self.assertEqual(len(item[key]['entities']),1)
            self.assertNotEqual(item['train']['entities'],item['heldout']['entities'])
            self.assertEqual(item['train']['split'],'train')
            self.assertEqual(item['heldout']['split'],'eval')

    def test_candidate_prompt_is_part_of_interface_identity(self):
        config=read_config(ROOT/'configs/interrupt/grpo-08b.json')
        original=interface(config)
        config['prompt']=COMPACT_PROMPT
        changed=interface(config)
        self.assertEqual(changed['prompt'],COMPACT_PROMPT)
        self.assertEqual({k:v for k,v in original.items() if k!='prompt'},
                         {k:v for k,v in changed.items() if k!='prompt'})

    def test_frozen_evaluation_uses_same_scene_seeds_before_and_after(self):
        from tests.test_interrupt_grpo import InterruptGRPOContracts
        episodes=InterruptGRPOContracts().group()
        for e in episodes:
            e.update(evaluation=True,credit_assignment='frozen-evaluation',success=False,
                     score=dict(deaths=1,kills_by_type={},health_lost=20))
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as temporary:
            output=Path(temporary);checkpoint=output/'checkpoint-initial'
            manifest=dict(evaluations=[])
            config=read_config(ROOT/'configs/interrupt/grpo-08b.json');config['prompt']=COMPACT_PROMPT
            with patch('scripts.experiments.interrupt_simple_learning.collect_group',return_value=episodes) as collect, patch('builtins.print'):
                evaluation(output,'before',config,fixtures(),checkpoint,0,'interface',10**12,manifest)
                before=[c.args for c in collect.call_args_list]
                collect.reset_mock()
                evaluation(output,'after',config,fixtures(),checkpoint,0,'interface',10**12,manifest)
                after=collect.call_args_list
            for a,b in zip(before,after):
                self.assertEqual(a[3],b.args[3])
                self.assertEqual(a[6],b.args[6])
                self.assertTrue(a[1]['evaluation'])
            self.assertEqual(len(manifest['evaluations']),8)


if __name__=='__main__':unittest.main()
