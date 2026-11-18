"""Reward attribution and first-life boundaries, without a model or game server."""
import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.experiments.interrupt_screen import case
from training.config import ROOT
from training.interrupt_eval import REWARD_VERSION, score_case, decision_transitions
from training.interrupt_grpo import read_config, interface, evaluate


class InterruptPPOContracts(unittest.TestCase):
    def score(self, events, **kwargs):
        return score_case(events,exit_ms=1000,end_ms=31000,kills_by_type={'husk':0},
            target_type='',required_count=0,required_kills={},missing_target_penalty=-.2,
            **kwargs)

    def test_new_scores_exclude_respawn_damage_but_legacy_scores_remain_reproducible(self):
        events=[dict(seq=1,t=1100,type='hurt',damage=4,monster_damage=True),
                dict(seq=2,t=1200,type='death'),
                dict(seq=3,t=1200,type='hurt',damage=20,monster_damage=True),
                dict(seq=4,t=1300,type='death')]
        new=self.score(events,stop_at_first_death=True)
        self.assertEqual(new['deaths'],1)
        self.assertEqual(new['health_lost'],4)
        self.assertAlmostEqual(new['reward'],-1.4)
        old=self.score(events)
        self.assertEqual(old['deaths'],2)
        self.assertEqual(old['health_lost'],24)
        self.assertFalse(new['success'])

    def test_ppo_profile_keeps_actor_scene_and_reward_settings_shared(self):
        ppo=read_config(ROOT/'configs/interrupt/ppo-08b.json')
        grpo=read_config(ROOT/'configs/interrupt/grpo-08b.json')
        for key in ppo:
            if key!='algorithm':self.assertEqual(ppo[key],grpo[key],key)
        self.assertEqual(ppo['algorithm']['gamma'],1.)
        self.assertEqual(interface(ppo)['reward_version'],REWARD_VERSION)
        self.assertEqual(interface(ppo)['credit_assignment'],'tool-decision-ppo-v2')

    def record(self):
        events=[dict(seq=1,t=1500,type='hurt',damage=2,monster_damage=True),
                dict(seq=2,t=2500,type='hurt',damage=4,monster_damage=True),
                dict(seq=3,t=3500,type='hurt',damage=2,monster_damage=True),
                dict(seq=4,t=3600,type='death')]
        score=score_case(events,exit_ms=3000,end_ms=3600,kills_by_type={'husk':1},
            target_type='',required_count=0,required_kills={'husk':2},missing_target_penalty=-.2,
            stop_at_first_death=True)
        return dict(events=events,initial_event_cursor=0,kill_stats_before={'husk':0},
            decisions=[dict(started_ms=1000,start_event_seq=0,kill_stats_at_start={'husk':0}),
                       dict(started_ms=2000,start_event_seq=1,kill_stats_at_start={'husk':1}),
                       dict(started_ms=3000,start_event_seq=2,kill_stats_at_start={'husk':1})],
            terminal_event_seq=4,score_end_ms=3600,score=score)

    def test_damage_kill_and_delayed_exit_rewards_have_exact_decision_credit(self):
        record=self.record();transitions=decision_transitions(record)
        self.assertEqual(len(transitions),3)
        self.assertAlmostEqual(transitions[0]['reward'],.1)  # kill +.2, damage -.1
        self.assertAlmostEqual(transitions[1]['reward'],-.2)
        self.assertAlmostEqual(transitions[2]['reward'],-1.5) # death, damage, exit, quota
        self.assertEqual(transitions[0]['components']['missing_required_targets'],0)
        self.assertEqual(transitions[2]['components']['missing_required_targets'],-.2)
        self.assertAlmostEqual(sum(t['reward'] for t in transitions),record['score']['reward'])
        self.assertEqual([t['terminated'] for t in transitions],[False,False,True])

    def test_regressing_kill_counter_is_not_silently_assigned_a_negative_kill(self):
        record=self.record();record['decisions'][1]['kill_stats_at_start']['husk']=-1
        with self.assertRaisesRegex(ValueError,'Non-monotonic'):
            decision_transitions(record)

    def test_fixed_evaluation_is_frozen_uses_eval_split_and_creates_no_optimizer(self):
        from tests.test_interrupt_grpo import InterruptGRPOContracts
        episodes=InterruptGRPOContracts().group()*2
        episodes=copy.deepcopy(episodes)
        for e in episodes:
            e.update(split='eval',credit_assignment='frozen-evaluation',success=True,
                     score=dict(kills_by_type={'husk':1},deaths=0))
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as temporary:
            output=Path(temporary);output.rmdir()
            args=SimpleNamespace(config=ROOT/'configs/interrupt/grpo-08b.json',checkpoint=None,
                                 output=output,max_scenes=1,max_seconds=600)
            with patch('training.interrupt_grpo.gpu_idle',return_value={'test_only':True}), \
                 patch('training.interrupt_grpo.collect_group',return_value=episodes) as collect, \
                 patch('training.algorithms.update_group',side_effect=AssertionError('Evaluation updated weights')), \
                 patch('training.interrupt_grpo.signal.signal'),patch('training.interrupt_grpo.signal.alarm'):
                self.assertEqual(evaluate(args),0)
            manifest=json.loads((output/'manifest.json').read_text())
            self.assertFalse(manifest['training'])
            self.assertFalse(manifest['value_head_loaded'])
            self.assertEqual(manifest['summary']['optimizer_steps'],0)
            self.assertEqual(collect.call_args.args[3]['split'],'eval')
            self.assertIsNone(collect.call_args.args[4])
            self.assertFalse(list(output.rglob('optimizer.pt')))


class PostExitDeath(unittest.IsolatedAsyncioTestCase):
    async def test_first_followup_death_ends_window_without_scoring_respawn(self):
        events=[];stop_reads=0;stopped=False
        class Game:
            async def _post(self,path,**kwargs):
                nonlocal stop_reads,stopped
                if path=='/stop':stopped=True;return {}
                if path=='/events':
                    if stopped:
                        stop_reads+=1
                        if stop_reads==2:
                            t=time.time()*1000
                            events.extend([dict(seq=1,t=t,type='hurt',damage=4,monster_damage=True),
                                dict(seq=2,t=t+1,type='death'),
                                dict(seq=3,t=t+2,type='hurt',damage=20,monster_damage=True),
                                dict(seq=4,t=t+3,type='death')])
                    return dict(events=[e for e in events if e['seq']>kwargs['since']],
                                last_seq=len(events),has_more=False)
                raise AssertionError(path)
            async def observe(self):return dict(connected=True,alive=True,health=20)
            async def close(self):pass
        game=Game()
        async def prepare(*args):return game,await game.observe(),await game.observe(),{'husk':0},0
        runtime=SimpleNamespace(prepare_generated=prepare,sampling_seed=1,max_turns=1,
                                episode_seconds=30,stats=lambda:{'husk':0})
        class Client:
            def reset_case(self,seed):pass
            async def complete(self,*args):
                return dict(message=dict(role='assistant',content=None,tool_calls=[dict(id='exit',type='function',
                    function=dict(name='switch_mode',arguments=json.dumps(dict(mode='task',payload=None))))]))
        async def direct(function,*args):return function(*args)
        spec=dict(version='interrupt-scenes-v2',id='post-exit-death',mission=dict(required_kills={}))
        with tempfile.TemporaryDirectory() as temporary:
            with patch('scripts.experiments.interrupt_screen.asyncio.to_thread',direct):
                result=await asyncio.wait_for(case(runtime,spec,Client(),Path(temporary)/'case',time.monotonic()+100),2)
        self.assertEqual(result['status'],'finished',result.get('error'))
        self.assertEqual(result['ending'],'death_after_exit')
        self.assertEqual(result['score']['deaths'],1)
        self.assertEqual(result['score']['health_lost'],4)
        self.assertEqual(result['terminal_event_seq'],2)
        self.assertEqual(result['reward_version'],REWARD_VERSION)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'CPU Torch/Transformers required')
class Qwen35CriticCPU(unittest.TestCase):
    def test_hybrid_qwen35_has_pre_decision_values_and_real_ppo_gradients(self):
        import torch
        from transformers import Qwen3_5Config,Qwen3_5TextConfig,Qwen3_5VisionConfig,Qwen3_5ForConditionalGeneration
        from peft import LoraConfig,get_peft_model
        from training.objective import completion_statistics, completion_statistics_batch
        from training.algorithms import trainable_parameters,update_group
        from tests.test_interrupt_grpo import InterruptGRPOContracts
        text=Qwen3_5TextConfig(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,layer_types=['linear_attention','full_attention'],
            linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=2,linear_num_value_heads=2,
            max_position_embeddings=32,rope_parameters=dict(rope_type='default',rope_theta=10000.,
                partial_rotary_factor=1.,mrope_section=[1,1,2],mrope_interleaved=True))
        vision=Qwen3_5VisionConfig(depth=1,hidden_size=32,intermediate_size=64,num_heads=4,
            patch_size=2,temporal_patch_size=1,spatial_merge_size=1,out_hidden_size=32,num_position_embeddings=16)
        config=Qwen3_5Config(text_config=text.to_dict(),vision_config=vision.to_dict(),
            image_token_id=30,video_token_id=31,vision_start_token_id=29,vision_end_token_id=28)
        model=Qwen3_5ForConditionalGeneration(config);model.requires_grad_(False)
        model=get_peft_model(model,LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj','in_proj_qkv','out_proj'],task_type='CAUSAL_LM'))
        model.eval();head=torch.nn.Linear(32,1)
        policy=SimpleNamespace(model=model,value_head=head,trainable=True,version=0)
        with torch.no_grad():
            _,before=completion_statistics(model,[0,1],[2,3],head)
            _,changed_completion=completion_statistics(model,[0,1],[4,1],head)
        self.assertTrue(torch.allclose(before,changed_completion,atol=1e-6))
        # Exercise real hybrid attention with unequal prompt/completion lengths,
        # including a zero token in a real prompt (padding is mask-based).
        prompts=[[0,1],[1,4,0,2],[3]]
        completions=[[2,3],[4],[1,2,4]]
        scalar=[completion_statistics(model,p,c,head) for p,c in zip(prompts,completions)]
        batched=completion_statistics_batch(model,prompts,completions,head)
        for (old_probs,old_value),(new_probs,new_value) in zip(scalar,batched):
            torch.testing.assert_close(old_probs,new_probs,atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(old_value,new_value,atol=1e-5,rtol=1e-5)
        scalar_loss=sum(probs.mean()+value.square() for probs,value in scalar)
        scalar_loss.backward()
        parameters=list(model.parameters())+list(head.parameters())
        expected=[p.grad.clone() if p.grad is not None else None for p in parameters]
        model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True)
        sum(probs.mean()+value.square() for probs,value in batched).backward()
        for parameter,gradient in zip(parameters,expected):
            if gradient is not None:torch.testing.assert_close(parameter.grad,gradient,atol=1e-5,rtol=1e-4)
        self.assertEqual(len(model.get_output_embeddings()._forward_pre_hooks),0)
        model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True)
        episodes=InterruptGRPOContracts().group()
        for i,e in enumerate(episodes):
            ids=[2,3] if i==0 else [4,1]
            with torch.no_grad():probs,value=completion_statistics(model,[0,1],ids,head)
            reward=float(i==0)
            e['reward']=reward
            e['steps']=[dict(sample=dict(policy_version=0,prompt_ids=[0,1],completion_ids=ids,
                completion_mask=[1,1],old_logprobs=probs.tolist(),old_value=float(value),reference_logprobs=None),
                transition=dict(reward=reward))]
        base={n:p.clone() for n,p in model.named_parameters() if not p.requires_grad}
        actor={n:p.clone() for n,p in model.named_parameters() if p.requires_grad}
        critic=head.weight.detach().clone()
        optimizer=torch.optim.AdamW(trainable_parameters(policy),lr=.001)
        settings=dict(epochs_per_group=1,clip_range=.2,kl_beta=0.,max_grad_norm=1.)
        algorithm=read_config(ROOT/'configs/interrupt/ppo-08b.json')['algorithm']
        algorithm.pop('minibatch_episodes')
        algorithm.update(minibatch_decisions=16,microbatch_decisions=2)
        update=update_group(policy,optimizer,episodes,settings,algorithm=algorithm)
        self.assertEqual(update['optimizer_steps'],1)
        self.assertFalse(torch.equal(critic,head.weight))
        self.assertTrue(any(not torch.equal(actor[n],p) for n,p in model.named_parameters() if n in actor))
        self.assertTrue(all(torch.equal(base[n],p) for n,p in model.named_parameters() if n in base))


if __name__=='__main__':unittest.main()
