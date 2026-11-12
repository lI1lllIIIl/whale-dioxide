import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

from scripts.experiments.interrupt_screen import execute_with_budget
from scripts.experiments.interrupt_finish_simple_learning import compatible_controller_repair,equal_state
from scripts.experiments.interrupt_simple_learning import learning_config
from training.config import ROOT


class TimeoutStopContracts(unittest.IsolatedAsyncioTestCase):
    async def test_episode_timeout_stops_action_without_cancelling_event_session(self):
        stopped=asyncio.Event();cancelled=False
        class Game:
            async def execute(self,call,args):
                nonlocal cancelled
                try:await stopped.wait()
                except asyncio.CancelledError:cancelled=True;raise
                return dict(tool='navigate',status='failed',error=dict(code='interrupted'))
            async def _post(self,path,**body):
                if path=='/stop':stopped.set();return {'stopped':True}
                if path=='/events':return {'events':[]}
                raise AssertionError(path)
        game=Game();result,expired=await execute_with_budget(game,{}, {},.001)
        self.assertTrue(expired);self.assertFalse(cancelled)
        self.assertEqual(result['error']['code'],'interrupted')
        self.assertEqual(await game._post('/events'),{'events':[]})

    async def test_external_cancellation_still_drains_the_action(self):
        cancelled=asyncio.Event()
        class Game:
            async def execute(self,*args):
                try:await asyncio.Event().wait()
                finally:cancelled.set()
        task=asyncio.create_task(execute_with_budget(Game(),{}, {},10))
        await asyncio.sleep(.001);task.cancel()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertTrue(cancelled.is_set())


class ControllerMigrationContracts(unittest.TestCase):
    def test_only_declared_timeout_controller_repair_is_compatible(self):
        old=dict(controller_version='interrupt-control-v3-first-life',controller_sha256='old',prompt='same',reward='same')
        new=dict(old,controller_version='interrupt-control-v4-action-deadline-stop',controller_sha256='new')
        self.assertEqual(set(compatible_controller_repair(old,new)),{'controller_version','controller_sha256'})
        for key in ('prompt','reward'):
            bad=dict(new);bad[key]='changed'
            with self.assertRaises(ValueError):compatible_controller_repair(old,bad)


@unittest.skipUnless(importlib.util.find_spec('torch'),'CPU Torch required')
class InterruptCheckpointRoundtrip(unittest.TestCase):
    def test_interrupt_restores_actor_critic_optimizer_rng_and_reward_identity(self):
        import torch
        from training.checkpoint import save_checkpoint,restore_checkpoint,rng_state
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
            path=Path(tmp);model=torch.nn.Linear(2,2);head=torch.nn.Linear(2,1)
            policy=SimpleNamespace(model=model,value_head=head,version=60,metadata={})
            optimizer=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=1e-5)
            loss=head(model(torch.ones(1,2))).square().sum();loss.backward();optimizer.step();optimizer.zero_grad()
            def save(directory):
                directory.mkdir();torch.save(model.state_dict(),directory/'actor.pt');torch.save(head.state_dict(),directory/'value_head.pt')
            def load(directory):
                model.load_state_dict(torch.load(directory/'actor.pt',weights_only=True));head.load_state_dict(torch.load(directory/'value_head.pt',weights_only=True))
                policy.version=json.loads((directory.parent/'checkpoint.json').read_text())['policy_version']
            policy.save=save;policy.load_training_adapter=load
            config=learning_config('ppo',32,3600,'4b')
            saved_optimizer=copy.deepcopy(optimizer.state_dict());saved_model=copy.deepcopy(model.state_dict());saved_head=copy.deepcopy(head.state_dict())
            record=save_checkpoint(path,policy,optimizer,config,'original-interface',30)
            saved_rng=rng_state();random.random();torch.rand(1)
            with torch.no_grad():
                for p in list(model.parameters())+list(head.parameters()):p.add_(1)
            policy.version=99
            self.assertEqual(restore_checkpoint(path,policy,optimizer,config,'original-interface'),30)
            self.assertEqual(policy.version,60);self.assertTrue(equal_state(saved_optimizer,optimizer.state_dict()))
            self.assertTrue(equal_state(saved_model,model.state_dict()));self.assertTrue(equal_state(saved_head,head.state_dict()))
            self.assertTrue(equal_state(saved_rng,rng_state()))
            record['reward_source_sha256']='wrong';(path/'checkpoint.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'Reward source'):restore_checkpoint(path,policy,optimizer,config,'original-interface')


if __name__=='__main__':unittest.main()
