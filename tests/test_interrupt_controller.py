"""A late model reply must not act in a dead/respawned interrupt episode."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.experiments.interrupt_screen import case


class ControllerDeathRace(unittest.IsolatedAsyncioTestCase):
    async def check(self,name,death_at):
        events=[];executed=[];posts=[]
        def death():
            events.append(dict(seq=1,type='death',t=time.time()*1000))
        class Game:
            async def _post(self,path,**kwargs):
                posts.append(path)
                if path=='/events':
                    unseen=[e for e in events if e['seq']>kwargs['since']]
                    return dict(events=unseen,last_seq=len(events),has_more=False)
                if path=='/stop' and death_at=='stop':death()
                return {}
            async def observe(self):
                # A respawn may already look healthy. The death event remains terminal.
                return dict(connected=True,alive=True,health=20)
            async def execute(self,*args):
                executed.append(args);raise AssertionError('A dead episode must never execute a tool')
            async def close(self):pass
        game=Game()
        async def prepare(*args):return game,await game.observe(),await game.observe(),dict(husk=0),0
        runtime=SimpleNamespace(prepare_generated=prepare,sampling_seed=1,max_turns=1,episode_seconds=30,stats=lambda:dict(husk=0))
        class Client:
            def reset_case(self,seed):pass
            async def complete(self,*args):
                if death_at=='generation':death()
                arguments=dict(mode='task',payload=None) if name=='switch_mode' else dict(entity_id=3)
                return dict(message=dict(role='assistant',content=None,tool_calls=[dict(id='late',type='function',function=dict(name=name,arguments=json.dumps(arguments)))]))
        spec=dict(version='interrupt-scenes-v2',id='test-death-race',mission=dict(required_kills={}))
        async def synchronous_stats(function,*args):return function(*args)
        with tempfile.TemporaryDirectory() as temporary:
            # Fake stats are constant, so no thread/executor is needed here.
            with patch('scripts.experiments.interrupt_screen.asyncio.to_thread',synchronous_stats):
                result=await case(runtime,spec,Client(),Path(temporary)/'case',time.monotonic()+100)
        self.assertEqual(result['status'],'finished',result.get('error'))
        self.assertEqual(result['ending'],'death')
        self.assertIsNone(result['exit_ms'])
        self.assertEqual(result['score']['deaths'],1)
        self.assertEqual(result['decisions'][0]['execution_skipped'],'death_before_dispatch' if death_at=='generation' else 'death_before_exit')
        self.assertEqual(executed,[])
        if death_at=='generation':self.assertNotIn('/stop',posts)

    async def test_late_exit_does_not_start_a_respawn_followup(self):
        await self.check('switch_mode','generation')

    async def test_late_attack_is_not_executed(self):
        await self.check('attack_entity','generation')

    async def test_death_during_stop_is_not_accepted_as_an_exit(self):
        await self.check('switch_mode','stop')


if __name__=='__main__':unittest.main()
