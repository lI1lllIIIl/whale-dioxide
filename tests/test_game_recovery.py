import asyncio
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from harness.game import GameClient
from harness.game_tools import execute
from harness.runner import HarnessError, TransportError


class ReconnectTests(unittest.IsolatedAsyncioTestCase):
    def client(self):
        transport = SimpleNamespace(aclose=AsyncMock())
        game = GameClient(None, None, transport, 'http://unused')
        game.connected = True
        game._post = AsyncMock()
        game._ready = AsyncMock(return_value=dict(ready=True))
        return game

    async def test_observation_reconnects_without_rebaselining_reward_or_closing_http(self):
        game = self.client()
        game.tracker.deaths = 2
        game.tracker.credited = dict(crafting_table=None)
        game._observe = AsyncMock(side_effect=[TransportError('not_connected', 'Disconnected'), dict(ready=True)])
        self.assertEqual(await game.observe(), dict(ready=True))
        game._post.assert_awaited_once_with('/connect')
        self.assertEqual(game.tracker.deaths, 2)
        self.assertEqual(game.tracker.credited, dict(crafting_table=None))
        self.assertFalse(game.closed)

    async def test_disconnected_mutation_is_reported_and_never_replayed(self):
        game = self.client()
        game._step = AsyncMock(side_effect=TransportError('not_connected', 'Disconnected'))
        result = await game.rpc('step', call_id='dig-1', tool='dig_block', args=dict(position=dict(x=1,y=64,z=0)))
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['error']['code'], 'connection_lost')
        self.assertFalse(result['error']['details']['action_replayed'])
        self.assertEqual(game._step.await_count, 1)
        game._post.assert_awaited_once_with('/connect')
        self.assertFalse(game.closed)

    async def test_progress_cancellation_preserves_service_and_event_cursor(self):
        game = self.client()
        game.tracker.cursor = 12
        game._progress = AsyncMock(side_effect=asyncio.CancelledError)
        with self.assertRaises(asyncio.CancelledError): await game.progress()
        self.assertFalse(game.closed)
        self.assertEqual(game.tracker.cursor, 12)
        game.client.aclose.assert_not_awaited()


class RecoveryAPI:
    def __init__(self):
        self.death = dict(pos=[0,64,0],dimension='overworld',t=1,items=dict(oak_log=3))
        self.state = dict(pos=[0,64,0],dimension='overworld',alive=True,ready=True,last_death=self.death)
        self.inventory = {}
        self.entities = [dict(id=2,pos=[1,64,0],type='item',name='item')]
        self.moves = []
        self.failure = None
        self.pickup = True

    async def _ready(self): return copy.deepcopy(self.state)

    async def _request(self, method, path):
        if path == '/status': return copy.deepcopy(self.state)
        if path == '/inventory': return dict(items=[dict(name=n,count=c) for n,c in self.inventory.items()])
        raise AssertionError(path)

    async def _post(self, path, **body):
        if path == '/get_entities': return dict(entities=copy.deepcopy(self.entities))
        if path == '/move_to':
            self.moves.append(body)
            if self.pickup: self.inventory = dict(oak_log=3)
            if self.failure: raise self.failure
            return {}
        raise AssertionError(path)

    async def wait_action(self, seconds): await asyncio.sleep(seconds)


class DeathDropTests(unittest.IsolatedAsyncioTestCase):
    async def test_recovery_uses_observed_item_entity_and_confirms_inventory_after_path_failure(self):
        game = RecoveryAPI()
        game.failure = HarnessError('path_not_found', 'Item picked up before path goal completed')
        result = await execute(game, 'recover_drops', {})
        self.assertEqual(result['recovered'], dict(oak_log=3))
        self.assertTrue(result['complete'])
        self.assertEqual(game.moves[0]['entity_id'], 2)
        self.assertNotIn('y', game.moves[0])
        self.assertEqual(result['attempts'][0]['error']['code'], 'path_not_found')

    async def test_missing_or_other_dimension_drops_do_not_invent_recovery(self):
        game = RecoveryAPI(); game.entities = []
        result = await execute(game, 'recover_drops', {})
        self.assertFalse(result['complete'])
        self.assertEqual(result['missing'], dict(oak_log=3))
        self.assertEqual(result['recovered'], {})
        self.assertEqual(game.moves, [])
        game.state['dimension'] = 'the_nether'
        with self.assertRaises(HarnessError) as error: await execute(game, 'recover_drops', {})
        self.assertEqual(error.exception.code, 'wrong_dimension')
        self.assertEqual(game.moves, [])

    async def test_legacy_death_without_dimension_does_not_assume_current_dimension(self):
        game = RecoveryAPI()
        game.death.pop('dimension')
        with self.assertRaises(HarnessError) as error:
            await execute(game, 'recover_drops', {})
        self.assertEqual(error.exception.code, 'unknown_death_dimension')
        self.assertEqual(game.moves, [])

    async def test_unknown_death_inventory_still_collects_observed_drops_without_claiming_a_known_total(self):
        game=RecoveryAPI();game.death.pop('items')
        result=await execute(game,'recover_drops',{})
        self.assertEqual(result['recovered'],dict(oak_log=3))
        self.assertIsNone(result['missing'])
        self.assertIsNone(result['complete'])

    async def test_recovery_stops_on_damage_without_trying_the_next_drop(self):
        game = RecoveryAPI(); game.pickup = False
        game.entities.append(dict(id=3,pos=[2,64,0]))
        game.failure = HarnessError('interrupted', 'Hurt')
        game.failure.details = dict(interrupted_by='hurt')
        with self.assertRaises(HarnessError) as error: await execute(game, 'recover_drops', {})
        self.assertEqual(error.exception.details['interrupted_by'], 'hurt')
        self.assertEqual(error.exception.details['recovered'], {})
        self.assertEqual(len(game.moves), 1)

    async def test_distant_death_uses_horizontal_travel_instead_of_a_guessed_height(self):
        game = RecoveryAPI();game.state['pos']=[20,70,0]
        result=await execute(game,'recover_drops',{})
        self.assertEqual({k:game.moves[0][k] for k in ('x','z','range')},dict(x=0,z=0,range=2))
        self.assertNotIn('y',game.moves[0])
        self.assertTrue(result['complete'])
