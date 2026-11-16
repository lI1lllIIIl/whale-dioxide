"""Offline entity transport and model-input checks, without Minecraft or inference."""
import copy
import json
import unittest

from harness.context import clean
from harness.game import GameClient
from harness.interrupts import InterruptManager
from harness.runner import HarnessOptions, Mode, ModeOptions, run_harness


ORIGIN = dict(x=.125, y=64, z=-.375)
HEADINGS = dict(N=(0, -1), NE=(1, -1), E=(1, 0), SE=(1, 1), S=(0, 1), SW=(-1, 1), W=(-1, 0), NW=(-1, -1))


def entity(identity, name, dx, dz, kind='animal'):
    return dict(id=identity, name=name, type=kind,
                pos=[ORIGIN['x'] + dx, ORIGIN['y'], ORIGIN['z'] + dz])


def population():
    result = [entity(index + 1, 'cow', 1 + index / 100, 0) for index in range(60)]
    for index, (dx, dz) in enumerate(HEADINGS.values()):
        # Deliberately unsorted; nearest selection must use exact distance.
        for offset, distance in enumerate((20, 2.0009, 2.0001)):
            result.append(entity(100 + 3 * index + offset, 'skeleton', dx * distance, dz * distance, 'hostile'))
    result.append(entity(200, 'skeleton', 0, -32, 'hostile'))
    return result


class EntityObservationTests(unittest.IsolatedAsyncioTestCase):
    async def test_complete_http_population_reaches_model_as_compass_counts_and_nearest_pairs(self):
        import httpx
        raw = population()
        requests = []

        async def respond(request):
            requests.append((request.url.path, json.loads(request.content or '{}')))
            if request.url.path == '/get_block':
                return httpx.Response(200, json=dict(ok=True, result=dict(name='air', pos=json.loads(request.content)['pos'])))
            values = {
                '/status': dict(pos=[.12, 64, -.38], dimension='overworld', health=20),
                '/inventory': dict(items=[], armor={}, held=None, empty_slots=36),
                '/get_entities': dict(radius=32, origin=list(ORIGIN.values()), entities=raw),
                '/find_blocks': dict(radius=8, scanned=0, blocks={}),
            }
            return httpx.Response(200, json=dict(ok=True, result=values[request.url.path]))

        class Model:
            async def complete(self, messages, tools):
                self.state = json.loads(messages[-1]['content'])['state']
                return dict(message=dict(role='assistant', content='finished'))

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            game = GameClient(None, None, client, 'http://game.test')
            state = await game.observe()
            original = copy.deepcopy(state)
            self.assertEqual(len(state['nearby_entities']), 85)
            self.assertIn(('/get_entities', dict(radius=32)), requests)
            model = Model()
            async def observe(): return state
            options = HarnessOptions(modes={mode: ModeOptions(model=model, prompt='test', observe=observe)
                                            for mode in Mode}, max_turns=1)
            await run_harness(options)
        summary = model.state['nearby_entities']
        self.assertEqual(summary['count'], 85)
        self.assertEqual(summary['radius'], 32)
        self.assertEqual(summary['origin'], dict(x=.12, y=64, z=-.38))
        self.assertEqual(tuple(summary['sectors']), tuple(HEADINGS))
        self.assertEqual(sum(group['count'] for sector in summary['sectors'].values() for group in sector.values()), 85)
        for index, direction in enumerate(HEADINGS):
            group = summary['sectors'][direction]['skeleton']
            self.assertEqual(group['count'], 4 if direction == 'N' else 3)
            self.assertEqual([e['id'] for e in group['nearest']], [102 + 3 * index, 101 + 3 * index])
            self.assertEqual(group['nearest'][0]['position'], dict(zip(('x', 'y', 'z'),
                [round(value, 2) for value in raw[60 + 3 * index + 2]['pos']])))
        self.assertEqual(summary['sectors']['E']['cow']['count'], 60)
        self.assertEqual(len(summary['sectors']['E']['cow']['nearest']), 2)
        self.assertEqual(state, original)
        self.assertEqual(clean(model.state), model.state)

    async def test_interrupt_handoffs_group_all_entities_but_keep_raw_private_snapshot(self):
        raw = population()
        state = dict(position=ORIGIN, dimension='overworld', local_map=dict(origin=[0, 64, -1], radius=0, layers=[]), nearby_entities=[
            {**e, 'position': dict(zip(('x', 'y', 'z'), e['pos']))} for e in raw])
        now = [0]
        manager = InterruptManager(clock=lambda: now[0], quiet_seconds=1)
        entry = json.loads(manager.enter(Mode.TASK, state, phase='generation'))
        self.assertEqual(entry['entry_observation']['nearby_entities']['count'], 85)
        self.assertNotIn('local_map', entry['entry_observation'])
        self.assertEqual(manager.frame['entry_observation']['local_map'], state['local_map'])
        self.assertEqual(len(manager.frame['entry_observation']['nearby_entities']), 85)
        now[0] = 2
        _, payload = manager.exit(Mode.TASK, 'resume', state)
        self.assertNotIn('local_map', json.loads(payload)['observation'])
        returned = json.loads(payload)['observation']['nearby_entities']
        self.assertEqual(returned['count'], 85)
        self.assertEqual(returned['sectors']['N']['skeleton']['count'], 4)
