"""Offline local-map configuration and actual harness-request checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from harness.config import read_config
from harness.game import GameClient
from harness.local_map import LOCAL_MAP_VERSION
from harness.model import ChatModel
from harness.runner import HarnessOptions, Mode, ModeOptions, run_harness
from training.alternating import stage_config
from tests.world_contract_fixtures import load_fresh_alternating as load_config
from training.survival import interface, validate_config
from training.survival_eval import evaluation_config

ROOT = Path(__file__).resolve().parents[1]


class LocalMapTests(unittest.IsolatedAsyncioTestCase):
    async def test_documented_block_queries_preserve_layers_mapping_and_default_dimensions(self):
        import httpx
        names = [
            'air', 'cave_air', 'void_air', 'grass_block', 'oak_log', 'stone', 'coal_ore', 'deepslate_iron_ore', 'ancient_debris',
            'oak_leaves', 'water', 'lava', 'fire', 'soul_fire', 'stone_bricks', None, 'end_stone', 'oak_slab',
            'crimson_hyphae', 'warped_stem', 'oak_planks', 'mud', 'smooth_basalt', 'redstone_block', 'air', 'wooden_door', 'blackstone',
        ]
        points = [(x, y, z) for y in range(62, 65) for z in range(-3, 0) for x in range(-2, 1)]
        blocks = dict(zip(points, names))
        queries = []

        async def respond(request):
            self.assertEqual(request.url.path, '/get_block')
            body = json.loads(request.content)
            queries.append(tuple(body['pos']))
            name = blocks.get(tuple(body['pos']))
            if name is None:
                return httpx.Response(200, json=dict(ok=False, error=dict(code='not_loaded', message='Not loaded')))
            return httpx.Response(200, json=dict(ok=True, result=dict(name=name, pos=body['pos'])))

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            game = GameClient(None, None, client, 'http://game.test', local_map=dict(radius=1, y_offsets=[-1, 0, 1]))
            mapped = await game._read_local_map([-.25, 63.75, -1.25])
            self.assertEqual(mapped, dict(origin=[-1, 63, -2], radius=1, layers=[
                dict(dy=-1, rows=['. . .', '土 木 石', '矿 矿 矿']),
                dict(dy=0, rows=['叶 水 熔', '火 火 ?', '? 石 ?']),
                dict(dy=1, rows=['木 木 木', '土 石 ?', '. ? 石']),
            ]))
            self.assertEqual(set(queries), set(points))
            queries.clear()
            defaults = await GameClient(None, None, client, 'http://game.test')._read_local_map([-.25, 63.75, -1.25])
        self.assertEqual(len(queries), 243)
        self.assertEqual(set(queries), {(x, y, z) for y in range(62, 65) for z in range(-6, 3) for x in range(-5, 4)})
        self.assertEqual([layer['dy'] for layer in defaults['layers']], [-1, 0, 1])
        self.assertTrue(all(len(layer['rows']) == 9 and all(len(row.split(' ')) == 9 for row in layer['rows']) for layer in defaults['layers']))

    async def test_refresh_reaches_all_modes_and_history_keeps_only_current_map(self):
        import httpx
        block = ['矿']
        queries, requests, summaries = [], [], []

        async def respond(request):
            path = request.url.path
            if path == '/get_block':
                body = json.loads(request.content)
                queries.append(body)
                name = ('coal_ore' if block[0] == '矿' else 'stone') if body['pos'] == [-1, 63, -2] else 'air'
                result = dict(name=name, pos=body['pos'])
            elif path == '/find_blocks':
                body = json.loads(request.content)
                summaries.append(body)
                names = ['stone', 'coal_ore'] if block[0] == '矿' else []
                result = dict(radius=8, scanned=len(names), blocks={
                    name: dict(count=1, nearest=[-1, 63, -2], dist=0) for name in names})
            else:
                result = {
                    '/status': dict(pos=[-.25, 63.75, -1.25], dimension='overworld', health=20),
                    '/inventory': dict(items=[], armor={}, held=None, empty_slots=36),
                    '/get_entities': dict(entities=[]),
                }[path]
            return httpx.Response(200, json=dict(ok=True, result=result))

        async def respond_model(request):
            body = json.loads(request.content)
            requests.append((Mode(body['model']), body['messages']))
            index = len(requests)
            if index == 1:
                block[0] = '石'
                name, args = 'check', {}
            elif index < 5:
                target = {2: 'thinking', 3: 'interrupt', 4: 'task'}[index]
                name, args = 'switch_mode', dict(mode=target, payload='continue')
            else:
                return httpx.Response(200, json=dict(choices=[dict(message=dict(role='assistant', content='finished'))]))
            message = dict(role='assistant', content=None, tool_calls=[
                dict(id=str(index), type='function', function=dict(name=name, arguments=json.dumps(args)))])
            return httpx.Response(200, json=dict(choices=[dict(message=message)]))

        async def execute(call, args): return dict(tool='check', status='succeeded')
        check = dict(name='check', parameters=dict(type='object', properties={}, required=[]))
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client, \
                   httpx.AsyncClient(transport=httpx.MockTransport(respond_model)) as model_client:
            game = GameClient(None, None, client, 'http://game.test')
            profiles = {mode: ModeOptions(model=ChatModel(
                dict(endpoint_env='E', model_env='M', api_key_env='K', timeout_ms=1000, max_completion_tokens=50),
                env=dict(E='http://model.test/v1/chat/completions', M=mode.value), client=model_client),
                prompt='test', observe=game.observe, tools=[check] if mode == Mode.TASK else [], execute=execute) for mode in Mode}
            await run_harness(HarnessOptions(modes=profiles, max_turns=5))
        self.assertEqual(len(queries), 5 * 243)
        self.assertEqual(summaries, [dict(radius=8)] * 5)
        expected = {(x, y, z) for y in range(62, 65) for z in range(-6, 3) for x in range(-5, 4)}
        for start in range(0, len(queries), 243):
            self.assertEqual({tuple(query['pos']) for query in queries[start:start+243]}, expected)
        self.assertEqual({mode for mode, _ in requests}, set(Mode))
        for index, (_, messages) in enumerate(requests):
            self.assertEqual(sum(message['content'].count('"local_map"') for message in messages if message.get('content')), 1)
            state = json.loads(messages[-1]['content'])['state']
            expected = '矿' if index == 0 else '石'
            self.assertEqual(state['local_map']['layers'][1]['rows'][4].split(' ')[4], expected)
            self.assertEqual(set(state['local_map']), {'origin', 'radius', 'layers'})
            self.assertEqual(state['nearby_blocks'], dict(radius=8, scope='client_loaded',
                exposed_only=True, names=['coal_ore', 'stone'] if index == 0 else []))

    def test_harness_defaults_and_shared_training_evaluation_settings_record_interface_identity(self):
        original = ROOT/'configs/harness/example.json'
        data = json.loads(original.read_text())
        data.pop('local_map')
        data['environment'] = str((original.parent/data['environment']).resolve())
        for mode in data['modes'].values():
            mode['prompt_file'] = str((original.parent/mode['prompt_file']).resolve())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'harness.json'; path.write_text(json.dumps(data))
            config, *_ = read_config(path)
        self.assertEqual(config['local_map'], dict(radius=4, y_offsets=[-1, 0, 1]))
        shared = load_config(ROOT/'configs/rl/survival-alternating-9b.json',
                             ['training.local_map.radius=1', 'training.local_map.y_offsets=[0,2]'])
        checkpoints = {role: None for role in shared['roles']}
        stage = validate_config(stage_config(shared, 'task', checkpoints, 0, shared['world_seed_start']))
        evaluation = evaluation_config(shared, checkpoints)
        expected = dict(radius=1, y_offsets=[0, 2])
        self.assertEqual(stage['local_map'], expected)
        self.assertEqual(evaluation['local_map'], expected)
        contract = interface(stage)
        self.assertEqual(contract['local_map'], expected)
        self.assertEqual(contract['local_map_format'], LOCAL_MAP_VERSION)
        self.assertEqual(contract['nearby_blocks'], dict(version='client-loaded-exposed-names-v1', radius=8))
        changed = copy.deepcopy(stage); changed['local_map']['radius'] = 2
        self.assertNotEqual(interface(changed)['role_sha256'], contract['role_sha256'])
