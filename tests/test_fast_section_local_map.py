"""Unit tests for fast /get_section local_map path and fallback in harness/game.py."""
import os
import unittest
from unittest.mock import AsyncMock, patch

from harness.game import GameClient
from harness.local_map import character
from harness.runner import HarnessError, TransportError


class FastSectionLocalMapTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_get_section_and_maps_occluded_to_stone(self):
        calls = []

        async def fake_post(path, **kwargs):
            calls.append((path, kwargs))
            if path == '/get_section':
                palette = ['occluded', 'air', 'water', 'oak_log']
                cells = [0] * 4096
                cells[(0 << 8) | (5 << 4) | 5] = 1
                cells[(0 << 8) | (5 << 4) | 6] = 2
                cells[(1 << 8) | (5 << 4) | 5] = 3
                return {'encoding': 'flat', 'palette': palette, 'data': cells}
            raise AssertionError(f'Unexpected call: {path}')

        with patch.dict(os.environ, {'AIMC_FAST_SECTION_LOCAL_MAP': '1'}):
            game = GameClient(None, None, None, 'http://127.0.0.1:18081/api/v1', local_map={'radius': 1, 'y_offsets': [0, 1]})
            game._post = AsyncMock(side_effect=fake_post)
            lm = await game._read_local_map([5.2, 64.0, 5.8])

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], '/get_section')
        self.assertEqual(lm['origin'], [5, 64, 5])
        S, W, M = character('stone'), character('water'), character('oak_log')
        self.assertEqual(lm['layers'][0]['rows'][1], f'{S} . {W}')
        self.assertEqual(lm['layers'][1]['rows'][1], f'{S} {M} {S}')

    async def test_falls_back_to_get_block_when_unknown_api(self):
        seen_paths = []

        async def fake_post(path, **kwargs):
            seen_paths.append(path)
            if path == '/get_section':
                raise TransportError('unknown_api', 'not supported')
            if path == '/get_block':
                return {'name': 'grass_block'}
            raise AssertionError(f'Unexpected path: {path}')

        with patch.dict(os.environ, {'AIMC_FAST_SECTION_LOCAL_MAP': '1'}):
            game = GameClient(None, None, None, 'http://127.0.0.1:18081/api/v1', local_map={'radius': 0, 'y_offsets': [0]})
            game._post = AsyncMock(side_effect=fake_post)
            lm1 = await game._read_local_map([0.5, 64.0, 0.5])
            lm2 = await game._read_local_map([0.5, 64.0, 0.5])

        G = character('grass_block')
        self.assertEqual(lm1['layers'][0]['rows'], [G])
        self.assertEqual(lm2['layers'][0]['rows'], [G])
        self.assertEqual(seen_paths.count('/get_section'), 1)
        self.assertEqual(seen_paths.count('/get_block'), 2)

    async def test_not_loaded_section_maps_to_question_mark(self):
        async def fake_post(path, **kwargs):
            if path == '/get_section':
                raise HarnessError('not_loaded', 'chunk not loaded')
            raise AssertionError(f'Unexpected path: {path}')

        with patch.dict(os.environ, {'AIMC_FAST_SECTION_LOCAL_MAP': '1'}):
            game = GameClient(None, None, None, 'http://127.0.0.1:18081/api/v1', local_map={'radius': 0, 'y_offsets': [0]})
            game._post = AsyncMock(side_effect=fake_post)
            lm = await game._read_local_map([0.5, 64.0, 0.5])

        self.assertEqual(lm['layers'][0]['rows'], ['?'])


if __name__ == '__main__':
    unittest.main()
