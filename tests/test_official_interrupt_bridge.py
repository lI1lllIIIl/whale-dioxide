import asyncio
import json
import unittest
from unittest.mock import AsyncMock

from harness.interrupts import InterruptManager
from harness.official_interrupt import (
    OfficialTickInterruptRunner,
    RemoteTickPolicy,
    parse_interrupt_endpoint,
    run_official_interrupt,
)
from harness.runner import Mode


class _FakeGame:
    def __init__(self, *, die_on_step: int | None = None):
        self.calls = []
        self.step = 0
        self.die_on_step = die_on_step
        self.alive = True
        self.health = 16.0

    async def _request(self, method, path):
        self.calls.append((method, path, {}))
        if path == '/status':
            if self.die_on_step is not None and self.step >= self.die_on_step:
                self.alive = False
                self.health = 0.0
            return {
                'pos': [10.5, 64.0, 10.5],
                'yaw': 0.0,
                'pitch': 0.0,
                'health': self.health,
                'food': 18,
                'alive': self.alive,
                'in_water': False,
                'in_lava': False,
                'on_fire': False,
                'oxygen': 20,
                'blocking': False,
                'last_death': None if self.alive else {'t': 999},
            }
        if path == '/inventory':
            return {
                'items': [
                    {'name': 'iron_sword', 'count': 1, 'slot': 36},
                    {'name': 'cooked_beef', 'count': 3, 'slot': 37},
                    {'name': 'cobblestone', 'count': 16, 'slot': 38},
                ],
                'held': {'name': 'iron_sword', 'count': 1, 'slot': 36},
                'offhand': {'name': 'shield', 'count': 1, 'slot': 45},
                'armor': {'chest': {'name': 'iron_chestplate'}},
            }
        return {}

    async def _post(self, path, **body):
        self.calls.append(('POST', path, dict(body)))
        if path == '/get_entities':
            return {
                'entities': [
                    {'id': 42, 'type': 'hostile', 'name': 'skeleton', 'pos': [12.0, 64.0, 10.5], 'dist': 1.5, 'health': 20.0},
                ]
            }
        if path == '/get_section':
            # Minimal valid RLE 4096 air section
            return {'palette': ['air'], 'data': [[0, 4096]]}
        if path == '/posture':
            return {'blocking': bool(body.get('shield'))}
        if path == '/control' and body.get('hit'):
            self.step += 1
        return {'ok': True}

    async def observe(self):
        return {
            'position': {'x': 10.5, 'y': 64.0, 'z': 10.5},
            'health': self.health,
            'food': 18,
            'alive': self.alive,
            'last_death': None if self.alive else {'t': 999},
            'inventory': {'iron_sword': 1},
            'nearby_entities': [],
        }


class OfficialInterruptBridgeTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_endpoint(self):
        self.assertEqual(parse_interrupt_endpoint('127.0.0.1:19612'), ('127.0.0.1', 19612))
        self.assertEqual(parse_interrupt_endpoint('tcp://127.0.0.1:19613/'), ('127.0.0.1', 19613))
        self.assertEqual(parse_interrupt_endpoint('localhost'), ('localhost', 19612))

    async def test_remote_policy_shield_look_order_attack_and_handoff(self):
        scripted_actions = ['<\u4e3e\u76fe>', '<\u653b\u51fb1>', '<\u4ea4\u56de>']
        idx = {'i': 0}

        async def fake_serve(reader, writer):
            try:
                _ = await reader.readline()
                writer.write((json.dumps({'actions': scripted_actions, 'version': 1}) + '\n').encode())
                await writer.drain()
                while line := await reader.readline():
                    frame = json.loads(line.decode())
                    act = scripted_actions[min(idx['i'], len(scripted_actions) - 1)]
                    idx['i'] += 1
                    writer.write((json.dumps({'tick': frame['tick'], 'action': act}) + '\n').encode())
                    await writer.drain()
            finally:
                writer.close()

        server = await asyncio.start_server(fake_serve, '127.0.0.1', 0)
        port = server.sockets[0].getsockname()[1]
        game = _FakeGame()
        manager = InterruptManager(quiet_seconds=2.0)
        manager.enter(Mode.TASK, {'last_death': None, 'nearby_entities': []}, phase='generation')
        logs = []
        try:
            target, report = await run_official_interrupt(
                game, manager, 'world-test', lambda k, d: logs.append((k, d)),
                endpoint=f'127.0.0.1:{port}', decision_ms=10, window_seconds=5.0,
            )
        finally:
            server.close()
            await server.wait_closed()

        self.assertEqual(target, Mode.TASK)
        # Verify /look happened BEFORE /posture(shield=True)
        look_i = next(i for i, (_, p, b) in enumerate(game.calls) if p == '/look' and b.get('entity_id') == 42)
        sh_i = next(i for i, (_, p, b) in enumerate(game.calls) if p == '/posture' and b.get('shield') is True)
        self.assertLess(look_i, sh_i)
        # Verify attack sent via /control(hit=True) and cleanup happened
        self.assertTrue(any(p == '/control' and b.get('hit') is True for _, p, b in game.calls))
        self.assertTrue(any(p == '/posture' and b == {} for _, p, b in game.calls))
        self.assertTrue(any(k == 'official_interrupt_ticks' for k, _ in logs))

    async def test_remote_policy_refused_falls_back_cleanly_without_crash(self):
        game = _FakeGame()
        manager = InterruptManager(quiet_seconds=2.0)
        manager.enter(Mode.TASK, {'last_death': None, 'nearby_entities': []}, phase='generation')
        fb = AsyncMock(return_value={'status': 'succeeded', 'data': {'result': {'ok': True}}})
        logs = []
        target, _ = await run_official_interrupt(
            game, manager, 'world-test', lambda k, d: logs.append((k, d)),
            endpoint='127.0.0.1:1', fallback_executor=fb,
        )
        self.assertEqual(target, Mode.TASK)
        fb.assert_awaited_once()
        self.assertTrue(any(k == 'official_interrupt_fallback' for k, _ in logs))

    async def test_death_during_official_interrupt_returns_thinking_with_grace(self):
        async def fake_serve(reader, writer):
            try:
                _ = await reader.readline()
                writer.write((json.dumps({'actions': ['<\u653b\u51fb1>'], 'version': 1}) + '\n').encode())
                await writer.drain()
                while line := await reader.readline():
                    frame = json.loads(line.decode())
                    writer.write((json.dumps({'tick': frame['tick'], 'action': '<\u653b\u51fb1>'}) + '\n').encode())
                    await writer.drain()
            finally:
                writer.close()

        server = await asyncio.start_server(fake_serve, '127.0.0.1', 0)
        port = server.sockets[0].getsockname()[1]
        game = _FakeGame(die_on_step=1)
        manager = InterruptManager(quiet_seconds=2.0)
        manager.enter(Mode.TASK, {'last_death': None, 'nearby_entities': []}, phase='generation')
        try:
            target, report = await run_official_interrupt(
                game, manager, 'world-test', lambda *_: None,
                endpoint=f'127.0.0.1:{port}', decision_ms=10, window_seconds=5.0,
            )
        finally:
            server.close()
            await server.wait_closed()

        self.assertEqual(target, Mode.THINKING)
        self.assertIn('interrupt_death', report)


if __name__ == '__main__':
    unittest.main()

