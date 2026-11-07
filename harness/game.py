"""Async JSONL client for the existing TypeScript game executor. No world reset."""
import asyncio
import json
from pathlib import Path
import uuid
from .runner import TransportError

ROOT = Path(__file__).resolve().parents[1]


class GameClient:
    def __init__(self, process, stderr, timeout=310):
        self.process, self.stderr, self.timeout = process, stderr, timeout
        self.lock = asyncio.Lock()
        self.closed = False

    @classmethod
    async def start(cls, config_path, events_path, timeout=310):
        stderr = Path(events_path).open('x')
        try:
            process = await asyncio.create_subprocess_exec('node', str(ROOT/'src/environment/worker.ts'), str(config_path),
                cwd=ROOT, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=stderr, limit=1000000)
        except BaseException:
            stderr.close()
            raise
        return cls(process, stderr, timeout)

    async def rpc(self, method, **arguments):
        async with self.lock:
            if self.closed or self.process.returncode is not None:
                raise TransportError('game_transport', 'Game worker is closed')
            try:
                request_id = uuid.uuid4().hex
                self.process.stdin.write((json.dumps({'id': request_id, 'method': method, **arguments}, allow_nan=False)+'\n').encode())
                await self.process.stdin.drain()
                line = await asyncio.wait_for(self.process.stdout.readline(), self.timeout)
                result = json.loads(line)
                if result.get('id') != request_id or 'error' in result or 'result' not in result:
                    raise TransportError('game_rpc_error', 'Game RPC failed; inspect game-events.jsonl')
                return result['result']
            except BaseException as error:
                # A cancelled/timed-out RPC must not leave an action running or a stale reply queued.
                await self._terminate()
                if isinstance(error, (asyncio.CancelledError, TransportError)):
                    raise
                raise TransportError('game_transport', 'Game RPC channel failed; session closed') from error

    async def _terminate(self):
        if self.closed:
            return
        self.closed = True
        if self.process.returncode is None:
            try:
                self.process.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
        self.stderr.close()

    async def close(self):
        if not self.closed:
            try:
                await asyncio.wait_for(self.rpc('close'), 5)
            finally:
                await self._terminate()

    async def observe(self):
        return await self.rpc('observe')

    async def probe(self):
        return await self.rpc('navigation_probe')

    async def recover(self, mode, target=None):
        return await self.rpc('recover', call_id=uuid.uuid4().hex, mode=mode, target=target)

    async def execute(self, call, args):
        return await self.rpc('step', call_id=call['id'], tool=call['function']['name'], args=args)
