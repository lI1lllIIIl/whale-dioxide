"""Async client for local and remote standard Agent API sessions."""
import asyncio
import copy
import contextvars
import math
from pathlib import Path
import os
import re
import time
from urllib.parse import urlsplit
from .game_progress import GameProgress
from .game_tools import TOOLS, execute, inventory_counts, point, stamped
from .coordinates import COORDINATE_VERSION
from .local_map import character, settings as map_settings
from .section_cache import decode_section
from .runner import HarnessError, TransportError
from .navigation_feedback import is_path_failure, navigation_feedback

ROOT = Path(__file__).resolve().parents[1]
ACTION_SCOPE = contextvars.ContextVar('game_action_scope', default=None)
NEARBY_BLOCKS_RADIUS = 8
NEARBY_BLOCKS_VERSION = 'client-loaded-exposed-names-v1'


class GameClient:
    def __init__(self, process, stderr, client, base_url, timeout=310, *, local_map=None):
        self.process, self.stderr, self.client = process, stderr, client
        self.base_url, self.timeout = base_url, timeout
        self.lock = asyncio.Lock()
        self.closed = False
        self.connected = False
        self.tracker = GameProgress()
        self.active_scope = None
        self.local_map = map_settings(local_map)
        self.watched_blocks = []
        self._fast_section_local_map = os.environ.get('AIMC_FAST_SECTION_LOCAL_MAP') == '1'
        self._section_local_map_supported = True

    @classmethod
    async def start(cls, config_path, events_path, timeout=310, *, local_only=False, local_map=None):
        try:
            from httpx import AsyncClient
        except ModuleNotFoundError as error:
            if error.name != 'httpx':
                raise
            # The pinned survival-training environment uses the httpx2 fork.
            from httpx2 import AsyncClient
        if not local_only and (base_url := os.environ.get('AIMC_GAME_API_URL')):
            url = urlsplit(base_url)
            if (url.scheme not in ('http', 'https') or not url.hostname or url.username is not None
                    or url.query or url.fragment or not url.path.rstrip('/').endswith('/api/v1')):
                raise TransportError('invalid_endpoint', 'Set AIMC_GAME_API_URL to a full HTTP(S) /api/v1 base URL')
            token = os.environ.get('AIMC_GAME_API_TOKEN')
            headers = {'Authorization': f'Bearer {token}'} if token else {}
            return cls(None, None, AsyncClient(headers=headers, follow_redirects=False, trust_env=False),
                       base_url.rstrip('/'), timeout, local_map=local_map)
        stderr = Path(events_path).open('x')
        process = None
        try:
            process = await asyncio.create_subprocess_exec('node', str(ROOT/'src/environment/http.ts'),
                str(Path(config_path).resolve()), '0', cwd=ROOT,
                stdout=asyncio.subprocess.PIPE, stderr=stderr)
            address = (await asyncio.wait_for(process.stdout.readline(), 15)).decode().strip()
            match = re.fullmatch(r'http://127\.0\.0\.1:([1-9][0-9]{0,4})/api/v1', address)
            if not match or int(match[1]) > 65535:
                raise TransportError('game_transport', 'Game HTTP service did not start; inspect game-events.jsonl')
            client = AsyncClient(follow_redirects=False, trust_env=False)
            return cls(process, stderr, client, address, timeout, local_map=local_map)
        except BaseException as error:
            try:
                if process is not None:
                    await cls._reap(process)
            finally:
                stderr.close()
            if isinstance(error, (asyncio.CancelledError, TransportError)):
                raise
            raise TransportError('game_transport', 'Could not start the game HTTP service; inspect game-events.jsonl') from error

    async def _request(self, method, path, body=None):
        scope = ACTION_SCOPE.get()
        if scope is not None and scope['cancelled'].is_set():
            error = HarnessError('interrupted', 'Tool chain stopped by interrupt manager')
            error.details = dict(interrupted_by='interrupt_manager')
            raise error
        response = await asyncio.wait_for(self.client.request(method, self.base_url + path,
            json=body, timeout=self.timeout), self.timeout)
        payload = response.json()
        if response.status_code == 200 and isinstance(payload, dict) and payload.get('ok') is True and 'result' in payload:
            return payload['result']
        error = payload.get('error') if isinstance(payload, dict) else None
        if isinstance(error, dict) and isinstance(error.get('code'), str):
            fatal = response.status_code in (401, 403, 404) or error['code'] in (
                'not_connected', 'session_invalid', 'unknown_api', 'unauthorized', 'forbidden',
            )
            error_type = TransportError if fatal else HarnessError
            issue = error_type(error['code'], str(error.get('message', 'Game HTTP request failed')))
            issue.details = {key: value for key, value in error.items() if key not in ('code', 'message')}
            raise issue
        raise TransportError('game_transport', f'Invalid game HTTP response (HTTP {response.status_code})')

    async def _post(self, path, **body):
        scope = ACTION_SCOPE.get()
        if (scope is not None and scope['cancelled'].is_set()
                and path not in ('/stop', '/events', '/status', '/ticks/stop', '/disconnect')):
            raise HarnessError('interrupted', 'Action cancelled by interrupt')
        try:
            return await self._request('POST', path, body)
        except TransportError:
            raise
        except HarnessError as error:
            scope = ACTION_SCOPE.get()
            if (path in ('/move_to', '/dig') and is_path_failure(error)
                    and (scope is None or not scope['cancelled'].is_set())):
                evidence = await navigation_feedback(self._request, path, body, error)
                error.details = {**getattr(error, 'details', {}), 'navigation': evidence}
            raise

    async def _ready(self):
        deadline = time.monotonic() + self.timeout
        while True:
            status = await self._request('GET', '/status')
            if status.get('ready'):
                return status
            if time.monotonic() >= deadline:
                raise TransportError('not_ready', 'Game did not become ready before the deadline')
            await asyncio.sleep(.5)

    async def _observe(self):
        for attempt in range(5):
            try:
                status = await self._request('GET', '/status')
                if status.get('alive') is False or status.get('ready') is False:
                    status = await self._ready()
                inventory, scan, blocks, local_map = await asyncio.gather(
                    self._request('GET', '/inventory'),
                    self._post('/get_entities', radius=32),
                    self._post('/find_blocks', radius=NEARBY_BLOCKS_RADIUS),
                    self._read_local_map(status['pos']),
                )
                entities = scan['entities']
                break
            except HarnessError as error:
                if error.code != 'not_ready' or attempt == 4:
                    raise
                await self._ready()
        watched = None
        if self.watched_blocks:
            watched = {}
            for bname in list(self.watched_blocks):
                try:
                    found = await self._post('/find_blocks', types=[bname], radius=32, limit=1)
                    blks = found.get('blocks') if isinstance(found, dict) else None
                    watched[bname] = point(blks[0]['pos']) if blks else None
                except HarnessError:
                    watched[bname] = None
        return {**status, 'connected': True, 'observed_at': stamped(), 'position': point(status['pos']),
                **({'watched_blocks': watched} if watched is not None else {}),
                'inventory': inventory_counts(inventory), 'equipment': inventory['armor'],
                'inventory_items': inventory['items'],
                'item_tags': inventory.get('item_tags'), 'enchantment_tags': inventory.get('enchantment_tags'), 'empty_slots': inventory['empty_slots'],
                'held_item': (inventory['held'] or {}).get('name'),
                'offhand_item': inventory.get('offhand'),
                'local_map': local_map,
                'nearby_blocks': dict(radius=NEARBY_BLOCKS_RADIUS, scope='client_loaded',
                                      exposed_only=True, names=sorted(blocks['blocks'])),
                'entity_scan': dict(radius=32, origin=point(scan.get('origin', status['pos'])),
                                    distance='3d', scope='client_tracked'),
                'nearby_entities': [{**{key: value for key, value in entity.items() if key != 'pos'},
                                     'position': point(entity['pos']),
                                     'category': 'Hostile mobs' if entity['type'] == 'hostile' else entity['type'],
                                     'attackable': entity['type'] in ('hostile', 'animal')}
                                    for entity in entities]}

    async def _read_local_map_via_sections(self, origin, radius, offsets, width, points):
        section_keys = sorted({(pt[0] >> 4, pt[1] >> 4, pt[2] >> 4) for pt in points})
        if not section_keys:
            return dict(origin=origin, radius=radius, layers=[dict(dy=dy, rows=[]) for dy in offsets])

        async def fetch_section(key):
            try:
                payload = await self._post(
                    '/get_section', cx=key[0], cy=key[1], cz=key[2], encoding='rle',
                )
            except TransportError as error:
                if error.code in ('unknown_api', 'not_found'):
                    self._section_local_map_supported = False
                return key, None
            except HarnessError as error:
                if error.code == 'not_loaded':
                    return key, 'not_loaded'
                return key, None
            decoded = decode_section(payload)
            return key, decoded

        tasks = [asyncio.create_task(fetch_section(key)) for key in section_keys]
        try:
            results = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        sections = dict(results)
        if any(val is None for val in sections.values()):
            return None

        STONE_CHAR = character('stone')
        cells = []
        for x, y, z in points:
            sec = sections[(x >> 4, y >> 4, z >> 4)]
            if sec == 'not_loaded':
                cells.append('?')
                continue
            name = sec[((y & 15) << 8) | ((z & 15) << 4) | (x & 15)]
            cells.append(STONE_CHAR if name == 'occluded' else character(name))

        layers = [dict(dy=dy, rows=[' '.join(cells[(layer * width + j) * width:(layer * width + j + 1) * width])
                                   for j in range(width)]) for layer, dy in enumerate(offsets)]
        return dict(origin=origin, radius=radius, layers=layers)

    async def _read_local_map(self, position):
        # Use the reported /status position, preserving the API's existing precision.
        origin = [math.floor(value) for value in position]
        radius, offsets = self.local_map['radius'], self.local_map['y_offsets']
        width = 2 * radius + 1
        points = [[origin[0] + i - radius, origin[1] + dy, origin[2] + j - radius]
                  for dy in offsets for j in range(width) for i in range(width)]
        if self._fast_section_local_map and self._section_local_map_supported:
            fast = await self._read_local_map_via_sections(origin, radius, offsets, width, points)
            if fast is not None:
                return fast

        async def read(point):
            try:
                return character((await self._post('/get_block', pos=point))['name'])
            except HarnessError as error:
                if error.code == 'not_loaded': return '?'
                raise

        # These documented reads are independent. Join them before returning
        # the observation, including on cancellation or a request error.
        tasks = [asyncio.create_task(read(point)) for point in points]
        try:
            cells = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done(): task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        layers = [dict(dy=dy, rows=[' '.join(cells[(layer * width + j) * width:(layer * width + j + 1) * width])
                                   for j in range(width)]) for layer, dy in enumerate(offsets)]
        return dict(origin=origin, radius=radius, layers=layers)

    async def _progress(self, *, baseline=False, finalize=False):
        tracker = self.tracker
        cursor = tracker.cursor
        events = []
        while True:
            sent=time.time()*1000
            batch = await self._post('/events', since=cursor, limit=500)
            received=time.time()*1000
            for original in batch['events']:
                event=copy.deepcopy(original)
                occurred=event.get('t');read_at=batch.get('read_at_unix_ms')
                if type(occurred) in (int,float) and type(read_at) in (int,float) and received>=sent:
                    # Offset bounds handle a remote API clock without assuming synchronization.
                    event['_local_time_bounds_ms']=[sent+occurred-read_at,received+occurred-read_at]
                elif urlsplit(self.base_url).hostname in ('localhost','127.0.0.1','::1') and type(occurred) in (int,float):
                    event['_local_time_bounds_ms']=[occurred,occurred]
                else:event['_local_time_bounds_ms']=None
                events.append(event)
            next_cursor = batch['last_seq']
            if not batch.get('has_more'):
                cursor = next_cursor
                break
            if next_cursor <= cursor:
                raise TransportError('game_transport', 'Invalid event pagination cursor')
            cursor = next_cursor
        for attempt in range(5):
            try:
                status = await self._request('GET', '/status')
                if status.get('alive') is False or status.get('ready') is False:
                    status = await self._ready()
                inventory = inventory_counts(await self._request('GET', '/inventory'))
                break
            except HarnessError as error:
                if error.code != 'not_ready' or attempt == 4:
                    raise
                await self._ready()
        advancements = []
        advancements_ready = False
        adv_deadline = time.monotonic() + min(10.0, float(self.timeout))
        while True:
            try:
                result = await self._post('/advancements', status='completed', include_recipes=False)
                advancements_ready = result.get('ready', True)
                advancements = result['advancements'] if advancements_ready else []
            except HarnessError as error:
                if error.code != 'not_ready':
                    raise
                advancements = []
                advancements_ready = False
            if advancements_ready or time.monotonic() >= adv_deadline:
                break
            await asyncio.sleep(0.5)
        progress = tracker.update(status, inventory, events, advancements, baseline=baseline, finalize=finalize,
                                  advancements_ready=advancements_ready)
        tracker.cursor = cursor
        return progress

    async def _step(self, call_id, tool, args, frame=None):
        start = time.monotonic()
        result = dict(call_id=call_id, tool=tool, started_at=stamped())
        scope = dict(cancelled=asyncio.Event(), done=asyncio.Event())
        self.active_scope = scope
        token = ACTION_SCOPE.set(scope)
        try:
            try:
                if frame is not None:
                    if frame.get('version') != COORDINATE_VERSION:
                        raise HarnessError('stale_coordinate_frame', 'Decision coordinate contract differs; observe again')
                    status = await self._request('GET', '/status')
                    if (status.get('dimension') != frame['dimension']
                            or status.get('last_death') != frame['last_death']
                            or status.get('alive') is False or status.get('ready') is False):
                        raise HarnessError('stale_coordinate_frame',
                            'Dimension or life changed since the decision observation; observe again')
                value = await execute(self, tool, args)
            except TransportError:
                raise
            except HarnessError as error:
                result.update(status='cancelled' if scope['cancelled'].is_set() else 'failed',
                    error={'code': error.code, 'message': str(error), 'details': getattr(error, 'details', {})})
            else:
                result.update(status='cancelled' if scope['cancelled'].is_set() else 'succeeded', data={'result': value})
        finally:
            ACTION_SCOPE.reset(token)
            self.active_scope = None
            scope['done'].set()
        return {**result, 'elapsed_ms': round((time.monotonic() - start) * 1000)}

    async def interrupt_events(self, cursor):
        """Independent reader; never advances the reward tracker's cursor."""
        if self.closed: raise TransportError('game_transport', 'Game HTTP service is closed')
        since = self.tracker.cursor if cursor is None else cursor
        batch = await self._post('/events', since=since, limit=500)
        if batch['events'] and batch['events'][0]['seq'] != since+1:
            raise TransportError('interrupt_event_gap', 'Event history was lost')
        return batch

    async def stop_action(self):
        """Stop the current tool chain and wait for its outstanding call to exit."""
        scope = self.active_scope
        if scope is not None: scope['cancelled'].set()
        try:
            await self._post('/stop')
        except HarnessError as error:
            # Instant death (e.g. creeper explosion) can briefly put the bot in not_ready/respawning state;
            # let the active scope drain and respawn instead of aborting the whole episode with interrupt_stop_failed!
            if error.code not in ('not_ready', 'bot_dead', 'dead'):
                raise
        if scope is not None: await scope['done'].wait()

    async def wait_action(self, seconds):
        scope = ACTION_SCOPE.get()
        if scope is None:
            await asyncio.sleep(seconds)
        else:
            try: await asyncio.wait_for(scope['cancelled'].wait(), seconds)
            except asyncio.TimeoutError: return
            error = HarnessError('interrupted', 'Tool wait stopped by interrupt manager')
            error.details = dict(interrupted_by='interrupt_manager')
            raise error

    async def _dispatch(self, method, arguments):
        if self.process is not None and self.process.returncode is not None:
            raise TransportError('game_transport', 'Game HTTP service exited')
        if method == 'spec':
            return {'tools': TOOLS}
        if method == 'connect':
            await self._post('/connect')
            self.connected = True
            await self._ready()
            await self._progress(baseline=True)
            return {'observation': await self._observe()}
        if method == 'observe':
            return await self._observe()
        if method == 'inventory':
            return await self._request('GET', '/inventory')
        if method == 'location':
            status = await self._request('GET', '/status')
            return dict(position=point(status['pos']), dimension=status['dimension'],
                        on_ground=status['on_ground'], alive=status['alive'])
        if method == 'progress':
            return await self._progress(**arguments)
        if method == 'step':
            return await self._step(**arguments)
        raise ValueError('Unknown game operation')

    async def rpc(self, method, **arguments):
        async with self.lock:
            if self.closed:
                if method == 'close':
                    return {'closed': True}
                raise TransportError('game_transport', 'Game HTTP service is closed')
            if method == 'close':
                return await self._close_locked()
            try:
                try:
                    return await self._dispatch(method, arguments)
                except TransportError as error:
                    if error.code != 'not_connected' or not self.connected or method not in ('observe', 'inventory', 'location', 'progress', 'step'):
                        raise
                    # The HTTP event stream survives a Minecraft disconnect.
                    # Reconnect once without resetting advancement/death credit.
                    await self._post('/connect')
                    await self._ready()
                    if method == 'step':
                        # Earlier calls in a composite action may have taken
                        # effect. Never replay a mutation after reconnecting.
                        return dict(call_id=arguments['call_id'], tool=arguments['tool'], status='failed',
                            error=dict(code='connection_lost', message='Minecraft reconnected; observe and choose a new action',
                                details=dict(reconnected=True, action_replayed=False)),
                            started_at=stamped(), elapsed_ms=0)
                    return await self._dispatch(method, arguments)
            except BaseException as error:
                if isinstance(error, asyncio.CancelledError) and method in ('observe', 'inventory', 'location', 'progress', 'spec'):
                    # Cancelling a read at a rollout deadline must not destroy
                    # the service needed for final observation/progress polls.
                    raise
                # A failed transport may have delivered the mutation.
                try:
                    if self.process is None and self.connected:
                        for path in ('/stop', '/disconnect'):
                            try:
                                await asyncio.wait_for(self._post(path), 5)
                            except Exception:
                                pass
                finally:
                    await self._terminate()
                if isinstance(error, (asyncio.CancelledError, TransportError)):
                    raise
                if isinstance(error, HarnessError):
                    raise TransportError(error.code, str(error)) from error
                raise TransportError('game_transport', 'Game HTTP request failed; session closed') from error

    @staticmethod
    async def _reap(process):
        if process.returncode is not None:
            return
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), 5)
        except asyncio.TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()

    async def _terminate(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process is not None:
                await self._reap(self.process)
        finally:
            if self.stderr is not None:
                self.stderr.close()
            await self.client.aclose()

    async def _close_locked(self):
        try:
            if self.connected and (self.process is None or self.process.returncode is None):
                await asyncio.wait_for(self._request('POST', '/disconnect', {}), 5)
            return {'closed': True}
        finally:
            await self._terminate()

    async def close(self):
        await self.rpc('close')

    async def observe(self):
        return await self.rpc('observe')

    async def progress(self, finalize=False):
        return await self.rpc('progress', finalize=finalize)

    async def execute(self, call, args):
        options = {'frame': call['_coordinate_frame']} if '_coordinate_frame' in call else {}
        return await self.rpc('step', call_id=call['id'], tool=call['function']['name'], args=args, **options)
