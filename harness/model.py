"""Independent, stateless async Chat Completions clients; no local model loading."""
import asyncio
import copy
import os
import uuid
from urllib.parse import urlsplit, urlunsplit
from .runner import HarnessError, validate_message


class ChatModel:
    def __init__(self, options, env=None, client=None):
        env = os.environ if env is None else env
        self.options = copy.deepcopy(options)
        self.endpoint = env.get(options['endpoint_env'], '')
        self.model = env.get(options['model_env'], '')
        self.key = env.get(options['api_key_env'])
        if not self.endpoint or not self.model:
            raise HarnessError('model_not_configured', f"Set {options['endpoint_env']} and {options['model_env']}")
        parsed = urlsplit(self.endpoint)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise HarnessError('invalid_endpoint', 'Use a full HTTP(S) URL without embedded credentials or query parameters')
        self.client = client
        self.owned = client is None
        self.control_origin = None

    def _client(self):
        import httpx
        if self.client is None:
            self.client = httpx.AsyncClient(follow_redirects=False, trust_env=False)
        return self.client

    def _headers(self):
        return {'Authorization': 'Bearer ' + self.key} if self.key else {}

    async def prepare_cancellation(self):
        """Require an acknowledged cancellation protocol for managed interrupts."""
        if self.control_origin is not None: return
        import httpx
        url = urlsplit(self.endpoint)
        origin = urlunsplit((url.scheme, url.netloc, '', '', ''))
        try:
            response = await asyncio.wait_for(self._client().get(origin+'/health', headers=self._headers(),
                timeout=self.options['timeout_ms']/1000), self.options['timeout_ms']/1000)
            metadata = response.json() if response.status_code == 200 else {}
        except (ValueError, httpx.HTTPError, asyncio.TimeoutError) as error:
            raise HarnessError('model_cancellation_unsupported', 'Could not verify model-service generation cancellation') from error
        if (not isinstance(metadata, dict) or metadata.get('model') != self.model
                or metadata.get('generation_cancellation') != 'reserved-generation-v1'):
            raise HarnessError('model_cancellation_unsupported', 'Event interrupts require a model service with acknowledged generation cancellation')
        self.control_origin = origin

    async def _control(self, path, body):
        response = await self.client.post(self.control_origin+path, headers=self._headers(), json=body,
                                          timeout=self.options['timeout_ms']/1000)
        if response.status_code != 200:
            raise HarnessError('model_cancel_failed', 'Model-service generation control failed')
        return response.json()

    async def _cancel_generation(self, registration, identity):
        async def cleanup():
            # Finish registration before cancelling its handle, even if the
            # caller was cancelled before the response reached this client.
            try: await registration
            except Exception: pass
            result = await self._control('/control/cancel', dict(generation_id=identity))
            if result.get('generation_id') != identity or result.get('stopped') is not True:
                raise HarnessError('model_cancel_failed', 'Model service did not confirm generation stopped')
        task = asyncio.create_task(cleanup())
        while not task.done():
            try: await asyncio.shield(task)
            except asyncio.CancelledError: pass
        task.result()

    async def _managed_post(self, headers, body, timeout):
        identity = uuid.uuid4().hex
        registration = asyncio.create_task(self._control('/control/generation', dict(generation_id=identity)))
        try:
            await asyncio.shield(registration)
            response = await self.client.post(self.endpoint,
                headers={**headers, 'X-AIMC-Generation-ID': identity}, json=body, timeout=timeout)
        except BaseException:
            await self._cancel_generation(registration, identity)
            raise
        if response.status_code != 200:
            await self._cancel_generation(registration, identity)
        return response

    async def complete(self, messages, tools):
        import httpx  # Offline config/runner imports need no HTTP dependency.
        self._client()
        timeout = self.options['timeout_ms'] / 1000
        body = {'model': self.model, 'messages': messages,
                # Optional Agent API controls use ordinary JSON Schema;
                # the game bridge still validates all supplied arguments.
                'tools': [{'type': 'function', 'function': {**tool, 'strict':
                    set(tool['parameters']['required']) == set(tool['parameters']['properties'])}}
                    for tool in tools],
                'tool_choice': 'auto', 'parallel_tool_calls': False,
                'max_completion_tokens': self.options['max_completion_tokens']}
        try:
            request = asyncio.create_task(self._managed_post(self._headers(), body, timeout) if self.control_origin else
                self.client.post(self.endpoint, headers=self._headers(), json=body, timeout=timeout))
            try:
                response = await asyncio.wait_for(asyncio.shield(request), timeout)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                request.cancel()
                while not request.done():
                    try: await asyncio.shield(request)
                    except asyncio.CancelledError: pass
                if not request.cancelled(): request.result()
                raise
        except (asyncio.TimeoutError, httpx.TimeoutException) as error:
            raise HarnessError('model_timeout', 'Model request timed out; no automatic retry') from error
        except httpx.HTTPError as error:
            raise HarnessError('model_connection_error', 'Model request failed; no automatic retry') from error
        if response.status_code != 200:
            raise HarnessError('model_http_error', f'Model endpoint returned HTTP {response.status_code}')
        try:
            body = response.json()
            message = body['choices'][0]['message']
            validate_message(message)
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise HarnessError('invalid_model_response', 'Expected a valid Chat Completions response') from error
        return {'message': message, 'usage': body.get('usage'), 'resolved_model': body.get('model'), 'response_id': body.get('id')}

    async def close(self):
        if self.owned and self.client is not None:
            await self.client.aclose()
            self.client = None
