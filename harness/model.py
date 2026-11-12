"""Independent, stateless async Chat Completions clients; no local model loading."""
import asyncio
import copy
import os
from urllib.parse import urlsplit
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

    async def complete(self, messages, tools):
        import httpx  # Offline config/runner imports need no HTTP dependency.
        if self.client is None:
            self.client = httpx.AsyncClient(follow_redirects=False, trust_env=False)
        timeout = self.options['timeout_ms'] / 1000
        try:
            response = await asyncio.wait_for(self.client.post(self.endpoint,
                headers={'Authorization': 'Bearer ' + self.key} if self.key else {},
                json={'model': self.model, 'messages': messages,
                      # Strict structured-output schemas require every field.
                      # Optional Agent API controls use ordinary JSON Schema;
                      # the game bridge still validates all supplied arguments.
                      'tools': [{'type': 'function', 'function': {**tool, 'strict':
                          set(tool['parameters']['required']) == set(tool['parameters']['properties'])}}
                          for tool in tools],
                      'tool_choice': 'auto', 'parallel_tool_calls': False,
                      'max_completion_tokens': self.options['max_completion_tokens']}, timeout=timeout), timeout)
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
