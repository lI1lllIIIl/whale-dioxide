"""Independent, stateless async Chat Completions clients; no local model loading."""
import asyncio
import copy
import json
import math
import time
import os
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from .thinking_gate import reasoning_enabled
from .runner import HarnessError, validate_message


def validate_model_options(options):
    """Validate HTTP settings without reading credentials or opening a connection."""
    required = {'endpoint_env', 'model_env', 'timeout_ms', 'max_completion_tokens'}
    optional = {'provider', 'thinking', 'reasoning_effort', 'enable_thinking', 'cancellation', 'api_key_env', 'api_key_file', 'transient_retries', 'retry_backoff_ms', 'fit_context_tokens', 'temperature', 'top_p'}
    if not isinstance(options, dict) or not required <= set(options) or set(options)-required-optional:
        raise ValueError('Invalid model configuration fields')
    provider = options.get('provider', 'openai')
    if provider not in ('openai', 'deepseek'):
        raise ValueError('model.provider must be openai or deepseek')
    if len(set(options) & {'api_key_env', 'api_key_file'}) != 1:
        raise ValueError('Specify exactly one of model.api_key_env and model.api_key_file')
    for key in ('endpoint_env', 'model_env', 'api_key_env', 'api_key_file'):
        if key not in options:
            continue
        if not isinstance(options[key], str) or not options[key].strip() or len(options[key]) > 1000:
            raise ValueError('Invalid model '+key)
    completion_limit = 16384 if provider == 'deepseek' else 8192
    for key, low, high in (('timeout_ms', 1, 300000), ('max_completion_tokens', 1, completion_limit)):
        if type(options[key]) is not int or not low <= options[key] <= high:
            raise ValueError('Invalid model '+key)
    for key in ('transient_retries', 'retry_backoff_ms'):
        if key in options and (type(options[key]) is not int or options[key] < 0):
            raise ValueError('Invalid model '+key)
    if provider != 'deepseek' and any(key in options for key in ('thinking', 'reasoning_effort')):
        raise ValueError('thinking and reasoning_effort require provider=deepseek')
    if 'enable_thinking' in options:
        if provider == 'deepseek' or type(options['enable_thinking']) is not bool:
            raise ValueError('enable_thinking must be a boolean for provider=openai')
    if 'thinking' in options and options['thinking'] not in ('enabled', 'disabled'):
        raise ValueError('model.thinking must be enabled or disabled')
    if 'reasoning_effort' in options and options['reasoning_effort'] not in ('none', 'low', 'high', 'max'):
        raise ValueError('Invalid DeepSeek reasoning_effort')
    if options.get('thinking') == 'enabled' and options.get('reasoning_effort') == 'none':
        raise ValueError('Enabled thinking conflicts with reasoning_effort=none')
    if 'fit_context_tokens' in options and (
            provider != 'openai' or type(options['fit_context_tokens']) is not bool):
        raise ValueError('model.fit_context_tokens must be a boolean for provider=openai')
    if options.get('cancellation', 'acknowledged') not in ('acknowledged', 'client'):
        raise ValueError('model.cancellation must be acknowledged or client')
    if 'temperature' in options:
        t_val = options['temperature']
        if isinstance(t_val, bool) or not isinstance(t_val, (int, float)) or not (0.0 <= float(t_val) <= 2.0):
            raise ValueError('model.temperature must be a number between 0.0 and 2.0')
    if 'top_p' in options:
        p_val = options['top_p']
        if isinstance(p_val, bool) or not isinstance(p_val, (int, float)) or not (0.0 < float(p_val) <= 1.0):
            raise ValueError('model.top_p must be a number in (0.0, 1.0]')


class ChatModel:
    def __init__(self, options, env=None, client=None):
        env = os.environ if env is None else env
        self.options = copy.deepcopy(options)
        validate_model_options(options)
        self.provider = options.get('provider', 'openai')
        self.cancellation = options.get('cancellation', 'acknowledged')
        self.endpoint = env.get(options['endpoint_env'], '')
        self.model = env.get(options['model_env'], '')
        if 'api_key_file' in options:
            try:
                self.key = Path(options['api_key_file']).expanduser().read_text(encoding='utf-8').strip()
            except (OSError, ValueError, RuntimeError):
                raise HarnessError('model_not_configured', 'Could not read model.api_key_file') from None
            if not self.key:
                raise HarnessError('model_not_configured', 'model.api_key_file is empty')
        else:
            self.key = env.get(options['api_key_env'])
        if not self.endpoint or not self.model:
            raise HarnessError('model_not_configured', f"Set {options['endpoint_env']} and {options['model_env']}")
        if self.provider == 'deepseek' and not self.key:
            raise HarnessError('model_not_configured', f"Set {options['api_key_env']}")
        parsed = urlsplit(self.endpoint)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise HarnessError('invalid_endpoint', 'Use a full HTTP(S) URL without embedded credentials or query parameters')
        self.client = client
        self.owned = client is None
        self.control_origin = None
        self._ppo_trace = None
        self._behavior_version = env.get('BEHAVIOR_VERSION')
        self._pending_response_id = None

    @property
    def ppo_trace(self):
        return self._ppo_trace

    @ppo_trace.setter
    def ppo_trace(self, path):
        if path is not None:
            if self._behavior_version is None:
                raise ValueError('Set BEHAVIOR_VERSION to the checkpoint policy_version of the recorded role')
            self._behavior_version = int(self._behavior_version)
        self._ppo_trace = path

    def _write_trace(self, suffix, row):
        with self.ppo_trace.with_suffix(suffix).open('a', encoding='utf-8') as stream:
            print(json.dumps(row), file=stream)

    def _record_behavior(self, body):
        choice = body['choices'][0]
        prompt, completion = body['prompt_token_ids'], choice['token_ids']
        entries = choice['logprobs']['content']
        if not prompt or not completion or len(entries) != len(completion) or any(
            entry['token'] != f'token_id:{token}' or not math.isfinite(entry['logprob'])
            for token, entry in zip(completion, entries)
        ):
            raise ValueError('Returned token IDs and behavior log probabilities do not match')
        self._write_trace('.behavior.jsonl', dict(response_id=body['id'], policy_version=self._behavior_version,
            prompt_ids=prompt, completion_ids=completion, behavior_logprobs=[entry['logprob'] for entry in entries],
            finish_reason=choice['finish_reason']))
        self._pending_response_id = body['id']

    def accept(self):
        if self._pending_response_id is not None:
            self._write_trace('.accepted.jsonl', dict(response_id=self._pending_response_id,
                                                      accepted_at_unix_ms=time.time_ns()/1e6))
            self.discard()

    def discard(self):
        self._pending_response_id = None

    def _client(self):
        import httpx
        if self.client is None:
            self.client = httpx.AsyncClient(follow_redirects=False, trust_env=False)
        return self.client

    def _headers(self):
        return {'Authorization': 'Bearer ' + self.key} if self.key else {}

    async def prepare_cancellation(self):
        """Verify the explicitly selected generation-cancellation capability."""
        if self.cancellation == 'client': return
        if self.control_origin is not None: return
        if self.provider == 'deepseek':
            raise HarnessError('model_cancellation_unsupported',
                'DeepSeek has no supported acknowledged remote-stop interface; client cancellation must be explicitly configured')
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

    def _openai_context(self, messages, tools, enabled):
        body = {'model': self.model, 'messages': messages,
                'tools': [{'type': 'function', 'function': {**tool, 'strict': tool.get('strict', True) and
                    set(tool['parameters']['required']) == set(tool['parameters']['properties'])}}
                    for tool in tools]}
        if enabled is not None:
            body['chat_template_kwargs'] = {'enable_thinking': enabled}
        return body

    async def fit_context(self, messages, tools, history):
        if not self.options.get('fit_context_tokens'):
            return messages, None

        import httpx
        start, turns = history
        enabled = reasoning_enabled(self.options.get('enable_thinking'))
        reserved = self.options['max_completion_tokens']
        url = urlsplit(self.endpoint)
        endpoint = urlunsplit((url.scheme, url.netloc, '/tokenize', '', ''))
        end = start
        for dropped in range(len(turns) + 1):
            prompt = messages if not dropped else messages[:start] + messages[end:]
            try:
                response = await self._client().post(
                    endpoint, json=self._openai_context(prompt, tools, enabled),
                    headers=self._headers(), timeout=self.options['timeout_ms']/1000,
                )
                response.raise_for_status()
                size = response.json()
                count, limit = size['count'], size['max_model_len']
            except (httpx.HTTPError, ValueError, TypeError, KeyError) as error:
                raise HarnessError('model_tokenize_error', 'Could not count tokens with the model service') from error
            if dropped == 0:
                original = count
            if count + reserved <= limit:
                trim = dict(dropped_turns=dropped, original_prompt_tokens=original, prompt_tokens=count,
                            completion_tokens=reserved, max_model_len=limit) if dropped else None
                return prompt, trim
            if dropped < len(turns):
                end += turns[dropped]
        # Wave-35A (FB world-03 36m context_budget kill): before failing, slim bulky observation.memory / local_map / interrupt_return
        # inside the history-free prompt so oversized transient payloads never terminate a live run early.
        def _slim_last_resort(msgs):
            slimmed = []
            for m in msgs:
                mc = copy.deepcopy(m)
                c = mc.get('content')
                if isinstance(c, str) and len(c) > 2000 and mc.get('role') != 'system':
                    try:
                        obj = json.loads(c)
                    except (ValueError, TypeError):
                        obj = None
                    if isinstance(obj, dict):
                        if obj.get('kind') == 'observation':
                            st = obj.get('state')
                            if isinstance(st, dict):
                                st.pop('local_map', None)
                                st.pop('nearby_blocks', None)
                                if isinstance(st.get('nearby_entities'), list):
                                    st['nearby_entities'] = st['nearby_entities'][:6]
                            mem = obj.get('memory')
                            if mem is not None and len(json.dumps(mem, ensure_ascii=False)) > 1800:
                                if isinstance(mem, dict):
                                    for mk, mv in list(mem.items()):
                                        if isinstance(mv, list) and len(mv) > 4:
                                            mem[mk] = mv[-4:]
                                    if len(json.dumps(mem, ensure_ascii=False)) > 2200:
                                        obj.pop('memory', None)
                                else:
                                    obj.pop('memory', None)
                        if isinstance(obj.get('payload'), str) and len(obj['payload']) > 2000:
                            try:
                                inner = json.loads(obj['payload'])
                            except (ValueError, TypeError):
                                inner = None
                            if isinstance(inner, dict) and inner.get('kind') == 'interrupt_return':
                                inner.pop('observation', None)
                                rep = inner.get('report')
                                if isinstance(rep, dict) and len(json.dumps(rep, ensure_ascii=False)) > 800:
                                    inner['report'] = {k: rep[k] for k in ('ticks', 'dispatched', 'reason', 'status') if k in rep}
                                obj['payload'] = json.dumps(inner, ensure_ascii=False, separators=(',', ':'))
                        mc['content'] = json.dumps(obj, ensure_ascii=False, separators=(',', ':'))
                slimmed.append(mc)
            return slimmed

        base_prompt = messages[:start] + messages[end:]
        slim_prompt = _slim_last_resort(base_prompt)
        try:
            response = await self._client().post(
                endpoint, json=self._openai_context(slim_prompt, tools, enabled),
                headers=self._headers(), timeout=self.options['timeout_ms']/1000,
            )
            response.raise_for_status()
            size2 = response.json()
            c2, lim2 = size2['count'], size2['max_model_len']
            if c2 + reserved <= lim2:
                return slim_prompt, dict(
                    dropped_turns=len(turns), original_prompt_tokens=original,
                    prompt_tokens=c2, completion_tokens=reserved, max_model_len=lim2,
                    slimmed_last_resort=True,
                )
            count, limit = c2, lim2
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            pass
        raise HarnessError('context_budget', f'Prompt without history needs {count + reserved} tokens, limit is {limit}')

    async def complete(self, messages, tools):
        import httpx  # Offline config/runner imports need no HTTP dependency.
        self._client()
        timeout = self.options['timeout_ms'] / 1000
        enabled = reasoning_enabled(self.options.get('enable_thinking'))
        if self.provider == 'deepseek':
            # DeepSeek strict tools require the beta endpoint and a restricted
            # schema. Ordinary tools keep optional arguments and local checks.
            body = {'model': self.model, 'messages': copy.deepcopy(messages),
                    'tools': [{'type': 'function', 'function': {k: copy.deepcopy(v) for k, v in tool.items()
                               if k != 'strict'}} for tool in tools],
                    'tool_choice': 'auto', 'max_tokens': self.options['max_completion_tokens']}
            for key in ('thinking', 'reasoning_effort'):
                if key in self.options:
                    body[key] = {'type': self.options[key]} if key == 'thinking' else self.options[key]
            if enabled is not None:
                body['thinking'] = {'type': 'enabled' if enabled else 'disabled'}
                if not enabled or body.get('reasoning_effort') == {'type': 'none'}:
                    body.pop('reasoning_effort', None)
        else:
            body = self._openai_context(messages, tools, enabled)
            body.update(tool_choice='auto', parallel_tool_calls=False,
                        max_completion_tokens=self.options['max_completion_tokens'])
        if self.ppo_trace is not None:
            self.discard()
            body.update(return_token_ids=True, return_tokens_as_token_ids=True, logprobs=True,
                        top_logprobs=0, temperature=1.0, top_p=1.0, top_k=-1, repetition_penalty=1.0)
        else:
            if 'temperature' in self.options:
                body['temperature'] = float(self.options['temperature'])
            if 'top_p' in self.options:
                body['top_p'] = float(self.options['top_p'])
        retries = self.options.get('transient_retries', 0)
        backoff_s = self.options.get('retry_backoff_ms', 500) / 1000.0
        async def post():
            for attempt in range(retries + 1):
                try:
                    response = (await self._managed_post(self._headers(), body, timeout) if self.control_origin else
                                await self.client.post(self.endpoint, headers=self._headers(), json=body, timeout=timeout))
                    if response.status_code not in (502, 503, 504) or attempt == retries:
                        return response
                except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError):
                    if attempt == retries: raise
                await asyncio.sleep(backoff_s * (attempt + 1))

        request = asyncio.create_task(post())
        try:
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
            raise HarnessError('model_timeout', 'Model request timed out') from error
        except httpx.HTTPError as error:
            raise HarnessError('model_connection_error', 'Model request failed') from error
        if response.status_code != 200:
            raise HarnessError('model_http_error', f'Model endpoint returned HTTP {response.status_code}')
        try:
            body = response.json()
            message = body['choices'][0]['message']
            validate_message(message)
            if self.ppo_trace is not None:
                self._record_behavior(body)
            if body.get('usage') is not None and not isinstance(body['usage'], dict):
                raise ValueError('Invalid usage object')
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise HarnessError('invalid_model_response', 'Expected a valid Chat Completions response') from error
        reason = body['choices'][0].get('finish_reason')
        result = {'message': message, 'usage': body.get('usage'), 'resolved_model': body.get('model'),
                  'response_id': body.get('id'), 'finish_reason': reason}
        if (self.provider == 'deepseek' or reason is not None) and reason not in ('stop', 'tool_calls'):
            code = {'length': 'generation_token_limit', 'time_limit': 'generation_time_limit', 'aborted': 'model_generation_aborted',
                    'content_filter': 'model_content_filtered',
                    'insufficient_system_resource': 'model_resource_exhausted'}.get(
                        reason if isinstance(reason, str) else None, 'invalid_model_response')
            detail = (' ended with '+reason if code != 'invalid_model_response' else ' did not finish successfully')
            error = HarnessError(code, 'Model generation'+detail+'; no action was executed')
            error.details = {'finish_reason': reason, 'engine_finish_reason': reason,
                             'completion_tokens': (body.get('usage') or {}).get('completion_tokens')}
            error.model_reply = result
            error.model_message = copy.deepcopy(message)
            raise error
        if body['choices'][0].get('parse_error'):
            raise HarnessError('invalid_model_output', body['choices'][0]['parse_error'])
        return result

    def cancellation_metadata(self):
        return dict(mode=self.cancellation, remote_stop_confirmation_required=self.cancellation == 'acknowledged',
                    remote_compute_or_billing_may_continue=self.cancellation == 'client')

    async def close(self):
        if self.owned and self.client is not None:
            await self.client.aclose()
            self.client = None
