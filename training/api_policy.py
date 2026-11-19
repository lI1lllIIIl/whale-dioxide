"""Frozen native Chat Completions sampling for evaluation only; no tokenizer or training."""
import asyncio
import copy
import json
import time

from harness.model import ChatModel, validate_model_options
from harness.runner import HarnessError, Mode


def api_models(value):
    if not isinstance(value, dict) or not value or set(value)-{m.value for m in Mode}:
        raise ValueError('API evaluation requires api_models for one or more harness roles')
    result = copy.deepcopy(value)
    for options in result.values():
        validate_model_options(options)
    return result


class APIPolicy:
    """The FrozenRollout policy interface, retaining provider-native messages."""
    trainable = False
    version = 0

    def __init__(self, options, *, env=None, client=None):
        self.model = ChatModel(options, env=env, client=client)
        self.metadata = dict(backend='api', provider=self.model.provider, model=self.model.model,
            thinking=options.get('thinking'), reasoning_effort=options.get('reasoning_effort'),
            max_new_tokens=options['max_completion_tokens'],
            cancellation=self.model.cancellation_metadata(),
            token_accounting='provider_usage_only; no local tokenizer',
            context_budget='harness character budget plus provider context enforcement')

    def encode(self, messages, tools):
        # This is native JSON, never Qwen's XML template or tokenizer IDs.
        return copy.deepcopy(messages)

    async def prepare_cancellation(self):
        await self.model.prepare_cancellation()

    async def sample_async(self, messages, tools, seed, reference=False, max_time=110, *, defer_scoring=True):
        if reference or not defer_scoring:
            raise ValueError('API policies support frozen evaluation only')
        functions = [{k: copy.deepcopy(v) for k, v in spec.get('function', spec).items() if k != 'strict'}
                     for spec in tools]
        started = time.monotonic()
        rejected = None
        try:
            reply = await asyncio.wait_for(self.model.complete(messages, functions), max_time)
        except (asyncio.TimeoutError, HarnessError) as error:
            if isinstance(error, HarnessError) and error.code in ('generation_token_limit', 'generation_time_limit'):
                reply = error.model_reply
                rejected = dict(code=error.code, details=error.details)
            elif not isinstance(error, HarnessError) or error.code == 'model_timeout':
                elapsed = time.monotonic()-started
                return dict(message=dict(role='assistant', content=None), parse_error=None,
                    finish_reason='time_limit', engine_finish_reason=None,
                    generation_seconds=elapsed, backend='api', usage=None)
            else:
                raise
        elapsed = time.monotonic()-started
        return dict(message=reply['message'], parse_error=None, finish_reason=reply['finish_reason'],
            engine_finish_reason=reply['finish_reason'], generation_seconds=elapsed, inference_seconds=elapsed,
            usage=reply['usage'], resolved_model=reply['resolved_model'], response_id=reply['response_id'],
            prompt_chars=len(json.dumps(messages, ensure_ascii=False)), backend='api', native_message=True,
            sampling_seed=None, seed_requested=seed, seed_supported=False,
            **({'provider_rejection': rejected} if rejected else {}))

    async def close(self):
        await self.model.close()
