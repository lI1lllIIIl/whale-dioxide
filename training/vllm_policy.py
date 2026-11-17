"""vLLM sampling for the survival harness; optimization uses a separate HF phase."""
import asyncio
import copy
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
import time
import uuid

from harness.runner import Mode
from scripts.local_model_server import eos_ids, parse_tools
from training.config import ROOT, local_path, read_policy
from training.policy import HFPolicy


def inference_settings(value=None):
    result = dict(backend='hf', gpu_memory_utilization=dict(task=.6, interrupt=.3),
                  enforce_eager=False, enable_prefix_caching=True, max_context_tokens=None, max_num_seqs=1,
                  attention_backend=None, gemm_tuning_file=None)
    if isinstance(value, dict) and 'api_models' in value:
        result['api_models'] = None
    if value is not None:
        if not isinstance(value, dict) or set(value)-set(result):
            raise ValueError('Unknown evaluation inference configuration')
        result.update(copy.deepcopy(value))
    if result['backend'] not in ('hf', 'vllm', 'api'):
        raise ValueError('evaluation.inference.backend must be hf, vllm or api')
    if type(result['max_num_seqs']) is not int or result['max_num_seqs'] < 1:
        raise ValueError('evaluation.inference.max_num_seqs must be a positive integer')
    for key in ('attention_backend', 'gemm_tuning_file'):
        if result[key] is not None and (not isinstance(result[key], str) or not result[key].strip()):
            raise ValueError(f'evaluation.inference.{key} must be a nonempty string or null')
    if result['backend'] == 'api':
        from training.api_policy import api_models
        result['api_models'] = api_models(result.get('api_models'))
    elif 'api_models' in result:
        raise ValueError('api_models requires evaluation.inference.backend=api')
    memory = result['gpu_memory_utilization']
    if not isinstance(memory, dict) or set(memory) != {'task', 'interrupt'} or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            or not 0 < v < 1 for v in memory.values()) or sum(memory.values()) >= 1:
        raise ValueError('vLLM engine memory fractions must be positive and total less than one')
    if any(type(result[k]) is not bool for k in ('enforce_eager', 'enable_prefix_caching')):
        raise ValueError('vLLM eager and prefix caching settings must be booleans')
    limit = result['max_context_tokens']
    if limit is not None and (type(limit) is not int or not 1024 <= limit <= 131072):
        raise ValueError('evaluation.inference.max_context_tokens must be null or an integer from 1024 to 131072')
    return result


@contextmanager
def gemm_tuning_environment(filename):
    """Give spawned inference workers an offline table without enabling live tuning.

    PyTorch substitutes %d with the device ordinal in the filename. Restore the
    parent's environment so this setting cannot leak into the HF update phase.
    """
    if filename is None:
        yield
        return
    values = dict(PYTORCH_TUNABLEOP_ENABLED='1', PYTORCH_TUNABLEOP_TUNING='0',
                  PYTORCH_TUNABLEOP_RECORD_UNTUNED='0',
                  PYTORCH_TUNABLEOP_FILENAME=str(local_path(filename)))
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def inference_policy(config, settings):
    """Apply the evaluation context window to the selected policy."""
    result = copy.deepcopy(config)
    if settings['max_context_tokens'] is not None:
        result['max_context_tokens'] = settings['max_context_tokens']
    if result['max_new_tokens'] >= result['max_context_tokens']:
        raise ValueError('Evaluation context must exceed reserved completion tokens')
    return result


def adapter_record(directory):
    """Read checkpoint provenance without gating the selected weights."""
    directory = local_path(str(directory))
    saved = json.loads((directory.parent/'checkpoint.json').read_text())
    weights = directory/'adapter_model.safetensors'
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    targets = saved['base']['lora_targets']
    return saved, dict(path=str(directory.relative_to(ROOT)), sha256=digest,
                       policy_version=saved['policy_version'], target_modules=len(targets))


async def finish_cleanup(task):
    while not task.done():
        try: await asyncio.shield(task)
        except asyncio.CancelledError: pass
    return task.result()


class VLLMPolicy:
    trainable = False
    record_logprobs = False
    # Keep the exact existing native chat template and context-budget check.
    encode = HFPolicy.encode

    def __init__(self, config, tokenizer, engine, *, thinking=False, adapter=None, saved=None, metadata=None, log=None):
        self.config, self.tokenizer, self.engine = config, tokenizer, engine
        self.enable_thinking, self.adapter = thinking, adapter
        self.record_logprobs = False
        self.version = saved['policy_version'] if saved else 0
        directory = local_path(config['model_dir'])
        generation_file = directory/'generation_config.json'
        if generation_file.exists():
            model_eos = json.loads(generation_file.read_text()).get('eos_token_id')
        else:
            # The pinned catalogue does not require a generation_config.json.
            # Match Transformers' generation settings derived from model config.
            from transformers import AutoConfig, GenerationConfig
            model_eos = GenerationConfig.from_model_config(AutoConfig.from_pretrained(
                directory, local_files_only=True, trust_remote_code=False)).eos_token_id
        self.stop_ids = eos_ids(model_eos, tokenizer.eos_token_id,
                               tokenizer.convert_tokens_to_ids('<|im_end|>'))
        self.metadata = metadata or {}
        self.log = log or (lambda *_: None)

    async def sample_async(self, prompt_ids, tools, seed, reference=False, max_time=110, *, defer_scoring=True):
        if reference or not defer_scoring:
            raise ValueError('vLLM sampling defers behavior/critic scoring to the HF phase')
        from vllm import SamplingParams
        request_id = uuid.uuid4().hex
        params = SamplingParams(temperature=self.config['temperature'], top_p=self.config['top_p'],
            top_k=self.config['top_k'] or -1, repetition_penalty=1., seed=seed,
            max_tokens=self.config['max_new_tokens'], stop_token_ids=self.stop_ids,
            logprobs=0 if self.record_logprobs else None)
        started = time.monotonic()
        latest, first_token = None, None

        async def generate():
            nonlocal latest, first_token
            async for output in self.engine.generate(dict(prompt_token_ids=prompt_ids), params,
                                                     request_id, lora_request=self.adapter):
                latest = output
                if first_token is None and output.outputs[0].token_ids:
                    first_token = time.monotonic()-started
                    self.log('vllm_first_token', dict(request_id=request_id, seconds=first_token))

        async def stop(reason):
            await self.engine.abort(request_id)
            # Request-scoped abort keeps other worlds and role requests alive.
            self.log('vllm_generation_cancelled', dict(request_id=request_id, stopped=True,
                finish_reason=reason, normalized_finish_reason='time_limit' if reason == 'time_limit' else 'revoked',
                engine_finish_reason=latest.outputs[0].finish_reason if latest else None))

        worker = asyncio.create_task(generate())
        timed_out = False
        try:
            await asyncio.wait_for(asyncio.shield(worker), max_time)
        except (asyncio.CancelledError, asyncio.TimeoutError) as error:
            await finish_cleanup(asyncio.create_task(stop('cancelled' if isinstance(error, asyncio.CancelledError) else 'time_limit')))
            worker.cancel()
            try: await finish_cleanup(worker)
            except asyncio.CancelledError: pass
            if isinstance(error, asyncio.CancelledError): raise
            timed_out = True
        ids = list(latest.outputs[0].token_ids) if latest else []
        raw = self.tokenizer.decode(ids, skip_special_tokens=False)
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        error = None
        try:
            if '<think>' in text and '</think>' not in text:
                raise ValueError('Incomplete reasoning block')
            message = parse_tools(text.split('</think>', 1)[-1].strip(), self.config['family'], tools)
        except (ValueError, KeyError, TypeError) as caught:
            error = str(caught); message = dict(role='assistant', content=text)
        elapsed = time.monotonic()-started
        engine_finish_reason = latest.outputs[0].finish_reason if latest else None
        behavior = None
        if self.record_logprobs:
            entries = latest.outputs[0].logprobs if latest else []
            behavior = [float(entry[token].logprob) for token, entry in zip(ids, entries)]
            if len(behavior) != len(ids) or any(not math.isfinite(v) for v in behavior):
                raise ValueError('Incomplete vLLM behavior logprobs')
        return dict(policy_version=self.version, prompt_ids=prompt_ids, completion_ids=ids,
            completion_mask=[1]*len(ids), old_logprobs=None, reference_logprobs=None,
            scoring_pending=True, reference_requested=False, scoring_seconds=None,
            raw=raw, message=message, parse_error=error, sampling_seed=seed,
            eos_reached=bool(not timed_out and engine_finish_reason=='stop'),
            generation_seconds=elapsed, inference_seconds=elapsed, first_token_seconds=first_token,
            finish_reason='time_limit' if timed_out else engine_finish_reason,
            engine_finish_reason=engine_finish_reason,
            normalized_finish_reason=('time_limit' if timed_out else
                {'stop':'completed', 'length':'token_limit', 'abort':'revoked'}.get(engine_finish_reason, engine_finish_reason)),
            backend='vllm', **(dict(behavior_logprobs=behavior) if self.record_logprobs else {}))


class VLLMPolicies:
    def __init__(self, settings, log=None):
        self.settings, self.log, self.engines = inference_settings(settings), log or (lambda *_: None), []

    async def load(self, c):
        from transformers import AutoTokenizer
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.lora.request import LoRARequest
        policies = {}
        groups = ((Mode.TASK, Mode.THINKING), (Mode.INTERRUPT,))
        for modes in groups:
            load_started = time.monotonic()
            configs = {m:read_policy(c['policy' if m==Mode.TASK else m.value+'_policy']) for m in modes}
            config = configs[modes[0]]
            directory = local_path(config['model_dir'])
            adapters = {m:local_path(c[m.value+'_adapter']) for m in modes if c.get(m.value+'_adapter')}
            records = {m:adapter_record(path) for m,path in adapters.items()}
            configs = {m:inference_policy(v, self.settings) for m,v in configs.items()}
            self.log('vllm_engine_loading', dict(modes=[m.value for m in modes], model=config['model']))
            args = AsyncEngineArgs(model=str(directory), tokenizer=str(directory), dtype='bfloat16',
                trust_remote_code=False, max_model_len=max(v['max_context_tokens'] for v in configs.values()),
                max_num_seqs=self.settings['max_num_seqs'],
                gpu_memory_utilization=self.settings['gpu_memory_utilization'][modes[0].value],
                enforce_eager=self.settings['enforce_eager'],
                enable_prefix_caching=self.settings['enable_prefix_caching'],
                attention_config=({'backend': self.settings['attention_backend']}
                                  if self.settings['attention_backend'] else {}),
                language_model_only=True, enable_lora=bool(adapters),
                max_lora_rank=max(v['lora_r'] for v in configs.values()),
                max_loras=max(1,len(adapters)), seed=c['seed'])
            with gemm_tuning_environment(self.settings['gemm_tuning_file']):
                engine = AsyncLLM.from_engine_args(args)
            self.engines.append(engine)
            tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
            for m in modes:
                saved, evaluated = records.get(m, (None, None))
                adapter = LoRARequest(m.value, list(modes).index(m)+1, str(adapters[m])) if m in adapters else None
                if adapter: await engine.add_lora(adapter)
                metadata = dict(model=config['model'], revision=config['revision'], quantization='none',
                    compute_dtype='bfloat16', backend='vllm', vllm=importlib.metadata.version('vllm'),
                    thinking=m in (Mode.THINKING, Mode.TASK), max_context_tokens=configs[m]['max_context_tokens'],
                    max_new_tokens=configs[m]['max_new_tokens'],
                    shared_engine_modes=[v.value for v in modes], evaluated_adapter=evaluated,
                    max_num_seqs=self.settings['max_num_seqs'])
                metadata.update(attention_backend=self.settings['attention_backend'],
                                gemm_tuning_file=self.settings['gemm_tuning_file'])
                policies[m] = VLLMPolicy(configs[m], tokenizer, engine, thinking=m in (Mode.THINKING, Mode.TASK),
                    adapter=adapter, saved=saved, metadata=metadata, log=self.log)
            self.log('vllm_engine_ready', dict(modes=[m.value for m in modes], model=config['model'],
                                             load_seconds=time.monotonic()-load_started))
        return policies

    def close(self):
        for engine in reversed(self.engines): engine.shutdown()
        self.engines.clear()
