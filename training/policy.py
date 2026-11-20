"""Frozen-backbone HF/PEFT policy. Construction is the only model-loading point."""
import copy
from collections.abc import Mapping
import hashlib
import json
import time
import threading
from functools import wraps
from pathlib import Path
from scripts.local_model_server import eos_ids, parse_tools
from .config import ROOT, local_path, read_policy
from .objective import completion_logprobs, completion_statistics
from .checkpoint import sft_actor_checkpoint, sft_actor_provenance


# Transformers generation changes process-wide RNG and may toggle PEFT state.
# Serialize every HF GPU operation across all worlds and roles, including
# reference scoring and critic bootstrap. vLLM has its own request scheduler.
HF_EXECUTION_LOCK = threading.RLock()


def serialized_hf(method):
    @wraps(method)
    def execute(*args, **kwargs):
        with HF_EXECUTION_LOCK:
            return method(*args, **kwargs)
    return execute


async def model_operation(method, *args):
    """Join a scoring worker before cancellation releases a sampling barrier."""
    import asyncio
    task = asyncio.create_task(asyncio.to_thread(method, *args))
    try: return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try: await asyncio.shield(task)
            except asyncio.CancelledError: pass
        task.result()
        raise


class ContextBudgetError(RuntimeError):
    pass


class GenerationCancelled(Exception):
    """An incomplete generation is diagnostic data, never an RL decision."""


class HFPolicy:
    def __init__(self, config, seed, trainable, adapter_dir=None, with_value_head=False, enable_thinking=False):
        import torch
        import transformers
        import peft
        import importlib.metadata
        from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig, set_seed
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        config = read_policy(config)
        self.config = config; self.version = 0; self.trainable = trainable; self.enable_thinking = enable_thinking
        if not torch.cuda.is_available():
            raise RuntimeError('Real policy collection/training requires an available CUDA GPU')
        set_seed(seed)
        directory = local_path(config['model_dir'])
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        loader = AutoModelForCausalLM if config['family'] == 'qwen3' else AutoModelForImageTextToText
        kwargs = {'local_files_only': True, 'trust_remote_code': False, 'dtype': torch.bfloat16,
                  'device_map': {'': 0}, 'attn_implementation': 'sdpa'}
        if config['quantization'] == 'nf4':
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = loader.from_pretrained(directory, **kwargs)
        self.stop_ids = eos_ids(model.generation_config.eos_token_id, self.tokenizer.eos_token_id,
                               self.tokenizer.convert_tokens_to_ids('<|im_end|>'))
        if config['quantization'] == 'nf4':
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=trainable,
                gradient_checkpointing_kwargs={'use_reentrant': False})
        else:
            model.requires_grad_(False)
            if trainable:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                model.enable_input_require_grads()
        # Resolve actual text-layer Linear modules, including Qwen3.5's hybrid
        # projections. Never train the unused vision tower or output head.
        targets = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
                   and name and not any(part in name.lower() for part in ['visual', 'vision', 'lm_head'])]
        if not targets:
            raise RuntimeError('No text Linear targets found; refusing an empty adapter')
        adapter = LoraConfig(r=config['lora_r'], lora_alpha=config['lora_alpha'], lora_dropout=0.0,
                             target_modules=targets, bias='none', task_type='CAUSAL_LM')
        self.model = get_peft_model(model, adapter)
        # Exact behavior-policy scoring requires no dropout between generation
        # and optimization. Qwen attention dropout is normally already zero.
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout): module.p = 0.0
        if not trainable: self.model.requires_grad_(False)
        illegal = [name for name, param in self.model.named_parameters() if param.requires_grad and 'lora_' not in name]
        if illegal: raise RuntimeError('Unexpected trainable base parameters: ' + str(illegal[:3]))
        self.model.eval()
        self.value_head = None
        if with_value_head:
            hidden = self.model.get_output_embeddings().weight.shape[1]
            self.value_head = torch.nn.Linear(hidden, 1, device=next(self.model.parameters()).device, dtype=torch.float32)
            torch.nn.init.zeros_(self.value_head.weight); torch.nn.init.zeros_(self.value_head.bias)
            self.value_head.requires_grad_(trainable); self.value_head.eval()
        self.metadata = {'model': config['model'], 'revision': config['revision'], 'quantization': config['quantization'],
                         'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__,
                         'bitsandbytes': importlib.metadata.version('bitsandbytes') if config['quantization'] == 'nf4' else None, 'eos_token_ids': self.stop_ids,
                         'lora_targets': targets, 'lora_r': config['lora_r'], 'lora_alpha': config['lora_alpha'],
                         'trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                         'compute_dtype': 'bfloat16', 'thinking': enable_thinking,
                         'max_context_tokens': config['max_context_tokens'], 'max_new_tokens': config['max_new_tokens'],
                         'sampling': {key: config[key] for key in ['temperature', 'top_p', 'top_k']},
                         'kl_reference': 'frozen quantized base with adapters disabled'}
        if trainable and config.get('offload_frozen_mlp'):
            from .frozen_mlp import offload_frozen_mlp
            self.metadata['offloaded_frozen_mlp_bytes'] = offload_frozen_mlp(self.model)
        self.metadata['value_head'] = {'enabled': with_value_head, 'alignment': 'pre-decision-v2',
            'trainable_parameters': sum(p.numel() for p in self.value_head.parameters() if p.requires_grad) if self.value_head is not None else 0}
        if adapter_dir is not None: self.load_evaluation_adapter(adapter_dir)

    def load_evaluation_adapter(self, directory):
        if self.trainable: raise ValueError('Use the training checkpoint restore path for trainable policies')
        self._load_adapter(directory, evaluation=True)

    def load_training_adapter(self, directory, *, restore_critic=True):
        if not self.trainable: raise ValueError('Training resume requires a trainable policy')
        self._load_adapter(directory, evaluation=False, restore_critic=restore_critic)

    def load_sft_actor(self, directory):
        """Import Task actor weights into a fresh PPO policy and critic."""
        if not self.trainable or self.value_head is None or self.version != 0:
            raise ValueError('SFT actor import requires a fresh trainable PPO policy')
        record = sft_actor_checkpoint(directory, self.config)
        self._load_actor_weights(local_path(str(directory))/'adapter')
        import torch
        torch.nn.init.zeros_(self.value_head.weight); torch.nn.init.zeros_(self.value_head.bias)
        self.value_head.requires_grad_(True); self.value_head.eval()
        self.version = 0
        provenance = sft_actor_provenance(directory, record, self.config)
        self.metadata['training_initialization'] = provenance
        return provenance

    def _load_actor_weights(self, directory):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        weights = directory / 'adapter_model.safetensors'
        state = load_file(str(weights), device='cpu')
        set_peft_model_state_dict(self.model, state)
        self.model.eval()
        return weights

    def _load_adapter(self, directory, evaluation, *, restore_critic=True):
        directory = local_path(str(directory))
        checkpoint = json.loads((directory.parent / 'checkpoint.json').read_text())
        weights = self._load_actor_weights(directory)
        if evaluation: self.model.requires_grad_(False)
        if restore_critic and self.value_head is not None:
            import torch
            critic = directory/'value_head.pt'
            critic_hash = hashlib.sha256(critic.read_bytes()).hexdigest()
            state = torch.load(critic, map_location='cpu', weights_only=True)
            self.value_head.load_state_dict(state, strict=True)
            self.value_head.requires_grad_(self.trainable and not evaluation)
            self.value_head.eval()
            self.metadata['checkpoint_critic_sha256'] = critic_hash
        self.version = checkpoint['policy_version']
        self.metadata['evaluated_adapter' if evaluation else 'resumed_adapter'] = {'path': str(directory.relative_to(ROOT)),
            'sha256': hashlib.sha256(weights.read_bytes()).hexdigest(), 'policy_version': self.version}
        self.metadata['checkpoint_interface_sha256'] = checkpoint.get('interface_sha256')

    def encode(self, messages, tools):
        messages = copy.deepcopy(messages)
        for message in messages:
            for call in message.get('tool_calls', []):
                if isinstance(call['function']['arguments'], str):
                    call['function']['arguments'] = json.loads(call['function']['arguments'])
        tokens = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                    add_generation_prompt=True, enable_thinking=getattr(self, 'enable_thinking', False), return_dict=False)
        if isinstance(tokens, Mapping): tokens = tokens['input_ids']
        if not isinstance(tokens, list) or not tokens or any(type(token) is not int for token in tokens):
            raise ValueError('Expected one flat list of prompt token IDs')
        if len(tokens) + self.config['max_new_tokens'] > self.config['max_context_tokens']:
            raise ContextBudgetError('Prompt plus reserved completion exceeds token budget')
        return tokens

    async def sample_async(self, *args, **kwargs):
        import asyncio
        import threading
        cancel = threading.Event()
        def generate():
            try: return self.sample(*args, **kwargs, cancel=cancel), None
            except Exception as error: return None, error
        worker = asyncio.create_task(asyncio.to_thread(generate))
        try:
            value, error = await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancel.set()
            # Cancelling an asyncio waiter does not stop its GPU worker. Join
            # before a peer role or optimizer can use the generation channel.
            while not worker.done():
                try: await asyncio.shield(worker)
                except asyncio.CancelledError: pass
            _, error = worker.result()
            if error is not None and not isinstance(error, GenerationCancelled): raise error
            raise
        if error is not None: raise error
        return value

    @serialized_hf
    def sample(self, prompt_ids, tools, seed, reference=False, max_time=110, *, defer_scoring=False, cancel=None):
        if cancel is not None and cancel.is_set(): raise GenerationCancelled()
        import torch
        from transformers import GenerationConfig, set_seed
        self.model.eval(); set_seed(seed)
        inputs = torch.tensor([prompt_ids], device=next(self.model.parameters()).device)
        # Fresh GenerationConfig avoids inherited top-k, repetition penalties,
        # forced tokens or other processors that would change the likelihood.
        generation = GenerationConfig(do_sample=True, temperature=self.config['temperature'],
            top_p=self.config['top_p'], top_k=self.config['top_k'],
            repetition_penalty=1.0, eos_token_id=self.stop_ids, pad_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=self.config['max_new_tokens'], use_cache=True, max_time=max_time)
        started = time.monotonic()
        extra = {}
        if cancel is not None:
            from transformers import StoppingCriteria, StoppingCriteriaList
            class Cancelled(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs): return cancel.is_set()
            extra['stopping_criteria'] = StoppingCriteriaList([Cancelled()])
        try:
            with torch.no_grad():
                result = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=generation, **extra)
            if cancel is not None and cancel.is_set(): raise GenerationCancelled()
        finally:
            if cancel is not None and cancel.is_set() and inputs.is_cuda:
                torch.cuda.synchronize(inputs.device)
        ids = result[0, len(prompt_ids):].tolist()
        generation_seconds = time.monotonic()-started
        raw = self.tokenizer.decode(ids, skip_special_tokens=False)
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        error = None
        try:
            if '<think>' in text and '</think>' not in text:
                raise ValueError('Incomplete reasoning block')
            text = text.split('</think>', 1)[-1].strip()
            message = parse_tools(text, self.config['family'], tools)
        except (ValueError, KeyError, TypeError) as caught:
            error = str(caught); message = {'role': 'assistant', 'content': text}
        sample = {'policy_version': self.version, 'prompt_ids': prompt_ids, 'completion_ids': ids,
                'completion_mask': [1] * len(ids), 'old_logprobs': None, 'reference_logprobs': None,
                'scoring_pending': True, 'reference_requested': reference, 'scoring_seconds': None,
                'raw': raw, 'message': message, 'parse_error': error, 'sampling_seed': seed,
                'eos_reached': bool(ids and ids[-1] in self.stop_ids), 'generation_seconds': generation_seconds,
                'finish_reason': ('stop' if ids and ids[-1] in self.stop_ids else
                    'length' if len(ids) >= self.config['max_new_tokens'] else 'time_limit'),
                'engine_finish_reason': None}
        from training.generation import normalize_finish
        normalize_finish(sample)
        if not defer_scoring:
            self.score_sample(sample)
        # Deferred samples report action-ready latency, excluding later scoring.
        # The default synchronous path retains its previous end-to-end meaning.
        sample['inference_seconds'] = time.monotonic()-started
        return sample

    @serialized_hf
    def score_sample(self, sample):
        """Score saved tokens against the unchanged sampling policy, outside play."""
        import torch
        if sample['policy_version'] != self.version:
            raise ValueError('Cannot score tokens with a different policy version')
        if sample.get('scoring_pending') is not True:
            raise ValueError('Sample likelihoods are already scored')
        started = time.monotonic()
        self.model.eval()
        with torch.no_grad():
            old, values = completion_statistics(self.model, sample['prompt_ids'], sample['completion_ids'], self.value_head)
            old = old.cpu().tolist()
            values = None if values is None else float(values.detach().cpu())
            ref = None
            if sample['reference_requested']:
                with self.model.disable_adapter():
                    ref = completion_logprobs(self.model, sample['prompt_ids'], sample['completion_ids']).cpu().tolist()
        # Publish only a complete score; a failed reference pass remains pending.
        if 'behavior_logprobs' in sample:
            import math
            behavior = sample['behavior_logprobs']
            if len(behavior) != len(old) or any(type(v) not in (int, float) or not math.isfinite(v) for v in behavior):
                raise ValueError('Invalid recorded behavior likelihoods')
            differences = [abs(a-b) for a,b in zip(old, behavior)]
            sample['behavior_hf_logprob_difference'] = dict(max_abs=max(differences, default=0.),
                mean_abs=sum(differences)/max(1,len(differences)))
            old = list(behavior)
        sample.update(old_logprobs=old, reference_logprobs=ref, scoring_pending=False,
                      scoring_seconds=time.monotonic()-started)
        if values is not None:
            sample['old_value'] = values

    @serialized_hf
    def value(self, prompt_ids):
        """Evaluate a boundary state without sampling a synthetic tool decision."""
        import torch
        if self.value_head is None: raise ValueError('Boundary bootstrap requires a critic')
        self.model.eval(); self.value_head.eval()
        with torch.no_grad():
            _, value = completion_statistics(self.model, prompt_ids, [self.stop_ids[0]], self.value_head)
        return float(value.detach().cpu())

    def save(self, directory):
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        if self.value_head is not None:
            import torch
            torch.save(self.value_head.state_dict(), Path(directory) / 'value_head.pt')
