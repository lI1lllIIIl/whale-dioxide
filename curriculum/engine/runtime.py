"""Configurable runtime settings for curriculum rollout collection and PPO updates.

Eliminates hardcoded machine paths, model commit hashes, ports, and stage lists from
the training engine. Every field can be overridden via a JSON file (--runtime) or
environment variables (AIMC_*).
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def _discover_single_subdir(base: Path) -> str:
    if base.is_dir():
        children = sorted(p for p in base.iterdir() if p.is_dir())
        if len(children) == 1:
            return str(children[0])
        if children:
            return str(children[-1])
    return str(base)


def _discover_vllm_bin() -> str:
    env_val = os.environ.get('AIMC_VLLM_BIN')
    if env_val:
        return env_val
    rocm_bin = ROOT / '.runtime/vllm-rocm721/venv/bin/vllm'
    if rocm_bin.is_file():
        return str(rocm_bin)
    found = shutil.which('vllm')
    return found or str(rocm_bin)


@dataclass(frozen=True)
class RuntimeConfig:
    vllm_bin: str
    model_9b: str
    model_4b: str
    interrupt_adapter: str
    port_9b: int = 19611
    port_4b: int = 19612
    gpu_mem_9b: float = 0.55
    gpu_mem_4b: float = 0.35
    max_model_len: int = 16384
    max_num_seqs: int = 4
    max_num_batched_tokens: int = 4096
    max_lora_rank: int = 8
    stages: tuple[str, ...] = ('22-thinking', '23-task', '24-thinking', '25-task')
    lock_file: str = str(ROOT / '.runtime/local-map-gpu0.lock')
    critic_lr: float = 3e-4
    kl_beta: float = 0.04
    base_seed: int = 20261122
    training_base_9b: str | None = None
    native_interrupt: bool = True
    native_interrupt_checkpoint: str = str(ROOT / 'models/interrupt-survival-food-v4-hunt-round8-20261128/checkpoint.pt')

    @classmethod
    def load(cls, path: Path | str | None = None, *, stages: tuple[str, ...] | None = None) -> 'RuntimeConfig':
        raw = json.loads(Path(path).read_text()) if path else {}

        def _get(key, env_key, default, cast=str):
            if env_key in os.environ and os.environ[env_key] != '':
                return cast(os.environ[env_key])
            if key in raw and raw[key] is not None:
                return cast(raw[key])
            return default

        raw_stages = stages
        if raw_stages is None:
            env_stages = os.environ.get('AIMC_STAGES')
            if env_stages:
                raw_stages = tuple(s.strip() for s in env_stages.split(',') if s.strip())
            elif 'stages' in raw:
                raw_stages = tuple(raw['stages'])
            else:
                raw_stages = cls.stages

        return cls(
            vllm_bin=_get('vllm_bin', 'AIMC_VLLM_BIN', _discover_vllm_bin(), str),
            model_9b=_get('model_9b', 'AIMC_MODEL_9B', _discover_single_subdir(ROOT / 'models/Qwen3.5-9B'), str),
            model_4b=_get('model_4b', 'AIMC_MODEL_4B', _discover_single_subdir(ROOT / 'models/Qwen3.5-4B'), str),
            interrupt_adapter=_get(
                'interrupt_adapter', 'AIMC_INTERRUPT_ADAPTER',
                str(ROOT / 'runs/hybrid-sft-20261119/interrupt_4b/adapter'), str,
            ),
            port_9b=_get('port_9b', 'AIMC_PORT_9B', 19611, int),
            port_4b=_get('port_4b', 'AIMC_PORT_4B', 19612, int),
            gpu_mem_9b=_get('gpu_mem_9b', 'AIMC_GPU_MEM_9B', 0.55, float),
            gpu_mem_4b=_get('gpu_mem_4b', 'AIMC_GPU_MEM_4B', 0.35, float),
            max_model_len=_get('max_model_len', 'AIMC_MAX_MODEL_LEN', 16384, int),
            max_num_seqs=_get('max_num_seqs', 'AIMC_MAX_NUM_SEQS', 4, int),
            max_num_batched_tokens=_get('max_num_batched_tokens', 'AIMC_MAX_NUM_BATCHED_TOKENS', 4096, int),
            max_lora_rank=_get('max_lora_rank', 'AIMC_MAX_LORA_RANK', 8, int),
            stages=tuple(raw_stages),
            lock_file=_get('lock_file', 'AIMC_GPU_LOCK', str(ROOT / '.runtime/local-map-gpu0.lock'), str),
            critic_lr=_get('critic_lr', 'AIMC_CRITIC_LR', 3e-4, float),
            kl_beta=_get('kl_beta', 'AIMC_KL_BETA', 0.04, float),
            base_seed=_get('base_seed', 'AIMC_BASE_SEED', 20261122, int),
            training_base_9b=_get('training_base_9b', 'AIMC_TRAINING_BASE_9B', None, str),
            native_interrupt=_get(
                'native_interrupt', 'AIMC_NATIVE_INTERRUPT', True,
                lambda v: v if isinstance(v, bool) else str(v).strip().lower() not in ('0', 'false', 'no', 'off'),
            ),
            native_interrupt_checkpoint=_get(
                'native_interrupt_checkpoint', 'AIMC_NATIVE_INTERRUPT_CHECKPOINT',
                str(ROOT / 'models/interrupt-survival-food-v4-hunt-round8-20261128/checkpoint.pt'), str,
            ),
        )

    def endpoint_env(self) -> dict[str, str]:
        return {
            'AIMC_TASK_ENDPOINT': f'http://127.0.0.1:{self.port_9b}/v1/chat/completions',
            'AIMC_TASK_MODEL': 'task',
            'AIMC_THINKING_ENDPOINT': f'http://127.0.0.1:{self.port_9b}/v1/chat/completions',
            'AIMC_THINKING_MODEL': 'thinking-v2',
            'AIMC_INTERRUPT_ENDPOINT': f'http://127.0.0.1:{self.port_4b}/v1/chat/completions',
            'AIMC_INTERRUPT_MODEL': 'interrupt-4b',
        }
