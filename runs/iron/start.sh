#!/usr/bin/env bash
set -eu
cd /workspace/aimc/runs/iron-ppo-v8-zero-relapse-20261123/work
source scripts/env.sh
export PATH="/workspace/aimc/.runtime/node/bin:/workspace/aimc/.runtime/java21/bin:$PATH"
export HIP_VISIBLE_DEVICES=0 VLLM_PLUGINS='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export JAVA_TOOL_OPTIONS='-XX:ActiveProcessorCount=2 -Xlog:os+container=off'
exec /workspace/aimc/.runtime/vllm-rocm721/venv/bin/python -u runs/iron/cycle.py
