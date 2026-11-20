#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=${1:?pass a fresh run directory}
export CPATH=/nix/store/60m4rxhg2fldqaak400c0lry96ijrzqn-python3-3.13.13/include/python3.13
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="runs/interrupt-action-ttft-5080-20261119-v1/deps:."
.venv-gpu/bin/python -u -m scripts.experiments.tick_interrupt.run "$out"
.venv-gpu/bin/python -m scripts.experiments.tick_interrupt.audit "$out"

