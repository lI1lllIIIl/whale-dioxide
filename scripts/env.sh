#!/usr/bin/env bash
# Source this file on the experiment host; it does not modify shell startup files.
AIMC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export AIMC_ROOT
export JAVA_HOME="$AIMC_ROOT/.runtime/java17"
export PATH="$AIMC_ROOT/.runtime/node/bin:$AIMC_ROOT/.runtime/uv/bin:$JAVA_HOME/bin:$PATH"
export AIMC_PYTHON="$AIMC_ROOT/.venv-gpu/bin/python"
export UV_CACHE_DIR="$AIMC_ROOT/.runtime/uv-cache"
export npm_config_cache="$AIMC_ROOT/.runtime/npm-cache"
