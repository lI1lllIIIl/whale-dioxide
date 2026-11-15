set -eu
export PYTHONPATH=/workspace/aimc/.runtime/kernel-validation-20261115/packages
export ROCM_PATH=/workspace/aimc/.runtime/kernel-validation-20261115/sysroot/opt/rocm-7.2.1
export ROCM_HOME="$ROCM_PATH" HIP_PATH="$ROCM_PATH"
export HIP_CLANG_PATH=/opt/rocm-7.2.1/llvm/bin
export HIP_ARCHITECTURES=gfx1100 PYTORCH_ROCM_ARCH=gfx1100 HIP_VISIBLE_DEVICES=0
export CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=2
export CC=/workspace/aimc/.runtime/vllm-rocm721/cc CXX=/workspace/aimc/.runtime/vllm-rocm721/cc
export CPATH=/workspace/aimc/.runtime/vllm-rocm721/sysroot/usr/include/python3.12:/workspace/aimc/.runtime/vllm-rocm721/sysroot/usr/include/x86_64-linux-gnu/python3.12
export PATH=/workspace/aimc/.runtime/kernel-validation-20261115/packages/bin:$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:/opt/rocm-7.2.1/lib
timeout 360 /workspace/aimc/.runtime/uv/bin/uv pip install --python /workspace/aimc/.venv-gpu/bin/python --target /workspace/aimc/.runtime/kernel-validation-20261115/packages --no-deps --no-build-isolation causal-conv1d==1.7.0
