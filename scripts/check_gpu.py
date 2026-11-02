#!/usr/bin/env python3
"""Verify the isolated GPU runtime with one 64x64 forward/backward operation, not training."""
import argparse
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    status = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.free,driver_version", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    free_mib, driver = status.stdout.strip().split(",", 1)
    if int(free_mib) < 2048:
        raise RuntimeError("GPU has less than 2 GiB free; no CUDA context or tensor was created")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("The installed PyTorch build cannot access CUDA")
    device = torch.device("cuda:0")
    value = torch.ones((64, 64), device=device, requires_grad=True)
    torch.cuda.reset_peak_memory_stats(device)
    result = value @ value.T
    result.mean().backward()
    torch.cuda.synchronize(device)
    forward_ok = bool(torch.all(result == 64).item())
    expected_gradient = 2 / value.shape[0]
    backward_ok = bool(torch.all(value.grad == expected_gradient).item())
    if not forward_ok or not backward_ok:
        raise RuntimeError("The tiny GPU forward/backward check produced an unexpected result")
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device), "compute_capability": torch.cuda.get_device_capability(device),
        "compiled_architectures": torch.cuda.get_arch_list(), "driver": driver.strip(),
        "free_mib_before_context": int(free_mib),
        "tensor_peak_bytes": torch.cuda.max_memory_allocated(device),
        "check": "64x64 FP32 matmul and backward", "forward_ok": forward_ok, "backward_ok": backward_ok,
        "expected_gradient": expected_gradient,
        "model_loaded": False, "optimizer_step_executed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
