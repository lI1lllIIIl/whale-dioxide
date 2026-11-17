"""Tune recorded BF16 linear GEMMs in the existing ROCm runtime, on GPU 0."""
import argparse
import fcntl
import json
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', nargs='+', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with open('/workspace/aimc/.runtime/local-map-gpu0.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import torch
        from torch.cuda import tunable
        torch.manual_seed(20261117)
        tunable.set_filename(str(out/'gemm0.csv'))
        tunable.enable(True)
        tunable.tuning_enable(True)
        tunable.record_untuned_enable(False)
        tunable.set_max_tuning_duration(10)
        tunable.set_max_tuning_iterations(50)
        tunable.set_rotating_buffer_size(256)
        entries = sorted({line for name in args.inputs for line in Path(name).read_text().splitlines()
                          if line.startswith('GemmTunableOp_BFloat16_TN,')})
        # Decode shapes and the normal chunked-prefill size. Other shapes retain
        # the default BLAS algorithm instead of searching during live inference.
        selected = [line for line in entries if int(line.split(',')[1].split('_')[2]) <= 16
                    or int(line.split(',')[1].split('_')[2]) == 2048]
        (out/'selected.csv').write_text('\n'.join(selected)+'\n')
        for i, line in enumerate(selected):
            _, shape = line.split(',')
            n, m, k = map(int, shape.split('_')[1:4])
            x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
            weight = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
            tunable.enable(False)
            reference = torch.nn.functional.linear(x, weight)
            torch.cuda.synchronize()
            started = time.monotonic()
            tunable.enable(True)
            result = torch.nn.functional.linear(x, weight)
            torch.cuda.synchronize()
            error = (result.float()-reference.float())
            row = dict(index=i+1, total=len(selected), signature=line,
                       seconds=time.monotonic()-started,
                       relative_l2=(error.norm()/reference.float().norm()).item(),
                       max_abs_error=error.abs().max().item(),
                       finite=bool(torch.isfinite(result).all().item()))
            if not row['finite'] or row['relative_l2'] > .01:
                raise RuntimeError(f'GEMM numerical regression: {row}')
            with (out/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            # Save completed tuning work after each shape, including validators.
            with (out/'gemm0.csv').open('w') as f:
                for key, value in tunable.get_validators():
                    f.write(f'Validator,{key},{value}\n')
                for op, signature, solution, duration in tunable.get_results():
                    f.write(f'{op},{signature},{solution},{duration}\n')
            print(json.dumps(row), flush=True)
            del x, weight, reference, result, error
        print(json.dumps(dict(kind='complete', entries=len(tunable.get_results()))), flush=True)


if __name__ == '__main__':
    main()
