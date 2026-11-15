"""Reserve GPU0 across sequential workers and stop only this probe's children."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/workspace/aimc/.runtime/kernel-validation-20261115/learning-probe')
WORKSPACE = Path('/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/workspace')
RESULTS = WORKSPACE / 'runs/diagnostic/kernel-learning-validation-20261115'
TRAIN_PYTHON = '/workspace/aimc/.venv-gpu/bin/python'
VLLM_PYTHON = '/workspace/aimc/.runtime/vllm-rocm721/venv/bin/python'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    locks = []
    for path in ['/workspace/aimc/.runtime/local-map-gpu0.lock',
                 '/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/control/flow.lock']:
        stream = open(path, 'a')
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(stream)
    lock_fds = tuple(stream.fileno() for stream in locks)
    RESULTS.mkdir(exist_ok=False)
    started = time.monotonic()
    status = dict(status='running', controller_pid=os.getpid(), phases=[])

    def save():
        temporary = RESULTS / 'status.tmp'
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(RESULTS / 'status.json')

    def interrupted(signum, frame):
        raise KeyboardInterrupt('Probe interrupted')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    data = Path('/workspace/aimc/runs/coordinate-sft-fixed-20261115T100811Z/data')
    train = (data / 'train.jsonl').read_text()
    (RESULTS / 'train.jsonl').write_text(train)
    dev = [json.loads(line) for line in (data / 'dev.jsonl').read_text().splitlines()]
    families = sorted({case['family'] for case in dev})
    # Predeclared balanced holdout: first four rows per family in the frozen dev file.
    selected = [case for family in families for case in [c for c in dev if c['family'] == family][:4]]
    coordinate_cases = [case for case in selected if 'position' in case['expected']['arguments']]
    for name, cases in [('dev-balanced.jsonl', selected), ('dev-coordinates.jsonl', coordinate_cases)]:
        (RESULTS / name).write_text(''.join(json.dumps(case, ensure_ascii=False, separators=(',', ':')) + '\n' for case in cases))
    assert len(selected) == 40 and len(coordinate_cases) == 28
    provenance = dict(training_source=str(data / 'train.jsonl'), training_sha256=digest(data / 'train.jsonl'),
        dev_source=str(data / 'dev.jsonl'), dev_source_sha256=digest(data / 'dev.jsonl'),
        holdout_ids=[case['id'] for case in selected], selection='first four examples of each family in frozen dev order',
        optimizer_updates=6, examples_per_update=8, supervised_training_examples_seen=48,
        generated_examples_per_adapter=40, teacher_forced_examples=28,
        script_sha256={p.name: digest(p) for p in ROOT.glob('*.py')})
    (RESULTS / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    env = os.environ.copy()
    env.update(HIP_VISIBLE_DEVICES='0', CC='/workspace/aimc/.runtime/vllm-rocm721/cc',
               PYTHONPATH=str(WORKSPACE), PYTHONDONTWRITEBYTECODE='1',
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    phases = [
        ('baseline', [TRAIN_PYTHON, '-B', str(ROOT / 'train_probe.py'), '--mode', 'baseline', '--root', str(RESULTS)], env.copy(), 1800),
        ('fast', [TRAIN_PYTHON, '-B', str(ROOT / 'train_probe.py'), '--mode', 'fast', '--root', str(RESULTS)], env.copy(), 1800),
        ('vllm-generation', [VLLM_PYTHON, '-B', str(ROOT / 'generate_probe.py'), '--root', str(RESULTS)], env.copy(), 2400),
    ]
    phases[1][2]['PYTHONPATH'] = '/workspace/aimc/.runtime/kernel-validation-20261115/packages:' + str(WORKSPACE)
    phases[1][2]['TRITON_CACHE_DIR'] = '/workspace/aimc/.runtime/kernel-validation-20261115/triton-cache'
    # Match the existing vLLM runtime activation, without changing the training runtime.
    activation = Path('/workspace/aimc/.runtime/vllm-rocm721/activate.sh').read_text()
    (RESULTS / 'vllm-activation-source.txt').write_text(activation)
    phases[2][2]['LD_LIBRARY_PATH'] = '/workspace/aimc/.runtime/vllm-rocm721/sysroot/usr/lib/x86_64-linux-gnu:/workspace/aimc/.runtime/vllm-rocm721/sysroot/opt/rocm-7.2.1/lib:/opt/rocm/lib' + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    phases[2][2]['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    child = None
    try:
        for name, command, worker_env, timeout in phases:
            deadline = time.monotonic() + 45
            while True:
                device = Path('/sys/class/drm/card1/device')
                used = int((device / 'mem_info_vram_used').read_text())
                busy = int((device / 'gpu_busy_percent').read_text())
                if used < 256 * 2**20 and busy <= 2:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'GPU not idle: {used=} {busy=}')
                time.sleep(1)
            phase = dict(name=name, command=command, status='running', started_seconds=time.monotonic() - started)
            status['phases'].append(phase)
            status['phase'] = name
            save()
            with (RESULTS / (name + '.log')).open('xb') as output:
                child = subprocess.Popen(command, cwd=WORKSPACE, env=worker_env, stdin=subprocess.DEVNULL,
                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=lock_fds)
                phase['pid'] = child.pid
                save()
                code = child.wait(timeout=timeout)
            phase.update(exit_code=code, status='completed' if code == 0 else 'failed',
                         finished_seconds=time.monotonic() - started)
            save()
            if code:
                raise RuntimeError(f'{name} exited {code}')
            child = None
            if name == 'fast':
                baseline = json.loads((RESULTS / 'baseline/report.json').read_text())
                fast = json.loads((RESULTS / 'fast/report.json').read_text())
                for key in ['initial_lora_sha256', 'selected_ids', 'train_sha256', 'eval_sha256', 'policy']:
                    assert baseline[key] == fast[key], key
        status.update(status='completed', seconds=time.monotonic() - started)
    except BaseException as error:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        status.update(status='failed', error=repr(error), seconds=time.monotonic() - started)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
