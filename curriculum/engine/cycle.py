"""Course-agnostic collect -> PPO learning cycle orchestrator."""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from curriculum import COURSE_NAMES, load_course

from .runtime import ROOT, RuntimeConfig


def read(p: Path):
    return json.loads(p.read_text())


def save(p: Path, obj) -> None:
    t = p.with_suffix('.writing')
    t.write_text(json.dumps(obj, indent=2))
    t.replace(p)


def sha(p: Path) -> str:
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def state(run_dir: Path, name: str, phase: str) -> None:
    print(f'[CYCLE] {name} -> {phase} ({time.strftime("%H:%M:%S")})', flush=True)
    save(run_dir / 'progress.json', dict(stage=name, phase=phase, utc=time.time()))


def svc(cmd, log: Path, *, cwd: Path | None = None):
    with log.open('a') as f:
        return subprocess.Popen(cmd, cwd=cwd or ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def stop(p) -> None:
    if p is None:
        return
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()


def wait_native_interrupt(proc, log_path: Path, timeout_s: int = 300):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'Native 0.8B Interrupt server exited prematurely (rc={proc.returncode})')
        if log_path.is_file():
            for line in log_path.read_text(errors='replace').splitlines():
                if line.startswith('ready '):
                    return line.strip()
        time.sleep(1)
    raise TimeoutError('Native 0.8B Interrupt startup timeout')


def wait_vllm(proc, port: int, label: str):
    for _ in range(360):
        if proc.poll() is not None:
            raise RuntimeError(f'vLLM {label} exited prematurely')
        try:
            return json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2))['data']
        except OSError:
            time.sleep(1)
    raise TimeoutError(f'vLLM {label} startup timeout')


def compute_interface_hash(course_name: str, course, run_dir: Path) -> str:
    parts = [sha(ROOT / 'configs/harness/hybrid-dual.json')]
    if course_name.startswith('mix:'):
        from curriculum.mix import parse_mix_spec
        for sub_name, count in parse_mix_spec(course_name):
            sub = load_course(sub_name, run_dir)
            parts.append(f'{sub_name}={count}')
            if sub.prompt:
                parts.extend((sha(sub.prompt), sub.goal, *sub.excluded_task_tools))
            if sub.extra_tools:
                parts.append(json.dumps(sub.extra_tools))
    else:
        if course.prompt:
            parts.extend((sha(course.prompt), course.goal, *course.excluded_task_tools))
        if course.extra_tools:
            parts.append(json.dumps(course.extra_tools))
    return hashlib.sha256(':'.join(parts).encode()).hexdigest()


def _ensure_runtime_env() -> None:
    os.environ.setdefault('VLLM_PLUGINS', '')
    os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('JAVA_TOOL_OPTIONS', '-XX:ActiveProcessorCount=2 -Xlog:os+container=off')
    if Path('/opt/rocm').exists():
        os.environ.setdefault('HIP_VISIBLE_DEVICES', '0')
    extra_bins = [str(p) for p in (ROOT / '.runtime/node/bin', ROOT / '.runtime/java21/bin') if p.is_dir()]
    if extra_bins:
        cur_path = os.environ.get('PATH', '')
        missing = [b for b in extra_bins if b not in cur_path.split(':')]
        if missing:
            os.environ['PATH'] = ':'.join(missing + ([cur_path] if cur_path else []))


def run(run_dir: Path, course_name: str = 'iron_pickaxe', eula: Path | None = None, runtime_path: Path | None = None, stages=None):
    _ensure_runtime_env()
    course = load_course(course_name, run_dir)
    rt = RuntimeConfig.load(runtime_path, stages=tuple(stages) if stages else None)
    Path(rt.lock_file).parent.mkdir(parents=True, exist_ok=True)
    lock = Path(rt.lock_file).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    actors = {role: run_dir / 'parents' / role / 'adapter' for role in ('task', 'thinking')}
    versions = {role: read(path.parent / 'checkpoint.json')['policy_version'] for role, path in actors.items()}

    for name in rt.stages:
        s = run_dir / name
        s.mkdir(exist_ok=True)
        role = name.split('-')[1]
        sampling = s / 'sampling.json'
        if sampling.is_file() and read(sampling).get('course', 'iron_pickaxe') != course_name:
            raise ValueError(f'{s} was collected for a different course')
        if (s / 'checkpoint/checkpoint.json').exists():
            actors[role] = s / 'checkpoint/adapter'
            versions[role] = read(s / 'checkpoint/checkpoint.json')['policy_version']
            continue
        if not (s / 'collected').exists():
            m9 = m4 = None
            try:
                if rt.native_interrupt:
                    state(run_dir, name, 'starting_native_interrupt_08b')
                    ni_log = s / 'interrupt-08b.log'
                    m4 = svc([
                        sys.executable, '-u', '-m', 'scripts.experiments.tick_interrupt.serve',
                        rt.native_interrupt_checkpoint,
                    ], ni_log, cwd=ROOT)
                    ready_line = wait_native_interrupt(m4, ni_log)
                    print(f'[CYCLE] {name}: 0.8B native interrupt {ready_line}', flush=True)

                state(run_dir, name, 'starting_vllm_9b')
                common = [
                    '--host', '127.0.0.1', '--dtype', 'bfloat16', '--language-model-only',
                    '--enable-lora', '--max-lora-rank', str(rt.max_lora_rank),
                    '--max-model-len', str(rt.max_model_len),
                    '--max-num-seqs', str(rt.max_num_seqs),
                    '--max-num-batched-tokens', str(rt.max_num_batched_tokens),
                    '--enforce-eager', '--enable-prefix-caching', '--enable-auto-tool-choice',
                    '--tool-call-parser', 'qwen3_xml', '--reasoning-parser', 'qwen3',
                ]
                m9 = svc([
                    rt.vllm_bin, 'serve', rt.model_9b,
                    *common, '--port', str(rt.port_9b),
                    '--gpu-memory-utilization', str(rt.gpu_mem_9b), '--max-loras', '2',
                    '--lora-modules', f'task={actors["task"]}', f'thinking-v2={actors["thinking"]}',
                ], s / 'vllm-9b.log')
                wait_vllm(m9, rt.port_9b, '9B')

                if not rt.native_interrupt:
                    state(run_dir, name, 'starting_vllm_4b')
                    m4 = svc([
                        rt.vllm_bin, 'serve', rt.model_4b,
                        *common, '--port', str(rt.port_4b),
                        '--gpu-memory-utilization', str(rt.gpu_mem_4b), '--max-loras', '1',
                        '--lora-modules', f'interrupt-4b={rt.interrupt_adapter}',
                    ], s / 'vllm-4b.log')
                    wait_vllm(m4, rt.port_4b, '4B')

                interface = compute_interface_hash(course_name, course, run_dir)
                save(sampling, dict(
                    role=role, course=course_name, versions=dict(versions),
                    actors={k: str(v) for k, v in actors.items()},
                    hashes={k: sha(v / 'adapter_model.safetensors') for k, v in actors.items()},
                    interface=interface, started_utc=time.time(),
                ))
                state(run_dir, name, 'collecting')
                collect = [
                    sys.executable, '-u', '-m', 'curriculum.engine.collect',
                    str(s), '--course', course_name,
                ]
                if eula is not None:
                    collect.extend(['--eula', str(eula)])
                if runtime_path is not None:
                    collect.extend(['--runtime', str(runtime_path)])
                subprocess.run(collect, check=True, env={**os.environ, 'BEHAVIOR_VERSION': str(versions[role])})
            finally:
                stop(m4)
                stop(m9)
                time.sleep(3)
        state(run_dir, name, 'learning')
        learn_cmd = [sys.executable, '-u', '-m', 'curriculum.engine.learn', str(s)]
        if runtime_path is not None:
            learn_cmd.extend(['--runtime', str(runtime_path)])
        subprocess.run(learn_cmd, check=True)
        actors[role] = s / 'checkpoint/adapter'
        versions[role] = read(s / 'checkpoint/checkpoint.json')['policy_version']
        state(run_dir, name, f'done_v{versions[role]}')
    state(run_dir, 'all', 'completed')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Collect and train a Minecraft curriculum.')
    parser.add_argument('run_dir', type=Path, help='Run directory under runs/ with parent checkpoints')
    parser.add_argument('--course', default='iron_pickaxe', help='Course name or mix:a=3,b=1')
    parser.add_argument('--eula', type=Path, help='Path to Minecraft server eula.txt')
    parser.add_argument('--runtime', type=Path, default=None, help='Optional JSON RuntimeConfig override')
    parser.add_argument('--stages', default=None, help='Comma-separated stage names (default: 22-thinking,23-task,24-thinking,25-task)')
    args = parser.parse_args(argv)
    stages = [s.strip() for s in args.stages.split(',') if s.strip()] if args.stages else None
    run(
        args.run_dir.resolve(), args.course,
        args.eula.resolve() if args.eula else None,
        args.runtime.resolve() if args.runtime else None,
        stages=stages,
    )


if __name__ == '__main__':
    main()
