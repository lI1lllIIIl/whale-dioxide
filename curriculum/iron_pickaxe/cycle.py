import argparse
import fcntl, hashlib, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

from curriculum import COURSE_NAMES, load_course

ROOT = Path(__file__).resolve().parents[2]

def read(p): return json.loads(p.read_text())
def save(p, obj):
    t = p.with_suffix('.writing')
    t.write_text(json.dumps(obj, indent=2))
    t.replace(p)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def state(run_dir, name, phase):
    print(f'[CYCLE] {name} -> {phase} ({time.strftime("%H:%M:%S")})', flush=True)
    save(run_dir / 'progress.json', dict(stage=name, phase=phase, utc=time.time()))
def svc(cmd, log):
    with log.open('a') as f:
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
def stop(p):
    if p is None: return
    if p.poll() is None:
        try: os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        try: p.wait(60)
        except subprocess.TimeoutExpired:
            try: os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()

def wait_vllm(proc, port, label):
    for _ in range(360):
        if proc.poll() is not None:
            raise RuntimeError(f'vLLM {label} exited prematurely')
        try:
            return json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2))['data']
        except OSError:
            time.sleep(1)
    raise TimeoutError(f'vLLM {label} startup timeout')

def run(run_dir, course_name='iron_pickaxe', eula=None):
    course = load_course(course_name, run_dir)
    lock = (ROOT / '.runtime/local-map-gpu0.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stages = ['22-thinking', '23-task', '24-thinking', '25-task']
    actors = {role: run_dir / 'parents' / role / 'adapter' for role in ('task', 'thinking')}
    versions = {role: read(path.parent / 'checkpoint.json')['policy_version'] for role, path in actors.items()}
    interrupt_adapter = ROOT / 'runs/hybrid-sft-20261119/interrupt_4b/adapter'

    for name in stages:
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
                state(run_dir, name, 'starting_vllm_9b')
                vllm_bin = str(ROOT / '.runtime/vllm-rocm721/venv/bin/vllm')
                common = [
                    '--host', '127.0.0.1', '--dtype', 'bfloat16', '--language-model-only',
                    '--enable-lora', '--max-lora-rank', '8', '--max-model-len', '16384',
                    '--max-num-seqs', '4', '--max-num-batched-tokens', '4096', '--enforce-eager',
                    '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_xml', '--reasoning-parser', 'qwen3',
                ]
                m9 = svc([
                    vllm_bin, 'serve', str(ROOT / 'models/Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a'),
                    *common, '--port', '19611', '--gpu-memory-utilization', '0.55', '--max-loras', '2',
                    '--lora-modules', f'task={actors["task"]}', f'thinking-v2={actors["thinking"]}',
                ], s / 'vllm-9b.log')
                wait_vllm(m9, 19611, '9B')

                state(run_dir, name, 'starting_vllm_4b')
                m4 = svc([
                    vllm_bin, 'serve', str(ROOT / 'models/Qwen3.5-4B/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'),
                    *common, '--port', '19612', '--gpu-memory-utilization', '0.35', '--max-loras', '1',
                    '--lora-modules', f'interrupt-4b={interrupt_adapter}',
                ], s / 'vllm-4b.log')
                wait_vllm(m4, 19612, '4B')

                files = sorted(p for top in ['harness', 'configs/harness'] for p in (ROOT / top).rglob('*') if p.suffix in ['.json', '.py', '.md', '.txt'])
                interface_parts = [sha(p) for p in files]
                if course.prompt:
                    interface_parts.extend((sha(course.prompt), course.goal, *course.excluded_task_tools))
                if course.extra_tools:
                    interface_parts.append(json.dumps(course.extra_tools))
                iface = hashlib.sha256(''.join(interface_parts).encode()).hexdigest()
                save(sampling, dict(
                    role=role, course=course_name, versions=dict(versions),
                    actors={r: str(p) for r, p in actors.items()},
                    hashes={r: sha(p / 'adapter_model.safetensors') for r, p in actors.items()},
                    critic_hashes={r: sha(p / 'value_head.pt') for r, p in actors.items()},
                    interface=iface, interrupt_adapter=str(interrupt_adapter),
                ))
                state(run_dir, name, 'rollout')
                collect = [sys.executable, '-u', '-m', 'curriculum.iron_pickaxe.collect_iron',
                           str(s), '--course', course_name]
                if eula is not None:
                    collect.extend(('--eula', str(eula)))
                subprocess.run(collect, check=True, env={**os.environ, 'BEHAVIOR_VERSION': str(versions[role])})
                (s / 'collected').touch()
            finally:
                stop(m4); stop(m9); time.sleep(3)
        state(run_dir, name, 'ppo_update')
        subprocess.run([sys.executable, '-u', '-m', 'curriculum.iron_pickaxe.learn_stage', str(s)], check=True)
        record = read(s / 'checkpoint/checkpoint.json')
        assert record['policy_version'] == versions[role] + 1 and (s / 'update.json').is_file()
        actors[role] = s / 'checkpoint/adapter'
        versions[role] = record['policy_version']
    state(run_dir, 'complete', 'finished')
    save(run_dir / 'complete.json', dict(versions=versions, actors={r: str(p) for r, p in actors.items()}))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Collect and train a Minecraft curriculum.')
    parser.add_argument('run_dir', type=Path, help='Run directory under runs/ with parent checkpoints')
    parser.add_argument('--course', choices=COURSE_NAMES, default='iron_pickaxe')
    parser.add_argument('--eula', type=Path, help='Path to an existing Minecraft server EULA file')
    args = parser.parse_args()
    run(args.run_dir.resolve(), args.course, args.eula.resolve() if args.eula else None)
