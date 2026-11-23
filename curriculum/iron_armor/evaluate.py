"""Collection-only four-world iron armor evaluation on the downloaded AMD actors."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from curriculum import load_course
from curriculum.iron_pickaxe.collect_iron import serve_world
from curriculum.iron_pickaxe.cycle import save, stop, svc, wait_vllm

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'models'
BASE_9B = MODELS / 'Qwen3.5-9B/c202236235762e1c871ad0ccb60c8ee5ba337b9a'
BASE_4B = MODELS / 'Qwen3.5-4B/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
EXPECTED = {
    'task': '9115a8177e31ab18352cf8171196fd5e59ba63b89c19e5d86349a707c0b5db4e',
    'thinking-v2': 'a3b23a532162bab09d5aff60b3d227242f068e90a70304470608dba4370a2b5a',
}


def worlds():
    return [dict(tag=f'fresh-{slot + 1:02d}', batch=0, slot=slot, port=25920+slot, difficulty='normal',
                 seed=20266100+slot, username=f'IronEval_{slot}', start='fresh', ckpt_kind='fresh_empty',
                 run_timeout_ms=25*60*1000) for slot in range(4)]


def start_model(base, roles, port, memory, adapters, directory):
    cmd = [sys.executable, '-m', 'vllm.entrypoints.cli.main', 'serve', str(base),
           '--host', '127.0.0.1', '--port', str(port), '--dtype', 'bfloat16',
           '--language-model-only', '--enable-lora', '--max-lora-rank', '8',
           '--max-loras', str(len(roles)), '--max-model-len', '16384', '--max-num-seqs', '4',
           '--max-num-batched-tokens', '4096', '--enforce-eager',
           '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_xml',
           '--reasoning-parser', 'qwen3', '--gpu-memory-utilization', str(memory),
           '--lora-modules', *(f'{role}={adapters[role]}' for role in roles)]
    proc = svc(cmd, directory / f'vllm-{port}.log')
    try:
        visible = {model['id']: model.get('root') for model in wait_vllm(proc, port, str(port))}
        assert all(visible.get(role) == str(adapters[role]) for role in roles), visible
    except BaseException:
        stop(proc)
        raise
    return proc


def run(directory, eula):
    inputs = directory / 'checkpoints'
    adapters = {
        'task': inputs / '25-task/checkpoint/adapter',
        'thinking-v2': inputs / '24-thinking/checkpoint/adapter',
        'interrupt-4b': inputs / 'interrupt_4b/adapter',
    }
    for name, expected in EXPECTED.items():
        adapter = adapters[name]
        with (adapter / 'adapter_model.safetensors').open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert digest == expected, (name, digest)
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True)
    assert 'A100' in gpu, gpu
    stage = directory / '01-task'
    stage.mkdir()
    save(stage / 'worlds.json', worlds())
    save(directory / 'hardware.json', dict(gpu=gpu.strip(), task_version=13, thinking_version=12))
    os.environ.update(BEHAVIOR_VERSION='13', AIMC_MC_AGENT_API_ENTRY=str(ROOT / 'mc-agent-api/src/index.js'))
    nine = four = None
    course = load_course('iron_armor', directory)
    try:
        nine = start_model(BASE_9B, ('task', 'thinking-v2'), 19611, .59, adapters, directory)
        four = start_model(BASE_4B, ('interrupt-4b',), 19612, .36, adapters, directory)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(serve_world, stage, world, 'iron_armor', course, eula): world
                       for world in worlds()}
            results = {}
            for future in concurrent.futures.as_completed(futures):
                world = futures[future]
                try:
                    results[world['tag']] = future.result()
                except Exception as error:
                    results[world['tag']] = dict(tag=world['tag'], reason='infrastructure_error', error=str(error))
                save(stage / 'metrics.json', [results[tag] for tag in sorted(results)])
                print(results[world['tag']], flush=True)
    finally:
        stop(four)
        stop(nine)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Existing directory under runs/ containing the AMD checkpoints')
    parser.add_argument('--eula', required=True, type=Path, help='Existing Minecraft server EULA file')
    args = parser.parse_args()
    run(args.run_dir.resolve(), args.eula.resolve())
