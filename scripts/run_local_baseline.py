#!/usr/bin/env python3
"""Run three bounded episodes against one already-running local baseline model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request('http://127.0.0.1:8000' + path, data=data,
                                 headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['qwen3', 'qwen35'])
    parser.add_argument('--tag', default='v1')
    parser.add_argument('--generation-log', type=Path)
    args = parser.parse_args()
    catalogue = json.loads((ROOT / 'environments/local-baseline-models.json').read_text())
    selected = next(model for model in catalogue['models'] if model['short'] == args.model)
    health = request('/health')
    if health['model'] != selected['id'] or health['revision'] != selected['revision']:
        raise RuntimeError('Local server identity does not match the pinned model')
    if health['max_context_tokens'] != catalogue['max_context_tokens']:
        raise RuntimeError('Local server context limit does not match the evaluation catalogue')
    env = dict(os.environ, AIMC_MODEL_ENDPOINT='http://127.0.0.1:8000/v1/chat/completions', AIMC_MODEL=selected['id'])
    env.pop('AIMC_MODEL_API_KEY', None)
    for seed in catalogue['episode_seeds']:
        label = f'baseline-{args.model}-s{seed}-{args.tag}'
        directory = ROOT / 'runs' / label
        if directory.exists():
            raise RuntimeError('Refusing to overwrite ' + label)
        subprocess.run(['python3', 'scripts/baseline_fixture.py', 'restore'], cwd=ROOT, check=True)
        request('/control/seed', {'seed': seed})
        subprocess.run(['python3', 'scripts/workspace.py', 'prepare-run', '--config', 'configs/local-model-baseline.json',
                        '--label', label], cwd=ROOT, check=True)
        generation_file = args.generation_log or ROOT / f'.runtime/{args.model}-generations.jsonl'
        offset = generation_file.stat().st_size
        fixture_bytes = (ROOT / 'data/fixtures/log-platform-v1/fixture.json').read_bytes()
        runtime = {'model_server': health, 'episode_seed': seed, 'model_catalogue': selected,
                   'fixture_manifest_sha256': hashlib.sha256(fixture_bytes).hexdigest()}
        (directory / 'model-runtime.json').write_text(json.dumps(runtime, indent=2) + '\n')
        (directory / 'fixture.json').write_bytes(fixture_bytes)
        (directory / 'inference-environment.txt').write_bytes((ROOT / '.runtime/baseline-freeze.txt').read_bytes())
        result = subprocess.run(['node', 'src/cli.ts', 'run', '--config', 'configs/local-model-baseline.json',
                                 '--run-dir', str(directory)], cwd=ROOT, env=env, timeout=650)
        with generation_file.open('rb') as stream:
            stream.seek(offset)
            (directory / 'logs/model-generations.jsonl').write_bytes(stream.read())
        if not (directory / 'result.json').exists():
            raise RuntimeError('Episode did not finalize; inspect ' + label)
        outcome = json.loads((directory / 'result.json').read_text())
        print(json.dumps({'run': label, 'exit_code': result.returncode, 'success': outcome['success'],
                          'reason': outcome['reason'], 'wall_ms': outcome['wall_ms']}, ensure_ascii=False), flush=True)
        # An inference backend error is infrastructure evidence, not a reason to repeat unchanged jobs.
        if outcome['reason'] in ['model_http_error', 'model_connection_error', 'model_timeout']:
            raise RuntimeError('Model infrastructure failure; inspect logs before further episodes')


if __name__ == '__main__':
    main()
