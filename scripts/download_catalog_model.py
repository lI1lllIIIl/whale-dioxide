#!/usr/bin/env python3
"""Download one registered, pinned model and verify every selected file.

Run from the workspace as: python -m scripts.download_catalog_model --model ID.
Existing verified files are reused, and curl resumes partial downloads. A content
hash mismatch aborts without replacing the existing model file.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--max-seconds', type=int, default=3600)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if not 60 <= args.max_seconds <= 14400:
        parser.error('Download budget must be between 60 and 14400 seconds')
    models = []
    for name in ['local-baseline-models.json', 'training-models.json']:
        path = ROOT / 'environments' / name
        if path.is_file():
            models.extend(json.loads(path.read_text())['models'])
    matches = [model for model in models if model['id'] == args.model]
    if len(matches) != 1:
        raise ValueError('Expected exactly one registered model')
    model = matches[0]
    endpoint = model['download_endpoint'].rstrip('/')
    runtime = ROOT / '.runtime'
    runtime.mkdir(exist_ok=True)
    metadata_path = args.metadata or runtime / f"{model['short']}-metadata.json"
    started = time.monotonic()
    deadline = started + args.max_seconds

    def fetch(url, target, resume=False):
        remaining = int(deadline - time.monotonic())
        if remaining < 1:
            raise TimeoutError('Download budget exhausted')
        command = ['curl', '-4', '-fLsS', '--connect-timeout', '15',
                   '--max-time', str(remaining), '--globoff']
        if resume:
            command.extend(['-C', '-'])
        subprocess.run([*command, '-o', str(target), url], check=True,
                       timeout=remaining + 20)

    if not metadata_path.exists():
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = metadata_path.with_suffix('.download')
        fetch(f"{endpoint}/api/models/{model['id']}/revision/{model['revision']}?blobs=true", temporary)
        metadata = json.loads(temporary.read_text())
        if metadata.get('sha') != model['revision'] or metadata.get('id') != model['id']:
            raise ValueError('Metadata model/revision mismatch')
        temporary.replace(metadata_path)
    metadata = json.loads(metadata_path.read_text())
    if metadata.get('sha') != model['revision'] or metadata.get('id') != model['id']:
        raise ValueError('Metadata model/revision mismatch')
    weight_hashes = {entry['rfilename']: entry.get('lfs', {}).get('sha256')
                     for entry in metadata['siblings'] if entry['rfilename'].endswith('.safetensors')}
    if weight_hashes != model['weight_sha256']:
        raise ValueError('Weight metadata differs from the pinned catalogue')
    directory = ROOT / 'models' / model['id'].split('/')[1] / model['revision']
    directory.mkdir(parents=True, exist_ok=True)
    selected = [entry for entry in metadata['siblings']
                if entry['rfilename'].endswith(('.json', '.safetensors', '.jinja', '.txt'))
                or entry['rfilename'] == 'LICENSE']
    # Download large shards first, keeping the small-file requests out of a burst.
    selected.sort(key=lambda entry: (not entry['rfilename'].endswith('.safetensors'), entry['rfilename']))
    verified = {}
    def download(entry):
        name = entry['rfilename']
        if Path(name).name != name:
            raise ValueError('Nested model paths are not supported')
        target = directory / name
        expected = entry.get('lfs', {}).get('sha256') or entry['blobId']

        def verify(path):
            if 'lfs' in entry:
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            else:
                data = path.read_bytes()
                digest = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
            if digest != expected:
                raise ValueError('Model content checksum mismatch: ' + name)
            return digest

        if not target.exists():
            temporary = target.with_suffix(target.suffix + '.partial')
            print(f'Downloading {name}', flush=True)
            fetch(f"{endpoint}/{model['id']}/resolve/{model['revision']}/{quote(name)}?download=true",
                  temporary, resume=True)
            verify(temporary)
            temporary.replace(target)
        digest = verify(target)
        verified[name] = {'digest': digest, 'bytes': target.stat().st_size}
        print(f'Verified {name} {target.stat().st_size}', flush=True)
    weights = [entry for entry in selected if entry['rfilename'].endswith('.safetensors')]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, weights))
    for entry in selected:
        if not entry['rfilename'].endswith('.safetensors'):
            download(entry)
    report = {'status': 'verified', 'model': model['id'], 'revision': model['revision'],
              'endpoint': endpoint, 'workers': args.workers,
              'files': verified, 'wall_seconds': time.monotonic() - started}
    (runtime / f"{model['short']}-download-verified.json").write_text(json.dumps(report, indent=2) + '\n')
    print('All registered model files verified', flush=True)


if __name__ == '__main__':
    main()
