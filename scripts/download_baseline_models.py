#!/usr/bin/env python3
"""Download pinned official checkpoint files through a reachable HF mirror.

Mirror is a transport workaround, not an alternative model. Verify Git blob SHA-1
for small files and LFS SHA-256 for weights against the pinned metadata catalogue.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODELS = [('qwen3', 'Qwen/Qwen3-4B-Instruct-2507', 'cdbee75f17c01a7cc42f958dc650907174af0554'),
          ('qwen35', 'Qwen/Qwen3.5-4B', '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a')]


def main():
    (ROOT / '.runtime').mkdir(exist_ok=True)
    jobs = []
    for short, name, revision in MODELS:
        catalogue = ROOT / f'.runtime/{short}-metadata.json'
        if not catalogue.exists():
            subprocess.run(['curl', '-fLsS', '--connect-timeout', '10', '--max-time', '60',
                            f'https://hf-mirror.com/api/models/{name}/revision/{revision}?blobs=true',
                            '-o', str(catalogue)], check=True)
        metadata = json.loads(catalogue.read_text())
        assert metadata['sha'] == revision
        directory = ROOT / 'models' / name.split('/')[1] / revision
        directory.mkdir(parents=True, exist_ok=True)
        for entry in metadata['siblings']:
            filename = entry['rfilename']
            if Path(filename).name != filename:
                raise ValueError('Unexpected nested model file path')
            if filename.endswith(('.json', '.safetensors', '.jinja', '.txt')) or filename == 'LICENSE':
                jobs.append((name, revision, directory, entry))

    def download(job):
        name, revision, directory, entry = job
        filename = entry['rfilename']; target = directory / filename
        expected = entry.get('lfs', {}).get('sha256')
        def verify(path):
            if expected:
                digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
            else:
                content = path.read_bytes()
                digest = hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest()
            return digest == (expected or entry['blobId'])
        if target.exists() and verify(target):
            return
        temporary = target.with_suffix(target.suffix + '.partial')
        subprocess.run(['curl', '-fLsS', '--retry', '2', '--connect-timeout', '10', '--max-time', '3600',
                        '-C', '-', f'https://hf-mirror.com/{name}/resolve/{revision}/{filename}?download=true',
                        '-o', str(temporary)], check=True)
        if not verify(temporary):
            raise RuntimeError(f'Checksum mismatch: {name}/{filename}')
        temporary.rename(target)
        print(f'Verified {name}/{filename} ({target.stat().st_size} bytes)', flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, jobs))
    print('All selected checkpoint files verified.', flush=True)


if __name__ == '__main__':
    main()
