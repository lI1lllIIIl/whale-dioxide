"""Shared, hash-verified Minecraft binaries; run directories retain only mutable state."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
VERSION = '1.20.4'
SERVER_SHA256 = 'c03fa6f39daa69ddf413c965a3a83084db746a7a138ce535a693293b5472d363'
RETENTION_VERSION = 'shared-minecraft-assets-v1'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def asset_root(root):
    # Snapshot workspaces link java17 to the host's existing runtime. Resolve
    # that link so they share binaries instead of caching them under runs/.
    runtime = (root/'.runtime/java17').resolve().parent
    path = Path(os.environ.get('AIMC_MINECRAFT_ASSETS', runtime/'minecraft')).resolve()
    if any(parent.name == 'runs' for parent in (path, *path.parents)):
        raise ValueError('Shared Minecraft assets must be outside experiment runs/')
    return path


def entries(archive):
    result = {}
    for kind in ('versions', 'libraries'):
        for line in archive.read(f'META-INF/{kind}.list').decode().splitlines():
            checksum, _, name = line.split('\t')
            relative = PurePosixPath(kind)/name
            if (relative.is_absolute() or '..' in relative.parts or
                    relative.suffix != '.jar' or len(checksum) != 64 or
                    any(c not in '0123456789abcdef' for c in checksum)):
                raise ValueError('Invalid bundled Minecraft asset entry')
            result[str(relative)] = checksum
    return result


def prepare_installation(root=ROOT, source=None):
    root = Path(root).resolve()
    cache = asset_root(root)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache/VERSION/SERVER_SHA256
    target.parent.mkdir(exist_ok=True)
    with (cache/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A killed preparer cannot run TemporaryDirectory cleanup. Under the
        # exclusive preparation lock these directories have no active writer.
        for stale in target.parent.glob('.prepare-*'):
            if stale.is_dir() and not stale.is_symlink():
                shutil.rmtree(stale)
        if not target.exists():
            host = (root/'.runtime/java17').resolve().parent.parent
            candidates = ([Path(source)] if source is not None else [])
            candidates += sorted((root/'servers').glob('aimc-1.20.4*/server.jar'))
            if host != root:
                candidates += sorted((host/'servers').glob('aimc-1.20.4*/server.jar'))
            jar = next((p for p in candidates if p.is_file()), None)
            if jar is None:
                raise FileNotFoundError('Install the pinned Minecraft 1.20.4 server once on the host')
            if digest(jar) != SERVER_SHA256:
                raise ValueError('Minecraft JAR checksum differs')
            with tempfile.TemporaryDirectory(prefix='.prepare-', dir=target.parent) as temp:
                staging = Path(temp)/'installation'
                staging.mkdir()
                shutil.copyfile(jar, staging/'server.jar')
                # Verify/extract once while locked, before any Java worker can
                # touch this installation. The official bundler reuses it.
                with ZipFile(staging/'server.jar') as archive:
                    files = entries(archive)
                    for relative, checksum in files.items():
                        destination = staging/relative
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open('META-INF/'+relative) as src, destination.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
                        if digest(destination) != checksum:
                            raise ValueError(f'Bundled Minecraft checksum differs: {relative}')
                files['server.jar'] = SERVER_SHA256
                record = dict(retention_version=RETENTION_VERSION, minecraft_version=VERSION,
                              server_jar_sha256=SERVER_SHA256, files_sha256=files)
                (staging/'installation.json').write_text(json.dumps(record, indent=2)+'\n')
                staging.rename(target)
        record = json.loads((target/'installation.json').read_text())
        # Do not repair/replace an installation that another worker may use.
        if record['server_jar_sha256'] != SERVER_SHA256 or digest(target/'server.jar') != SERVER_SHA256:
            raise ValueError('Shared Minecraft installation is corrupt')
        with ZipFile(target/'server.jar') as archive:
            expected = {**entries(archive), 'server.jar': SERVER_SHA256}
        if record['files_sha256'] != expected:
            raise ValueError('Shared Minecraft manifest differs from the pinned bundle')
        for relative, checksum in expected.items():
            if relative != 'server.jar' and digest(target/relative) != checksum:
                raise ValueError(f'Shared Minecraft asset is corrupt: {relative}')
    return target, record


def remove_local_binaries(server):
    """Remove only known runtime files in this stopped server, never worlds."""
    server = Path(server)
    props = server/'server.properties'
    level = 'world'
    if props.exists():
        for line in props.read_text().splitlines():
            if line.startswith('level-name='):
                level = line.split('=', 1)[1]
    jar = server/'server.jar'
    if jar.is_file() or jar.is_symlink():
        jar.unlink()
    for name in ('libraries', 'versions'):
        directory = server/name
        if name == level or directory.is_symlink() or not directory.is_dir():
            continue
        # os.walk does not follow symlink directories, unlike recursive glob.
        for base, dirs, files in os.walk(directory, topdown=False, followlinks=False):
            for filename in files:
                p = Path(base)/filename
                if p.suffix == '.jar':
                    p.unlink()
            try:
                Path(base).rmdir()  # Non-JAR evidence, if present, remains.
            except OSError:
                pass


def server_command(root, server, *, source=None, arguments=('nogui',)):
    root, server = Path(root).resolve(), Path(server).resolve()
    installation, record = prepare_installation(root, source)
    server.mkdir(parents=True, exist_ok=True)
    metadata = dict(record, shared_installation=str(installation),
                    java_runtime=str((root/'.runtime/java17').resolve()))
    (server/'runtime-assets.json').write_text(json.dumps(metadata, indent=2)+'\n')
    # Caller owns this stopped server directory. This also migrates leftovers
    # from earlier runs without deleting configuration, logs, or world files.
    remove_local_binaries(server)
    return [str(root/'.runtime/java17/bin/java'), '-XX:ActiveProcessorCount=2',
            '-Xms512M', '-Xmx2G', f'-DbundlerRepoDir={installation}',
            '-jar', str(installation/'server.jar'), *arguments]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--server', type=Path, required=True)
    args = parser.parse_args()
    command = server_command(args.root, args.server)
    os.chdir(args.server)
    os.execv(command[0], command)


if __name__ == '__main__':
    main()
