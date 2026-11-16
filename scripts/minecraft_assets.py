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
VERSION = '1.21.11'
SERVER_SHA256 = 'f83b8e093865806f931c7e34aae41b177d4c076335263dd124c75d6d65dd1726'
LEGACY_SERVER_SHA256 = 'c03fa6f39daa69ddf413c965a3a83084db746a7a138ce535a693293b5472d363'
RETENTION_VERSION = 'shared-minecraft-assets-v1'


def release(version):
    if version == VERSION:
        return SERVER_SHA256, 21
    if version == '1.20.4':
        return LEGACY_SERVER_SHA256, 17
    raise ValueError('Unsupported Minecraft server version: '+version)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def asset_root(root, version=VERSION):
    # Snapshot workspaces link Java to the host's .runtime. System Java may
    # live outside the workspace, where we must not try to install assets.
    _, major = release(version)
    java = (root/f'.runtime/java{major}').resolve()
    runtime = next((p for p in java.parents if p.name == '.runtime'), (root/'.runtime').resolve())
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


def prepare_installation(root=ROOT, source=None, *, version=VERSION):
    root = Path(root).resolve()
    server_checksum, major = release(version)
    cache = asset_root(root, version)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache/version/server_checksum
    target.parent.mkdir(exist_ok=True)
    with (cache/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A killed preparer cannot run TemporaryDirectory cleanup. Under the
        # exclusive preparation lock these directories have no active writer.
        for stale in target.parent.glob('.prepare-*'):
            if stale.is_dir() and not stale.is_symlink():
                shutil.rmtree(stale)
        if not target.exists():
            java = (root/f'.runtime/java{major}').resolve()
            runtime = next((p for p in java.parents if p.name == '.runtime'), root/'.runtime')
            host = runtime.parent
            candidates = ([Path(source)] if source is not None else [])
            for workspace in dict.fromkeys((root, host)):
                candidates.append(workspace/f'.runtime/downloads/minecraft-{version}-server.jar')
                candidates += sorted((workspace/'servers').glob(f'aimc-{version}*/server.jar'))
            jar = next((p for p in candidates if p.is_file()), None)
            if jar is None:
                raise FileNotFoundError(f'Install the pinned Minecraft {version} server once on the host')
            if digest(jar) != server_checksum:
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
                files['server.jar'] = server_checksum
                record = dict(retention_version=RETENTION_VERSION, minecraft_version=version,
                              server_jar_sha256=server_checksum, files_sha256=files)
                (staging/'installation.json').write_text(json.dumps(record, indent=2)+'\n')
                staging.rename(target)
        record = json.loads((target/'installation.json').read_text())
        # Do not repair/replace an installation that another worker may use.
        if record['server_jar_sha256'] != server_checksum or digest(target/'server.jar') != server_checksum:
            raise ValueError('Shared Minecraft installation is corrupt')
        with ZipFile(target/'server.jar') as archive:
            expected = {**entries(archive), 'server.jar': server_checksum}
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


def server_command(root, server, *, source=None, arguments=('nogui',), version=VERSION):
    root, server = Path(root).resolve(), Path(server).resolve()
    _, major = release(version)
    installation, record = prepare_installation(root, source, version=version)
    server.mkdir(parents=True, exist_ok=True)
    metadata = dict(record, shared_installation=str(installation),
                    java_runtime=str((root/f'.runtime/java{major}').resolve()))
    (server/'runtime-assets.json').write_text(json.dumps(metadata, indent=2)+'\n')
    # Caller owns this stopped server directory. This also migrates leftovers
    # from earlier runs without deleting configuration, logs, or world files.
    remove_local_binaries(server)
    return [str(root/f'.runtime/java{major}/bin/java'), '-XX:ActiveProcessorCount=2',
            '-Xms512M', '-Xmx2G', f'-DbundlerRepoDir={installation}',
            '-jar', str(installation/'server.jar'), *arguments]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--version', default=VERSION, choices=(VERSION, '1.20.4'))
    args = parser.parse_args()
    command = server_command(args.root, args.server, version=args.version)
    os.chdir(args.server)
    os.execv(command[0], command)


if __name__ == '__main__':
    main()
