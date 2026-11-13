#!/usr/bin/env python3
"""Prepare/restore only AIMC's isolated 1.20.4 test world, using normal saves.

Run on the authorized experiment host. Never touches another server or client.
The fixture intentionally supplies logs on a flat platform; it is not exploration.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from server_control import server_lock

ROOT = Path(__file__).resolve().parents[1]
# AIMC_INSTANCE selects an independent server on this host: instance 0 owns
# 127.0.0.1:25565 and the unsuffixed paths, extra instances add a port offset
# and a "-N" path suffix so several isolated experiments can run in parallel.
INSTANCE = int(os.environ.get('AIMC_INSTANCE', '0'))
SUFFIX = '' if INSTANCE == 0 else f'-{INSTANCE}'
PORT = 25565 + INSTANCE
SERVER = ROOT / f'servers/aimc-1.20.4{SUFFIX}'
FIXTURE = ROOT / f'data/fixtures{SUFFIX}/log-platform-v1'
SESSION = f'aimc-server{SUFFIX}'


def tmux(*args, check=True):
    return subprocess.run(['tmux', *args], check=check, capture_output=True, text=True)


def alive():
    return tmux('has-session', '-t', SESSION, check=False).returncode == 0


def console(command):
    tmux('send-keys', '-t', SESSION + ':0', '-l', command)
    tmux('send-keys', '-t', SESSION + ':0', 'Enter')


def stop():
    if alive():
        console('stop')
        for _ in range(120):
            if not alive():
                break
            time.sleep(0.5)
        else:
            raise RuntimeError('Server has not stopped; no world files were replaced')
        text = (SERVER / 'logs/latest.log').read_text()
        if 'All dimensions are saved' not in text:
            raise RuntimeError('Normal save was not confirmed; no world files were replaced')


def start():
    if alive():
        raise RuntimeError('AIMC server is already running')
    latest = SERVER / 'logs/latest.log'
    before = latest.stat().st_mtime_ns if latest.exists() else None
    # tmux panes inherit the tmux server's environment, not this process's, so
    # the instance selector must be part of the pane command itself.
    tmux('new-session', '-d', '-s', SESSION, '-c', str(ROOT),
         f'AIMC_INSTANCE={INSTANCE} bash scripts/start-server.sh')
    for _ in range(120):
        if not alive():
            raise RuntimeError('Server exited during startup')
        if latest.exists() and latest.stat().st_mtime_ns != before and 'Done (' in latest.read_text():
            return
        time.sleep(0.5)
    raise RuntimeError('Server startup timed out; inspect its console')


def hashes(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob('*')) if path.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['create', 'restore', 'stop', 'start'])
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    with server_lock(args.lock_fd):
        run(args)


def run(args):
    properties = (SERVER / 'server.properties').read_text()
    if 'server-ip=127.0.0.1' not in properties or f'server-port={PORT}' not in properties:
        raise RuntimeError('Only the isolated loopback server may be controlled')
    if args.action == 'stop':
        stop(); return
    if args.action == 'start':
        start(); return
    if args.action == 'create':
        if FIXTURE.exists():
            raise RuntimeError('Fixture already exists; refusing to overwrite')
        stop()
        backup = ROOT / 'data/backups' / ('pre-baseline-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
        backup.mkdir(parents=True, exist_ok=False)
        shutil.copytree(SERVER / 'world', backup / 'world')
        shutil.copyfile(SERVER / 'server.properties', backup / 'server.properties')
        start()
        commands = [
            'gamerule doDaylightCycle false', 'gamerule doWeatherCycle false',
            'gamerule doMobSpawning false', 'gamerule randomTickSpeed 0',
            'gamerule spawnRadius 0', 'time set 6000', 'weather clear',
            'forceload add -48 -16 -16 16',
            'fill -48 99 -16 -16 99 16 minecraft:grass_block',
            'fill -48 100 -16 -16 110 16 minecraft:air',
            'setworldspawn -32 100 0 0', 'kill @e[type=!minecraft:player]',
        ]
        commands += [f'setblock {x} 100 {z} minecraft:oak_log'
                     for x in (-28, -24) for z in (-4, 0, 4)]
        for command in commands:
            console(command)
        time.sleep(2)
        stop()
        FIXTURE.mkdir(parents=True, exist_ok=False)
        shutil.copytree(SERVER / 'world', FIXTURE / 'world')
        metadata = {'id': 'log-platform-v1', 'world_seed': 0, 'initial_player': 'AIMCBase',
                    'description': 'Empty-inventory survival spawn on a grass platform with six nearby oak logs',
                    'commands': commands, 'backup': str(backup.relative_to(ROOT)),
                    'world_files_sha256': hashes(FIXTURE / 'world')}
        (FIXTURE / 'fixture.json').write_text(json.dumps(metadata, indent=2) + '\n')
    else:
        metadata = json.loads((FIXTURE / 'fixture.json').read_text())
        if hashes(FIXTURE / 'world') != metadata['world_files_sha256']:
            raise RuntimeError('Fixture snapshot has changed')
        stop()
        # Preserve the previous completed episode world before replacing it.
        retired = ROOT / 'data/baseline-worlds' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        retired.parent.mkdir(parents=True, exist_ok=True)
        (SERVER / 'world').rename(retired)
        shutil.copytree(FIXTURE / 'world', SERVER / 'world')
        if hashes(SERVER / 'world') != metadata['world_files_sha256']:
            raise RuntimeError('Restored world checksum mismatch')
    start()
    print(json.dumps({'ready': True, 'fixture': str(FIXTURE), 'action': args.action}))


if __name__ == '__main__':
    main()
