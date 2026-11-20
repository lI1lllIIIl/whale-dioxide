#!/usr/bin/env python3
"""Prepare/restore an isolated test world, or control one survival worker.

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
# Historical fixture callers retain 1.20.4. New survival workers explicitly
# select 1.21.11; they never reopen an old fixture world with a new server.
VERSION = os.environ.get('AIMC_MINECRAFT_VERSION', '1.20.4')
if VERSION not in ('1.20.4', '1.21.11'):
    raise ValueError('Unsupported Minecraft server version: '+VERSION)
PORT = int(os.environ.get('AIMC_SERVER_PORT', 25565 + INSTANCE))
SERVER = ROOT / f'servers/aimc-{VERSION}{SUFFIX}'
FIXTURE = ROOT / f'data/fixtures{SUFFIX}'
if VERSION != '1.20.4': FIXTURE /= VERSION
FIXTURE /= 'log-platform-v1'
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
         f'AIMC_INSTANCE={INSTANCE} AIMC_SERVER_PORT={PORT} AIMC_MINECRAFT_VERSION={VERSION} bash scripts/start-server.sh')
    try:
        for _ in range(2 * int(os.environ.get('AIMC_SERVER_START_SECONDS', '60'))):
            if not alive():
                raise RuntimeError('Server exited during startup')
            if latest.exists() and latest.stat().st_mtime_ns != before and 'Done (' in latest.read_text():
                return
            time.sleep(0.5)
        raise RuntimeError('Server startup timed out; inspect its console')
    except BaseException as error:
        try:
            stop()  # Only this invocation's successfully created tmux session.
        except Exception as cleanup_error:
            error.add_note('Server cleanup failed: '+str(cleanup_error))
        raise


def hashes(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob('*')) if path.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['create', 'restore', 'stop', 'start', 'assert-stopped'])
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    with server_lock(args.lock_fd):
        run(args)


def run(args):
    if args.action == 'assert-stopped':
        if alive():
            raise RuntimeError('AIMC server is already running; no files were changed')
        return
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
        if VERSION == '1.21.11':
            names = {'doDaylightCycle':'minecraft:advance_time', 'doWeatherCycle':'minecraft:advance_weather',
                     'doMobSpawning':'minecraft:spawn_mobs', 'randomTickSpeed':'minecraft:random_tick_speed',
                     'spawnRadius':'minecraft:respawn_radius'}
            commands = [' '.join([parts[0], names.get(parts[1], parts[1]), *parts[2:]])
                        if (parts := command.split())[0] == 'gamerule' else command for command in commands]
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
