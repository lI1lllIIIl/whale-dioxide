#!/usr/bin/env python3
"""Explicitly prepare/reset the RL fixtures on the isolated 1.20.4 server.

Administrator commands are used only by this controller during initialization.
No commands are exposed to the model. Creation and reset never run on import.
"""
import argparse
import hashlib
import uuid
import json
from pathlib import Path
import shutil
import time
from baseline_fixture import ROOT, SERVER, PORT, SUFFIX, console, hashes, start, stop
from server_control import server_lock

FIXTURES = {'rl-resources-train-v1': -32, 'rl-resources-eval-v1': 48,
            'rl-resources-train-v2': -32, 'rl-resources-eval-v2': 48}


def directory(fixture_id):
    if fixture_id not in FIXTURES:
        raise ValueError('Unknown RL fixture')
    return ROOT / f'data/fixtures{SUFFIX}' / fixture_id


def commands(fixture_id):
    x = FIXTURES[fixture_id]
    stone_y = 99 if fixture_id.endswith('v1') else 100
    output = ['gamerule doDaylightCycle false', 'gamerule doWeatherCycle false',
              'gamerule doMobSpawning false', 'gamerule randomTickSpeed 0', 'gamerule spawnRadius 0',
              'time set 6000', 'weather clear', f'forceload add {x-16} -16 {x+16} 16',
              f'fill {x-16} 99 -16 {x+16} 99 16 minecraft:grass_block',
              f'fill {x-16} 100 -16 {x+16} 110 16 minecraft:air',
              f'fill {x-9} {stone_y} 3 {x-5} {stone_y} 7 minecraft:stone',
              f'setworldspawn {x} 100 0 0', 'kill @e[type=!minecraft:player]']
    # Evaluation has a different spawn, ore layout and wood type, not merely a new sampling seed.
    wood = 'oak_log' if '-train-' in fixture_id else 'birch_log'
    for dx in (4, 8):
        for z in (-4, 0, 4):
            output.append(f'setblock {x+dx} 100 {z} minecraft:{wood}')
    for z in (-4, -2, 0):
        output += [f'setblock {x-5} 100 {z} minecraft:iron_ore', f'setblock {x-8} 100 {z} minecraft:coal_ore']
    return output


def player_uuid():
    raw = bytearray(hashlib.md5(b'OfflinePlayer:AIMCRL').digest())
    raw[6] = (raw[6] & 0x0f) | 0x30; raw[8] = (raw[8] & 0x3f) | 0x80
    return str(uuid.UUID(bytes=bytes(raw)))


def confirm_setup(script):
    # FIFO console marker confirms the server actually evaluated all checks.
    marker = 'AIMC_FIXTURE_DONE_' + uuid.uuid4().hex
    invalid = 'AIMC_FIXTURE_INVALID_' + uuid.uuid4().hex
    latest = SERVER / 'logs/latest.log'
    offset = latest.stat().st_size
    for command in script:
        parts = command.split()
        if parts[0] == 'setblock':
            console('execute unless block ' + ' '.join(parts[1:5]) + ' run say ' + invalid)
        elif parts[0] == 'fill':
            for corner in (parts[1:4], parts[4:7]):
                console('execute unless block ' + ' '.join(corner + [parts[7]]) + ' run say ' + invalid)
    console('say ' + marker)
    for _ in range(100):
        with latest.open() as stream:
            stream.seek(offset); text = stream.read()
        if marker in text:
            if invalid in text: raise RuntimeError('Fixture block checks failed; inspect server log')
            return
        time.sleep(.1)
    raise RuntimeError('Fixture setup acknowledgment timed out')


def run(action, fixture_id):
    properties = (SERVER / 'server.properties').read_text()
    if 'server-ip=127.0.0.1' not in properties or f'server-port={PORT}' not in properties:
        raise RuntimeError('Only the isolated loopback server may be controlled')
    if action == 'stop':
        stop(); return {'stopped': True}
    dest = directory(fixture_id)
    if action == 'create':
        if dest.exists():
            raise RuntimeError('Refusing to overwrite fixture')
        stop()
        backup = ROOT / f'data/backups{SUFFIX}' / (fixture_id + '-' + str(time.time_ns()))
        backup.mkdir(parents=True, exist_ok=False)
        shutil.copytree(SERVER / 'world', backup / 'world')
        start()
        # Ensure destination chunks have loaded before issuing fill/setblock.
        x = FIXTURES[fixture_id]
        console(f'forceload add {x-16} -16 {x+16} 16')
        time.sleep(5)
        script = commands(fixture_id)
        for command in script:
            console(command)
        try:
            confirm_setup(script)
        finally:
            stop()
        # Only the controller-owned offline player is cleared in the prepared
        # copy; the complete pre-setup world remains in the recovery backup.
        for folder, suffix in [('playerdata', '.dat'), ('playerdata', '.dat_old'), ('stats', '.json'), ('advancements', '.json')]:
            (SERVER / 'world' / folder / (player_uuid() + suffix)).unlink(missing_ok=True)
        dest.mkdir(parents=True, exist_ok=False)
        shutil.copytree(SERVER / 'world', dest / 'world')
        data = {'id': fixture_id, 'ruleset': 'strict_survival', 'commands': script,
                'spawn': {'x': x+0.5, 'y': 100, 'z': 0.5}, 'initial_player': 'AIMCRL',
                'backup': str(backup.relative_to(ROOT)), 'world_files_sha256': hashes(dest / 'world')}
        (dest / 'fixture.json').write_text(json.dumps(data, indent=2) + '\n')
        return {'created': fixture_id, 'server_running': False}
    metadata = json.loads((dest / 'fixture.json').read_text())
    if metadata['id'] != fixture_id or metadata['ruleset'] != 'strict_survival' or hashes(dest / 'world') != metadata['world_files_sha256']:
        raise RuntimeError('Fixture integrity check failed')
    # The RL player must start without persistent progress in every snapshot.
    if (dest / 'world/playerdata' / (player_uuid() + '.dat')).exists():
        raise RuntimeError('RL fixture contains an existing AIMCRL player; prepare a clean fixture')
    stop()
    retired = ROOT / f'data/rl-worlds{SUFFIX}' / str(time.time_ns())
    retired.parent.mkdir(parents=True, exist_ok=True)
    (SERVER / 'world').rename(retired)
    shutil.copytree(dest / 'world', SERVER / 'world')
    if hashes(SERVER / 'world') != metadata['world_files_sha256']:
        raise RuntimeError('Restored world checksum mismatch')
    start()
    return {'fixture_id': fixture_id, 'restored': True, 'manifest': metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['create', 'restore', 'stop', 'plan'])
    parser.add_argument('--fixture', choices=sorted(FIXTURES), default='rl-resources-train-v2')
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    if args.action == 'plan':
        print(json.dumps({'fixture': args.fixture, 'commands': commands(args.fixture)}, indent=2)); return
    with server_lock(args.lock_fd):
        print(json.dumps(run(args.action, args.fixture)))


if __name__ == '__main__':
    main()
