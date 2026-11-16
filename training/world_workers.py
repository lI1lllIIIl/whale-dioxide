"""Deterministic, independently locked Minecraft worker slots shared by collectors."""
from contextlib import ExitStack, contextmanager
import json
import re

from scripts.server_control import server_lock
from scripts.minecraft_assets import VERSION
from training.config import ROOT, local_path


def concurrency(c):
    value = c.get('world_concurrency', 1)
    if type(value) is not int or value < 1:
        raise ValueError('world_concurrency must be a positive integer')
    return value


def workers(c):
    count = concurrency(c)
    instance = c.get('instance', 10)
    if type(instance) is not int or instance < 0:
        raise ValueError('instance must be a nonnegative integer')
    environment = json.loads(local_path(c['environment']).read_text())
    server = environment['server']
    if server['host'] != '127.0.0.1':
        raise ValueError('World workers require a loopback Minecraft server')
    if server['version'] != VERSION:
        raise ValueError('World workers require Minecraft '+VERSION+'; historical worlds are not upgraded')
    port = server['port']
    if type(port) is not int or not 1 <= port <= 65535 or port+count-1 > 65535:
        raise ValueError('World worker Minecraft ports must fit in 1..65535')
    username = server['username']
    if not isinstance(username, str) or not re.fullmatch(r'[A-Za-z0-9_]{1,16}', username):
        raise ValueError('World worker usernames must contain 1..16 ASCII letters, digits or underscores')
    result = []
    for slot in range(count):
        suffix = '' if slot == 0 else '_'+str(slot)
        if len(suffix) >= 16:
            raise ValueError('Worker slot cannot fit a Minecraft username')
        number = instance+slot
        result.append(dict(slot=slot, instance=number, port=port+slot,
            username=username[:16-len(suffix)]+suffix,
            server_directory=str(ROOT/('servers/aimc-'+VERSION+('' if number == 0 else '-'+str(number)))),
            session='aimc-server'+('' if number == 0 else '-'+str(number)),
            lock_path=str(ROOT/('.runtime/minecraft-control'+('' if number == 0 else '-'+str(number))+'.lock'))))
    return result


@contextmanager
def worker_locks(c):
    # Reserve every configured slot before model loading or touching a server.
    # An unavailable slot releases all previous locks without mutating worlds.
    with ExitStack() as stack:
        yield {w['slot']:stack.enter_context(server_lock(lock_path=w['lock_path'])) for w in workers(c)}


def lock_for(lock_fd, slot):
    return lock_fd[slot] if isinstance(lock_fd, dict) else lock_fd
