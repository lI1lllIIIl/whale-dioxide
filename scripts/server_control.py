"""Cross-process ownership of the one isolated Minecraft server."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lock_name():
    # Read lazily: a spawned rollout worker sets AIMC_INSTANCE after importing
    # this module, and must still take its own instance's lock.
    instance = int(os.environ.get('AIMC_INSTANCE', '0'))
    return '.runtime/minecraft-control.lock' if instance == 0 else f'.runtime/minecraft-control-{instance}.lock'


@contextmanager
def server_lock(inherited_fd=None, *, lock_path=None):
    path = Path(lock_path) if lock_path is not None else ROOT / lock_name()
    path.parent.mkdir(exist_ok=True)
    owned = inherited_fd is None
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600) if owned else inherited_fd
    try:
        if not owned and (os.fstat(fd).st_dev, os.fstat(fd).st_ino) != (path.stat().st_dev, path.stat().st_ino):
            raise RuntimeError('Inherited lock does not belong to this server')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('The isolated server is owned by another controller; no action was taken') from error
        yield fd
    finally:
        if owned:
            os.close(fd)  # Closing the last inherited descriptor releases flock.
