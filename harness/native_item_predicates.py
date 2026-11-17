"""Pinned vanilla JSON codec adapter, using the existing Java/runtime assets only."""
import atexit
import asyncio
from functools import lru_cache
import json
from pathlib import Path
import selectors
import subprocess
import tempfile
import threading
from scripts.minecraft_assets import asset_root, VERSION, SERVER_SHA256

ROOT=Path(__file__).resolve().parents[1]
_lock=threading.RLock()
_process=None
_directory=None
_log=None


def close():
    global _process,_directory,_log
    if _process is not None:
        try:_process.stdin.close()
        except OSError:pass
        try:_process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            _process.terminate()
            try:_process.wait(timeout=3)
            except subprocess.TimeoutExpired:_process.kill();_process.wait()
        _process.stdout.close();_process=None
    if _log is not None:_log.close();_log=None
    if _directory is not None:_directory.cleanup();_directory=None


atexit.register(close)


async def prepare():
    """Compile/start once before a world is started, without blocking its loop."""
    def initialize():
        with _lock:_start()
    await asyncio.to_thread(initialize)


def _read():
    with selectors.DefaultSelector() as selector:
        selector.register(_process.stdout,selectors.EVENT_READ)
        if not selector.select(timeout=30):raise RuntimeError('Vanilla predicate codec timed out')
    line=_process.stdout.readline()
    if not line:
        raise RuntimeError('Vanilla predicate codec exited:\n'+Path(_log.name).read_text())
    return json.loads(line)


def _start():
    global _process,_directory,_log
    if _process is not None:return
    installation=asset_root(ROOT,VERSION)/VERSION/SERVER_SHA256
    manifest=json.loads((installation/'installation.json').read_text())
    jars=[installation/path for path in manifest['files_sha256'] if path!='server.jar']
    java=ROOT/'.runtime/java21/bin'
    _directory=tempfile.TemporaryDirectory(prefix='aimc-native-item-codec-')
    _log=open(Path(_directory.name)/'codec.log','w')
    classpath=':'.join(str(path) for path in jars)
    try:
        subprocess.run([str(java/'javac'),'-proc:none','-cp',classpath,'-d',_directory.name,
            str(ROOT/'scripts/native/ItemPredicateBridge.java')],stdout=_log,stderr=_log,timeout=30,check=True)
        _process=subprocess.Popen([str(java/'java'),'-Xmx512m','-cp',_directory.name+':'+classpath,
            'aimc.nativepredicate.ItemPredicateBridge'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=_log,
            text=True,bufsize=1,cwd=_directory.name)
        if _read()['ready'] is not True:raise RuntimeError('Native codec did not initialize')
    except BaseException as error:
        error.add_note(Path(_log.name).read_text())
        close()
        raise


@lru_cache(maxsize=4096)
def _request(encoded):
    with _lock:
        _start()
        try:
            _process.stdin.write(encoded+'\n');_process.stdin.flush()
            result=_read()
        except BaseException:
            close()
            raise
        return result


def query(predicate, **data):
    try:
        return _request(json.dumps(dict(predicate=predicate,**data),sort_keys=True,separators=(',',':'),allow_nan=False))
    except (ValueError,TypeError) as error:
        # Invalid model predicates are codec results. Broken bridge data is fatal.
        raise RuntimeError('Invalid native predicate bridge data') from error
