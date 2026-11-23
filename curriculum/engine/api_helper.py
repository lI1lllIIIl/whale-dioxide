import json
import os
import secrets
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

@contextmanager
def official_backend(stage, tag, mc_port, username, slot):
    api_port = 19410 + int(slot)
    base = f'http://127.0.0.1:{api_port}/api/v1'
    password = secrets.token_urlsafe(24)
    config = stage / f'{tag}-api.json'
    with os.fdopen(os.open(config, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump(dict(
            http=dict(host='127.0.0.1', port=api_port),
            minecraft=dict(host='127.0.0.1', port=mc_port, version='1.21.11'),
            auth=dict(type='offline', password=password, allowedUsernames=[username]),
            readiness=dict(type='direct'),
        ), f)
    root = Path(__file__).resolve().parents[2]
    api_entry = os.environ.get('AIMC_MC_AGENT_API_ENTRY', str(root / 'mc-agent-api/src/index.js'))
    with (stage / f'{tag}-api.log').open('w') as log:
        proc = subprocess.Popen(['node', api_entry, str(config)], stdout=log, stderr=log)
        try:
            for _ in range(80):
                if proc.poll() is not None:
                    raise RuntimeError(f'mc-agent-api exited during startup for {tag}')
                try:
                    req = Request(base + '/auth/login', json.dumps(dict(username=username, password=password)).encode(), {'Content-Type': 'application/json'})
                    with urlopen(req, timeout=4) as res:
                        token = json.load(res)['token']
                    break
                except HTTPError:
                    raise
                except URLError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f'mc-agent-api login timeout for {tag}')
            for _ in range(100):
                try:
                    with urlopen(Request(base + '/status', headers={'Authorization': 'Bearer ' + token}), timeout=4) as res:
                        state = json.load(res).get('result') or {}
                    if state.get('ready'):
                        break
                except HTTPError as err:
                    if json.load(err)['error']['code'] not in ('not_ready', 'not_connected', 'wrong_server'):
                        raise
                time.sleep(0.4)
            else:
                raise RuntimeError(f'mc-agent-api readiness timeout for {tag}')
            os.environ.update(AIMC_GAME_API_URL=base, AIMC_GAME_API_TOKEN=token)
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
