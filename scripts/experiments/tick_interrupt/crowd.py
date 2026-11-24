"""Frozen 32-husk stress test for the trained 24-name policy on a new flat world."""
import argparse
import json
import socket
import time
from pathlib import Path

import torch

from training.interrupt_metrics import atomic_json
from training.interrupt_worker import ScenarioRuntime
from scripts.server_control import server_lock
from .audit_names import check
from .curriculum import build_scenes, collect, digest
from .policy import ACTIONS, FOOD_ACTIONS, COMBAT_ACTIONS, ROOT, TickPolicy, REV
from .run import PORT, start_world


def run(out):
    parent=json.loads((out/'result.json').read_text())
    assert parent['status']=='finished'
    checkpoint=out/'round-3-overworld/checkpoint.pt'
    sha=digest(checkpoint)
    assert sha==parent['rounds'][-1]['checkpoint_sha256']
    torch.set_num_threads(1)
    saved=torch.load(checkpoint,weights_only=True,map_location='cpu')
    assert saved['version']==3 and saved['revision']==REV and saved['actions'] in (ACTIONS,FOOD_ACTIONS,COMBAT_ACTIONS)
    policy=TickPolicy(saved['actions'])
    with torch.no_grad():
        for name,param in policy.learned().items():param.copy_(saved['params'][name])
    for width in range(384,1025,64):policy.warm(width)
    folder=out/'crowd-flat';folder.mkdir()
    rt=ScenarioRuntime(folder,time.monotonic()+300,0,PORT,0,None)
    record=dict(checkpoint_sha256=sha,policy_version=3,training=False)
    try:
        start_world(rt)
        scene=build_scenes(rt,'flat')[0]
        # A ring with distinct starting blocks, two to four cells from the player.
        columns=[(x,z) for x in range(-4,5) for z in range(-4,5) if 4<=x*x+z*z<=16]
        columns.sort(key=lambda col:(col[0]**2+col[1]**2,col))
        scene['mobs']=[f'{x+.5} 100 {z+.5}' for x,z in columns[:32]]
        atomic_json(folder/'scene.json',scene)
        _,report=collect(rt,policy,folder/'rollout',400,180,3,scene,91122,evaluation=True)
        record['episode']=report
        record['names']=check([folder/'rollout/trajectory.jsonl'],policy.actions,melee_only=True)
        assert record['names']['peak_mobs']>=25
    finally:
        rt.close();record['cleanup_errors']=rt.cleanup_errors;atomic_json(folder/'result.json',record)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);args=p.parse_args()
    with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{PORT}.lock'):
        with socket.socket() as probe:probe.bind(('127.0.0.1',PORT))
        run(args.out.resolve())

