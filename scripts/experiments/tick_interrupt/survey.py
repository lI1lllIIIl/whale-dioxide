"""Generate and save untouched Overworld regions for terrain-stratified combat."""
import argparse
import re
import time
from pathlib import Path

from scripts.server_control import server_lock
from training.interrupt_worker import ScenarioRuntime
from training.interrupt_metrics import atomic_json
from .curriculum import loaded
from .run import PORT, ROOT, start_world


def locate(rt, origin, kind, name):
    x, z = origin
    output = rt.barrier([f'execute positioned {x} 70 {z} run locate {kind} minecraft:{name}'])
    found = re.search(r'is at \[(-?\d+), [^,]+, (-?\d+)\]', output)
    if not found:
        raise RuntimeError(output[-1000:])
    return list(map(int, found.groups()))


def survey(out):
    out.mkdir()
    rt = ScenarioRuntime(out, time.monotonic()+3600, 0, PORT, 0, None)
    anchors = []
    try:
        start_world(rt, natural=True, structures=True)
        for zone,origin in enumerate(((0,0),(3500,-3500),(-5500,5500))):
            for kind,name in [('biome','plains'),('structure','mineshaft'),('structure','village_plains')]:
                center=locate(rt,origin,kind,name)
                x,z=center
                bounds=f'{x-54} {z-54} {x+54} {z+54}'
                rt.barrier([f'forceload add {bounds}'])
                for dx in (-54,0,54):
                    for dz in (-54,0,54):
                        loaded(rt,x+dx,z+dz)
                rt.barrier(['save-all flush', f'forceload remove {bounds}'])
                entry=dict(zone=zone,split='eval' if zone==2 else 'train',feature=name,center=center)
                anchors.append(entry)
                atomic_json(out/'anchors.json',anchors)
                print(entry,flush=True)
    finally:
        rt.close()
    if rt.cleanup_errors:
        raise RuntimeError(rt.cleanup_errors)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{PORT}.lock'):
        survey(args.out.resolve())
