"""Serve a frozen native action checkpoint to the distillation harness over loopback."""
import argparse
import asyncio
from functools import partial
import json
from pathlib import Path
import random

import torch

from harness.assistance import FOOD
from harness.local_map import STONE, character
from .policy import REV, TickPolicy


async def handle_world(reader, writer, *, policy, version):
    async def send(value):
        writer.write((json.dumps(value) + '\n').encode())
        await writer.drain()

    try:
        world = json.loads(await reader.readline())
        rng = random.Random(world['seed'])
        await send(dict(actions=policy.actions, version=version, foodPriority=FOOD,
                        stoneNames=sorted(STONE), palette={i: character(n) for i, n in world['registry']}))
        while line := await reader.readline():
            frame = json.loads(line)
            ids, slots = policy.encode(frame['observation'], frame['history'])
            choice = policy.decide(ids, slots, rng)
            await send(dict(tick=frame['tick'], action=policy.actions[choice['a']], input_tokens=len(ids)))
    except ConnectionError:
        pass
    finally:
        writer.close()


async def serve(checkpoint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    policy = TickPolicy(saved['actions'])
    if policy.first != saved['first_action_id'] or saved['revision'] != REV:
        raise ValueError('Checkpoint action tokens or model revision differ from the policy')
    params = policy.learned()
    if set(params) != set(saved['params']):
        raise ValueError('Checkpoint parameter names differ from the policy')
    with torch.no_grad():
        for name, tensor in params.items():
            tensor.copy_(saved['params'][name])
            if not torch.equal(tensor.cpu(), saved['params'][name]):
                raise ValueError(f'Checkpoint tensor differs after loading: {name}')
    for width in (320, 384, 448, 512, 576):
        policy.warm(width)
    server = await asyncio.start_server(partial(handle_world, policy=policy, version=saved['version']),
                                        '127.0.0.1', 19612)
    async with server:
        print('ready', saved['version'], len(policy.actions), flush=True)
        await server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    asyncio.run(serve(parser.parse_args().checkpoint))
