"""Serve a frozen native action checkpoint to the distillation harness over loopback."""
import argparse
import asyncio
from functools import partial
import json
from pathlib import Path

import torch

from harness.assistance import FOOD
from harness.hybrid_skills import HUNT_MEAT, MELEE_SWORDS
from harness.local_map import STONE, character
from .policy import COLLECTION_WIDTHS, REV, TickPolicy
from .survival_food import LOOT_PROTOCOLS, PROTOCOL_V4, protocol_decision_ticks


async def read_item_frame(reader):
    # A dense group of dropped stacks can exceed asyncio's default 64 KiB line size.
    parts = []
    while True:
        try:
            parts.append(await reader.readuntil(b'\n'))
            return b''.join(parts)
        except asyncio.LimitOverrunError as error:
            parts.append(await reader.readexactly(error.consumed))
        except asyncio.IncompleteReadError as error:
            if parts or error.partial:
                raise
            return b''


async def handle_world(reader, writer, *, policy, version):
    async def send(value):
        writer.write((json.dumps(value) + '\n').encode())
        await writer.drain()

    try:
        world = json.loads(await reader.readline())
        protocol = getattr(policy, 'protocol', None)
        decision_ticks = getattr(policy, 'decision_ticks', protocol_decision_ticks(protocol))
        await send(dict(actions=policy.actions, version=version, foodPriority=FOOD, swordPriority=MELEE_SWORDS,
                        decisionTicks=decision_ticks, meleeState=(protocol == PROTOCOL_V4),
                        **({'protocol': protocol, 'huntMeat': HUNT_MEAT} if protocol else {}),
                        stoneNames=sorted(STONE), palette={i: character(n) for i, n in world['registry']}))
        next_frame = partial(read_item_frame, reader) if protocol in LOOT_PROTOCOLS else reader.readline
        while line := await next_frame():
            frame = json.loads(line)
            ids, slots = policy.encode(frame['observation'], frame['history'])
            choice = policy.decide(ids, slots)
            await send(dict(tick=frame['tick'], action=policy.actions[choice['a']], input_tokens=len(ids)))
    except ConnectionError:
        pass
    finally:
        writer.close()


async def serve(checkpoint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    policy = TickPolicy(saved['actions'], contextual_value=saved.get('contextual_value',False),
                        lora_layers=saved.get('lora_layers',1))
    from .action_scope import stored_scope
    policy.action_scope = stored_scope(saved)
    from .training_reward import stored_variant
    policy.reward_variant = stored_variant(saved)
    policy.protocol = saved.get('protocol')
    policy.decision_ticks = saved.get('decision_ticks', protocol_decision_ticks(policy.protocol))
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
    for width in COLLECTION_WIDTHS:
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
