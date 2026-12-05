"""Serve a frozen native action checkpoint to the distillation harness over loopback."""
import argparse
import asyncio
from functools import partial
import json
import os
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


def has_sword_and_shield(observation) -> bool:
    """Return True only when the bot carries a melee sword and has/wears a shield."""
    if not isinstance(observation, dict):
        return False
    eq = observation.get('equipment')
    if not isinstance(eq, dict):
        return False
    has_sword = bool(eq.get('best_sword'))
    shield_state = observation.get('shield_state')
    has_shield = bool(eq.get('has_shield')) or (
        isinstance(shield_state, dict) and bool(shield_state.get('equipped'))
    )
    return has_sword and has_shield


class CheckpointRouter:
    """Hot-swap tiny LoRA/head parameter dicts on one shared 0.8B TickPolicy by equipment state."""

    def __init__(self, policy, base_params: dict, combat_params: dict | None = None):
        self.policy = policy
        self.learned = policy.learned()
        self.base_params = base_params
        self.combat_params = combat_params
        self.active = 'base'

    def select_for(self, observation) -> str:
        desired = 'combat' if (self.combat_params is not None and has_sword_and_shield(observation)) else 'base'
        if desired != self.active:
            src = self.combat_params if desired == 'combat' else self.base_params
            with torch.no_grad():
                for name, tensor in self.learned.items():
                    tensor.copy_(src[name])
            self.active = desired
        return self.active


async def handle_world(reader, writer, *, policy, version, router=None):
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
            if router is not None:
                router.select_for(frame['observation'])
            ids, slots = policy.encode(frame['observation'], frame['history'])
            choice = policy.decide(ids, slots)
            await send(dict(tick=frame['tick'], action=policy.actions[choice['a']], input_tokens=len(ids)))
    except ConnectionError:
        pass
    finally:
        writer.close()


async def serve(checkpoint, combat_checkpoint=None):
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

    combat_params = None
    combat_version = None
    if combat_checkpoint is not None:
        combat_saved = torch.load(combat_checkpoint, map_location='cpu', weights_only=True)
        if (
            combat_saved['actions'] != saved['actions']
            or combat_saved['first_action_id'] != saved['first_action_id']
            or combat_saved['revision'] != REV
            or set(combat_saved['params']) != set(params)
        ):
            raise ValueError('Combat checkpoint is incompatible with base interrupt checkpoint')
        combat_params = combat_saved['params']
        combat_version = combat_saved['version']
    router = CheckpointRouter(policy, saved['params'], combat_params) if combat_params is not None else None

    for width in COLLECTION_WIDTHS:
        policy.warm(width)
    server = await asyncio.start_server(partial(handle_world, policy=policy, version=saved['version'], router=router),
                                        '127.0.0.1', 19612)
    async with server:
        if combat_version is not None:
            print('ready', saved['version'], len(policy.actions), f'combat={combat_version}', flush=True)
        else:
            print('ready', saved['version'], len(policy.actions), flush=True)
        await server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--combat-checkpoint', type=Path, default=None,
                        help='Optional checkpoint used when observation has both a sword and a shield.')
    args = parser.parse_args()
    combat_ckpt = args.combat_checkpoint
    if combat_ckpt is None and os.environ.get('AIMC_COMBAT_INTERRUPT_CHECKPOINT'):
        combat_ckpt = Path(os.environ['AIMC_COMBAT_INTERRUPT_CHECKPOINT'])
    asyncio.run(serve(args.checkpoint, combat_checkpoint=combat_ckpt))
