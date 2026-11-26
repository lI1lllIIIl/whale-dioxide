"""Continue the tick policy on flat two-mob fights with paired held-out seeds."""
import argparse
import json
import socket
import time
from pathlib import Path

import torch

from scripts.server_control import server_lock
from training.interrupt_metrics import atomic_json
from training.interrupt_worker import ScenarioRuntime
from .audit import audit
from .curriculum import build_scenes, collect, digest
from .policy import ACTIONS, BOW_ACTIONS, FOOD_ACTIONS, HANDOFF_ACTIONS, REV, ROOT, TickPolicy, update
from .run import PORT, start_world, FAST_KILL_MAX, FAST_KILL_TICKS

HORIZON = 1200
GAMES = 8


MELEE_TYPES = ('husk', 'zombie', 'spider')
SINGLE_TYPES = (*MELEE_TYPES, 'skeleton')


def mixed_scene(scene, index, round_index):
    """Alternate four singles and four pairs, reversing spawn order in the second block."""
    block, case = divmod(index, 8)
    reverse = (round_index + block) % 2
    positions = scene['mobs']
    if case < 4:
        types = [SINGLE_TYPES[case]]
        positions = [positions[(reverse + case) % 2]]
    else:
        pair = case - 4
        first = (round_index + pair // 2 + block) % 3
        second = 'skeleton' if pair % 2 else MELEE_TYPES[(first + 1) % 3]
        types = [MELEE_TYPES[first], second]
        if (reverse + pair // 2) % 2:
            types.reverse()
    return {**scene, 'mobs': positions, 'mob_types': types}


def restore_policy(saved, shield=False, *, bow=False, handoff=False, lora_layers=None):
    actions = saved['actions']
    if handoff:
        actions = HANDOFF_ACTIONS
    elif bow and len(actions) < len(BOW_ACTIONS):
        actions = BOW_ACTIONS
    elif shield and len(actions) < len(ACTIONS):
        actions = ACTIONS
    expand = actions != saved['actions']
    if expand:
        assert actions[:len(saved['actions'])] == saved['actions']
    extend_value = handoff and not saved.get('contextual_value', False) and 'protocol' not in saved
    old_depth = saved.get('lora_layers', 1)
    depth = old_depth if lora_layers is None else lora_layers
    if depth < old_depth:
        raise ValueError('Restoring into fewer LoRA layers would discard learned weights')
    policy = TickPolicy(actions, contextual_value=extend_value or saved.get('contextual_value', False),
                        lora_layers=depth)
    from .action_scope import stored_scope
    policy.action_scope=stored_scope(saved)
    policy.critic_replay_optimizer_state = saved.get('critic_replay_optimizer')
    from .training_reward import stored_variant
    policy.reward_variant = stored_variant(saved)
    policy.objective_hostile_reward = saved.get('objective_hostile_reward', False)
    if 'protocol' in saved:
        policy.protocol = saved['protocol']
    from .survival_food import protocol_decision_ticks
    policy.decision_ticks = saved.get('decision_ticks', protocol_decision_ticks(saved.get('protocol')))
    assert saved['revision'] == REV and saved['first_action_id'] == policy.first
    params = policy.learned()
    added = params.keys() - saved['params'].keys()
    last = len(policy.net.layers)
    expected = {f'net.layers.{i}.mlp.down_proj.lora_{part}.default.weight'
                for i in range(last-depth, last-old_depth) for part in ('A','B')}
    assert added == expected and saved['params'].keys() <= params.keys()
    grown_slices = {}
    if expand:
        for name in ('rows', 'head'):
            grown_slices[name] = slice(0,len(saved['actions']))
    if extend_value:
        grown_slices['value.weight'] = (slice(None), slice(0,saved['params']['value.weight'].shape[1]))
    with torch.no_grad():
        # PEFT initializes new B matrices to zero, preserving the parent policy.
        assert all(torch.count_nonzero(params[n]).item() == 0 for n in added if '.lora_B.' in n)
        for name, old in saved['params'].items():
            param = params[name]
            if name in grown_slices:
                param[grown_slices[name]].copy_(old)
            else:
                param.copy_(old)
    optimizer = torch.optim.AdamW(params.values(), lr=1e-5, weight_decay=0)
    old_optimizer = saved['optimizer']
    if added:
        # Adam serializes positional IDs. Insert unused IDs for new parameters while
        # retaining each old moment under its original named parameter.
        group, = old_optimizer['param_groups']
        ids = dict(zip(saved['params'], group['params'], strict=True))
        next_id = max(ids.values()) + 1
        ids.update((name, next_id+i) for i, name in enumerate(sorted(added)))
        group = dict(group, params=[ids[name] for name in params])
        old_optimizer = dict(old_optimizer, param_groups=[group])
    optimizer.load_state_dict(old_optimizer)
    for name, region in grown_slices.items():
        param = params[name]
        state = optimizer.state.get(param, {})
        for key in ('exp_avg', 'exp_avg_sq'):
            if key in state:
                old = state[key]
                grown = old.new_zeros(param.shape)
                grown[region].copy_(old)
                state[key] = grown
    return policy, optimizer


def run(out, checkpoint, resume=False, shield=False, eval_only=False, mixed=False):
    train_games = 16 if mixed else GAMES
    runtime_dir = out
    if resume:
        report = json.loads((out/'result.json').read_text())
        completed = len(report['updates'])
        assert report['status'] == 'paused' and 0 < completed < 3
        assert checkpoint == Path(report['resume_checkpoint'])
        assert digest(checkpoint) == report['updates'][-1]['sha256']
        assert report.get('mixed', False) == mixed
        assert len(report['episodes']) == GAMES+train_games*completed
        runtime_dir = out/f'resume-round-{completed+1}'
    runtime_dir.mkdir()
    torch.manual_seed(19122)
    torch.set_num_threads(1)
    if checkpoint is None:
        policy = TickPolicy(ACTIONS if shield else FOOD_ACTIONS)
        optimizer = torch.optim.AdamW(policy.learned().values(), lr=1e-5, weight_decay=0)
        version = 0
    else:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if resume:
            assert not shield or report['actions'] == ACTIONS
        policy, optimizer = restore_policy(saved, shield)
        version = saved['version']
    for w in (320, 384, 448, 512, 576):
        policy.warm(w)
    if resume:
        assert report['actions'] == policy.actions and report['horizon'] == HORIZON
        report.update(status='running', resumed_from=report.pop('resume_checkpoint'))
        report.pop('pause_reason')
    else:
        report = dict(status='running', checkpoint_in=str(checkpoint) if checkpoint else None,
                      source_sha256=digest(checkpoint) if checkpoint else None, base_revision=REV,
                      name_sampling='uniform_os_random', melee_range_blocks=3, attack_mask='can_melee', eval_only=eval_only,
                      mixed=mixed, train_games_per_round=train_games, actions=policy.actions, horizon=HORIZON, gpu=torch.cuda.get_device_name(), episodes=[], updates=[])
    rt = ScenarioRuntime(runtime_dir, time.monotonic()+(10800 if mixed else 7200), 0, PORT, 0, None)
    atomic_json(out/'result.json',report)
    try:
        start_world(rt)
        layouts = build_scenes(rt, 'flat')
        if '<举盾>' in policy.actions:
            for scene in layouts:
                scene['mob_types'] = ['husk','skeleton']
            report['mob_types'] = list(SINGLE_TYPES) if mixed else layouts[0]['mob_types']
            report['fast_kill_max'] = FAST_KILL_MAX
            report['fast_kill_ticks'] = FAST_KILL_TICKS
        def play(group, index, layout, seed, round_index=0):
            name = f'{group}-{index}'
            scene = mixed_scene(layouts[layout], index, round_index) if mixed else layouts[layout]
            data, stats = collect(rt,policy,out/name,len(report['episodes']),HORIZON,version,scene,seed,
                                  evaluation=not group.startswith('train-'))
            report['episodes'].append(dict(name=name,layout=layout,seed=seed,mob_types=scene.get('mob_types'),spawn_positions=scene['mobs'],**stats))
            atomic_json(out/'result.json',report)
            return data
        def evaluate(group):
            for j in range(GAMES):
                play(group,j,3+j%2,(81000 if mixed else 71500)+j)
        if not resume:
            evaluate('before')
        for k in range(len(report['updates']), 0 if eval_only else 3):
            rollouts = [play(f'train-{k+1}', j, (k+j)%3, (82000 if mixed else 72000)+k*train_games+j, k) for j in range(train_games)]
            version += 1
            folder = out/f'round-{k+1}'
            folder.mkdir()
            metrics = update(policy, rollouts, folder, optimizer=optimizer, version=version)
            report['updates'].append(dict(**metrics, sha256=digest(folder/'checkpoint.pt')))
            atomic_json(out/'result.json',report)
        if not eval_only:
            evaluate('after')
        report['audit'] = audit(sorted(out.glob('*/trajectory.jsonl')))
        report['status'] = 'finished'
    except BaseException as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        rt.close()
        report['cleanup_errors'] = rt.cleanup_errors
        atomic_json(out/'result.json',report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('checkpoint',type=Path,nargs='?',help='omit to train fresh LoRA and action/value heads from the base model')
    parser.add_argument('--resume',action='store_true',help='continue a run paused between rounds')
    parser.add_argument('--shield',action='store_true',help='enable shield actions, skeleton observations and timed kill bonuses')
    parser.add_argument('--eval-only', action='store_true', help='play only the eight frozen-policy held-out episodes')
    parser.add_argument('--mixed', action='store_true', help='train on sixteen single and paired four-species fights per round')
    args = parser.parse_args()
    if args.mixed and not args.shield:
        parser.error('mixed encounters use the shield and bow observations: pass --shield')
    if args.resume and args.eval_only:
        parser.error('--resume requires a training run')
    with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{PORT}.lock'):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',PORT))
        run(args.out.resolve(),args.checkpoint.resolve() if args.checkpoint else None,args.resume,args.shield,args.eval_only,args.mixed)
