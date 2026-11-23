"""Course-agnostic PPO update stage for curriculum training."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

from curriculum import load_course
from training.algorithms import ppo_targets, trainable_parameters, update_group
from training.checkpoint import save_checkpoint
from training.objective import completion_logprobs
from training.policy import HFPolicy
from training.rollout import validate_group

from . import thinking_prepare as old
from .runtime import RuntimeConfig
from .task_prepare import completed_world, task_world

ENGINE_CONFIG_DIR = Path(__file__).resolve().parent / 'configs'


def read(p: Path):
    return json.loads(p.read_text())


def dump(p: Path, v) -> None:
    p.write_text(json.dumps(v, ensure_ascii=False, allow_nan=False))


def sha(p: Path) -> str:
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def thinking_episode(world, interface, cfg, seed, version):
    accepted = list(old.rows(world / 'thinking.accepted.jsonl'))
    samples = {s['response_id']: s for s in old.rows(world / 'thinking.behavior.jsonl')}
    terminal = completed_world(read(world / 'result.json'))
    if len(accepted) < (1 if terminal else 2):
        return None
    boundary = accepted[-1]['response_id']
    events = list(old.rows(world / 'events.jsonl'))
    request = None
    for j, e in enumerate(events):
        t, v = e['type'], e['data']
        if t == 'harness_model_request' and v['mode'] == 'thinking':
            request = j
        if t == 'harness_model_response_world' and v['mode'] == 'thinking' and v['reply']['response_id'] == boundary:
            break
    else:
        return None
    obs = old.observation(events[request]['data']['messages'])
    dest = world / 'learning-prefix'
    dest.mkdir(exist_ok=True)
    trace = events[:] if terminal else events[:request]
    for i in range(1, len(trace)):
        if trace[i]['type'] == 'ppo_task_lifecycle' and trace[i - 1]['type'] == 'harness_transition':
            trace[i - 1], trace[i] = trace[i], trace[i - 1]

    def write_rows(name, items):
        with (dest / name).open('w') as f:
            for row in items:
                print(json.dumps(row), file=f)

    write_rows('events.jsonl', trace if terminal else trace + [events[request]])
    kept = accepted if terminal else accepted[:-1]
    write_rows('thinking-accepted.jsonl', kept)
    write_rows('thinking-behavior.jsonl', [samples[a['response_id']] for a in kept])
    dump(dest / 'result.json', {
        **read(world / 'result.json'),
        'finished_at_utc': read(world / 'result.json')['finished_at_utc'] if terminal else events[request]['timestamp'],
    })
    dump(dest / 'ppo-final-progress.json', read(world / 'ppo-final-progress.json') if terminal else obs['global_progress'])
    ep = old.prepare(dest, interface, cfg, seed)
    ep.update(fixture_id=world.name, episode_id=world.parent.name + '/' + world.name, policy_version=version)
    if terminal:
        ep.update(terminated=True, truncated=False, terminal_for_learning=True, bootstrap_value=0.0)
    else:
        ep['bootstrap_prompt_ids'] = samples[boundary]['prompt_ids']
    ep['reward_cutoff_utc'] = None if terminal else events[request]['timestamp']
    return ep


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(description='Run one PPO learning stage for a curriculum.')
    parser.add_argument('stage', type=Path)
    parser.add_argument('--runtime', type=Path, default=None)
    args = parser.parse_args(argv)

    stage = args.stage.resolve()
    runtime = RuntimeConfig.load(args.runtime.resolve() if args.runtime else None)
    meta = read(stage / 'sampling.json')
    course_name = meta.get('course', 'iron_pickaxe')
    course = load_course(course_name, stage.parent)
    role = meta['role']
    source = Path(meta['actors'][role])
    anchor = stage.parent / 'parents' / role / 'adapter'
    version = meta['versions'][role]
    cfg = read(ENGINE_CONFIG_DIR / f'{role}-config.json')
    worlds = read(stage / 'worlds.json')
    stage_num = int(stage.name.split('-')[0]) if stage.name.split('-')[0].isdigit() else 0
    cfg.update(
        goal=course.goal,
        world_seeds=[w['seed'] for w in worlds],
        episode_seconds=600,
        seed=runtime.base_seed + stage_num,
        sampling=meta,
    )
    if course.objective:
        cfg.update(curriculum=course_name, task_credit='task-local')
    if course.extra_learning_config is not None:
        cfg.update(course.extra_learning_config())

    interface = meta['interface']
    eps = []
    restore_eps = 0
    fresh_eps = 0
    for w in worlds:
        p = stage / w['tag']
        if not (p / 'result.json').is_file() or not (p / 'ppo-final-progress.json').is_file():
            print('skip incomplete world:', w['tag'], flush=True)
            continue
        w_course_name = w.get('_subcourse') or course_name
        w_course = load_course(w_course_name, stage.parent) if w.get('_subcourse') else course
        world_cfg = {**cfg, 'goal': w.get('goal', w_course.goal)}
        if w_course.objective:
            world_cfg.update(curriculum=w_course_name, task_credit='task-local')
        if w_course.extra_learning_config is not None:
            world_cfg.update(w_course.extra_learning_config())
        try:
            if role == 'task':
                group = task_world(
                    p, dict(policy_version=version, actor_sha256=meta['hashes'][role]),
                    interface, world_cfg, w['username'],
                )
            else:
                ep = thinking_episode(p, interface, world_cfg, w['seed'], version)
                group = [ep] if ep is not None else []
        except Exception as e:
            print('skip world', w['tag'], 'err:', e, flush=True)
            continue
        cutoff = group[0].get('reward_cutoff_utc') if group else None
        if group:
            w_course.reward(p, group, role, datetime.fromisoformat(cutoff).timestamp() if cutoff else None)
        if group:
            if w['start'] == 'restore':
                restore_eps += len(group)
            else:
                fresh_eps += len(group)
        eps.extend(group)
    steps = [s for ep in eps for s in ep['steps']]
    print(
        f'[{stage.name}] role={role} course={course_name} eps={len(eps)} '
        f'(restore={restore_eps} fresh={fresh_eps}) steps={len(steps)}',
        flush=True,
    )
    assert steps, f'No training steps collected for {stage.name}!'

    kl_beta = float(cfg['algorithm'].get('kl_beta', runtime.kl_beta))
    ref_lps = None
    if kl_beta > 0.0 and anchor.is_dir() and anchor.resolve() != source.resolve():
        print(f'[{stage.name}] computing anchor reference_logprobs from {anchor} (kl_beta={kl_beta})', flush=True)
        ref_pol = HFPolicy(cfg['policy'], version=0, adapter_dir=anchor)
        ref_pol.model.eval()
        ref_lps = []
        for s in steps:
            sm = s['sample']
            with torch.no_grad():
                lp = completion_logprobs(ref_pol.model, sm['prompt_ids'], sm['completion_ids'])
                ref_lps.append([float(x) for x in lp.detach().cpu().tolist()])
        del ref_pol
        torch.cuda.empty_cache()

    pol = HFPolicy(cfg['policy'], version=version, adapter_dir=source)
    critic_lr = runtime.critic_lr
    actor_params = [p for n, p in pol.model.named_parameters() if p.requires_grad and not n.startswith('value_head.')]
    critic_params = list(pol.value_head.parameters())
    assert actor_params and critic_params
    assert len(actor_params) + len(critic_params) == len(trainable_parameters(pol))
    optim = torch.optim.AdamW([
        {'params': actor_params, 'lr': cfg['optimizer']['learning_rate'], 'weight_decay': cfg['optimizer']['weight_decay']},
        {'params': critic_params, 'lr': critic_lr, 'weight_decay': 0.0},
    ])

    vh_norm_before = float(pol.value_head.weight.norm().item())
    vh_bias_before = float(pol.value_head.bias.item())
    assert vh_norm_before > 1e-4, f'Critic unexpectedly near-zero: norm={vh_norm_before}'

    opt_path = source.parent / 'optimizer.pt'
    if opt_path.is_file():
        opt_state = torch.load(opt_path, map_location='cpu', weights_only=True)
        if len(opt_state.get('param_groups', [])) == 2:
            optim.load_state_dict(opt_state)
            optim.param_groups[0]['lr'] = cfg['optimizer']['learning_rate']
            optim.param_groups[1]['lr'] = critic_lr

    assert pol.version == version
    for j, s in enumerate(steps):
        sm = s['sample']
        sm['reference_requested'] = False
        pol.score_sample(sm)
        assert sm['behavior_logprobs'] == sm['old_logprobs']
        if kl_beta > 0.0:
            sm['reference_logprobs'] = ref_lps[j] if ref_lps is not None else list(sm['old_logprobs'])
        if j % 20 == 0:
            print('scored', j + 1, '/', len(steps), flush=True)
    for ep in eps:
        if 'bootstrap_prompt_ids' in ep:
            ep['bootstrap_value'] = pol.value(ep['bootstrap_prompt_ids'])
    validate_group(eps, len(eps), algorithm='ppo')
    dump(stage / 'targets.json', [ppo_targets(ep, cfg['algorithm']) for ep in eps])
    dump(stage / 'episodes.json', eps)
    update = update_group(pol, optim, eps, cfg['optimizer'], None, cfg['algorithm'], seed=cfg['seed'])
    assert update['optimizer_steps'] == 1 and pol.version == version + 1
    tmp = stage / 'checkpoint-tmp'
    record = save_checkpoint(tmp, pol, optim, cfg, interface, version + 1)
    for name, h in record['artifacts_sha256'].items():
        assert sha(tmp / name) == h
    assert record['artifacts_sha256']['adapter/adapter_model.safetensors'] != meta['hashes'][role]
    assert all(math.isfinite(v) for u in update['updates'] for v in u.values() if isinstance(v, float))
    vh_norm_after = float(pol.value_head.weight.norm().item())
    vh_bias_after = float(pol.value_head.bias.item())
    u0 = update['updates'][0]
    dump(stage / 'update.json', dict(
        role=role, course=course_name, source_version=version, version=pol.version,
        decisions=len(steps), worlds=len(worlds), restore_eps=restore_eps, fresh_eps=fresh_eps,
        critic_lr=critic_lr, kl_beta=kl_beta, normalize_advantages=cfg['algorithm']['normalize_advantages'],
        critic_norm_before=vh_norm_before, critic_bias_before=vh_bias_before,
        critic_norm_after=vh_norm_after, critic_bias_after=vh_bias_after,
        update=update,
    ))
    tmp.rename(stage / 'checkpoint')
    print(
        f'[{stage.name}] PPO SAVED v={pol.version} EV={update.get("old_value_explained_variance"):.4f} '
        f'vloss={u0.get("value_loss"):.4f} approx_kl={u0.get("approx_kl"):.6f} '
        f'ref_kl={u0.get("reference_kl")} clip={u0.get("clip_fraction"):.4f}',
        flush=True,
    )


if __name__ == '__main__':
    main()
