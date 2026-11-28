"""Course-agnostic PPO update stage for curriculum training."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path

from curriculum import load_course
from training.algorithms import ppo_targets, update_group
from training.checkpoint import save_checkpoint
from training.objective import completion_logprobs
from training.policy import HFPolicy
from training.rollout import validate_group

from . import thinking_prepare as old
from .runtime import ROOT, RuntimeConfig
from .qa_gate import run_post_update_qa, run_pre_update_qa, save_qa_report
from .task_prepare import completed_world, task_world

FINITE_HORIZON_REASONS = frozenset((
    'model_finished', 'run_budget', 'turn_budget', 'context_budget', 'wall_budget', 'step_budget',
))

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
    result = read(world / 'result.json')
    success = completed_world(result)
    terminal = success or result['reason'] in FINITE_HORIZON_REASONS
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
        **result,
        'finished_at_utc': result['finished_at_utc'] if terminal else events[request]['timestamp'],
    })
    dump(dest / 'ppo-final-progress.json', read(world / 'ppo-final-progress.json') if terminal else obs['global_progress'])
    ep = old.prepare(dest, interface, cfg, seed)
    ep.update(fixture_id=world.name, episode_id=world.parent.name + '/' + world.name, policy_version=version,
              course_success=success)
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
    if runtime.training_base_9b:
        cfg['policy'] = {**cfg['policy'], 'model_dir': runtime.training_base_9b}
    elif not (ROOT / cfg['policy']['model_dir']).is_dir() and Path(runtime.model_9b).is_dir():
        resolved_9b = Path(runtime.model_9b).resolve()
        try:
            model_dir_str = str(resolved_9b.relative_to(ROOT))
        except ValueError:
            model_dir_str = str(resolved_9b)
        cfg['policy'] = {**cfg['policy'], 'model_dir': model_dir_str}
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
            world_cfg.update(curriculum=w_course_name, task_credit='task-local', conditions_only=True)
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
            if w['start'] == 'restore':
                restore_eps += len(group)
            else:
                fresh_eps += len(group)
        eps.extend(group)

    assert eps, f'No valid PPO episodes collected for {stage.name}!'
    steps = [s for ep in eps for s in ep['steps']]
    assert steps, f'No training steps collected for {stage.name}!'
    print(
        f'[{stage.name}] role={role} course={course_name} v={version} episodes={len(eps)} '
        f'(restore={restore_eps} fresh={fresh_eps}) decisions={len(steps)}',
        flush=True,
    )

    cfg['algorithm'].pop('minibatch_episodes', None)
    cfg['algorithm'].update(minibatch_decisions=len(steps), microbatch_decisions=1)
    for r, p_actor in meta['actors'].items():
        assert sha(Path(p_actor) / 'adapter_model.safetensors') == meta['hashes'][r]
    assert version > 0, f'Refusing zero-init critic start: version={version}'

    critic_lr = min(runtime.critic_lr, float(os.environ.get('AIMC_CRITIC_LR_CAP', '5e-5')))
    kl_beta = float(cfg['optimizer'].get('kl_beta', runtime.kl_beta))
    pol = HFPolicy(cfg['policy'], cfg['seed'], trainable=True, with_value_head=True, enable_thinking=False)
    actor_params = [param for param in pol.model.parameters() if param.requires_grad]
    critic_params = [param for param in pol.value_head.parameters() if param.requires_grad]
    optim = torch.optim.AdamW([
        {'params': actor_params, 'lr': cfg['optimizer']['learning_rate']},
        {'params': critic_params, 'lr': critic_lr},
    ])

    ref_lps = None
    if kl_beta > 0.0 and anchor.is_dir() and source.resolve() != anchor.resolve():
        print(f'[{stage.name}] scoring anchor reference logprobs (kl_beta={kl_beta}) from {anchor}', flush=True)
        pol._load_actor_weights(anchor)
        pol.model.eval()
        ref_lps = []
        with torch.no_grad():
            for j, s in enumerate(steps):
                sm = s['sample']
                lp = completion_logprobs(pol.model, sm['prompt_ids'], sm['completion_ids']).cpu().tolist()
                ref_lps.append(lp)
                if j % 20 == 0:
                    print(f'  ref scored {j + 1}/{len(steps)}', flush=True)

    info = read(source.parent / 'checkpoint.json')
    for name, h in info['artifacts_sha256'].items():
        assert sha(source.parent / name) == h, name
    pol.load_training_adapter(source, restore_critic=True)
    vh_norm_before = float(pol.value_head.weight.norm().item())
    vh_bias_before = float(pol.value_head.bias.item())
    assert vh_norm_before > 1e-4, f'Critic unexpectedly near-zero: norm={vh_norm_before}'
    print(
        f'[{stage.name}] loaded non-zero critic: norm={vh_norm_before:.5f} bias={vh_bias_before:.5f} '
        f'critic_lr={critic_lr} kl_beta={kl_beta} norm_adv={cfg["algorithm"]["normalize_advantages"]}',
        flush=True,
    )

    opt_path = source.parent / 'optimizer.pt'
    critic_warmup_only = False
    if opt_path.is_file():
        opt_state = torch.load(opt_path, map_location='cpu', weights_only=True)
        if len(opt_state.get('param_groups', [])) == 2:
            optim.load_state_dict(opt_state)
            optim.param_groups[0]['lr'] = cfg['optimizer']['learning_rate']
            optim.param_groups[1]['lr'] = critic_lr
            print(f'[{stage.name}] restored 2-group optimizer state', flush=True)
    elif os.environ.get('AIMC_CRITIC_WARMUP_FIRST_STAGE', '1') == '1' and source.resolve() == anchor.resolve():
        critic_warmup_only = True
        for param in actor_params:
            param.requires_grad_(False)
        optim.param_groups[0]['lr'] = 0.0
        warmup_critic_lr = critic_lr
        optim.param_groups[1]['lr'] = warmup_critic_lr
        print(f'[{stage.name}] first stage on fresh parent without optimizer state -> critic-only warmup (actor frozen, critic_lr={warmup_critic_lr})', flush=True)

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
    targets_list = [ppo_targets(ep, cfg['algorithm']) for ep in eps]
    dump(stage / 'targets.json', targets_list)
    dump(stage / 'episodes.json', eps)
    pre_qa = run_pre_update_qa(stage.name, role, eps, targets_list, critic_warmup_only=critic_warmup_only)
    save_qa_report(stage / 'qa_report.json', pre_qa)
    if not pre_qa['passed']:
        print(f'[{stage.name}] [QA-GATE PRE-UPDATE] FAILED: {pre_qa["violations"]}', flush=True)
        raise RuntimeError(f'Pre-update QA gate failed for {stage.name}: {pre_qa["violations"]}')
    print(f'[{stage.name}] [QA-GATE PRE-UPDATE] PASS max|V|={pre_qa["summary"]["max_abs_v"]:.3f} V={pre_qa["summary"]["v_range"]} R={pre_qa["summary"]["r_range"]} adv={pre_qa["summary"]["adv_range"]} warnings={pre_qa["warnings"]}', flush=True)
    update = update_group(pol, optim, eps, cfg['optimizer'], None, cfg['algorithm'], seed=cfg['seed'])
    if critic_warmup_only:
        for param in actor_params:
            param.requires_grad_(True)
            optim.state.pop(param, None)
        optim.param_groups[0]['lr'] = cfg['optimizer']['learning_rate']
        optim.param_groups[1]['lr'] = critic_lr
    expected_steps = int(cfg['optimizer'].get('epochs_per_group', 1))
    assert update['optimizer_steps'] == expected_steps and pol.version == version + expected_steps, (
        f"unexpected PPO update count: steps={update['optimizer_steps']} expected={expected_steps} pol.v={pol.version} v={version}"
    )
    tmp = stage / 'checkpoint-tmp'
    record = save_checkpoint(tmp, pol, optim, cfg, interface, pol.version)
    for name, h in record['artifacts_sha256'].items():
        assert sha(tmp / name) == h
    if not critic_warmup_only:
        assert record['artifacts_sha256']['adapter/adapter_model.safetensors'] != meta['hashes'][role]
    else:
        assert (
            record['artifacts_sha256']['adapter/value_head.pt'] != info['artifacts_sha256'].get('adapter/value_head.pt')
        ), 'critic warmup did not update value_head.pt'
    assert all(math.isfinite(v) for u in update['updates'] for v in u.values() if isinstance(v, float))
    vh_norm_after = float(pol.value_head.weight.norm().item())
    vh_bias_after = float(pol.value_head.bias.item())
    u0 = update['updates'][-1]
    dump(stage / 'update.json', dict(
        role=role, course=course_name, source_version=version, version=pol.version,
        decisions=len(steps), worlds=len(worlds), restore_eps=restore_eps, fresh_eps=fresh_eps,
        critic_lr=critic_lr, kl_beta=kl_beta, normalize_advantages=cfg['algorithm']['normalize_advantages'],
        critic_norm_before=vh_norm_before, critic_bias_before=vh_bias_before,
        critic_norm_after=vh_norm_after, critic_bias_after=vh_bias_after,
        update=update,
    ))
    post_qa = run_post_update_qa(stage.name, role, update, critic_warmup_only=critic_warmup_only)
    save_qa_report(stage / 'qa_report.json', pre_qa, post_qa)
    if not post_qa['passed']:
        print(f'[{stage.name}] [QA-GATE POST-UPDATE] FAILED: {post_qa["violations"]}', flush=True)
        raise RuntimeError(f'Post-update QA gate failed for {stage.name}: {post_qa["violations"]}')
    print(f'[{stage.name}] [QA-GATE POST-UPDATE] PASS warnings={post_qa["warnings"]}', flush=True)
    tmp.rename(stage / 'checkpoint')
    def _fmt(val, spec='.4f'):
        return format(val, spec) if isinstance(val, (int, float)) else str(val)
    print(
        f'[{stage.name}] PPO SAVED v={pol.version} EV={_fmt(update.get("old_value_explained_variance"))} '
        f'vloss={_fmt(u0.get("value_loss"))} approx_kl={_fmt(u0.get("approx_kl"), ".6f")} '
        f'ref_kl={u0.get("reference_kl")} clip={_fmt(u0.get("clip_fraction"))} '
        f'critic_norm={vh_norm_before:.4f}->{vh_norm_after:.4f}',
        flush=True,
    )


if __name__ == '__main__':
    main()
