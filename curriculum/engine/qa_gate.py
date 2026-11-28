"""Fail-fast RL quality-assurance gates for PPO training stages.

Prevents silent value-head drift, finite-horizon bootstrap sign inversion,
and runaway policy drift away from the DPO anchor before any checkpoint
is updated or promoted.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _extract_action_kind(step: dict[str, Any]) -> str:
    msg = (step.get('sample') or {}).get('message') or {}
    calls = msg.get('tool_calls') or []
    names = [(c.get('function') or {}).get('name') or '' for c in calls if isinstance(c, dict)]
    if not names:
        er = step.get('environment_results') or []
        names = [
            (r.get('tool_name') or r.get('name') or r.get('tool') or '')
            for r in er if isinstance(r, dict)
        ]
        names = [n for n in names if n]
    if not names:
        return 'no_tool'
    if any(n == 'switch_mode' for n in names):
        return 'switch_mode'
    if any(n.startswith('skill_') for n in names):
        return 'skill'
    return 'primitive'


def run_pre_update_qa(
    stage_name: str,
    role: str,
    episodes: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    *,
    critic_warmup_only: bool = False,
    require_finite_horizon: bool = True,
) -> dict[str, Any]:
    """Audit PPO targets BEFORE update_group mutates any weights."""
    assert len(episodes) == len(targets), f'episodes({len(episodes)}) != targets({len(targets)})'
    violations: list[str] = []
    warnings: list[str] = []

    all_v: list[float] = []
    all_r: list[float] = []
    all_a: list[float] = []
    ep_summaries: list[dict[str, Any]] = []
    action_advs: dict[str, list[float]] = {'skill': [], 'switch_mode': [], 'primitive': [], 'no_tool': []}

    for idx, (ep, tg) in enumerate(zip(episodes, targets)):
        advs = [float(x) for x in (tg.get('advantages') or [])]
        rets = [float(x) for x in (tg.get('returns') or [])]
        vals = [float(x) for x in (tg.get('old_values') or tg.get('values') or [])]
        if not vals:
            vals = [float(s['sample']['old_value']) for s in (ep.get('steps') or []) if isinstance((s.get('sample') or {}).get('old_value'), (int, float))]

        for name, arr in (('values', vals), ('returns', rets), ('advantages', advs)):
            if any(not math.isfinite(x) for x in arr):
                violations.append(f'ep{idx}: non-finite {name}')

        term = ep.get('terminal_for_learning')
        boot = ep.get('bootstrap_value')
        if require_finite_horizon and role == 'thinking':
            if term is not True or (boot is not None and abs(float(boot)) > 1e-9):
                violations.append(f'ep{idx}: bootstrap leakage (terminal_for_learning={term}, bootstrap_value={boot})')

        all_v.extend(vals)
        all_r.extend(rets)
        all_a.extend(advs)

        for st, a in zip(ep.get('steps') or [], advs):
            action_advs[_extract_action_kind(st)].append(a)

        ep_summaries.append(dict(
            idx=idx,
            fixture_id=ep.get('fixture_id'),
            course_success=bool(ep.get('course_success')),
            terminal_for_learning=term,
            bootstrap_value=boot,
            ep_reward=float(ep.get('reward', 0.0)),
            n_steps=len(advs),
            v_min=min(vals) if vals else None,
            v_max=max(vals) if vals else None,
            r_mean=_mean(rets),
            adv_mean=_mean(advs),
        ))

    max_abs_v = max((abs(v) for v in all_v), default=0.0)
    v_limit = 8.0 if role == 'thinking' else 3.0
    if max_abs_v > v_limit:
        violations.append(f'{role} critic scale out of range: max|V|={max_abs_v:.3f} > {v_limit:.1f}')
    if not critic_warmup_only and all_v and all_r:
        v_bias = abs((sum(all_v) / len(all_v)) - (sum(all_r) / len(all_r)))
        bias_limit = 1.5 if role == 'thinking' else 0.8
        if v_bias > bias_limit:
            violations.append(f'{role} critic mean bias too large: |mean(V)-mean(R)|={v_bias:.3f} > {bias_limit:.1f}')

    # Sign consistency checks (zero inversion!)
    if role == 'thinking':
        succ_eps = [e for e in ep_summaries if e['course_success'] and e['adv_mean'] is not None]
        fail_eps = [e for e in ep_summaries if not e['course_success'] and e['adv_mean'] is not None]
        if succ_eps and fail_eps:
            succ_r = _mean([e['r_mean'] for e in succ_eps])
            fail_r = _mean([e['r_mean'] for e in fail_eps])
            succ_a = _mean([e['adv_mean'] for e in succ_eps])
            fail_a = _mean([e['adv_mean'] for e in fail_eps])
            if succ_r is not None and fail_r is not None and succ_r <= fail_r:
                violations.append(f'thinking return inversion: succ_R={succ_r:.3f} <= fail_R={fail_r:.3f}')
            if succ_a is not None and fail_a is not None and succ_a <= fail_a:
                violations.append(f'thinking advantage inversion: succ_adv={succ_a:+.3f} <= fail_adv={fail_a:+.3f}')
            if succ_a is not None and succ_a < -0.05:
                violations.append(f'thinking winning episode penalized: succ_adv={succ_a:+.3f} < -0.05')
    else:
        # Task role: high-return tasks (R >= 0.8) must beat failed tasks (R <= 0.1)
        high_eps = [e for e in ep_summaries if e['r_mean'] is not None and e['r_mean'] >= 0.8 and e['adv_mean'] is not None]
        low_eps = [e for e in ep_summaries if e['r_mean'] is not None and e['r_mean'] <= 0.1 and e['adv_mean'] is not None]
        if high_eps and low_eps:
            hi_a = _mean([e['adv_mean'] for e in high_eps])
            lo_a = _mean([e['adv_mean'] for e in low_eps])
            if hi_a is not None and lo_a is not None and hi_a <= lo_a:
                violations.append(f'task advantage inversion: high_R_adv={hi_a:+.3f} <= low_R_adv={lo_a:+.3f}')
            if hi_a is not None and hi_a <= 0.0 and not critic_warmup_only:
                violations.append(f'task successful episode non-positive advantage: high_R_adv={hi_a:+.3f}')

        # Warn if switch_mode decisions are uniformly heavily penalized
        sw_advs = action_advs['switch_mode']
        if sw_advs and _mean(sw_advs) is not None and _mean(sw_advs) < -0.6:
            warnings.append(f'task switch_mode mean_adv={_mean(sw_advs):+.3f} (n={len(sw_advs)}) — monitor survival handoffs')

    report = dict(
        stage=stage_name,
        role=role,
        critic_warmup_only=critic_warmup_only,
        passed=len(violations) == 0,
        violations=violations,
        warnings=warnings,
        summary=dict(
            n_episodes=len(episodes),
            n_decisions=len(all_a),
            max_abs_v=round(max_abs_v, 4),
            v_range=[round(min(all_v), 4), round(max(all_v), 4)] if all_v else None,
            r_range=[round(min(all_r), 4), round(max(all_r), 4)] if all_r else None,
            adv_range=[round(min(all_a), 4), round(max(all_a), 4)] if all_a else None,
            action_breakdown={
                k: dict(n=len(v), mean_adv=round(_mean(v), 4) if v else None)
                for k, v in action_advs.items() if v
            },
        ),
        episodes=ep_summaries,
    )
    return report


def run_post_update_qa(
    stage_name: str,
    role: str,
    update: dict[str, Any],
    *,
    critic_warmup_only: bool = False,
) -> dict[str, Any]:
    """Audit PPO update metrics BEFORE promoting checkpoint-tmp -> checkpoint."""
    violations: list[str] = []
    warnings: list[str] = []
    updates = update.get('updates') or []
    if not updates:
        violations.append('no update metrics recorded')
        return dict(stage=stage_name, role=role, passed=False, violations=violations, warnings=warnings)

    u0 = updates[0]
    u = updates[-1]
    approx_kl = u.get('approx_kl')
    ref_kl = u.get('reference_kl') if u.get('reference_kl') is not None else u.get('ref_kl')
    clip_frac = u.get('clip_fraction')
    grad_norm = u.get('gradient_norm') if u.get('gradient_norm') is not None else u.get('grad_norm')
    ev = update.get('old_value_explained_variance')
    if ev is None:
        ev = u.get('explained_variance')

    for k, val in (('value_loss', u.get('value_loss')), ('approx_kl', approx_kl), ('reference_kl', ref_kl),
                   ('clip_fraction', clip_frac), ('gradient_norm', grad_norm)):
        if isinstance(val, (int, float)) and not math.isfinite(val):
            violations.append(f'non-finite {k}={val}')

    v0, v1 = u0.get('value_loss'), u.get('value_loss')
    if len(updates) >= 2 and isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
        if v1 > max(2.0, 5.0 * v0 + 1.0):
            warnings.append(f'critic value_loss jumped across epochs: {v0:.4f} -> {v1:.4f} (consider lower critic_lr)')

    if not critic_warmup_only:
        if isinstance(approx_kl, (int, float)) and approx_kl > 0.025:
            violations.append(f'runaway approx_kl={approx_kl:.5f} > 0.025')
        if isinstance(ref_kl, (int, float)) and ref_kl > 0.08:
            violations.append(f'runaway ref_kl={ref_kl:.5f} > 0.08 (drifting too far from DPO anchor)')
        if isinstance(clip_frac, (int, float)) and clip_frac > 0.25:
            violations.append(f'excessive clip_fraction={clip_frac:.4f} > 0.25')
        if isinstance(ev, (int, float)) and math.isfinite(ev) and ev < -0.5:
            violations.append(f'critic explained_variance severely negative after warmup: EV={ev:.4f} < -0.5')
        elif isinstance(ev, (int, float)) and math.isfinite(ev) and ev < 0.0:
            warnings.append(f'critic EV slightly negative: EV={ev:.4f}')

    return dict(
        stage=stage_name,
        role=role,
        critic_warmup_only=critic_warmup_only,
        passed=len(violations) == 0,
        violations=violations,
        warnings=warnings,
        final_step=dict(
            value_loss_first=v0,
            value_loss=v1,
            explained_variance=ev,
            approx_kl=approx_kl,
            ref_kl=ref_kl,
            clip_fraction=clip_frac,
            grad_norm=grad_norm,
        ),
    )


def save_qa_report(path: Path, pre: dict[str, Any], post: dict[str, Any] | None = None) -> None:
    payload = dict(pre_update=pre, post_update=post, overall_passed=bool(pre.get('passed') and (post is None or post.get('passed'))))
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
