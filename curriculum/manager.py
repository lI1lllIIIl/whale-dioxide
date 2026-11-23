"""Unified curriculum manager & multi-scenario progression pipeline."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import (
    ALL_SCENARIO_NAMES,
    COURSE_NAMES,
    get_spec,
    list_specs,
    load_course,
    validate_no_blind_seed_leak,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGES = ('22-thinking', '23-task', '24-thinking', '25-task')


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def _resolve_backend(course_name: str):
    if course_name.startswith('mix:'):
        from .mix import parse_mix_spec
        for sub, _ in parse_mix_spec(course_name):
            sub_spec = get_spec(sub)
            if sub_spec.backend != 'cycle':
                raise ValueError(f'Mix course only supports cycle courses, got {sub!r} ({sub_spec.backend})')
        return 'cycle', ('thinking', 'task'), None
    spec = get_spec(course_name)
    return spec.backend, spec.roles, spec.default_config


def plan_course(course_name: str, run_dir: Path, stages: tuple[str, ...] = DEFAULT_STAGES) -> dict:
    backend, roles, default_cfg = _resolve_backend(course_name)
    if backend != 'cycle':
        return {
            'course': course_name,
            'backend': backend,
            'roles': list(roles),
            'default_config': default_cfg,
            'stages': {},
        }
    course = load_course(course_name, run_dir)
    planned = {}
    for stage in stages:
        worlds = course.plan(stage)
        validate_no_blind_seed_leak(worlds)
        planned[stage] = worlds
    return {
        'course': course_name,
        'backend': backend,
        'roles': list(roles),
        'metric': course.metric,
        'goal': course.goal,
        'stages': planned,
    }


def _copy_checkpoint_dir(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    shutil.copytree(src, dst)


def seed_parents(run_dir: Path, thinking_ckpt: Path, task_ckpt: Path) -> None:
    """Populate run_dir/parents/{thinking,task} from source checkpoint directories."""
    parents = run_dir / 'parents'
    parents.mkdir(parents=True, exist_ok=True)
    for role, src in (('thinking', thinking_ckpt), ('task', task_ckpt)):
        if not (src / 'checkpoint.json').is_file() or not (src / 'adapter').is_dir():
            raise FileNotFoundError(f'Missing {role} checkpoint artifacts in {src}')
        _copy_checkpoint_dir(src, parents / role)


def resolve_stage_outputs(course_run_dir: Path) -> dict[str, Path]:
    """Return final thinking/task checkpoint paths produced by a completed cycle course."""
    out = {}
    for role, candidates in (
        ('thinking', ('24-thinking', '22-thinking')),
        ('task', ('25-task', '23-task')),
    ):
        for stage_name in candidates:
            ckpt = course_run_dir / stage_name / 'checkpoint'
            if (ckpt / 'checkpoint.json').is_file() and (ckpt / 'adapter').is_dir():
                out[role] = ckpt
                break
        if role not in out:
            fallback = course_run_dir / 'parents' / role
            if (fallback / 'checkpoint.json').is_file():
                out[role] = fallback
    return out


def build_run_command(
    course_name: str,
    run_dir: Path,
    *,
    eula: Path | None = None,
    config: Path | None = None,
    runtime: Path | None = None,
    stages: tuple[str, ...] | None = None,
) -> list[str]:
    backend, _, default_cfg = _resolve_backend(course_name)
    if backend == 'cycle':
        cmd = [sys.executable, '-u', '-m', 'curriculum.engine.cycle', str(run_dir), '--course', course_name]
        if eula is not None:
            cmd.extend(['--eula', str(eula)])
        if runtime is not None:
            cmd.extend(['--runtime', str(runtime)])
        if stages:
            cmd.extend(['--stages', ','.join(stages)])
        return cmd
    if backend == 'interrupt_grpo':
        cfg = config or (ROOT / default_cfg)
        return [sys.executable, '-u', '-m', 'training.interrupt_grpo', '--config', str(cfg), '--run-dir', str(run_dir)]
    if backend == 'alternating':
        cfg = config or (ROOT / default_cfg)
        return [sys.executable, '-u', '-m', 'training.alternating', '--config', str(cfg), '--run-dir', str(run_dir)]
    raise ValueError(f'Unsupported curriculum backend: {backend}')


def run_course(
    course_name: str,
    run_dir: Path,
    *,
    eula: Path | None = None,
    config: Path | None = None,
    runtime: Path | None = None,
    stages: tuple[str, ...] | None = None,
    dry_run: bool = False,
) -> dict:
    backend, _, _ = _resolve_backend(course_name)
    run_dir = run_dir.resolve()
    plan_info = plan_course(course_name, run_dir, stages=stages or DEFAULT_STAGES) if backend == 'cycle' else None
    cmd = build_run_command(
        course_name, run_dir,
        eula=eula.resolve() if eula else None,
        config=config.resolve() if config else None,
        runtime=runtime.resolve() if runtime else None,
        stages=stages,
    )
    summary = {
        'course': course_name,
        'backend': backend,
        'run_dir': str(run_dir),
        'command': cmd,
        'dry_run': dry_run,
    }
    if plan_info is not None:
        summary['stage_world_counts'] = {k: len(v) for k, v in plan_info['stages'].items()}
    if dry_run:
        return summary
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    summary['status'] = 'completed'
    if backend == 'cycle':
        outputs = resolve_stage_outputs(run_dir)
        summary['output_checkpoints'] = {k: str(v) for k, v in outputs.items()}
    return summary


def load_schedule(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get('steps'), list) or not data['steps']:
        raise ValueError(f'Schedule {path} must define a non-empty "steps" list')
    for idx, step in enumerate(data['steps']):
        if not isinstance(step, dict) or 'course' not in step:
            raise ValueError(f'Schedule step {idx} missing "course"')
        _resolve_backend(step['course'])
    return data


def run_pipeline(
    schedule_path: Path,
    workspace_dir: Path,
    *,
    eula: Path | None = None,
    runtime: Path | None = None,
    thinking_parent: Path | None = None,
    task_parent: Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Execute or validate a multi-scenario curriculum schedule with automatic checkpoint handoff."""
    schedule = load_schedule(schedule_path)
    workspace_dir = workspace_dir.resolve()
    state_path = workspace_dir / 'curriculum_state.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {
        'schedule_name': schedule.get('name', schedule_path.stem),
        'schedule_path': str(schedule_path.resolve()),
        'steps': {},
    }

    init_parents = schedule.get('initial_parents') or {}
    current_thinking = (
        thinking_parent.resolve() if thinking_parent else
        (Path(init_parents['thinking']).resolve() if init_parents.get('thinking') else None)
    )
    current_task = (
        task_parent.resolve() if task_parent else
        (Path(init_parents['task']).resolve() if init_parents.get('task') else None)
    )

    results = []
    for idx, step in enumerate(schedule['steps']):
        course_name = step['course']
        backend, _, _ = _resolve_backend(course_name)
        step_id = step.get('id') or f'{idx + 1:02d}-{course_name}'
        step_dir = workspace_dir / step_id
        prev_state = state['steps'].get(step_id) or {}
        if prev_state.get('status') == 'completed' and not dry_run:
            if backend == 'cycle':
                outs = resolve_stage_outputs(step_dir)
                current_thinking = outs.get('thinking', current_thinking)
                current_task = outs.get('task', current_task)
            results.append({'step_id': step_id, 'course': course_name, 'status': 'skipped_completed'})
            continue

        starts_manifest = step.get('starts_manifest')
        if starts_manifest and not dry_run:
            src_starts = Path(starts_manifest)
            if not src_starts.is_absolute():
                src_starts = (schedule_path.parent / src_starts).resolve()
            step_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_starts, step_dir / 'starts.json')

        if backend == 'cycle' and not dry_run:
            if current_thinking and current_task and not (step_dir / 'parents/task/checkpoint.json').is_file():
                seed_parents(step_dir, current_thinking, current_task)

        cfg_path = Path(step['config']) if step.get('config') else None
        if cfg_path and not cfg_path.is_absolute():
            cfg_path = (ROOT / cfg_path).resolve()

        step_stages = tuple(step['stages']) if step.get('stages') else None
        res = run_course(course_name, step_dir, eula=eula, config=cfg_path, runtime=runtime, stages=step_stages, dry_run=dry_run)
        res['step_id'] = step_id
        if backend == 'cycle':
            res['parent_handoff'] = {
                'thinking': str(current_thinking) if current_thinking else None,
                'task': str(current_task) if current_task else None,
            }
            if dry_run:
                current_thinking = step_dir / '24-thinking/checkpoint'
                current_task = step_dir / '25-task/checkpoint'
            else:
                outs = resolve_stage_outputs(step_dir)
                current_thinking = outs.get('thinking', current_thinking)
                current_task = outs.get('task', current_task)

        results.append(res)
        if not dry_run:
            state['steps'][step_id] = {
                'course': course_name,
                'backend': backend,
                'status': 'completed',
                'completed_at': time.time(),
                'output_checkpoints': res.get('output_checkpoints', {}),
            }
            _write_json(state_path, state)

    return {
        'schedule': schedule.get('name', schedule_path.stem),
        'workspace_dir': str(workspace_dir),
        'dry_run': dry_run,
        'steps': results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='python -m curriculum', description='Unified AIMC curriculum training manager')
    sub = parser.add_subparsers(dest='command', required=True)

    p_list = sub.add_parser('list', help='List all registered training scenarios')
    p_list.add_argument('--backend', choices=('cycle', 'interrupt_grpo', 'alternating'), default=None)
    p_list.add_argument('--json', action='store_true')

    p_plan = sub.add_parser('plan', help='Inspect world rollout plans and verify blind-seed isolation')
    p_plan.add_argument('course', help='Course name or mix:a=3,b=1')
    p_plan.add_argument('--stage', default='22-thinking')
    p_plan.add_argument('--all-stages', action='store_true')
    p_plan.add_argument('--run-dir', type=Path, default=Path('/tmp/curriculum-plan-preview'))
    p_plan.add_argument('--json', action='store_true')

    p_run = sub.add_parser('run', help='Run one scenario course')
    p_run.add_argument('course', help='Scenario name or mix:a=3,b=1')
    p_run.add_argument('run_dir', type=Path)
    p_run.add_argument('--eula', type=Path, default=None)
    p_run.add_argument('--config', type=Path, default=None)
    p_run.add_argument('--runtime', type=Path, default=None)
    p_run.add_argument('--stages', default=None)
    p_run.add_argument('--dry-run', action='store_true')

    p_pipe = sub.add_parser('pipeline', help='Run or validate a multi-scenario curriculum schedule')
    p_pipe.add_argument('schedule', type=Path)
    p_pipe.add_argument('workspace_dir', type=Path)
    p_pipe.add_argument('--eula', type=Path, default=None)
    p_pipe.add_argument('--runtime', type=Path, default=None)
    p_pipe.add_argument('--thinking-parent', type=Path, default=None)
    p_pipe.add_argument('--task-parent', type=Path, default=None)
    p_pipe.add_argument('--dry-run', action='store_true')

    args = parser.parse_args(argv)
    if args.command == 'list':
        specs = list_specs(backend=args.backend)
        if args.json:
            print(json.dumps([spec.__dict__ for spec in specs], indent=2))
        else:
            for spec in specs:
                print(f'{spec.name:22s} backend={spec.backend:14s} roles={",".join(spec.roles):13s} metric={spec.metric:18s} | {spec.description}')
        return 0

    if args.command == 'plan':
        stages = DEFAULT_STAGES if args.all_stages else (args.stage,)
        out = plan_course(args.course, args.run_dir, stages=stages)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(f'Course: {out["course"]} (metric={out["metric"]})')
            print(f'Goal: {out["goal"]}')
            for st, worlds in out['stages'].items():
                print(f'  Stage {st}: {len(worlds)} worlds (blind-seed check: PASS)')
                for w in worlds:
                    print(f'    - {w["tag"]:14s} start={w["start"]:7s} seed={w["seed"]} diff={w["difficulty"]:8s} kind={w.get("ckpt_kind","")}')
        return 0

    if args.command == 'run':
        stages = tuple(s.strip() for s in args.stages.split(',') if s.strip()) if args.stages else None
        out = run_course(args.course, args.run_dir, eula=args.eula, config=args.config, runtime=args.runtime, stages=stages, dry_run=args.dry_run)
        print(json.dumps(out, indent=2))
        return 0

    if args.command == 'pipeline':
        out = run_pipeline(args.schedule, args.workspace_dir, eula=args.eula, runtime=args.runtime, thinking_parent=args.thinking_parent, task_parent=args.task_parent, dry_run=args.dry_run)
        print(json.dumps(out, indent=2))
        return 0

    return 1
