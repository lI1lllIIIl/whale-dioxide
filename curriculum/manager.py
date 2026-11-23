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


def plan_course(course_name: str, run_dir: Path, stages: tuple[str, ...] = DEFAULT_STAGES) -> dict:
    spec = get_spec(course_name)
    if spec.backend != 'cycle':
        return {
            'course': course_name,
            'backend': spec.backend,
            'roles': list(spec.roles),
            'default_config': spec.default_config,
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
        'backend': spec.backend,
        'roles': list(spec.roles),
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
) -> list[str]:
    spec = get_spec(course_name)
    if spec.backend == 'cycle':
        cmd = [sys.executable, '-u', '-m', 'curriculum.iron_pickaxe.cycle', str(run_dir), '--course', course_name]
        if eula is not None:
            cmd.extend(['--eula', str(eula)])
        return cmd
    if spec.backend == 'interrupt_grpo':
        cfg = config or (ROOT / spec.default_config)
        return [sys.executable, '-u', '-m', 'training.interrupt_grpo', '--config', str(cfg), '--run-dir', str(run_dir)]
    if spec.backend == 'alternating':
        cfg = config or (ROOT / spec.default_config)
        return [sys.executable, '-u', '-m', 'training.alternating', '--config', str(cfg), '--run-dir', str(run_dir)]
    raise ValueError(f'Unsupported curriculum backend: {spec.backend}')


def run_course(
    course_name: str,
    run_dir: Path,
    *,
    eula: Path | None = None,
    config: Path | None = None,
    dry_run: bool = False,
) -> dict:
    spec = get_spec(course_name)
    run_dir = run_dir.resolve()
    plan_info = plan_course(course_name, run_dir) if spec.backend == 'cycle' else None
    cmd = build_run_command(course_name, run_dir, eula=eula.resolve() if eula else None, config=config.resolve() if config else None)
    summary = {
        'course': course_name,
        'backend': spec.backend,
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
    if spec.backend == 'cycle':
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
        get_spec(step['course'])
    return data


def run_pipeline(
    schedule_path: Path,
    workspace_dir: Path,
    *,
    eula: Path | None = None,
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
    current_thinking = Path(init_parents['thinking']).resolve() if init_parents.get('thinking') else None
    current_task = Path(init_parents['task']).resolve() if init_parents.get('task') else None

    results = []
    for idx, step in enumerate(schedule['steps']):
        course_name = step['course']
        spec = get_spec(course_name)
        step_id = step.get('id') or f'{idx + 1:02d}-{course_name}'
        step_dir = workspace_dir / step_id
        prev_state = state['steps'].get(step_id) or {}
        if prev_state.get('status') == 'completed' and not dry_run:
            if spec.backend == 'cycle':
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

        if spec.backend == 'cycle' and not dry_run:
            if current_thinking and current_task and not (step_dir / 'parents/task/checkpoint.json').is_file():
                seed_parents(step_dir, current_thinking, current_task)

        cfg_path = Path(step['config']) if step.get('config') else None
        if cfg_path and not cfg_path.is_absolute():
            cfg_path = (ROOT / cfg_path).resolve()

        res = run_course(course_name, step_dir, eula=eula, config=cfg_path, dry_run=dry_run)
        res['step_id'] = step_id
        if spec.backend == 'cycle':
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
                'backend': spec.backend,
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
    p_plan.add_argument('course', choices=COURSE_NAMES)
    p_plan.add_argument('--stage', default='22-thinking')
    p_plan.add_argument('--all-stages', action='store_true')
    p_plan.add_argument('--run-dir', type=Path, default=Path('/tmp/curriculum-plan-preview'))
    p_plan.add_argument('--json', action='store_true')

    p_run = sub.add_parser('run', help='Run one scenario course')
    p_run.add_argument('course', choices=ALL_SCENARIO_NAMES)
    p_run.add_argument('run_dir', type=Path)
    p_run.add_argument('--eula', type=Path, default=None)
    p_run.add_argument('--config', type=Path, default=None)
    p_run.add_argument('--dry-run', action='store_true')

    p_pipe = sub.add_parser('pipeline', help='Run or validate a multi-scenario curriculum schedule')
    p_pipe.add_argument('schedule', type=Path)
    p_pipe.add_argument('workspace_dir', type=Path)
    p_pipe.add_argument('--eula', type=Path, default=None)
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
        out = run_course(args.course, args.run_dir, eula=args.eula, config=args.config, dry_run=args.dry_run)
        print(json.dumps(out, indent=2))
        return 0

    if args.command == 'pipeline':
        out = run_pipeline(args.schedule, args.workspace_dir, eula=args.eula, dry_run=args.dry_run)
        print(json.dumps(out, indent=2))
        return 0

    return 1
