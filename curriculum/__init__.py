"""Shared entry points for curriculum world selection, registry, and replay rewards."""
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from .registry import (
    ALL_SCENARIO_NAMES,
    BLIND_SEEDS,
    CYCLE_COURSE_NAMES,
    REGISTRY,
    CourseSpec,
    get_spec,
    list_specs,
    validate_no_blind_seed_leak,
)


@dataclass(frozen=True)
class Course:
    """Hooks called by the collector before rollout and by the learner before PPO."""

    goal: str
    plan: Callable[[str], list[dict]]
    reward: Callable[[Path, list[dict], str, float | None], None]
    objective: Callable[..., Callable[[object, int | None], Awaitable[dict]]] | None = None
    prompt: Path | None = None
    excluded_task_tools: tuple[str, ...] = ()
    extra_tools: tuple[tuple[str, tuple[str, ...]], ...] = ()
    metric: str = 'full_set'


COURSE_NAMES = CYCLE_COURSE_NAMES


def load_course(name: str, run_dir: Path) -> Course:
    spec = get_spec(name)
    if spec.backend != 'cycle' or not spec.course_module:
        raise ValueError(f'Scenario {name!r} uses backend {spec.backend!r}, not a cycle Course.')
    module = import_module(spec.course_module)
    if hasattr(module, 'create_course'):
        return module.create_course(run_dir / 'starts.json')
    return module.COURSE


def prepare_world_start(world: Path, source: Path | str | None) -> None:
    """Copy a saved world, or let Minecraft generate a world from its configured seed."""
    if source is not None:
        shutil.copytree(source, world)
        (world / 'session.lock').unlink(missing_ok=True)
