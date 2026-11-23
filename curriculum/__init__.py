"""Shared entry points for curriculum world selection and replay rewards."""
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path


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


COURSE_NAMES = ('iron_pickaxe', 'iron_armor', 'diamond', 'navigation')


def load_course(name: str, run_dir: Path) -> Course:
    module = import_module(f'.{name}.course', __name__)
    if name == 'iron_pickaxe':
        return module.COURSE
    return module.create_course(run_dir / 'starts.json')


def prepare_world_start(world: Path, source: Path | str | None) -> None:
    """Copy a saved world, or let Minecraft generate a world from its configured seed."""
    if source is not None:
        shutil.copytree(source, world)
        (world / 'session.lock').unlink(missing_ok=True)
