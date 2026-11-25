"""Lightweight multi-course mixer (`mix:course_a=3,course_b=1`) to prevent catastrophic forgetting.

Combines worlds from multiple registered cycle courses into a single PPO stage batch.
Each world retains its own `_subcourse`, goal, prompt, tools, objective, and reward hook.
"""
from pathlib import Path


def parse_mix_spec(spec: str) -> list[tuple[str, int]]:
    """Parse `'mix:iron_armor=3,iron_pickaxe=1'` into `[('iron_armor', 3), ('iron_pickaxe', 1)]`."""
    if not spec.startswith('mix:'):
        raise ValueError(f'Not a mix course spec: {spec!r}')
    body = spec[4:].strip()
    if not body:
        raise ValueError('Empty mix specification; expected e.g. mix:iron_armor=3,iron_pickaxe=1')
    items: list[tuple[str, int]] = []
    seen = set()
    for part in body.split(','):
        part = part.strip()
        if '=' not in part:
            raise ValueError(f'Invalid mix entry {part!r}; expected <course>=<worlds>')
        name, raw_n = part.split('=', 1)
        name = name.strip()
        n = int(raw_n.strip())
        if n < 1:
            raise ValueError(f'Mix count must be >= 1 for {name!r}, got {n}')
        if name in seen:
            raise ValueError(f'Duplicate course {name!r} in mix spec {spec!r}')
        seen.add(name)
        items.append((name, n))
    return items


def build_mixed_course(spec: str, run_dir: Path):
    """Build a `Course` that samples worlds from multiple courses per stage."""
    from . import Course, load_course, validate_no_blind_seed_leak

    entries = parse_mix_spec(spec)
    subcourses = {name: load_course(name, run_dir) for name, _ in entries}

    def plan(stage_name: str) -> list[dict]:
        combined: list[dict] = []
        stage = int(stage_name.split('-', 1)[0])
        # Consecutive Thinking/Task stages share a rotation. Each role covers
        # the next slice on its next stage, beginning at the default stage 22.
        rotation = (stage - 22) // 2
        for name, count in entries:
            worlds = subcourses[name].plan(stage_name)
            if count > len(worlds):
                raise ValueError(f'{name} has {len(worlds)} worlds in {stage_name}, requested {count}')
            start = (rotation * count) % len(worlds)
            picked = (worlds[start:] + worlds[:start])[:count]
            validate_no_blind_seed_leak(picked)
            for w in picked:
                item = dict(w)
                item['_subcourse'] = name
                item.setdefault('goal', subcourses[name].goal)
                item['tag'] = f'{name[:6]}-{w["tag"]}'
                combined.append(item)
        # Re-assign clean non-overlapping batch/slot/port indices (max 4 parallel worlds per batch).
        for idx, item in enumerate(combined):
            item['batch'] = idx // 4
            item['slot'] = idx % 4
            item['port'] = 25920 + (idx % 4)
        validate_no_blind_seed_leak(combined)
        return combined

    def reward(world_dir: Path, episodes: list[dict], role: str, cutoff: float | None = None) -> None:
        # Individual worlds dispatch directly to their `_subcourse` in `curriculum.engine.learn`.
        # Fallback if invoked directly on the composite course: apply first subcourse.
        subcourses[entries[0][0]].reward(world_dir, episodes, role, cutoff)

    goal = 'Mixed curriculum: ' + '; '.join(f'{n}x {name}' for name, n in entries)
    primary_extra = subcourses[entries[0][0]].extra_learning_config
    return Course(goal=goal, plan=plan, reward=reward, metric='mixed', extra_learning_config=primary_extra)
