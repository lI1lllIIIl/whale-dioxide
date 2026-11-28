"""Central registry for all AIMC training scenarios and curriculum backends."""
from dataclasses import dataclass

BLIND_SEEDS = frozenset(range(20261120, 20261128))


@dataclass(frozen=True)
class CourseSpec:
    """Declarative metadata describing one trainable scenario."""

    name: str
    backend: str  # 'cycle' | 'interrupt_grpo' | 'alternating'
    roles: tuple[str, ...]
    metric: str
    description: str
    course_module: str | None = None
    default_config: str | None = None
    stages: tuple[str, ...] = ('22-thinking', '23-task', '24-thinking', '25-task')


REGISTRY: dict[str, CourseSpec] = {
    'iron_pickaxe': CourseSpec(
        name='iron_pickaxe',
        backend='cycle',
        roles=('thinking', 'task'),
        metric='iron_pickaxe',
        description='Pure survival progression from bare hands through wood, stone, smelting, and iron pickaxe (v8).',
        course_module='curriculum.iron_pickaxe.course',
    ),
    'nether_portal': CourseSpec(
        name='nether_portal',
        backend='cycle',
        roles=('thinking', 'task'),
        metric='enter_nether',
        description='Hybrid v13 progression from diamond_boots through diamond_pickaxe, flint_and_steel, Hot Stuff lava_bucket, water-to-obsidian, and entering the Nether.',
        course_module='curriculum.nether_portal.course',
    ),
    'diamond_boots': CourseSpec(
        name='diamond_boots',
        backend='cycle',
        roles=('thinking', 'task'),
        metric='diamond_boots',
        description='Hybrid v9 survival progression through wood/food, stone, iron/lava/shield/armor, Y=-54 deep mining, and diamond_boots.',
        course_module='curriculum.diamond_boots.course',
    ),
    'food': CourseSpec(
        name='food',
        backend='cycle',
        roles=('thinking', 'task'),
        metric='food_supply',
        description='Hunting animals, cooking raw meat in a furnace, foraging bread, and maintaining hunger >= 16.',
        course_module='curriculum.food.course',
    ),
    'iron_armor': CourseSpec(
        name='iron_armor',
        backend='cycle',
        roles=('thinking', 'task'),
        metric='full_set',
        description='Obtain and hold a complete 4-piece iron armor set (helmet, chestplate, leggings, boots).',
        course_module='curriculum.iron_armor.course',
    ),
    'diamond': CourseSpec(
        name='diamond',
        backend='cycle',
        roles=('thinking', 'task'),
        metric='full_set',
        description='Obtain and hold a complete 4-piece diamond armor set including deep-mining acquisition.',
        course_module='curriculum.diamond.course',
    ),
    'navigation': CourseSpec(
        name='navigation',
        backend='cycle',
        roles=('thinking', 'task'),
        metric='navigation',
        description='Named POI memory, surface/underground route navigation, and multi-hop return trips.',
        course_module='curriculum.navigation.course',
    ),
    'interrupt_combat': CourseSpec(
        name='interrupt_combat',
        backend='interrupt_grpo',
        roles=('interrupt',),
        metric='interrupt_survival',
        description='Bounded native-token GRPO/PPO combat & emergency interrupt training (4B interrupt policy).',
        default_config='configs/rl/train-stage1-qwen35.json',
        stages=('interrupt-grpo',),
    ),
    'survival_alternating': CourseSpec(
        name='survival_alternating',
        backend='alternating',
        roles=('thinking', 'task'),
        metric='survival_reward',
        description='General alternating Thinking/Task RL runner via training.alternating.',
        default_config='configs/rl/train-survival-thinking-ppo-qwen35.json',
        stages=('alternating',),
    ),
}

CYCLE_COURSE_NAMES: tuple[str, ...] = tuple(
    name for name, spec in REGISTRY.items() if spec.backend == 'cycle'
)
ALL_SCENARIO_NAMES: tuple[str, ...] = tuple(REGISTRY.keys())


def get_spec(name: str) -> CourseSpec:
    if name not in REGISTRY:
        raise KeyError(f'Unknown curriculum scenario {name!r}. Available: {", ".join(ALL_SCENARIO_NAMES)}')
    return REGISTRY[name]


def list_specs(*, backend: str | None = None) -> list[CourseSpec]:
    specs = list(REGISTRY.values())
    if backend is not None:
        specs = [spec for spec in specs if spec.backend == backend]
    return specs


def validate_no_blind_seed_leak(worlds: list[dict]) -> None:
    leaked = [int(w['seed']) for w in worlds if 'seed' in w and int(w['seed']) in BLIND_SEEDS]
    if leaked:
        raise ValueError(f'Blind evaluation seed leakage detected: {sorted(set(leaked))}')
