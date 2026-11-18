"""Native world archives and start selection for phased survival collection."""
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
import subprocess
from typing import Protocol
import uuid

from harness.item_predicates import matches, validate
from harness.runner import HarnessState
from training.config import ROOT, local_path

BRANCH_SECONDS = 900
BATCH_SIZE = 8
DEFAULT_PREDICATES = {
    'wooden_pickaxe_before_mine_stone': {
        'inventory_item': {'items': 'minecraft:wooden_pickaxe'},
        'before_advancement': 'minecraft:story/mine_stone',
    },
}


def settings(value):
    if value is None:
        return None
    local_path(value['directory'])
    result = copy.deepcopy(value)
    result.setdefault('item_predicates', DEFAULT_PREDICATES)
    result.setdefault('sampler', 'mixed')
    if result['sampler'] not in SAMPLERS:
        raise ValueError('Unknown world checkpoint sampler: '+result['sampler'])
    result['item_predicates'] = copy.deepcopy(result['item_predicates'])
    for rule in result['item_predicates'].values():
        rule['inventory_item'] = validate(rule['inventory_item'])
    return result


@dataclass(frozen=True)
class Checkpoint:
    directory: Path
    state: dict

    @classmethod
    def read(cls, path):
        directory = local_path(str(path))
        state = json.loads((directory/'checkpoint.json').read_text())
        if state['version'] != 1:
            raise ValueError('Incompatible world checkpoint version')
        return cls(directory, state)


@dataclass(frozen=True)
class RolloutStart:
    kind: str = 'fresh'
    checkpoint: Checkpoint | None = None
    trigger: str | None = None

    def provenance(self):
        result = dict(kind=self.kind)
        if self.checkpoint:
            state = self.checkpoint.state
            result.update(checkpoint_id=state['checkpoint_id'], checkpoint=str(self.checkpoint.directory),
                origin_world=state['origin_world'], source_world=state['source_world'],
                parent_checkpoint=state['parent_checkpoint'], source_partition=state['partition'], trigger=self.trigger)
        return result


class StartSampler(Protocol):
    def sample(self, pool: list[Checkpoint], count: int, rng: random.Random) -> list[RolloutStart]: ...


class MixedStartSampler:
    """Choose labels uniformly, then origins uniformly within the selected label."""
    def sample(self, pool, count, rng):
        starts = [RolloutStart() for _ in range(min(4, count))]
        for kind in ('advancement', 'bottleneck'):
            label_key = 'advancements' if kind == 'advancement' else 'bottlenecks'
            used_origins = set()
            for _ in range(min(2, count-len(starts))):
                by_label = {}
                for checkpoint in pool:
                    origin = checkpoint.state['origin_world']
                    if origin not in used_origins:
                        for label in checkpoint.state[label_key]:
                            by_label.setdefault(label, {}).setdefault(origin, []).append(checkpoint)
                if not by_label:
                    starts.append(RolloutStart())
                    continue
                label = rng.choice(sorted(by_label))
                origins = by_label[label]
                origin = rng.choice(sorted(origins))
                used_origins.add(origin)
                starts.append(RolloutStart(kind, rng.choice(origins[origin]), label))
        return starts


SAMPLERS: dict[str, StartSampler] = {'mixed': MixedStartSampler()}


class CheckpointStore:
    def __init__(self, config, *, partition='train'):
        self.root = local_path(config['directory'])
        self.predicates = config['item_predicates']
        self.partition = partition
        self.sampler = SAMPLERS[config.get('sampler', 'mixed')]

    def pool(self):
        entries = (Checkpoint.read(path.parent) for path in sorted(self.root.glob('[!.]*/checkpoint.json')))
        return [entry for entry in entries if entry.state['partition'] == self.partition]

    def capture(self, native_world, state):
        self.root.mkdir(parents=True, exist_ok=True)
        checkpoint_id = uuid.uuid4().hex
        staging = self.root/('.partial-'+checkpoint_id)
        entry = self.root/checkpoint_id
        staging.mkdir()
        try:
            shutil.copytree(native_world, staging/'world', ignore=shutil.ignore_patterns('session.lock'))
            state = dict(state, version=1, checkpoint_id=checkpoint_id, partition=self.partition)
            (staging/'checkpoint.json').write_text(json.dumps(state, ensure_ascii=False, allow_nan=False)+'\n')
            staging.rename(entry)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return Checkpoint(entry, state)

    def bottlenecks(self, inventory, completed, seen):
        items = [*inventory['items'], *(piece for piece in inventory['armor'].values() if piece)]
        if inventory['offhand']:
            items.append(inventory['offhand'])
        return [label for label, rule in self.predicates.items()
            if label not in seen and rule.get('before_advancement') not in completed
            and any(matches(rule['inventory_item'], item, inventory) is True for item in items)]


def rollout_start_batches(config, count, capacity, *, store=None):
    """Take one archive snapshot before dispatching each logical batch."""
    size = BATCH_SIZE if store else capacity
    for offset in range(0, count, size):
        batch_count = min(size, count-offset)
        if store:
            seeds = config['world_seed_start'] if 'world_seed_start' in config else config['world_seeds']
            rng = random.Random(f"{config['seed']}:{seeds}:{offset}")
            starts = store.sampler.sample(store.pool(), batch_count, rng)
        else:
            starts = [RolloutStart() for _ in range(batch_count)]
        yield offset, starts


def collector_state(collector):
    task = collector.tasks.current
    if task and task['status'] not in ('active', 'suspended'):
        task = None
    return copy.deepcopy(dict(harness=collector.runtime.snapshot(), task=task,
        game_seconds=collector.clock.now(), inventory_high_water=collector.tasks.inventory_high_water,
        runtime_hints=collector.tasks.hints.snapshot()))


def branch_collector(collector, state, observation, cursor):
    """Load private context and residual budgets into a new rollout ledger."""
    runtime = HarnessState.restore(state['harness'])
    collector.options.max_turns += runtime.turns
    collector.turn_start = runtime.turns
    runtime.pending_request = None
    runtime.global_progress = None
    if runtime.interrupt_state:
        runtime.interrupt_state.update(cursor=cursor, last_event_seq=cursor)
    collector.runtime = runtime
    task = copy.deepcopy(state['task'])
    if task is not None:
        task['started_game_seconds'] -= state['game_seconds']
        # Ancestor facts remain in the checkpoint. The new reward ledger owns
        # only environment observations and results after the fork.
        task['environment_evidence'] = []
        task['environment_results'] = []
        task['initial_observation'] = copy.deepcopy(observation)
        task['final_observation'] = copy.deepcopy(observation)
        task.pop('assigned_by_decision_id', None)
        task.pop('origin_thinking_decision_id', None)
    collector.tasks.current = task
    collector.tasks.latest_observation = copy.deepcopy(observation)
    high_water = dict(state['inventory_high_water'] or {})
    for item, count in observation['inventory'].items():
        high_water[item] = max(count, high_water.get(item, 0))
    collector.tasks.inventory_high_water = high_water
    collector.tasks.hints.restore(state['runtime_hints'])


def install_startup_freeze(world):
    """Start frozen on the pinned vanilla server, compensating its first level tick."""
    bootstrap = subprocess.run(['node', str(ROOT/'scripts/checkpoint_bootstrap.mjs'), str(world/'level.dat')],
                               check=True, capture_output=True, text=True)
    rules = json.loads(bootstrap.stdout)
    root = world/'datapacks/aimc-restore'
    tags = root/'data/minecraft/tags/function'
    functions = root/'data/aimc/function'
    tags.mkdir(parents=True)
    functions.mkdir(parents=True)
    (root/'pack.mcmeta').write_text(json.dumps(dict(pack=dict(
        description='AIMC checkpoint restore', min_format=[94, 1], max_format=[94, 1]))))
    (tags/'load.json').write_text('{"values":["aimc:freeze"]}')
    (functions/'freeze.mcfunction').write_text('tick freeze\n')
    commands = [f"gamerule {name} {str(value).lower()}" for name, value in rules.items()]
    (functions/'restore_rules.mcfunction').write_text('\n'.join(commands)+'\n')
