"""Goal, world selection and rewards for the v8 iron-pickaxe course."""
import json
from pathlib import Path

from curriculum import Course

from .iron_reward_v8 import apply

ROOT = Path(__file__).resolve().parents[2]
STONE_MANIFEST = ROOT / 'runs/stone-ckpt-pool-20261122/pool/manifest.json'
PARTIAL_MANIFEST = ROOT / 'runs/stone-ckpt-pool-20261122/partial/pool/manifest.json'
GOAL = 'Survive in this natural world and progress through wood, stone, and iron tools.'
BLIND_SEEDS = set(range(20261120, 20261128))

def plan(stage_name, stone_manifest=STONE_MANIFEST, partial_manifest=PARTIAL_MANIFEST):
    num = int(stage_name.split('-')[0])
    role = stage_name.split('-')[1]
    stone_ckpts = [dict(**c, _base=str(stone_manifest.parent)) for c in json.loads(stone_manifest.read_text())['checkpoints'] if c.get('valid')]
    partial_ckpts = []
    if partial_manifest is not None and partial_manifest.is_file():
        partial_ckpts = [dict(**c, _base=str(partial_manifest.parent)) for c in json.loads(partial_manifest.read_text())['checkpoints'] if c.get('valid')]
    assert len(stone_ckpts) >= 6, f'Need >=6 stone ckpts, got {len(stone_ckpts)}'

    # v8 Mix: 4 stone-restore (batch 0) + 1 underground-partial + 3 fresh unseen worlds (batch 1)!
    n_partial = min(1, len(partial_ckpts))
    n_stone = 5 - n_partial
    s_off = ((num - 22) * n_stone) % len(stone_ckpts)
    chosen = [stone_ckpts[(s_off + i) % len(stone_ckpts)] for i in range(n_stone)]
    if n_partial > 0:
        p_off = ((num - 22) * n_partial) % len(partial_ckpts)
        chosen.extend(partial_ckpts[(p_off + i) % len(partial_ckpts)] for i in range(n_partial))

    out = []
    for idx, c in enumerate(chosen):
        batch = 0 if idx < 4 else 1
        slot = idx if idx < 4 else idx - 4
        diff = ['normal', 'peaceful'][idx % 2]
        assert int(c['seed']) not in BLIND_SEEDS, f'Blind seed leak: {c["seed"]}'
        out.append(dict(
            tag=f'{role}-r{idx + 1:02d}', batch=batch, slot=slot, port=25920 + slot,
            difficulty=diff, seed=int(c['seed']), username=c['username'],
            start='restore', ckpt_kind=c.get('kind', 'stone'),
            source=str(Path(c['_base']) / c['tag'] / 'world'),
            previous_furnace=bool(c.get('has_furnace', False)),
            run_timeout_ms=480_000, source_ckpt=c['tag'],
        ))

    fresh_base = 20261700 + num * 10
    for k in range(3):
        seed = fresh_base + k
        assert seed not in BLIND_SEEDS
        slot = 1 + k
        diff = ['normal', 'normal', 'peaceful'][k]
        out.append(dict(
            tag=f'{role}-f{k + 1:02d}', batch=1, slot=slot, port=25920 + slot,
            difficulty=diff, seed=seed, username=f'IronV8F_{num}_{k}',
            start='fresh', ckpt_kind='fresh', previous_furnace=False, run_timeout_ms=720_000,
        ))
    return out

COURSE = Course(goal=GOAL, plan=plan, reward=apply)
