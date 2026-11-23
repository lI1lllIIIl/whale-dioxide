"""Goal, world selection, datapack hooks, and rewards for the v8 iron-pickaxe course."""
import json
import os
import re
import shutil
import time
from pathlib import Path

from curriculum import BLIND_SEEDS, Course

from .iron_pack import install
from .iron_reward_v8 import apply

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STONE_MANIFEST = Path(os.environ.get('AIMC_STONE_MANIFEST', str(ROOT / 'runs/stone-ckpt-pool-20261122/pool/manifest.json')))
PARTIAL_MANIFEST = Path(os.environ.get('AIMC_PARTIAL_MANIFEST', str(ROOT / 'runs/stone-ckpt-pool-20261122/partial/pool/manifest.json')))
GOAL = 'Survive in this natural world and progress through wood, stone, and iron tools.'


def plan(stage_name, stone_manifest=STONE_MANIFEST, partial_manifest=PARTIAL_MANIFEST):
    num = int(stage_name.split('-')[0])
    role = stage_name.split('-')[1]
    stone_ckpts = [dict(**c, _base=str(stone_manifest.parent)) for c in json.loads(stone_manifest.read_text())['checkpoints'] if c.get('valid')]
    partial_ckpts = []
    if partial_manifest is not None and partial_manifest.is_file():
        partial_ckpts = [dict(**c, _base=str(partial_manifest.parent)) for c in json.loads(partial_manifest.read_text())['checkpoints'] if c.get('valid')]
    assert len(stone_ckpts) >= 6, f'Need >=6 stone ckpts, got {len(stone_ckpts)}'

    # v8 Mix: 4 stone-restore (batch 0) + 1 underground-partial + 3 fresh unseen worlds (batch 1).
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


def prepare_world(world: Path, w: dict, stage: Path) -> None:
    if w['start'] == 'restore':
        dp_dir = world / 'datapacks'
        if dp_dir.is_dir():
            for old_pack in dp_dir.glob('aimc_iron_*'):
                shutil.rmtree(old_pack)
    jar = next((ROOT / '.runtime/minecraft/1.21.11').glob('*/versions/*/*.jar'))
    install(world, jar, stage.name.replace('-', '') + w['tag'].replace('-', ''), w['previous_furnace'])


def parse_console_line(line: str) -> dict | None:
    if '] AIMC_NEW_' not in line:
        return None
    m = re.search(r'\] AIMC_NEW_RAW_IRON (\d+)\s*$', line)
    if m:
        return dict(time=time.time(), kind='iron', total=int(m[1]))
    if line.rstrip().endswith('] AIMC_NEW_FURNACE'):
        return dict(time=time.time(), kind='furnace')
    return None


def summarize_world(dest: Path, w: dict, entries: list[dict], prog: dict) -> dict:
    inv = {}
    skill_iron_calls = 0
    manual_dig_calls = 0
    ev_path = dest / 'events.jsonl'
    if ev_path.is_file():
        for line in ev_path.read_text().splitlines():
            e = json.loads(line)
            t = e.get('type')
            if t == 'game_tool_result':
                r = e.get('data', {})
                if r.get('tool') == 'observe' and r.get('status') == 'succeeded':
                    obs = (r.get('data') or {}).get('result') or {}
                    if isinstance(obs.get('inventory'), dict):
                        inv = obs['inventory']
            elif t == 'harness_model_response_world':
                msg = (e.get('data', {}).get('reply') or {}).get('message') or {}
                for tc in msg.get('tool_calls') or []:
                    fn = (tc.get('function') or {}).get('name', '')
                    if fn == 'skill_smelt_iron_gear':
                        skill_iron_calls += 1
                    elif fn in ('dig_block', 'collect_blocks'):
                        manual_dig_calls += 1
    return dict(
        raw_iron=max([e['total'] for e in entries if e.get('kind') == 'iron'] + [int(inv.get('raw_iron', 0))]),
        iron_ingot=int(inv.get('iron_ingot', 0)),
        iron_pickaxe=(
            bool(inv.get('iron_pickaxe', 0))
            or ('iron_pickaxe' in (prog.get('completed') or []))
            or ('minecraft:story/iron_tools' in (prog.get('completed') or []))
        ),
        new_furnace=any(e.get('kind') == 'furnace' for e in entries),
        skill_iron_calls=skill_iron_calls,
        manual_dig_calls=manual_dig_calls,
    )


def format_batch_summary(batch_metrics: list[dict]) -> str:
    return (
        f'iron_pick={sum(1 for m in batch_metrics if m.get("iron_pickaxe"))}/{len(batch_metrics)} '
        f'raw={[m.get("raw_iron", 0) for m in batch_metrics]} '
        f'skill_iron={[m.get("skill_iron_calls", 0) for m in batch_metrics]} '
        f'man_dig={[m.get("manual_dig_calls", 0) for m in batch_metrics]} '
        f'deaths={sum(m.get("deaths", 0) for m in batch_metrics)}'
    )


def extra_learning_config() -> dict:
    choice = HERE / 'reward-choice.json'
    return {'iron_reward_mode': json.loads(choice.read_text())['mode']} if choice.is_file() else {}


COURSE = Course(
    goal=GOAL,
    plan=plan,
    reward=apply,
    metric='iron_pickaxe',
    prepare_world=prepare_world,
    ready_token='AIMC_PACK_READY',
    parse_console_line=parse_console_line,
    summarize_world=summarize_world,
    format_batch_summary=format_batch_summary,
    extra_learning_config=extra_learning_config,
)
