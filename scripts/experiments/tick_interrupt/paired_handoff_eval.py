"""Paired sampled and greedy handoff evaluation on the same held-out Minecraft cases."""
import argparse
from pathlib import Path

import torch

from scripts.server_control import server_lock
from training.interrupt_metrics import atomic_json
from .curriculum import digest
from .flat_long import restore_policy
from .handoff_reward import observed_safe_handoff, successful_handoff
from .natural_train import play, read
from .policy import HANDOFF_ACTION, ROOT
from .run import PORT


def outcome(row):
    handoff, dead = row['handoff'], row['dead']
    return dict(reason=row['termination_reason'], ticks=row['ticks'], forced=row['forced'],
                handoff=handoff is not None,
                safe_completion=successful_handoff(handoff, dead, row['assigned_targets'], row['target_kills']),
                unsafe_handoff=handoff is not None and not observed_safe_handoff(handoff, dead),
                unfinished_handoff=handoff is not None and bool(handoff['unfinished']),
                safe_timeout=row['termination_reason'] == 'safe_handoff_timeout')


def evaluate(out, checkpoint, source, port):
    out.mkdir(parents=True, exist_ok=True)
    cases = read(source/'plan.json')['eval']
    manifest = dict(checkpoint=str(checkpoint), sha256=digest(checkpoint), source=str(source),
                    cases=cases, survey=str((source/'survey').resolve()), handoff_min_tick=0)
    manifest_path = out/'plan.json'
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError('The paired cases or checkpoint differ from the existing evaluation')
    atomic_json(manifest_path, manifest)
    survey = out/'survey'
    if not survey.exists():
        survey.symlink_to(manifest['survey'], target_is_directory=True)
    if survey.resolve() != Path(manifest['survey']):
        raise ValueError('Paired evaluation survey differs from the cases')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    policy, _ = restore_policy(saved)
    if HANDOFF_ACTION not in policy.actions:
        raise ValueError('The evaluated checkpoint lacks the handoff action')
    for width in (320, 384, 448, 512, 576, 640, 704, 768):
        policy.warm(width)
    pairs = []
    for index, case in enumerate(cases):
        pair = dict(site=case['site'], seed=case['seed'])
        pairs.append(pair)
        order = ('argmax', 'sample_t1') if index % 2 == 0 else ('sample_t1', 'argmax')
        for mode in order:
            # Both arms use the evaluation action mask, including a zero curriculum lockout.
            scene = dict(case, handoff_min_tick=0, greedy_collection=(mode == 'argmax'))
            row = play(out, policy, scene, f'eval-{mode}-{index:02d}', index, saved['version'], port)
            if row['action_selection'] != mode:
                raise ValueError(f'Unexpected action selection in {row["name"]}')
            pair[mode] = outcome(row)
            totals = {}
            for selection in ('argmax', 'sample_t1'):
                rows = [p[selection] for p in pairs if selection in p]
                totals[selection] = dict(episodes=len(rows), **{key: sum(r[key] for r in rows) for key in
                    ('handoff', 'safe_completion', 'unsafe_handoff', 'unfinished_handoff', 'safe_timeout', 'ticks', 'forced')})
            atomic_json(out/'paired.json', dict(sha256=manifest['sha256'], version=saved['version'],
                complete=all(t['episodes'] == len(cases) for t in totals.values()), totals=totals, pairs=pairs))
            print(case['site'], mode, pair[mode], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('source', type=Path, help='Run containing the held-out plan and survey')
    parser.add_argument('--port', type=int, default=PORT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with server_lock(lock_path=ROOT/f'.runtime/interrupt-game-port-{args.port}.lock'):
        evaluate(args.output.resolve(), args.checkpoint.resolve(), args.source.resolve(), args.port)
