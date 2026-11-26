"""Freeze an in-progress v1 validation choice before migrating its actor to v2."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .retrain_data import read
from .survival_food import PROTOCOL, THREE_GEAR_PROTOCOLS, make_cases, score_outcome, summarize_outcomes


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


V2_SELECTION_SCHEMA = "worst_gear_survival_then_mean_task_success_v2"
V3_SELECTION_SCHEMA = "worst_three_gear_survival_then_mean_task_success_v3"
V2_SCORE_FIELDS = ("worst_gear_hostile_survival", "mean_objective_success", "hostile_survival",
                   "creeper_survival", "food_success", "assigned_hostile_success", "hostile_kills", "mean_return")


def score(metrics):
    """Compare fixed validation decks lexicographically, starting with survival."""
    groups = metrics["by_equipment"]
    equipment = {"empty_unarmored", "empty_armored", "sword_unarmored", "sword_armored"}
    if metrics.get("protocol") in THREE_GEAR_PROTOCOLS:
        equipment.remove("empty_armored")
    if set(groups) != equipment or any(not group["hostile_encounters"] for group in groups.values()):
        raise ValueError("Each scheduled equipment group must have a hostile encounter")
    if not all(metrics[key] for key in ("accepted", "hostile_encounters", "creeper_encounters", "hunt_encounters")):
        raise ValueError("Evaluation must contain accepted hostile, creeper, and hunting encounters")
    worst_gear = min(group["hostile_survived"] / group["hostile_encounters"] for group in groups.values())
    hostile_survival = metrics["hostile_survived"] / metrics["hostile_encounters"]
    creeper_survival = metrics["creeper_survived"] / metrics["creeper_encounters"]
    food_success = metrics["food_success"] / metrics["hunt_encounters"]
    hostile_kills = metrics["hostile_kills"] / metrics["hostile_encounters"]
    observed_return = (metrics["survived"] - metrics["deaths"] + metrics["food_success"]
                       + metrics["hostile_kills"] + metrics.get("abandoned_target_loot_penalty", 0.)) / metrics["accepted"]
    from .training_reward import stored_variant
    if stored_variant(metrics) or metrics.get('objective_hostile_reward'):
        observed_return = metrics["reward_sum"] / metrics["accepted"]
        if observed_return != metrics["mean_return"]:
            raise ValueError("Selection return differs from settled game receipts")
    if "assigned_hostile_encounters" in metrics:
        objectives = metrics["objective_success"]
        names = ("survive", "kill_hostile", "hunt_animal")
        if not all(objectives[name]["encounters"] for name in names):
            raise ValueError("The v2 validation deck must include all three assigned objectives")
        mean_success = sum(objectives[name]["successes"]/objectives[name]["encounters"] for name in names)/len(names)
        assigned_success = metrics["assigned_hostile_successes"] / metrics["assigned_hostile_encounters"]
        return (worst_gear, mean_success, hostile_survival, creeper_survival, food_success,
                assigned_success, hostile_kills, observed_return)
    return worst_gear, hostile_survival, creeper_survival, food_success, hostile_kills, observed_return


def candidate_records(v1, sites_file, study):
    ppo = v1 / 'ppo'
    if study['config']['protocol'] != PROTOCOL or study['config']['sites'] != digest(sites_file):
        raise ValueError('V1 selection requires its original validation survey and scoring protocol')
    sites = read(sites_file)
    indexed = {e['round']: e for e in study['evaluations']}
    completed = {int(f.stem.split('-')[1]) for f in ppo.glob('validation-*.json')
                 if read(f)['metrics']['accepted'] == 16}
    if completed != set(indexed) or 0 not in indexed:
        raise ValueError('The completed validation decks and published study entries differ; freeze after publication')
    updates = {u['round']: u for u in study['updates']}
    records = []
    for index, entry in sorted(indexed.items()):
        label = f'validation-{index}'
        path = ppo / (label + '.json')
        summary = read(path)
        cases = make_cases(sites, 'validation', index, protocol=PROTOCOL)
        if summary['cases'] != cases or len(cases) != 16:
            raise ValueError(f'{label} does not contain the original fixed deck')
        weights = v1 / (f'ppo/round-{index}/checkpoint.pt' if index else 'critic/checkpoint.pt')
        expected = updates[index]['sha256'] if index else study['config']['parent']
        if digest(weights) != expected or (index and updates[index]['version'] != entry['version']):
            raise ValueError(f'{label} does not match its checkpoint')
        rows, evidence = [], []
        for i, case in enumerate(cases):
            receipt = ppo / f'{label}-{i:02d}/receipt.json'
            row = read(receipt)
            stats_file = (ppo / row['trace']).parents[1] / 'vanilla-stats.json'
            stats = read(stats_file)['stats']
            expected_outcome = score_outcome(case['objective'], case['requested_types'], row['dead'], stats)
            if (not row['ticks'] or row['version'] != entry['version'] or row['action_selection'] != 'argmax'
                    or any(row[k] != v for k, v in case.items()) or row['survival_food_outcome'] != expected_outcome
                    or int(row['dead']) != stats.get('minecraft:custom', {}).get('minecraft:deaths', 0)):
                raise ValueError(f'{label} receipt does not agree with its confirmed game outcome: {receipt.name}')
            evidence.append(dict(receipt=receipt.parent.name, sha256=digest(receipt), vanilla_sha256=digest(stats_file)))
            rows.append(row)
        metrics = summarize_outcomes(rows)
        rank = list(score(metrics))
        if metrics != entry['metrics'] or metrics != summary['metrics'] or rank != entry['score']:
            raise ValueError(f'{label} recomputed metrics/rank differ from the study')
        records.append(dict(round=index, version=entry['version'], score=rank, metrics=metrics,
                            checkpoint=str(weights.relative_to(v1)), checkpoint_sha256=expected,
                            summary_sha256=digest(path), evidence=evidence))
    best = max(records, key=lambda e: e['score'])
    if (best['round'], best['score']) != (study['best_round'], study['best_score']):
        raise ValueError('The published best round disagrees with independent validation-only selection')
    return records, best


def snapshot_fields(v1, sites, raw):
    study = json.loads(raw)
    records, best = candidate_records(v1, sites, study)
    sha = hashlib.sha256(raw).hexdigest()
    return dict(protocol=PROTOCOL, kind='frozen_v1_validation_selection', stop_reason='objective_updated',
                selection_basis='validation_only', old_convergence_claimed=False,
                source_study_sha256=sha, source_snapshot=f'v1-study-{sha}.json',
                recorded_updates=len(study['updates']), candidates=records, best_round=best['round'],
                selected_sha256=best['checkpoint_sha256'], selected=best['checkpoint'])


def write_once(path, payload):
    # Atomic create-only publication also prevents concurrent freezes overwriting a pinned choice.
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(payload)
        temp = Path(f.name)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f'Immutable selection at {path} already contains different data')
    finally:
        temp.unlink()


def freeze(v1, sites, manifest):
    path = v1 / 'ppo/study.json'
    raw = path.read_bytes()
    study = json.loads(raw)
    if study.get('status') == 'finished':
        raise ValueError('V1 already finished; use the original completed-study migration')
    fields = snapshot_fields(v1, sites, raw)
    if path.read_bytes() != raw:
        raise ValueError('V1 published a newer study while freezing; retry against the current study')
    write_once(manifest.parent / fields['source_snapshot'], raw)
    write_once(manifest, (json.dumps(fields, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode())
    return fields


def verify(v1, sites, manifest):
    pin = read(manifest)
    raw = (manifest.parent / pin['source_snapshot']).read_bytes()
    if snapshot_fields(v1, sites, raw) != pin:
        raise ValueError('The selection does not reproduce from its study snapshot and validation receipts')
    frozen = json.loads(raw)
    current = read(v1 / 'ppo/study.json')
    # Non-validation updates can finish while the study is winding down. A newly completed
    # validation needs its own immutable selection, even if it leaves the same winner.
    if (current['config'] != frozen['config'] or current['evaluations'] != frozen['evaluations']
            or current['updates'][:len(frozen['updates'])] != frozen['updates']
            or current['best_round'] != frozen['best_round'] or current['best_score'] != frozen['best_score']):
        raise ValueError('The frozen selection is stale or is not a prefix of the actual v1 study')
    return pin


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('freeze','verify'))
    ap.add_argument('v1_run', type=Path)
    ap.add_argument('sites', type=Path)
    ap.add_argument('manifest', type=Path)
    a = ap.parse_args()
    fields = (freeze if a.action == 'freeze' else verify)(a.v1_run, a.sites, a.manifest)
    print(json.dumps({k: fields[k] for k in ('stop_reason','source_study_sha256','best_round','selected_sha256')},
                     indent=2), flush=True)
