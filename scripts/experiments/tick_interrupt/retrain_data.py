"""Select evidence-backed demonstrations from historical native Interrupt training encounters."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random

PROTOCOL = "survival_food_v1"
IRON = ["iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots"]
MEAT = {
    "chicken": {"chicken", "cooked_chicken"},
    "pig": {"porkchop", "cooked_porkchop"},
    "cow": {"beef", "cooked_beef"},
    "sheep": {"mutton", "cooked_mutton"},
    "rabbit": {"rabbit", "cooked_rabbit"},
}


def version_fields(protocol):
    """Extra identity fields on v2+ artifacts. Archived v1 signatures stay byte-compatible."""
    if protocol == PROTOCOL:
        return {}
    from .survival_food import (ABANDON_LOOT_COST, DECISION_TICKS_V4, LOOT_PROTOCOLS, PROTOCOL_V2,
                                PROTOCOL_V4, REWARD_SCHEMA_V2, WINDOW_TICKS)
    if protocol not in LOOT_PROTOCOLS:
        raise ValueError(f"Unknown survival/food protocol {protocol}")
    fields = dict(observation_schema=("visible_item_entities_melee_cooldown_5hz_v4" if protocol == PROTOCOL_V4
                                      else "visible_item_entities_source_and_pickups_v2"),
                  encounter_schema=("survival_hunt_assigned_hostile_six_by_four_v2" if protocol == PROTOCOL_V2 else
                                    "survival_hunt_sword_assigned_hostile_three_gear_v3"),
                  reward_schema=REWARD_SCHEMA_V2,
                  abandoned_target_loot_cost=ABANDON_LOOT_COST, window_ticks=WINDOW_TICKS)
    if protocol == PROTOCOL_V4:
        fields["decision_ticks"] = DECISION_TICKS_V4
    return fields


def has_v4_melee_observation(observation):
    melee = observation.get("melee_state")
    return (isinstance(melee, dict) and isinstance(melee.get("ticks_since_attack"), int)
            and isinstance(melee.get("cooldown_ticks"), int) and isinstance(melee.get("ready"), bool))


def has_v2_loot_observation(observation):
    observed = observation.get("survival_food", {})
    drops = observed.get("item_drops")
    return (isinstance(drops, list) and isinstance(observed.get("target_picked"), dict)
            and all(isinstance(item.get("target_source"), bool) for item in drops))


def split_site(site):
    bucket = int.from_bytes(hashlib.sha256(("tick-retrain-v1:" + site).encode()).digest()[:4], "big")
    if bucket % 5 == 0:
        return "valid"
    return "test" if bucket % 10 == 1 else "train"


def map_observation(observation, objective, armored=None):
    extra = {"objective": objective}
    if armored is not None:
        extra["armor"] = IRON if armored else [None] * 4
    result = dict(observation, survival_food=extra)
    if objective == "survive":
        result["requested_remaining"] = 0
        result["nearby_entities"] = [dict(mob, requested=False) for mob in observation["nearby_entities"]]
    return result


def read(path):
    return json.loads(path.read_text())


def demonstrations(receipt, per_episode):
    episode = read(receipt)
    if (not episode["ticks"] or episode.get("split") == "holdout" or episode["kind"] == "flat"
            or not episode["site"].startswith("train_")):
        return []
    run = receipt.parent.parent
    trace = run / episode["trace"]
    attempt = trace.parent.parent
    stats = read(attempt / "vanilla-stats.json")["stats"]
    commands = {json.loads(line)["command"] for line in (attempt / "administrator-commands.jsonl").read_text().splitlines()}
    armored = all(any(command.endswith(" with " + item) for command in commands) for item in IRON)
    if not armored:
        return []  # The legacy suite did not label any unarmored demonstration.
    hunted = set(episode.get("requested_types") or []) & MEAT.keys()
    objective = "hunt_animal" if hunted else "survive"
    picked = stats.get("minecraft:picked_up", {})
    food = sum(picked.get("minecraft:" + name, 0) for animal in hunted for name in MEAT[animal])
    hunted_kill = episode.get("target_kills", 0) > 0 and any(
        stats.get("minecraft:killed", {}).get("minecraft:" + animal, 0) for animal in hunted)
    handoff = episode.get("handoff") or {}
    duration = episode["ticks"] + handoff.get("ticks", 0)
    survived = not episode["dead"] and (duration >= 600 or handoff.get("elapsed_ms", 0) >= 30000)
    success = survived and (not hunted or (food > 0 and hunted_kill))
    candidates = {}
    for line in trace.open():
        step = json.loads(line)
        if step["forced"]:
            continue
        action = step["action"]
        if action == "<nop>":
            continue
        if action == "<交回>":
            if (episode["dead"] or (hunted and handoff.get("unfinished") and not food)):
                group = "discourage_handoff"
            elif success and not hunted:
                group = "survived_handoff"
            else:
                # Legacy receipts do not say when food entered the inventory.
                continue
        elif action.startswith(("<攻击", "<射")):
            if not (success or (hunted_kill if hunted else episode["kills"] > 0)):
                continue
            if action.startswith("<攻击") and step.get("dispatch") != "attack_sent":
                continue
            if hunted and not any(m.get("requested") and m["slot"] == int(action[-3:-1])
                                  for m in step["observation"]["nearby_entities"]):
                continue
            group = "hunt_attack" if hunted else "combat_attack"
        elif success and (not hunted or not step["observation"].get("requested_remaining") == 0):
            if step.get("placed"):
                group = "place"
            elif action in ("<吃>", "<举盾>", "<收盾>"):
                group = "use"
            elif action.startswith(("<向", "<跳", "<挖")):
                group = "move_or_dig"
            else:
                continue
        else:
            continue
        # Keep a small, reproducible, diverse set per encounter. Avoid making
        # stationary post-fight trajectories dominate the imitation objective.
        item = dict(source=run.name, episode=receipt.parent.name, site=episode["site"],
                    split=split_site(episode["site"]), tick=step["tick"], group=group,
                    action=action, history=step["history"],
                    observation=map_observation(step["observation"], objective, armored))
        candidates.setdefault(group, []).append(item)
    rng = random.Random(run.name + "/" + receipt.parent.name)
    for entries in candidates.values():
        rng.shuffle(entries)
    chosen = []
    while any(candidates.values()) and len(chosen) < per_episode:
        for group in sorted(candidates):
            if candidates[group] and len(chosen) < per_episode:
                chosen.append(candidates[group].pop())
    return chosen


def prepare(output, sources, per_episode=16):
    output.mkdir(exist_ok=True, parents=True)
    counts = Counter()
    sites = {}
    episodes = Counter()
    missing_evidence = []
    samples = output / "actor-examples.jsonl.gz"
    temp = samples.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        for source in sources:
            for receipt in sorted(source.glob("train-*/receipt.json")):
                trace = source / read(receipt)['trace']
                if not (trace.parent.parent / 'vanilla-stats.json').exists():
                    missing_evidence.append(str(receipt))
                    continue
                rows = demonstrations(receipt, per_episode)
                if rows:
                    episodes[source.name] += 1
                for row in rows:
                    counts[row["split"], row["group"]] += 1
                    sites[row["site"]] = row["split"]
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    if set(sites.values()) != {"train", "valid", "test"}:
        raise ValueError(f"Missing dataset partition: {sorted(set(sites.values()))}")
    temp.replace(samples)
    result = dict(protocol=PROTOCOL, sources=[str(s) for s in sources], per_episode=per_episode,
                  episodes=dict(episodes), missing_vanilla_stats=missing_evidence, sites=sites, groups={"/".join(k): n for k, n in counts.items()},
                  sha256=hashlib.sha256(samples.read_bytes()).hexdigest())
    (output / "actor-data.json").write_text(json.dumps(result, indent=2) + "\n")
    print("SFT examples", sum(counts.values()), "episodes", sum(episodes.values()), result["groups"], flush=True)


def merge_v2_demonstrations(paths, output):
    """Combine actually successful v2 demonstrations while retaining each source's geographic split."""
    from collections import defaultdict
    from .retrain_selection import write_once
    from .survival_food import PROTOCOL_V2
    from training.interrupt_metrics import atomic_json

    output.mkdir(parents=True, exist_ok=True)
    dst = output / 'actor-examples.jsonl.gz'
    rows, sources, identities, source_hashes = [], [], set(), set()
    totals = defaultdict(Counter)
    frame_groups = Counter()
    for path in paths:
        manifest_path = path.parent / 'actor-data.json'
        evidence = read(manifest_path)
        payload = path.read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        if evidence.get('protocol') != PROTOCOL_V2 or evidence.get('sha256') != sha or sha in source_hashes:
            raise ValueError(f'Duplicate or unverified v2 demonstration package at {path}')
        source_hashes.add(sha)
        folder = output / f"source-{len(sources):02d}"
        write_once(folder/"actor-data.json", manifest_path.read_bytes())
        write_once(folder/"actor-examples.jsonl.gz", payload)
        episodes = {}
        for ep in evidence['episodes']:
            site, part, objective = ep['site'], ep['split'], ep['objective']
            if not site.startswith('train_') or part != split_site(site) or ep['name'] in episodes:
                raise ValueError(f'Invalid demonstration episode or geographic partition at {ep["name"]}')
            if objective not in ('hunt_animal', 'kill_hostile'):
                raise ValueError(f'Unexpected demonstration objective at {ep["name"]}')
            gear = ('sword' if ep['loadout']['swords'] else 'empty') + ('_armored' if ep['loadout']['armored'] else '_unarmored')
            key = f'{objective}/{part}/{gear}'
            outcome = ep.get('outcome') or {}
            complete = bool(outcome.get('food_success') if objective == 'hunt_animal' else outcome.get('assigned_hostile_success'))
            eligible = complete and outcome.get('survived') and outcome.get('abandoned_target_loot_handoffs') == 0
            totals[key]['attempts'] += 1
            totals[key]['objective_completed'] += int(complete)
            totals[key]['survived_completed_without_abandonment'] += int(bool(eligible))
            episodes[ep['name']] = (ep, key, eligible)
        positives = set()
        discarded = 0
        accepted = 0
        for line in gzip.decompress(payload).splitlines():
            row = json.loads(line)
            ep, key, eligible = episodes[row['episode']]
            obs = row['observation'].get('survival_food', {})
            if (row['site'] != ep['site'] or row['split'] != ep['split']
                    or obs.get('objective') != ep['objective'] or not has_v2_loot_observation(row['observation'])):
                raise ValueError(f'Row differs from its real v2 observation or site, {path}/{row["episode"]}')
            if not eligible:
                discarded += 1
                continue
            identity = (row['source'], row['episode'], row['tick'])
            if identity in identities:
                raise ValueError(f'Duplicate demonstrated decision {identity}')
            identities.add(identity)
            rows.append(line)
            accepted += 1
            if ep['name'] not in positives:
                totals[key]['positive_episodes'] += 1
                positives.add(ep['name'])
            totals[key]['positive_frames'] += 1
            frame_groups[f'{row["split"]}/{row["group"]}'] += 1
        sources.append(dict(path=str(path), archived_directory=folder.name, sha256=sha, manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                            attempted=len(episodes), positive_episodes=len(positives), positive_frames=accepted,
                            discarded_unsuccessful_frames=discarded))
    tmp = dst.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(b'\n'.join(rows) + (b'\n' if rows else b''), mtime=0))
    tmp.replace(dst)
    fields = dict(protocol=PROTOCOL_V2, **version_fields(PROTOCOL_V2), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
                  sources=sources, groups=dict(sorted(frame_groups.items())),
                  by_objective_split_equipment={k:dict(v) for k,v in sorted(totals.items())},
                  usable_for_sft=all(any(k.startswith(p+'/') for k in frame_groups) for p in ('train','valid','test')))
    atomic_json(output/'actor-data.json', fields)
    return dst, fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--per-episode", type=int, default=16)
    args = parser.parse_args()
    prepare(args.output, args.sources, args.per_episode)
