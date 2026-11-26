"""Train a fresh four-layer Interrupt adapter and evaluate checkpoints in the live game."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import statistics

import torch

from scripts.server_control import server_lock
from training.interrupt_metrics import atomic_json
from .action_scope import allows_label,stamp,stored_scope
from .training_reward import reward_fields, stamp_variant, stored_variant
from .flat_long import restore_policy
from .natural_train import collect_cases, rollout_for_update
from .policy import (COLLECTION_WIDTHS, HANDOFF_ACTIONS, NOGRAD_BATCH, PPO_BATCH_SIZE, PPO_KL_BETA,
                     PPO_MICROBATCH, ROOT, REV, TickPolicy, update)
from .replay_buffer import build_sil_samples, load_critic_window
from .retrain_data import has_v2_loot_observation, has_v4_melee_observation, read, version_fields
from .retrain_selection import V2_SCORE_FIELDS, V2_SELECTION_SCHEMA, V3_SELECTION_SCHEMA, score
from .run import PORT, percent
from .survival_food import (FIXED_PROTOCOLS, LOOT_PROTOCOLS, OBJECTIVE_HOSTILE_REWARD, PROTOCOL, PROTOCOL_V2, PROTOCOL_V3,
                            PROTOCOL_V4, THREE_GEAR_PROTOCOLS, make_cases, protocol_decision_ticks, summarize_outcomes)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_scope(path):
    return stored_scope(torch.load(path,map_location="cpu",weights_only=True))


def checkpoint_variant(path):
    return stored_variant(torch.load(path, map_location="cpu", weights_only=True))


def save(policy, opt, where, version):
    tmp = where.with_suffix(".tmp")
    policy.save_checkpoint(tmp, opt, version)
    tmp.replace(where)


def load(path, *, protocol=PROTOCOL):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved.get("protocol") != protocol or any(saved.get(k) != v for k,v in reward_fields(protocol, stored_variant(saved)).items()) or saved.get("lora_layers") != 4
            or saved["actions"] != HANDOFF_ACTIONS or saved["contextual_value"]):
        raise ValueError(f"Expected a four-layer {protocol} checkpoint with matching observation and reward schemas")
    policy, optimizer = restore_policy(saved)
    return policy, optimizer, saved["version"]


def fresh(out, *, protocol=PROTOCOL):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "checkpoint.pt").exists():
        load(out / "checkpoint.pt", protocol=protocol)
        return
    policy = TickPolicy(HANDOFF_ACTIONS, contextual_value=False, lora_layers=4)
    policy.protocol = protocol
    policy.decision_ticks = protocol_decision_ticks(protocol)
    adapters = {name: value for name, value in policy.learned().items() if ".lora_" in name}
    assert len(adapters) == 8 and all(torch.count_nonzero(param) == 0 for name, param in adapters.items()
                                      if ".lora_B." in name)
    opt = torch.optim.AdamW(policy.learned().values(), lr=1e-5, weight_decay=0)
    save(policy, opt, out / "checkpoint.pt", 0)
    atomic_json(out / "initialization.json", dict(protocol=protocol, **version_fields(protocol), base_revision=REV, seed=19122,
                checkpoint_sha256=digest(out / "checkpoint.pt"), adapter_names=list(adapters),
                trainable={name: list(value.shape) for name, value in policy.learned().items()},
                historical_weights_loaded=False))


def encode_data(policy, path, *, protocol=PROTOCOL):
    partitions = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if protocol in LOOT_PROTOCOLS and not has_v2_loot_observation(row["observation"]):
                raise ValueError(f"Missing observed v2 dropped items or attributed pickups at {row['site']} tick {row['tick']}")
            if protocol == PROTOCOL_V4 and not has_v4_melee_observation(row["observation"]):
                raise ValueError(f"Missing observed v4 melee cooldown state at {row['site']} tick {row['tick']}")
            if protocol in THREE_GEAR_PROTOCOLS and row.get("protocol") != protocol:
                raise ValueError(f"{protocol} SFT requires the curated, equipment-filtered examples")
            scope=getattr(policy,"action_scope",None)
            if scope is not None and (stored_scope(row)!=scope or not allows_label(row['action'],row['observation'],scope)):
                raise ValueError("SFT row and actor action scope differ")
            ids, slots = policy.encode(row["observation"], row["history"])
            partitions[row["split"]].append((ids, slots, policy.actions.index(row["action"]), row["group"]))
    return partitions


def sft_loss(policy, sample):
    ids, slots, act, group = sample
    lp, _ = policy(*policy.inputs(ids, slots))
    if group == "discourage_handoff":
        return -torch.cat([lp[:act], lp[act + 1:]]).logsumexp(0), lp
    return -lp[act], lp


def handoff_label(sample, handoff_action):
    _, _, action, group = sample
    if group == "discourage_handoff":
        return "negative"
    return "positive" if action == handoff_action else "other"


def imitation_group(sample, handoff_action):
    if handoff_action is not None and handoff_label(sample, handoff_action) == "positive":
        return "positive_handoff"
    return sample[3]


def sft_losses_batch(policy, samples):
    items = [(ids, slots, None) for ids, slots, _, _ in samples]
    lps, _ = policy.forward_batch(*policy.batch_inputs(items))
    losses = []
    for row, (_, _, act, group) in enumerate(samples):
        lp = lps[row]
        if group == "discourage_handoff":
            losses.append(-torch.cat([lp[:act], lp[act + 1:]]).logsumexp(0))
        else:
            losses.append(-lp[act])
    return torch.stack(losses), lps


@torch.no_grad()
def evaluate_imitation(policy, rows, *, track_handoff=False):
    totals = defaultdict(list)
    correct = Counter()
    probes = defaultdict(lambda: dict(n=0, chosen=0, probability_sum=0.))
    selection_groups = defaultdict(list)
    handoff = policy.actions.index("<交回>") if track_handoff else None
    ordered = sorted(rows, key=lambda sample: len(sample[0]))
    for start in range(0, len(ordered), NOGRAD_BATCH):
        chunk = ordered[start:start + NOGRAD_BATCH]
        losses, lps = sft_losses_batch(policy, chunk)
        tops = lps.argmax(dim=-1).tolist()
        for row_idx, sample in enumerate(chunk):
            _, _, act, group = sample
            loss_val = losses[row_idx].item()
            totals[group].append(loss_val)
            top = tops[row_idx]
            chosen = top == act
            correct[group] += int(not chosen if group == "discourage_handoff" else chosen)
            if track_handoff:
                selection_groups[imitation_group(sample, handoff)].append(loss_val)
                probe = probes[handoff_label(sample, handoff)]
                probe["n"] += 1
                probe["chosen"] += int(top == handoff)
                probe["probability_sum"] += lps[row_idx, handoff].exp().item()
    result = dict(n=sum(map(len, totals.values())), group_mean_nll=statistics.mean(map(statistics.mean, totals.values())),
                  groups={k: dict(n=len(v), nll=statistics.mean(v), correct=correct[k]) for k, v in totals.items()})
    if track_handoff:
        result["selection_group_mean_nll"] = statistics.mean(map(statistics.mean, selection_groups.values()))
        result["selection_groups"] = {k:dict(n=len(v), nll=statistics.mean(v)) for k,v in selection_groups.items()}
        result["handoff"] = {k:dict(n=v["n"], chosen=v["chosen"], rate=v["chosen"]/v["n"],
                                    mean_probability=v["probability_sum"]/v["n"]) for k,v in probes.items()}
    return result


def sft(out, checkpoint, samples, batch_size, patience, *, refine=False, protocol=PROTOCOL):
    out.mkdir(parents=True, exist_ok=True)
    signature = dict(checkpoint=digest(checkpoint), examples=digest(samples), batch_size=batch_size, patience=patience)
    restricted=checkpoint_scope(checkpoint)
    signature.update(stamp(restricted))
    if protocol == PROTOCOL_V2:
        origin = read(checkpoint.parent / "migration.json")
        manifest = read(samples.parent / "actor-data.json")
        if (origin.get("migrated_sha256") != signature["checkpoint"] or manifest.get("protocol") != protocol
                or manifest.get("sha256") != signature["examples"] or refine):
            raise ValueError("V2 imitation needs the frozen migration and its real v2 demonstration manifest")
        signature.update(protocol=protocol, learning_rate=7e-5, **version_fields(protocol))
    if protocol in THREE_GEAR_PROTOCOLS:
        origin = read(checkpoint.parent / "initialization.json")
        manifest = read(samples.parent / "actor-data.json")
        if stored_scope(origin)!=restricted or stored_scope(manifest)!=restricted:
            raise ValueError("SFT data or initialization carries a different action scope")
        if (refine or origin.get("historical_weights_loaded") is not False or origin.get("protocol") != protocol
                or origin.get("checkpoint_sha256") != signature["checkpoint"] or manifest.get("protocol") != protocol
                or manifest.get("sha256") != signature["examples"]):
            raise ValueError(f"{protocol} imitation requires the sealed untrained actor and curated demonstration pack")
        signature.update(protocol=protocol, learning_rate=7e-5, handoff_weighting="positive_handoff_single_group",
                         selection_schema="one_vote_per_action_group_positive_handoff_pooled_v3",
                         manifest_sha256=digest(samples.parent / "actor-data.json"), **version_fields(protocol))
    if refine:
        origin = read(checkpoint.parent / "sft.json")
        if (origin.get("status") != "finished" or origin["config"].get("refine")
                or origin.get("selected_sha256") != signature["checkpoint"]):
            raise ValueError("Refinement requires the selected checkpoint of completed first-stage SFT")
        signature.update(refine=True, learning_rate=7e-5)
    report_path = out / "sft.json"
    report = read(report_path) if report_path.exists() else dict(config=signature, epochs=[], best_epoch=0)
    if report["config"] != signature:
        raise ValueError("SFT input changed since this run was initialized")
    if report.get("status") == "finished":
        return
    epoch = len(report["epochs"])
    source = out / f"epoch-{epoch}.pt" if epoch else checkpoint
    policy, opt, version = load(source, protocol=protocol)
    if not epoch:
        if refine:
            if version != 1:
                raise ValueError("Refinement requires first-stage SFT policy version 1")
            opt = torch.optim.AdamW(policy.learned().values(), lr=signature["learning_rate"], weight_decay=0)
        else:
            if version != 0:
                raise ValueError("SFT requires the freshly initialized policy")
            for group in opt.param_groups:
                group["lr"] = signature.get("learning_rate", 2e-4)
    parts = encode_data(policy, samples, protocol=protocol)
    training, valid = parts["train"], parts["valid"]
    track_handoff = protocol in THREE_GEAR_PROTOCOLS
    handoff_action = policy.actions.index("<交回>") if track_handoff else None
    nll_key = "selection_group_mean_nll" if track_handoff else "group_mean_nll"
    freq = Counter(imitation_group(row,handoff_action) for row in training)
    weights = {k: n**-0.5 for k,n in freq.items()}
    normalizer = statistics.mean(weights[imitation_group(row,handoff_action)] for row in training)
    if track_handoff:
        counts = Counter(handoff_label(row,handoff_action) for row in training)
        mass = Counter()
        for row in training:
            mass[handoff_label(row,handoff_action)] += weights[imitation_group(row,handoff_action)]
        report["training_handoff"] = {label:dict(n=n, share=n/len(training), weight_share=mass[label]/mass.total())
                                      for label,n in counts.items()}
    if "initial" not in report:
        report["initial"] = evaluate_imitation(policy, valid, track_handoff=track_handoff)
        report["best_nll"] = report["initial"][nll_key]
        # A fresh Adam optimizer is used for PPO, independent of imitation.
        if refine:
            shutil.copyfile(checkpoint, out / "best-0.tmp")
            (out / "best-0.tmp").replace(out / "best-0.pt")
        else:
            entry_opt = torch.optim.AdamW(policy.learned().values(), lr=1e-5, weight_decay=0)
            save(policy, entry_opt, out / "best-0.pt", 1)
        atomic_json(report_path, report)
    while epoch - report["best_epoch"] < patience:
        epoch += 1
        indices = list(range(len(training)))
        random.Random(19122 + epoch).shuffle(indices)
        for start in range(0, len(indices), batch_size):
            group = [training[index] for index in indices[start:start+batch_size]]
            opt.zero_grad(set_to_none=True)
            packed = sorted(group, key=lambda sample: len(sample[0]))
            for sub in range(0, len(packed), PPO_MICROBATCH):
                chunk = packed[sub:sub + PPO_MICROBATCH]
                losses, _ = sft_losses_batch(policy, chunk)
                w = torch.tensor(
                    [weights[imitation_group(row, handoff_action)] / (normalizer * len(group)) for row in chunk],
                    device=losses.device, dtype=torch.float32)
                (losses * w).sum().backward()
            torch.nn.utils.clip_grad_norm_(policy.learned().values(), 1., error_if_nonfinite=True)
            opt.step()
        metrics = evaluate_imitation(policy, valid, track_handoff=track_handoff)
        if metrics[nll_key] + .005 < report["best_nll"]:
            entry_opt = torch.optim.AdamW(policy.learned().values(), lr=1e-5, weight_decay=0)
            save(policy, entry_opt, out / f"best-{epoch}.pt", 1)
            report.update(best_epoch=epoch, best_nll=metrics[nll_key])
        save(policy, opt, out / f"epoch-{epoch}.pt", epoch)
        report["epochs"].append(dict(epoch=epoch, validation=metrics))
        atomic_json(report_path, report)
        print("SFT epoch", epoch, "validation", metrics[nll_key], "best epoch", report["best_epoch"], flush=True)
    del policy, opt
    torch.cuda.empty_cache()
    policy, _, _ = load(out / f"best-{report['best_epoch']}.pt", protocol=protocol)
    report.update(status="finished", stop_reason="validation_nll_plateau",
                  test=evaluate_imitation(policy, parts["test"], track_handoff=track_handoff), selected=f"best-{report['best_epoch']}.pt")
    target = out / "checkpoint.pt"
    tmp = target.with_suffix(".tmp")
    shutil.copyfile(out / report["selected"], tmp)
    tmp.replace(target)
    report["selected_sha256"] = digest(target)
    atomic_json(report_path, report)


def timing_report(directory, rows):
    latencies = []
    dispatched = sum(r["dispatched"] for r in rows)
    forced = sum(r["forced"] for r in rows)
    for row in rows:
        if row["ticks"]:
            with (directory / row["trace"]).open() as trace:
                for line in trace:
                    latency = json.loads(line)["latency"]
                    if latency is not None:
                        latencies.append(latency)
    if len(latencies) != dispatched or dispatched + forced != sum(r["ticks"] for r in rows):
        raise ValueError("The dispatched latency samples do not match the signed frame counts")
    return dict(dispatched=dispatched, forced=forced, forced_fraction=forced/(dispatched+forced) if dispatched+forced else None,
                p50_ms=statistics.median(latencies) if latencies else None,
                p95_ms=percent(latencies,.95), p99_ms=percent(latencies,.99), max_ms=max(latencies,default=None))


def collect(out, policy, sites, split, round_id, version, worlds, *, protocol=PROTOCOL, objective_hostile_reward=False):
    label = f"{split}-{round_id}"
    cases = make_cases(sites, split, round_id, protocol=protocol)
    if protocol == PROTOCOL_V2 and (len(cases) != 24 or sum(c["objective"] == "kill_hostile" for c in cases) != 8):
        raise ValueError("V2 requires the four original and two assigned-hostile encounters under each loadout")
    if protocol in THREE_GEAR_PROTOCOLS and Counter(c["objective"] for c in cases) != dict(survive=6, hunt_animal=6, kill_hostile=4):
        raise ValueError("Expected six survival, six food and four sword-only assigned-hostile encounters")
    restriction=stamp(getattr(policy,"action_scope",None))
    restriction.update(stamp_variant(getattr(policy, "reward_variant", None)))
    if objective_hostile_reward:
        restriction["objective_hostile_reward"] = objective_hostile_reward
    cases=[dict(case,**restriction) for case in cases] if restriction else cases
    rows = list(collect_cases(out, policy, cases, label, version, worlds))
    metrics = summarize_outcomes(rows)
    meta = dict(protocol=protocol, **version_fields(protocol)) if protocol in LOOT_PROTOCOLS else {}
    if protocol in LOOT_PROTOCOLS:
        meta.update(restriction)
        meta["worlds"] = worlds
        if split != "train":
            meta["timing"] = timing_report(out, rows)
    atomic_json(out / (label + ".json"), dict(cases=cases, metrics=metrics, **meta))
    return rows, metrics


def warm_collection(policy):
    for width in COLLECTION_WIDTHS:
        policy.warm(width)


def calibration_rounds(sites, *, protocol=PROTOCOL):
    from itertools import combinations
    from .retrain_data import split_site
    # Select sites before opening a rollout. Each critic partition needs both
    # objectives with real unarmored observations, including mixed encounters.
    rounds = [make_cases(sites, "train", index, protocol=protocol) for index in range(32)]
    required = {(partition, c["objective"]) for c in rounds[0] for partition in ("train", "valid", "test")}
    for left, right in combinations(range(len(rounds)), 2):
        pair = rounds[left] + rounds[right]
        covered = {(split_site(case["site"]), case["objective"]) for case in pair}
        if covered == required and len({case["site"] for case in pair}) >= 8:
            return (left, right)
    raise ValueError("Survey lacks two distinct training decks covering all critic partitions and objectives")


def collect_critic(out, checkpoint, sites_path, survey, worlds, *, protocol=PROTOCOL):
    out.mkdir(parents=True, exist_ok=True)
    link = out / "survey"
    if not link.exists():
        link.symlink_to(survey.resolve(), target_is_directory=True)
    if link.resolve() != survey.resolve():
        raise ValueError("Different terrain survey on resume")
    sites = read(sites_path)
    rounds = calibration_rounds(sites, protocol=protocol)
    config = dict(checkpoint=digest(checkpoint), sites=digest(sites_path), rounds=list(rounds),
                  objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD, **stamp(checkpoint_scope(checkpoint)))
    if protocol in LOOT_PROTOCOLS:
        config.update(protocol=protocol, **reward_fields(protocol, checkpoint_variant(checkpoint)))
    plan = out / "sampling-plan.json"
    if plan.exists() and read(plan) != config:
        raise ValueError("Critic sampling weights or sites changed on resume")
    atomic_json(plan, config)
    policy, _, version = load(checkpoint, protocol=protocol)
    warm_collection(policy)
    scores = {}
    with ExitStack() as stack:
        for offset in range(worlds):
            stack.enter_context(server_lock(lock_path=ROOT/f".runtime/interrupt-game-port-{PORT+offset}.lock"))
        for index in rounds:
            _, scores[index] = collect(out, policy, sites, "train", index, version, worlds,
                                       protocol=protocol, objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD)
            print("Critic calibration rollout", index, scores[index], flush=True)
    atomic_json(out / "collection.json", dict(config=config, metrics=scores))


def ppo(out, checkpoint, sites_path, survey, worlds, patience, every, *, protocol=PROTOCOL,
        epochs=None, lr=None, critic_window=None, sil_coef=None,
        gamma=1., gae_lambda=1., min_episode_decisions=1):
    saved_parent = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved_parent.get("objective_hostile_reward") != OBJECTIVE_HOSTILE_REWARD:
        raise ValueError("Refit the critic with the objective-specific hostile reward before PPO")
    if "critic_ridge" in saved_parent and saved_parent["critic_ridge"] is None:
        raise ValueError("Refusing PPO start from a degenerate constant critic (critic_ridge=None)")
    epochs = (2 if protocol == PROTOCOL_V4 else 1) if epochs is None else epochs
    lr = (2e-5 if protocol == PROTOCOL_V4 else None) if lr is None else lr
    critic_window = (4 if protocol == PROTOCOL_V4 else 1) if critic_window is None else critic_window
    sil_coef = (0.1 if protocol == PROTOCOL_V4 else 0.0) if sil_coef is None else sil_coef
    out.mkdir(parents=True, exist_ok=True)
    link = out / "survey"
    if not link.exists():
        link.symlink_to(survey.resolve(), target_is_directory=True)
    if link.resolve() != survey.resolve():
        raise ValueError("Different terrain survey on resume")
    sites = read(sites_path)
    signature = dict(parent=digest(checkpoint), sites=digest(sites_path), protocol=protocol,
                     patience=patience, eval_every=every, worlds=worlds, gamma=gamma, gae_lambda=gae_lambda,
                     objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD, minibatch_frames=PPO_BATCH_SIZE, kl_beta=PPO_KL_BETA)
    if min_episode_decisions != 1:
        signature["min_episode_decisions"] = min_episode_decisions
    if epochs != 1:
        signature["epochs"] = epochs
    if lr is not None:
        signature["learning_rate"] = lr
    if critic_window > 1:
        signature["critic_window"] = critic_window
    if sil_coef > 0:
        signature["sil_coef"] = sil_coef
    eval_worlds = worlds if protocol in LOOT_PROTOCOLS else 1
    signature.update(reward_fields(protocol, checkpoint_variant(checkpoint)), **stamp(checkpoint_scope(checkpoint)))
    if protocol in LOOT_PROTOCOLS:
        signature.update(validation_worlds=eval_worlds, test_worlds=eval_worlds,
                         selection_schema=V3_SELECTION_SCHEMA if protocol in THREE_GEAR_PROTOCOLS else V2_SELECTION_SCHEMA, score_fields=list(V2_SCORE_FIELDS))
    record = out / "study.json"
    state = read(record) if record.exists() else dict(config=signature, updates=[], evaluations=[], best_round=0)
    if state["config"] != signature:
        raise ValueError("PPO data or training settings differ on resume")
    if state.get("status") == "finished":
        return
    def path_at(index):
        return out / f"round-{index}/checkpoint.pt" if index else checkpoint
    round_id = len(state["updates"])
    policy, opt, version = load(path_at(round_id), protocol=protocol)
    if lr is not None:
        for group in opt.param_groups:
            group["lr"] = lr
    warm_collection(policy)
    with ExitStack() as stack:
        for offset in range(worlds):
            stack.enter_context(server_lock(lock_path=ROOT/f".runtime/interrupt-game-port-{PORT+offset}.lock"))
        while True:
            if round_id % every == 0 and not any(e["round"] == round_id for e in state["evaluations"]):
                _, metrics = collect(out, policy, sites, "validation", round_id, version, eval_worlds,
                                     protocol=protocol, objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD)
                if metrics["scheduled"] != metrics["accepted"]:
                    raise RuntimeError("Incomplete paired validation encounters; see validation receipts")
                rank = score(metrics)
                if not state["evaluations"] or rank > tuple(state["best_score"]):
                    state.update(best_round=round_id, best_score=rank)
                entry = dict(round=round_id, version=version, metrics=metrics, score=rank)
                if protocol in LOOT_PROTOCOLS:
                    entry["timing"] = read(out / f"validation-{round_id}.json")["timing"]
                state["evaluations"].append(entry)
                atomic_json(record, state)
                print("PPO validation", round_id, rank, "best round", state["best_round"], flush=True)
            if round_id - state["best_round"] >= patience * every:
                break
            round_id += 1
            rows, metrics = collect(out, policy, sites, "train", round_id, version, worlds,
                                    protocol=protocol, objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD)
            dest = out / f"round-{round_id}"
            dest.mkdir(exist_ok=True)
            rollouts = [rollout_for_update(out, policy, row) for row in rows if row["ticks"]]
            if not rollouts:
                raise RuntimeError("No accepted training encounter in this round")
            version += 1
            critic_past = load_critic_window(out, round_id, critic_window) if critic_window > 1 else None
            sil_samples, sil_summary = build_sil_samples(out, round_id) if sil_coef > 0 else (None, {})
            changed = update(policy, rollouts, dest, opt, version, gamma=gamma, gae_lambda=gae_lambda,
                             min_episode_decisions=min_episode_decisions, episode_balanced=True,
                             epochs=epochs, sil_samples=sil_samples, sil_coef=sil_coef, critic_replay=critic_past)
            if sil_summary:
                changed["sil_pool"] = sil_summary
            if protocol in LOOT_PROTOCOLS:
                changed.update(protocol=protocol, **reward_fields(protocol, getattr(policy,"reward_variant",None)), **stamp(getattr(policy,"action_scope",None)))
            if getattr(policy,"action_scope",None) is not None:
                dispatched=sum(r["dispatched"] for r in rows)
                forced=sum(r["forced"] for r in rows)
                if changed["samples"]!=dispatched or forced+dispatched!=sum(r["ticks"] for r in rows):
                    raise ValueError("PPO optimizer samples disagree with the signed game decisions")
                changed.update(dispatched=dispatched,forced_excluded=forced,adam_updates=changed["steps"])
            changed["sha256"] = digest(dest / "checkpoint.pt")
            atomic_json(dest / "update.json", changed)
            state["updates"].append(dict(round=round_id, version=version, samples=changed["samples"],
                                         steps=changed["steps"], sha256=changed["sha256"], training=metrics))
            atomic_json(record, state)
        # The independent cases are opened only after selecting weights with validation.
        del policy, opt
        torch.cuda.empty_cache()
        for index in dict.fromkeys([0, state["best_round"]]):
            policy, opt, version = load(path_at(index), protocol=protocol)
            warm_collection(policy)
            _, metrics = collect(out, policy, sites, "test", index, version, eval_worlds,
                                 protocol=protocol, objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD)
            if metrics["accepted"] != metrics["scheduled"]:
                raise RuntimeError("Incomplete independent encounters; see test receipts")
            state.setdefault("test", {})[str(index)] = metrics
            del policy, opt
            torch.cuda.empty_cache()
        selected = path_at(state["best_round"])
        state.update(status="finished", stop_reason="fixed_validation_no_improvement",
                     selected=str(selected.resolve()), selected_sha256=digest(selected))
        atomic_json(record, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fresh", "sft", "collect-critic", "ppo"):
        cmd = sub.add_parser(name)
        cmd.add_argument("out", type=Path)
        if name != "fresh":
            cmd.add_argument("checkpoint", type=Path)
        cmd.add_argument("--protocol", choices=FIXED_PROTOCOLS, default=PROTOCOL)
        if name == "sft":
            cmd.add_argument("samples", type=Path)
            cmd.add_argument("--refine", action="store_true", help="Continue from completed first-stage SFT with a new optimizer")
            cmd.add_argument("--batch-size", type=int, default=16)
            cmd.add_argument("--patience", type=int, default=3)
        if name in ("collect-critic", "ppo"):
            cmd.add_argument("sites", type=Path)
            cmd.add_argument("survey", type=Path)
            cmd.add_argument("--worlds", type=int, choices=range(1, 5), default=4)
        if name == "ppo":
            cmd.add_argument("--patience", type=int, default=4)
            cmd.add_argument("--eval-every", type=int, default=2)
            cmd.add_argument("--epochs", type=int, default=None)
            cmd.add_argument("--lr", type=float, default=None)
            cmd.add_argument("--critic-window", type=int, default=None)
            cmd.add_argument("--sil-coef", type=float, default=None)
            cmd.add_argument("--gamma", type=float, default=1.)
            cmd.add_argument("--gae-lambda", type=float, default=1.)
            cmd.add_argument("--min-episode-decisions", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(19122)
    if args.command == "fresh":
        fresh(args.out, protocol=args.protocol)
    elif args.command == "sft":
        sft(args.out, args.checkpoint, args.samples, args.batch_size, args.patience, refine=args.refine, protocol=args.protocol)
    elif args.command == "collect-critic":
        collect_critic(args.out, args.checkpoint, args.sites, args.survey, args.worlds, protocol=args.protocol)
    else:
        ppo(args.out, args.checkpoint, args.sites, args.survey, args.worlds, args.patience, args.eval_every,
            protocol=args.protocol, epochs=args.epochs, lr=args.lr,
            critic_window=args.critic_window, sil_coef=args.sil_coef, gamma=args.gamma,
            gae_lambda=args.gae_lambda, min_episode_decisions=args.min_episode_decisions)


if __name__ == "__main__":
    main()
