"""Read-only experiment index across SFT, PPO, and frozen game evaluation."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from typing import Any


@lru_cache(maxsize=512)
def _json_at(path: str, mtime_ns: int, size: int) -> Any:
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def read_json(path: Path) -> Any:
    try:
        stat = path.stat()
        return _json_at(str(path), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _manifest_path(run: Path) -> Path | None:
    paths = list(run.glob("workspace/runs/*/manifest.json"))
    if (run / "manifest.json").is_file():
        paths.append(run / "manifest.json")
    return max(paths, key=lambda path: path.stat().st_mtime) if paths else None


def _update_time(run: Path, manifest_path: Path | None) -> float:
    paths = [run]
    if manifest_path:
        paths.append(manifest_path)
    paths.extend(path for name in ("train.log", "phase.json", "exit-status.json")
                 if (path := run / name).exists())
    paths.extend(run.glob("group-*"))
    paths.extend(run.glob("workspace/runs/*/world-*/events.jsonl"))
    return max(path.stat().st_mtime for path in paths)


def _kind(run: Path, manifest: dict[str, Any]) -> str:
    if (run / "train.log").is_file() and (run / "selected-checkpoint.json").is_file():
        return "sft"
    if manifest.get("kind") == "frozen-survival-evaluation":
        return "evaluation"
    if manifest.get("stages") is not None:
        return "alternating"
    if manifest.get("groups") is not None or any(run.glob("group-*/update.json")):
        return "ppo"
    if any(run.glob("workspace/runs/*/world-*/events.jsonl")):
        return "evaluation"
    return "other"


def _roles(manifest: dict[str, Any], plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    roles: dict[str, dict[str, Any]] = {}
    policies = manifest.get("policies") or {}
    for role in ("thinking", "task", "interrupt"):
        policy = policies.get(role) or {}
        configured = (manifest.get("config") or {}).get(
            "policy" if role == "task" else role + "_policy") or {}
        if not isinstance(configured, dict):
            configured = {}
        adapter = policy.get("evaluated_adapter") or {}
        version = adapter.get("policy_version")
        if version is None:
            version = policy.get("policy_version")
        if policy or configured:
            roles[role] = {
                "model": policy.get("model") or configured.get("model"),
                "revision": policy.get("revision") or configured.get("revision"),
                "backend": policy.get("backend"),
                "policy_version": version,
                "adapter": adapter.get("path") or policy.get("adapter"),
                "adapter_sha256": adapter.get("sha256"),
                "max_context_tokens": policy.get("max_context_tokens") or configured.get("max_context_tokens"),
            }
    configured_roles = (manifest.get("config") or {}).get("roles") or {}
    for role, value in configured_roles.items():
        policy = value.get("policy") or {}
        if isinstance(policy, dict):
            roles.setdefault(role, {"model": policy.get("model"), "revision": policy.get("revision"),
                                    "adapter": value.get("checkpoint"),
                                    "max_context_tokens": policy.get("max_context_tokens")})
    if not roles and isinstance(plan.get("model"), str):
        roles["task"] = {"model": plan["model"], "adapter": None,
                         "max_context_tokens": None}
    return roles


def experiment_summary(run: Path) -> dict[str, Any]:
    manifest_path = _manifest_path(run)
    manifest = read_json(manifest_path) if manifest_path else {}
    manifest = manifest if isinstance(manifest, dict) else {}
    plan = read_json(run / "run-plan.json") or {}
    kind = _kind(run, manifest)
    status = manifest.get("status")
    exit_status = read_json(run / "exit-status.json") or {}
    if exit_status.get("status") == "failed":
        status = "failed"
    if not status:
        status = exit_status.get("status") or "unknown"
    roles = _roles(manifest, plan)
    if not roles:
        interface = read_json(run / "interface.json") or {}
        initial = read_json(run / "checkpoint-initial/checkpoint.json") or {}
        policy = interface.get("policy") or {}
        role = (initial.get("config") or {}).get("role")
        if role in ("thinking", "task", "interrupt") and isinstance(policy, dict):
            roles[role] = {"model": policy.get("model"), "revision": policy.get("revision"),
                           "adapter": "checkpoint-initial", "policy_version": initial.get("policy_version"),
                           "max_context_tokens": policy.get("max_context_tokens")}
    return {"id": run.name, "kind": kind, "status": status,
            "updated": _update_time(run, manifest_path),
            "roles": roles,
            "manifest": str(manifest_path.relative_to(run)).replace("\\", "/") if manifest_path else None,
            "error": manifest.get("error") or exit_status.get("error"),
            "phase": (read_json(run / "phase.json") or {}).get("phase"),
            "started_at": manifest.get("started_at_utc") or (read_json(run / "started.json") or {}).get("started_at_utc")}


def list_experiments(runs: Path) -> list[dict[str, Any]]:
    if not runs.is_dir():
        return []
    entries = [experiment_summary(path) for path in runs.iterdir() if path.is_dir()]
    return sorted(entries, key=lambda entry: entry["updated"], reverse=True)


def _sft_metrics(run: Path) -> dict[str, Any]:
    train, validation = [], []
    try:
        with (run / "train.log").open(encoding="utf-8", errors="replace") as source:
            for line in source:
                if not line.startswith("{"):
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("stage") == "eval_loss":
                    validation.append({"step": event.get("step"), "value": event.get("eval_loss"),
                                       "by_family": {key: value.get("eval_loss") for key, value in
                                                     (event.get("by_family") or {}).items()}})
                elif "step" in event and "loss" in event:
                    train.append({"step": event["step"], "value": event["loss"],
                                  "gradient_norm": event.get("gradient_norm"),
                                  "seconds": event.get("seconds")})
    except OSError:
        pass
    selected = read_json(run / "selected-checkpoint.json") or {}
    return {"train_loss": train, "eval_loss": validation, "selected_checkpoint": selected.get("selected")}


def _ppo_metrics(run: Path) -> dict[str, Any]:
    groups = []
    for directory in sorted(run.glob("group-*")):
        update = read_json(directory / "update.json") or {}
        result = read_json(directory / "result.json") or {}
        if not update and not result:
            continue
        episodes = list(directory.glob("episode*.json"))
        episodes += list(directory.glob("worker-*/member-*/episode.json"))
        episodes += list(directory.glob("parallel-*/episode.json"))
        rewards, successes = [], 0
        for path in episodes:
            item = read_json(path) or {}
            if isinstance(item.get("reward"), (int, float)):
                rewards.append(item["reward"])
            successes += bool(item.get("success"))
        updates = update.get("updates") or result.get("updates") or []
        last = updates[-1] if updates else {}
        groups.append({"group": directory.name, "rewards": rewards,
                       "successes": successes, "episodes": len(episodes),
                       "actor_loss": last.get("actor_loss"), "value_loss": last.get("value_loss"),
                       "approx_kl": last.get("approx_kl"), "clip_fraction": last.get("clip_fraction"),
                       "optimizer_steps": update.get("optimizer_steps") or result.get("optimizer_steps"),
                       "checkpoint_status": result.get("checkpoint_status")})
    return {"groups": groups, "reward_total": sum(sum(group["rewards"]) for group in groups),
            "success_total": sum(group["successes"] for group in groups),
            "episode_total": sum(group["episodes"] for group in groups)}


def experiment_detail(runs: Path, experiment_id: str) -> dict[str, Any] | None:
    run = runs / experiment_id
    try:
        run.resolve().relative_to(runs.resolve())
    except ValueError:
        return None
    if not run.is_dir() or run.name != experiment_id:
        return None
    summary = experiment_summary(run)
    manifest_path = _manifest_path(run)
    manifest = read_json(manifest_path) if manifest_path else {}
    manifest = manifest if isinstance(manifest, dict) else {}
    detail = {**summary, "inference_events": (manifest.get("inference_events") or [])[-8:],
              "evaluation": manifest.get("summary"),
              "worlds": [{key: world.get(key) for key in ("status", "world_seed", "success", "ending", "metrics")}
                         for world in manifest.get("episodes") or []],
              "stages": [{key: stage.get(key) for key in ("role", "round", "status", "summary", "output",
                                                             "initial_checkpoint", "frozen_checkpoints")}
                         for stage in manifest.get("stages") or []]}
    if summary["kind"] == "sft":
        detail["metrics"] = _sft_metrics(run)
    elif summary["kind"] == "ppo":
        detail["metrics"] = _ppo_metrics(run)
    else:
        detail["metrics"] = {}
    return detail


def compare_evaluations(runs: Path, left_id: str, right_id: str) -> dict[str, Any] | None:
    left = experiment_detail(runs, left_id)
    right = experiment_detail(runs, right_id)
    if left is None or right is None:
        return None
    result: dict[str, Any] = {"left": left_id, "right": right_id, "comparable": False,
                              "reasons": [], "delta": {}}
    if left["kind"] != "evaluation" or right["kind"] != "evaluation":
        result["reasons"].append("仅支持比较冻结评测")
        return result

    def profile(experiment_id: str) -> dict[str, Any]:
        run = runs / experiment_id
        path = _manifest_path(run)
        manifest = read_json(path) if path else {}
        config = (manifest or {}).get("config") or {}
        inference = config.get("inference") or {}
        return {"world_seeds": config.get("world_seeds"),
                "episode_seconds": config.get("episode_seconds"),
                "max_turns": config.get("max_turns"),
                "goal": config.get("goal"),
                "local_map": config.get("local_map"),
                "max_context_tokens": inference.get("max_context_tokens")}

    lprofile, rprofile = profile(left_id), profile(right_id)
    if not lprofile["world_seeds"] or not rprofile["world_seeds"]:
        result["reasons"].append("缺少世界种子，无法做公平比较")
    for key in lprofile:
        if lprofile[key] != rprofile[key]:
            result["reasons"].append(key + " 配置不同")
    if left["status"] != "completed" or right["status"] != "completed":
        result["reasons"].append("两次评测均完成后才能比较结果")
    if not left.get("evaluation") or not right.get("evaluation"):
        result["reasons"].append("缺少评测汇总")
    if result["reasons"]:
        return result
    result["comparable"] = True
    for key in ("reward", "deaths", "successes", "game_seconds"):
        a = (left.get("evaluation") or {}).get(key)
        b = (right.get("evaluation") or {}).get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            result["delta"][key] = b - a
    return result
