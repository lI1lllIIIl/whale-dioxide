"""Build a self-contained, read-only rollout report from aimc Harness JSONL logs."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent


def _point(value: Any) -> dict[str, float] | None:
    if isinstance(value, Mapping):
        values = [value.get(axis) for axis in ("x", "y", "z")]
    elif isinstance(value, (list, tuple)) and len(value) >= 3:
        values = list(value[:3])
    else:
        return None
    if any(type(item) not in (int, float) for item in values):
        return None
    return dict(zip(("x", "y", "z"), (float(item) for item in values)))


def _observation(messages: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not isinstance(messages, list):
        return None, None
    for message in reversed(messages):
        if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
            continue
        try:
            value = json.loads(message["content"])
        except ValueError:
            continue
        if not isinstance(value, Mapping) or value.get("kind") != "observation":
            continue
        state = value.get("state")
        if isinstance(state, Mapping):
            return dict(state), dict(value.get("global_progress") or {})
    return None, None


def _state_summary(state: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not state:
        return None
    pos = _point(state.get("position")) or _point(state.get("pos"))
    inventory = state.get("inventory")
    return {
        "position": pos,
        "dimension": state.get("dimension"),
        "health": state.get("health"),
        "food": state.get("food"),
        "oxygen": state.get("oxygen"),
        "on_fire": state.get("on_fire"),
        "in_water": state.get("in_water"),
        "in_lava": state.get("in_lava"),
        "submerged": state.get("submerged"),
        "time_of_day": state.get("time_of_day"),
        "held_item": state.get("held_item"),
        "nearby_entities": state.get("nearby_entities"),
        "local_map": state.get("local_map"),
        "inventory": inventory if isinstance(inventory, Mapping) else {},
    }


def _arguments(value: Any) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return None, str(value)
    return (dict(parsed), None) if isinstance(parsed, Mapping) else (None, str(value))


def _error(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    return {key: value.get(key) for key in ("code", "message", "details") if value.get(key) is not None}


def _messages(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [{key: item.get(key) for key in ("role", "name", "content", "tool_call_id", "tool_calls")
             if item.get(key) is not None} for item in value if isinstance(item, Mapping)]


def _turn(number: int) -> dict[str, Any]:
    return {"turn": number, "mode": None, "time": None, "state": None,
            "progress": None, "request": False, "response": False,
            "model_text": "", "calls": [], "output_errors": [],
            "generation": None, "transition": None, "messages": [], "local_messages": [],
            "reward": None, "task_id": None}


def parse_events(path: Path) -> dict[str, Any]:
    """Normalize observed world state, decisions, results, and incomplete turns."""
    turns: dict[int, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    call_index: dict[str, dict[str, Any]] = {}
    pending_game: dict[str, dict[str, Any]] = {}
    orphan_game: list[dict[str, Any]] = []
    started: dict[str, Any] | None = None
    finished: dict[str, Any] | None = None
    boundaries: list[dict[str, Any]] = []
    active_turn: int | None = None

    def get_turn(number: Any) -> dict[str, Any] | None:
        if type(number) is not int or number < 0:
            return None
        return turns.setdefault(number, _turn(number))

    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError as exc:
                if not line.endswith("\n"):
                    break  # A running writer may not have completed its final line.
                raise ValueError(f"Invalid JSON on line {line_number}") from exc
            if not isinstance(event, Mapping) or not isinstance(event.get("data"), Mapping):
                raise ValueError(f"Invalid event on line {line_number}")
            kind, data = event.get("type"), event["data"]
            counts[str(kind)] += 1
            if kind == "natural_world_started":
                started = {"state": _state_summary(data.get("initial_observation")),
                           "level": data.get("level")}
                continue
            if kind == "natural_world_finished":
                finished = {"game_seconds": data.get("game_seconds"),
                            "optimizer_pause_seconds": data.get("optimizer_pause_seconds"),
                            "progress": data.get("progress")}
                continue
            if kind == "training_fragment_boundary":
                boundaries.append({key: data.get(key) for key in
                                   ("index", "mode", "task_id", "reason", "terminal", "decisions", "policy_version")})
                continue
            if kind == "game_tool_result":
                call_id = data.get("call_id")
                outcome = {"tool": data.get("tool"), "status": data.get("status"),
                           "elapsed_ms": data.get("elapsed_ms"), "error": _error(data.get("error")),
                           "data": data.get("data")}
                if isinstance(call_id, str) and call_id in call_index:
                    call_index[call_id]["game_result"] = outcome
                elif isinstance(call_id, str):
                    pending_game[call_id] = outcome
                else:
                    orphan_game.append(outcome)
                continue
            if kind == "harness_model_request_local":
                turn = get_turn(data.get("turn"))
                if turn is not None:
                    turn["local_messages"] = _messages(data.get("messages"))
                    local_state, _ = _observation(data.get("messages"))
                    if isinstance(local_state, Mapping):
                        logical_task = local_state.get("logical_task")
                        if isinstance(logical_task, Mapping):
                            turn["task_id"] = logical_task.get("task_id")
                continue
            if kind == "generation":
                turn = get_turn(active_turn)
                sample = data.get("sample")
                if turn is not None and isinstance(sample, Mapping):
                    turn["generation"] = {
                        key: sample.get(key) for key in
                        ("backend", "finish_reason", "generation_seconds", "inference_seconds",
                         "first_token_seconds", "policy_version", "parse_error")}
                    turn["generation"]["prompt_tokens"] = len(sample.get("prompt_ids") or [])
                    turn["generation"]["completion_tokens"] = len(sample.get("completion_ids") or [])
                    turn["generation"]["eligible_for_update"] = data.get("eligible_for_update")
                    turn["task_id"] = data.get("task_id") or turn["task_id"]
                continue
            turn = get_turn(data.get("turn"))
            if turn is None:
                continue
            turn["mode"] = data.get("mode") or turn["mode"]
            turn["time"] = turn["time"] or event.get("time")
            if kind == "harness_model_request":
                active_turn = turn["turn"]
                turn["request"] = True
                turn["messages"] = _messages(data.get("messages"))
                state, progress = _observation(data.get("messages"))
                turn["state"] = _state_summary(state)
                turn["progress"] = progress
                if isinstance(state, Mapping):
                    logical_task = state.get("logical_task")
                    if isinstance(logical_task, Mapping):
                        turn["task_id"] = logical_task.get("task_id")
            elif kind == "harness_model_response":
                turn["response"] = True
                reply = data.get("reply") or {}
                message = reply.get("message") if isinstance(reply, Mapping) else None
                if not isinstance(message, Mapping):
                    continue
                turn["model_text"] = str(message.get("content") or "")
                for raw_call in message.get("tool_calls") or []:
                    if not isinstance(raw_call, Mapping):
                        continue
                    function = raw_call.get("function") or {}
                    if not isinstance(function, Mapping):
                        continue
                    args, raw_args = _arguments(function.get("arguments"))
                    call = {"id": raw_call.get("id"), "tool": function.get("name"),
                            "arguments": args, "raw_arguments": raw_args,
                            "target": _point((args or {}).get("position")) if data.get("coordinate_space") == "world" else None,
                            "status": None, "error": None, "game_result": None}
                    turn["calls"].append(call)
                    if isinstance(call["id"], str):
                        call_index[call["id"]] = call
                        if call["id"] in pending_game:
                            call["game_result"] = pending_game.pop(call["id"])
            elif kind == "harness_tool_result":
                result = data.get("result")
                if not isinstance(result, Mapping):
                    continue
                call = call_index.get(result.get("call_id"))
                if call is None:
                    call = {"id": result.get("call_id"), "tool": result.get("tool"),
                            "arguments": None, "raw_arguments": None, "target": None,
                            "status": None, "error": None, "game_result": None}
                    turn["calls"].append(call)
                call["status"] = result.get("status")
                call["error"] = _error(result.get("error"))
                value = result.get("data")
                if isinstance(value, Mapping):
                    call["data_keys"] = sorted(str(key) for key in value)
                call["data"] = value
            elif kind == "harness_model_output_error":
                error = data.get("error")
                turn["output_errors"].append(str(error))
            elif kind == "harness_transition":
                turn["transition"] = {"from": data.get("from"), "to": data.get("to"),
                                      "payload": data.get("payload"), "reason": data.get("reason")}

    orphan_game.extend(pending_game.values())
    ordered = [turns[key] for key in sorted(turns)]
    game_results = [call["game_result"] for turn in ordered for call in turn["calls"]
                    if call.get("game_result")]
    game_results.extend(orphan_game)
    return {
        "source": path.name,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "event_counts": dict(counts),
        "started": started, "finished": finished, "turns": ordered,
        "boundaries": boundaries,
        "orphan_game_results": orphan_game,
        "summary": {
            "turns": len(ordered), "requests": counts["harness_model_request"],
            "responses": counts["harness_model_response"],
            "tool_successes": sum(x.get("status") == "succeeded" for x in game_results),
            "tool_failures": sum(x.get("status") == "failed" for x in game_results),
            "unmatched_requests": sum(turn["request"] and not turn["response"] for turn in ordered),
            "error_codes": dict(Counter((x.get("error") or {}).get("code") or "unknown"
                                        for x in game_results if x.get("status") == "failed")),
        },
    }


def parse_episode(path: Path) -> dict[str, Any]:
    """Normalize a training episode or its atomic partial snapshot."""
    episode = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(episode, Mapping) and isinstance(episode.get("fragment"), Mapping):
        episode = {**episode["fragment"], "partial_reason": episode.get("reason")}
    if not isinstance(episode, Mapping) or not isinstance(episode.get("steps"), list):
        raise ValueError("Expected an episode object with steps")
    turns: list[dict[str, Any]] = []
    for index, step in enumerate(episode["steps"]):
        if not isinstance(step, Mapping):
            continue
        messages = _messages(step.get("messages"))
        sample = step.get("sample") or {}
        transition = step.get("transition") or {}
        if not isinstance(sample, Mapping):
            sample = {}
        if not isinstance(transition, Mapping):
            transition = {}
        state, progress = _observation(messages)
        if index == 0 and state is None:
            state = episode.get("initial_observation")
        turn = _turn(index)
        turn.update(mode=episode.get("role") or "training", request=True,
                    response=bool(sample.get("message")), messages=messages,
                    state=_state_summary(state), progress=progress,
                    reward=transition.get("reward"),
                    generation={key: sample.get(key) for key in
                                ("generation_seconds", "inference_seconds", "parse_error", "eos_reached")})
        turn["generation"]["prompt_tokens"] = len(sample.get("prompt_ids") or [])
        turn["generation"]["completion_tokens"] = len(sample.get("completion_ids") or [])
        response = sample.get("message") or {}
        if isinstance(response, Mapping):
            turn["model_text"] = str(response.get("content") or "")
            for raw_call in response.get("tool_calls") or []:
                if not isinstance(raw_call, Mapping):
                    continue
                function = raw_call.get("function") or {}
                if not isinstance(function, Mapping):
                    continue
                arguments, raw_arguments = _arguments(function.get("arguments"))
                call = {"id": raw_call.get("id"), "tool": function.get("name"),
                        "arguments": arguments, "raw_arguments": raw_arguments,
                        "target": _point((arguments or {}).get("position")),
                        "status": None, "error": None, "data": None, "game_result": None}
                result = transition.get("tool_result")
                if isinstance(result, Mapping):
                    call.update(status=result.get("status"), error=_error(result.get("error")),
                                data=result.get("data"))
                turn["calls"].append(call)
        turns.append(turn)
    # In some training formats, tool feedback is only present in the next prompt.
    by_id = {call["id"]: call for turn in turns for call in turn["calls"] if isinstance(call["id"], str)}
    for turn in turns:
        for message in turn["messages"]:
            call = by_id.get(message.get("tool_call_id"))
            if call is None or call["status"] is not None:
                continue
            try:
                result = json.loads(message.get("content") or "")
            except (TypeError, ValueError):
                continue
            if isinstance(result, Mapping):
                call.update(status=result.get("status"), error=_error(result.get("error")),
                            data=result.get("data"))
    calls = [call for turn in turns for call in turn["calls"]]
    errors = Counter((call.get("error") or {}).get("code") or "unknown" for call in calls
                     if call.get("status") == "failed")
    return {"source": str(path), "kind": "episode", "partial": path.name.startswith("partial"),
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "event_counts": {}, "started": {"state": _state_summary(episode.get("initial_observation")),
                                               "level": episode.get("task_id")},
            "finished": {"reward": episode.get("reward"), "success": episode.get("success"),
                         "reason": episode.get("reason")} if episode.get("terminated") or episode.get("truncated") else None,
            "turns": turns, "orphan_game_results": [],
            "summary": {"turns": len(turns), "requests": len(turns),
                        "responses": sum(turn["response"] for turn in turns),
                        "tool_successes": sum(call.get("status") == "succeeded" for call in calls),
                        "tool_failures": sum(call.get("status") == "failed" for call in calls),
                        "unmatched_requests": sum(not turn["response"] for turn in turns),
                        "error_codes": dict(errors), "reward": episode.get("reward"),
                        "success": episode.get("success"), "task_id": episode.get("task_id"),
                        "partial_reason": episode.get("partial_reason")}}


def build_report(source: Path, output: Path) -> dict[str, Any]:
    report = parse_events(source) if source.name == "events.jsonl" else parse_episode(source)
    payload = json.dumps(report, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (HERE / "viewer.html").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__ROLLOUT_DATA__", payload), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Harness events.jsonl or training episode/partial JSON")
    parser.add_argument("--output", type=Path, help="Standalone HTML output")
    args = parser.parse_args()
    output = args.output or HERE / "output" / (args.source.parent.name + ".html")
    report = build_report(args.source, output)
    print(json.dumps({"output": str(output.resolve()), "summary": report["summary"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
