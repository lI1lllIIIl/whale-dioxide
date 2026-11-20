"""Read-only live browser for Harness events and training episode snapshots."""
from __future__ import annotations

import argparse
import gzip
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

try:
    from .build import parse_episode, parse_events
    from .catalog import compare_evaluations, experiment_detail, experiment_summary, list_experiments
except ImportError:  # Direct script execution on the server.
    from build import parse_episode, parse_events
    from catalog import compare_evaluations, experiment_detail, experiment_summary, list_experiments

ROOT = Path(__file__).resolve().parent
_cache: dict[str, object] = {"key": None, "report": None}
_lock = Lock()


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _artifacts(run: Path) -> list[Path]:
    """Use known output layouts; never recurse through copied source or checkpoints."""
    patterns = (
        "workspace/runs/*/world-*/events.jsonl",
        "workspace/runs/*/world-*/partial-fragment.json",
        "workspace/runs/*/stage-*/world-*/events.jsonl",
        "workspace/runs/*/stage-*/world-*/partial-fragment.json",
        "workspace/runs/*/stage-*/group-*/episode.json",
        "workspace/runs/*/group-*/events.jsonl",
        "workspace/runs/*/group-*/partial*.json",
        "workspace/runs/*/group-*/episode*.json",
        "workspace/runs/*/group-*/parallel-*/partial.json",
        "workspace/runs/*/group-*/parallel-*/episode.json",
        "workspace/runs/*/group-*/worker-*/member-*/episode.json",
        "world-*/events.jsonl", "world-*/partial-fragment.json", "group-*/events.jsonl",
        "group-*/partial*.json", "group-*/episode*.json",
        "group-*/parallel-*/partial.json", "group-*/parallel-*/episode.json",
        "group-*/worker-*/member-*/episode.json",
    )
    return [path for pattern in patterns for path in run.glob(pattern)
            if path.is_file() and path.suffix in (".json", ".jsonl")]


def list_runs(runs: Path, explicit: Path | None = None,
              experiment: str | None = None) -> list[dict[str, object]]:
    if explicit is not None:
        return [{"id": str(explicit.resolve()), "label": explicit.parent.name,
                 "kind": "events" if explicit.name == "events.jsonl" else "episode",
                 "updated": explicit.stat().st_mtime}] if explicit.is_file() else []
    if not runs.is_dir():
        return []
    entries = []
    for run in runs.iterdir():
        if not run.is_dir():
            continue
        if experiment and run.name != experiment:
            continue
        files = _artifacts(run)
        for path in files:
            relative = str(path.relative_to(runs)).replace("\\", "/")
            entries.append({"id": relative, "label": relative,
                            "kind": "events" if path.name == "events.jsonl" else "episode",
                            "updated": path.stat().st_mtime})
        if not files:
            for manifest in run.glob("workspace/runs/*/manifest.json"):
                relative = str(manifest.relative_to(runs)).replace("\\", "/")
                entries.append({"id": relative, "label": relative,
                                "kind": "preparing", "updated": manifest.stat().st_mtime})
    return sorted(entries, key=lambda entry: float(entry["updated"]), reverse=True)


def _resolve(runs: Path, item_id: str, explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit if item_id in ("", str(explicit.resolve())) else None
    path = runs / item_id
    if not item_id or not _inside(runs, path) or not path.is_file():
        return None
    return path


def load_report(path: Path, runs: Path | None = None) -> dict[str, object]:
    stat = path.stat()
    experiment = None
    if runs is not None and _inside(runs, path):
        name = path.resolve().relative_to(runs.resolve()).parts[0]
        experiment = experiment_summary(runs / name)
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size,
           experiment["updated"] if experiment else None,
           experiment["status"] if experiment else None)
    with _lock:
        if _cache["key"] == key:
            return _cache["report"]  # type: ignore[return-value]
        if path.name == "events.jsonl":
            report = parse_events(path)
            report["kind"] = "events"
        elif path.name == "manifest.json":
            manifest = json.loads(path.read_text(encoding="utf-8"))
            report = {"source": str(path), "kind": "preparing", "status": manifest.get("status", "preparing"),
                      "event_counts": {}, "summary": {"turns": 0}, "turns": [], "orphan_game_results": []}
        else:
            report = parse_episode(path)
        if experiment:
            report["source"] = str(path.resolve().relative_to(runs.resolve())).replace("\\", "/")
            report["experiment"] = experiment["id"]
            report["run_status"] = experiment["status"]
            report["roles"] = experiment["roles"]
            report["run_error"] = experiment["error"]
        report["updated"] = stat.st_mtime
        _cache.update(key=key, report=report)
        return report


def live_snapshot(runs: Path, explicit: Path | None, experiment_id: str,
                  item_id: str, previous_version: str = "",
                  follow_latest: bool = False, compare_id: str = "") -> dict[str, object]:
    experiments = list_experiments(runs)
    if follow_latest or not any(entry["id"] == experiment_id for entry in experiments):
        experiment_id = str(experiments[0]["id"]) if experiments else ""
        item_id = ""
    entries = list_runs(runs, explicit, experiment_id)
    if follow_latest or not any(entry["id"] == item_id for entry in entries):
        item_id = str(entries[0]["id"]) if entries else ""
    experiment = next((entry for entry in experiments if entry["id"] == experiment_id), None)
    item = next((entry for entry in entries if entry["id"] == item_id), None)
    version = json.dumps([experiment_id, item_id, item["updated"] if item else None,
                          experiment["updated"] if experiment else None, compare_id,
                          experiments[0]["id"] if experiments else None], separators=(",", ":"))
    if version == previous_version:
        return {"changed": False, "version": version}
    overview = experiment_detail(runs, experiment_id) if experiment_id else None
    path = _resolve(runs, item_id, explicit) if item_id else None
    report = load_report(path, runs if explicit is None else None) if path else None
    comparison = compare_evaluations(runs, experiment_id, compare_id) if compare_id else None
    return {"changed": True, "version": version, "experiments": experiments,
            "experiment_id": experiment_id, "runs": entries, "item_id": item_id,
            "overview": overview, "report": report, "comparison": comparison}


def make_handler(runs: Path, log: Path | None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, status: int, payload: bytes, kind: str = "application/json; charset=utf-8") -> None:
            compressed = len(payload) > 1024 and "gzip" in self.headers.get("Accept-Encoding", "").lower()
            if compressed:
                payload = gzip.compress(payload, compresslevel=5)
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Vary", "Accept-Encoding")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/api/live":
                query = parse_qs(url.query)
                param = lambda name: query.get(name, [""])[0]
                try:
                    snapshot = live_snapshot(runs, log, param("experiment"), param("id"),
                                             param("version"), param("follow") == "1", param("compare"))
                    self._send(200, json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode())
                except (OSError, ValueError, KeyError) as exc:
                    self._send(503, json.dumps({"error": "snapshot_unavailable", "message": str(exc)}).encode())
                return
            if url.path in ("/", "/index.html"):
                self._send(200, (ROOT / "live.html").read_bytes(), "text/html; charset=utf-8")
                return
            if url.path == "/api/runs":
                experiment = parse_qs(url.query).get("experiment", [None])[0]
                self._send(200, json.dumps({"runs": list_runs(runs, log, experiment)}, ensure_ascii=False).encode())
                return
            if url.path == "/api/experiments":
                self._send(200, json.dumps({"experiments": list_experiments(runs)}, ensure_ascii=False).encode())
                return
            if url.path == "/api/overview":
                experiment_id = parse_qs(url.query).get("id", [""])[0]
                overview = experiment_detail(runs, experiment_id)
                if overview is None:
                    self._send(404, b'{"error":"experiment_not_found"}')
                else:
                    self._send(200, json.dumps(overview, ensure_ascii=False, separators=(",", ":")).encode())
                return
            if url.path == "/api/compare":
                query = parse_qs(url.query)
                comparison = compare_evaluations(runs, query.get("left", [""])[0],
                                                 query.get("right", [""])[0])
                if comparison is None:
                    self._send(404, b'{"error":"experiment_not_found"}')
                else:
                    self._send(200, json.dumps(comparison, ensure_ascii=False).encode())
                return
            if url.path in ("/api/report", "/api/state"):
                item_id = parse_qs(url.query).get("id", [""])[0]
                if not item_id:
                    entries = list_runs(runs, log)
                    item_id = str(entries[0]["id"]) if entries else ""
                path = _resolve(runs, item_id, log)
                if path is None:
                    self._send(404, b'{"error":"run_not_found"}')
                    return
                try:
                    body = json.dumps(load_report(path, runs if log is None else None), ensure_ascii=False,
                                      separators=(",", ":")).encode()
                except (OSError, ValueError, KeyError) as exc:
                    self._send(503, json.dumps({"error": "report_unavailable", "message": str(exc)}).encode())
                    return
                self._send(200, body)
                return
            self._send(404, b'{"error":"not_found"}')

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--log", type=Path, help="Pin one events.jsonl or episode.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18766)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.runs, args.log))
    print(f"Live viewer: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
