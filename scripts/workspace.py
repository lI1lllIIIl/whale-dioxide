#!/usr/bin/env python3
"""Inspect, snapshot and transfer the workspace without running an experiment."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from datetime import datetime, timezone
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("configs", "docs", "notebooks", "scripts", "templates", "src", "tests", "plans", "legacy", "environments", "training", "harness", "stage1")
LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}\Z")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_files():
    files = [ROOT / name for name in ("README.md", ".gitignore", "sources.json", "package.json", "package-lock.json", "tsconfig.json")]
    for name in SOURCE_DIRS:
        files.extend(
            path for path in (ROOT / name).rglob("*")
            if path.is_file() and not path.is_symlink()
            and "__pycache__" not in path.parts
            and ".ipynb_checkpoints" not in path.parts
            and path.suffix not in (".pyc", ".pyo")
        )
    files.extend(ROOT / name / ".gitkeep" for name in ("external", "models", "data", "runs"))
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_config(config, source_ids, path):
    require(config["schema_version"] == 2, "Expected text/function-call experiment schema v2")
    require(LABEL.fullmatch(config["experiment_id"]), "Invalid experiment_id")
    require(config["status"] == "planned", "Source configs must remain planned designs")
    require("mineflayer" in source_ids, "Missing Mineflayer source provenance")
    result = subprocess.run(["node", str(ROOT / "src/cli.ts"), "validate", "--config", str(path)],
                            cwd=ROOT, capture_output=True, text=True)
    require(result.returncode == 0, result.stderr.strip() or "Configuration validation failed")
    return 1  # The first runtime deliberately executes one episode per prepared record.


def check_workspace():
    sources = read_json(ROOT / "sources.json")
    require(sources["schema_version"] == 2, "Unsupported source schema")
    ids = {item["id"] for item in sources["upstreams"]}
    require(len(ids) == len(sources["upstreams"]), "Duplicate source IDs")
    for item in sources["upstreams"]:
        require(re.fullmatch(r"[0-9a-f]{40}", item["code_revision"]), "Missing full upstream commit")
    package = read_json(ROOT / "package.json")
    lock = read_json(ROOT / "package-lock.json")
    require(lock["packages"][""]["dependencies"] == package["dependencies"], "Dependency lock is out of date")
    require(lock["packages"][""]["devDependencies"] == package["devDependencies"], "Development dependency lock is out of date")
    for item in sources["upstreams"]:
        require(package["dependencies"][item["package"]] == item["package_version"], "Source catalogue/package version mismatch")
    files = source_files()
    for path in files:
        require(path.is_file(), f"Missing workspace file: {path}")
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        elif path.suffix == ".ipynb":
            notebook = read_json(path)
            require(notebook["nbformat"] == 4, "Expected notebook format 4")
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    require(not cell["outputs"] and cell["execution_count"] is None,
                            "Portable notebooks must have no saved executions")
                    ast.parse("".join(cell["source"]), filename=str(path))
    configs = sorted((ROOT / "configs").glob("*.json"))
    require(bool(configs), "No experiment configs found")
    for path in configs:
        count = validate_config(read_json(path), ids, path)
        print(f"OK {path.relative_to(ROOT)}: {count} planned evaluation episodes")
    for path in sorted(path for path in (ROOT / 'configs/rl').glob('*.json') if path.name.startswith(('train-', 'eval-'))):
        result = subprocess.run(['python3', '-m', 'training.cli', 'validate', '--config', str(path)],
                                cwd=ROOT, capture_output=True, text=True)
        require(result.returncode == 0, result.stderr.strip() or 'RL configuration validation failed')
        print(f"OK {path.relative_to(ROOT)}: offline RL configuration")
    for path in sorted((ROOT / 'configs/harness').glob('*.json')):
        kind = read_json(path).get('modes')
        module = 'harness.cli' if kind is not None else 'harness.trained'
        result = subprocess.run(['python3', '-m', module, 'validate', '--config', str(path)],
                                cwd=ROOT, capture_output=True, text=True)
        require(result.returncode == 0, result.stderr.strip() or 'Harness configuration validation failed')
        print(f"OK {path.relative_to(ROOT)}: offline harness configuration")
    syntax = subprocess.run(["node", str(ROOT / "scripts/check.mjs")], cwd=ROOT, capture_output=True, text=True)
    require(syntax.returncode == 0, syntax.stderr.strip() or "Native TypeScript syntax check failed")
    print(f"OK {len(files)} source files and native TypeScript syntax; no live game validation performed")
    return sources, files


def archive_sources(destination, files):
    hashes = {}
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            content = path.read_bytes()
            archive.writestr("aimc/" + relative, content)
            hashes[relative] = hashlib.sha256(content).hexdigest()
    return hashes


def prepare_run(args, sources, files):
    path = args.config if args.config.is_absolute() else ROOT / args.config
    config = read_json(path)
    count = validate_config(config, {item["id"] for item in sources["upstreams"]}, path)
    now = datetime.now(timezone.utc)
    label = args.label or f"{now:%Y%m%dT%H%M%S%fZ}-{config['experiment_id']}"
    require(LABEL.fullmatch(label), "Invalid label: use 1-80 letters, digits, '.', '_' or '-'")
    run_root = args.runs_root if args.runs_root.is_absolute() else ROOT / args.runs_root
    destination = run_root / label
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "config.json", config)
    write_json(destination / "sources.json", sources)
    archive = destination / "workspace-source.zip"
    snapshot_hashes = archive_sources(archive, files)
    write_json(destination / "manifest.json", {
        "schema_version": 2,
        "run_id": label,
        "experiment_id": config["experiment_id"],
        "status": "planned",
        "record_created_at_utc": now.isoformat(),
        "started_at_utc": None,
        "finished_at_utc": None,
        "planned_evaluation_episodes": count,
        "config_sha256": sha256(destination / "config.json"),
        "sources_sha256": sha256(destination / "sources.json"),
        "workspace_snapshot": {
            "archive": archive.name,
            "archive_sha256": sha256(archive),
            "files_sha256": snapshot_hashes,
        },
        "runtime": None,
        "model_service": None,
        "result": None,
    })
    shutil.copyfile(ROOT / "templates/run-report.md", destination / "report.md")
    shutil.copyfile(ROOT / "templates/episodes.csv", destination / "episodes.csv")
    (destination / "logs").mkdir()
    print(f"Prepared {destination}; status=planned, experiment has not started")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Check source files and experimental designs only")
    prepare = commands.add_parser("prepare-run", help="Create an empty, provenance-tracked run record")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--label")
    prepare.add_argument("--runs-root", type=Path, default=Path("runs"))
    bundle = commands.add_parser("bundle", help="Package source files, excluding assets and results")
    bundle.add_argument("--output", type=Path, default=Path("dist/aimc-workspace.zip"))
    args = parser.parse_args()
    try:
        sources, files = check_workspace()
        if args.command == "prepare-run":
            prepare_run(args, sources, files)
        elif args.command == "bundle":
            destination = args.output if args.output.is_absolute() else ROOT / args.output
            destination.parent.mkdir(parents=True, exist_ok=True)
            archive_sources(destination, files)
            print(f"Created {destination} (SHA-256 {sha256(destination)})")
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
