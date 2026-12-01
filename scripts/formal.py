"""Simple local entry point: check (default), run/resume, status. No implicit run."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.inference import experiment_lock, read_completed
from vggt_budget.planning import fingerprint, make_plan, read_json, validate_manifest, write_json
from vggt_budget.upstream_patch import prepare_upstream

FREEZE = ROOT/"results/preflight_20261129/freeze.json"
OUTPUT = ROOT/"outputs/formal_v1"


def frozen_source_hashes():
    paths = sorted((ROOT/"vggt_budget").glob("*.py")) + [ROOT/"scripts/formal.py", ROOT/"scripts/analyze_formal.py"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_text().encode()).hexdigest() for p in paths}


def check():
    freeze = read_json(FREEZE)
    if frozen_source_hashes() != freeze["source_hashes"]:
        raise ValueError("Code changed after freeze. Review the difference before starting/resuming.")
    config = read_json(ROOT/"configs/formal_v1.json")
    if fingerprint(config) != freeze["config_sha256"]:
        raise ValueError("Formal configuration changed after freeze")
    for name, expected in freeze["versions"].items():
        actual = importlib.import_module(name).__version__
        if actual != expected:
            raise ValueError(f"Dependency changed: {name} {actual} != {expected}")
    if prepare_upstream(ROOT/"external/RobustVGGT", apply=False) != freeze["upstream_patch"]:
        raise ValueError("Upstream patch changed")
    checkpoint = ROOT/"checkpoints/VGGT-1B/model.safetensors"
    if checkpoint.stat().st_size != freeze["checkpoint_bytes"]:
        raise ValueError("Checkpoint missing or changed size")
    plans = []
    for scene in freeze["evaluation_scenes"]:
        manifest = read_json(ROOT/"data/manifests"/f"{scene}.json")
        validate_manifest(manifest)
        plan = make_plan(manifest, config)
        if fingerprint(plan) != freeze["plan_sha256"][scene]:
            raise ValueError(f"Scene manifest or plan changed: {scene}")
        disk_plan = read_json(OUTPUT/"plans"/f"{scene}.json")
        if disk_plan != plan:
            raise ValueError(f"Saved plan changed: {scene}")
        for row in complete_records(OUTPUT/scene/"results.jsonl"):
            if row["status"] not in ("ok", "oom_under_declared_cap"):
                raise ValueError(f"An invalid result needs investigation: {scene}/{row['id']}")
        plans.append(plan)
    for path, size in freeze["data_file_bytes"].items():
        if (ROOT/path).stat().st_size != size:
            raise ValueError(f"Prepared data file size changed: {path}")
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != freeze["gpu"]:
        raise ValueError("The frozen local CUDA device is unavailable or changed")
    low, high = freeze["runtime"]["planning_range_seconds"]
    print(f"READY: {len(plans)} scenes, {sum(len(p['configurations']) for p in plans)} settings; estimated {low/60:.0f}-{high/60:.0f} minutes.")
    print("Check only: no model loaded and no held-out predictions generated.")
    return freeze, plans


def complete_records(path):
    """Read-only inspection tolerates only an interrupted last JSON fragment."""
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines)-1 and not line.endswith("\n"):
                break
            raise ValueError(f"Corrupt result record in {path}") from None
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate results: {path}")
    return rows


def status():
    freeze = read_json(FREEZE)
    total, done, ok, oom = 0, 0, 0, 0
    for scene in freeze["evaluation_scenes"]:
        expected = len(read_json(OUTPUT/"plans"/f"{scene}.json")["configurations"])
        path = OUTPUT/scene/"results.jsonl"
        # A concurrent append can expose an unfinished final line. Status is
        # strictly read-only and leaves recovery to the locked runner.
        rows = complete_records(path)
        successes = sum(r["status"] == "ok" for r in rows)
        failures = sum(r["status"] == "oom_under_declared_cap" for r in rows)
        print(f"{scene}: {len(rows)}/{expected}; valid={successes}, OOM={failures}")
        total += expected
        done += len(rows)
        ok += successes
        oom += failures
    print(f"TOTAL {done}/{total}; valid={ok}, OOM={oom}")
    print("NOT STARTED" if done == 0 else "COMPLETE" if done == total else "PARTIAL: run the same run command to resume")


def recover_completed_metadata(folder, plan):
    """Handle interruption after the last result flush but before metadata save.

    The child has already validated source/plan provenance. Only a full set of
    valid terminal records permits this bookkeeping recovery; no inference is
    repeated and no quality record is changed.
    """
    with experiment_lock(folder):
        rows = read_completed(folder/"results.jsonl")
        if {r["id"] for r in rows} != {s["id"] for s in plan["configurations"]}:
            raise ValueError("Child exited without a complete result set")
        if any(r["status"] not in ("ok", "oom_under_declared_cap") for r in rows):
            raise ValueError("Invalid results cannot be marked complete")
        metadata = read_json(folder/"metadata.json")
        if metadata["status"] != "completed":
            active = metadata.pop("active_session", None)
            if active:
                metadata.setdefault("sessions", []).append({**active, "interrupted": True})
            metadata.update(status="completed", attempted_configurations=len(rows),
                            completion_recovered_at_utc=datetime.now(timezone.utc).isoformat())
            write_json(folder/"metadata.json", metadata)


def run():
    with experiment_lock(OUTPUT):
        freeze, plans = check()
        log_folder = OUTPUT/"logs"
        log_folder.mkdir(exist_ok=True)
        log_path = log_folder/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+".log")
        with log_path.open("a") as log:
            for plan in plans:
                scene = plan["scene"]
                command = [sys.executable, "-u", "-m", "vggt_budget", "run", "--resume",
                           "--plan", str(OUTPUT/"plans"/f"{scene}.json"), "--output", str(OUTPUT/scene)]
                print(f"Starting/resuming {scene}; log: {log_path}", flush=True)
                child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1, start_new_session=True)
                try:
                    for line in child.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    result = child.wait()
                except KeyboardInterrupt:
                    import signal
                    os.killpg(child.pid, signal.SIGINT)
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGTERM)
                        child.wait()
                    raise
                if result:
                    raise RuntimeError(f"{scene} stopped (exit {result}). Completed settings are kept; see {log_path}.")
                recover_completed_metadata(OUTPUT/scene, plan)
        subprocess.run([sys.executable, "scripts/analyze_formal.py"], cwd=ROOT, check=True)
        status()
        print(f"Results: {ROOT/'results/formal_v1/report.md'}")


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", nargs="?", choices=("check", "run", "status"), default="check")
    args = parser.parse_args()
    try:
        {"check": check, "run": run, "status": status}[args.action]()
    except KeyboardInterrupt:
        print("Stopped. Completed settings are saved. Use the same run command to resume.")
        sys.exit(130)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print(f"STOPPED: {error}", file=sys.stderr)
        sys.exit(1)
