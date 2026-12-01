"""Prepare/run an additive extension, preserving every original frozen artifact.

New inputs: N=16/24/32, R=224/336/518, seeds=0/1/2 when available.
Two existing seed-0 settings per scene are repeated as timing/geometry anchors.
The unchanged formal inference implementation performs all model computation.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.inference import experiment_lock, read_completed
from vggt_budget.planning import fingerprint, make_plan, read_json, validate_manifest, write_json
from vggt_budget.protocol import estimate_runtime
from vggt_budget.upstream_patch import prepare_upstream

OUT = ROOT / "outputs/extension_v1"
DEST = ROOT / "results/extension_v1"
CONFIG = ROOT / "configs/extension_v1.json"
FREEZE = DEST / "freeze.json"


def source_hash(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode()).hexdigest()


def old_freeze():
    return read_json(ROOT / "results/preflight_20261129/freeze.json")


def source_folder(scene):
    branch = "development_v2" if scene in old_freeze()["development_scenes"] else "formal_v1"
    return ROOT / "outputs" / branch / scene


def verify_original():
    frozen = old_freeze()
    for path, expected in frozen["source_hashes"].items():
        if source_hash(ROOT / path) != expected:
            raise ValueError(f"Original frozen source changed: {path}")
    if fingerprint(read_json(ROOT / "configs/formal_v1.json")) != frozen["config_sha256"]:
        raise ValueError("Original formal config changed")
    for name, expected in frozen["versions"].items():
        if importlib.import_module(name).__version__ != expected:
            raise ValueError(f"Dependency changed: {name}")
    if prepare_upstream(ROOT / "external/RobustVGGT", apply=False) != frozen["upstream_patch"]:
        raise ValueError("Upstream changed")
    if (ROOT / "checkpoints/VGGT-1B/model.safetensors").stat().st_size != frozen["checkpoint_bytes"]:
        raise ValueError("Checkpoint missing or changed size")
    return frozen


def prepare():
    if FREEZE.exists():
        check()
        print("Existing extension freeze verified; not overwritten.")
        return
    frozen = verify_original()
    config = read_json(CONFIG)
    old_config = read_json(ROOT / "configs/formal_v1.json")
    for key in ("long_edges", "seeds", "query_count", "eval_long_edge", "allocator_cap_gib",
                "strict_memory_cap", "memory_implementation", "warmups", "repeats", "precision", "depth_alignment"):
        if config[key] != old_config[key]:
            raise ValueError(f"Extension changes fixed comparison variable: {key}")
    plans, sources, records, model_loads = [], {}, [], []
    for scene in frozen["development_scenes"] + frozen["evaluation_scenes"]:
        original = source_folder(scene)
        prior_plan, prior_meta = read_json(original / "plan.json"), read_json(original / "metadata.json")
        prior_rows = read_completed(original / "results.jsonl")
        if prior_meta["status"] != "completed" or len(prior_rows) != len(prior_plan["configurations"]):
            raise ValueError(f"Incomplete original scene: {scene}")
        if fingerprint(prior_plan) != prior_meta["plan_sha256"]:
            raise ValueError(f"Original plan mismatch: {scene}")
        if scene in frozen["evaluation_scenes"] and fingerprint(prior_plan) != frozen["plan_sha256"][scene]:
            raise ValueError(f"Original frozen evaluation plan changed: {scene}")
        manifest = validate_manifest(prior_plan["manifest"])
        if fingerprint(manifest) != fingerprint(read_json(ROOT / "data/manifests" / (scene+".json"))):
            raise ValueError("Current manifest differs from the original")
        count = len(manifest["views"])
        if count < min(config["view_counts"]):
            plan = {"schema_version": 1, "scene": scene, "manifest": manifest,
                    "manifest_sha256": fingerprint(manifest), "config": config, "config_sha256": fingerprint(config),
                    "configurations": [], "skipped": [{"seed": s, "requested": n, "reason": "not_enough_images"}
                        for s in config["seeds"] for n in config["view_counts"]]}
        else:
            plan = make_plan(manifest, config)
        new_ids = [s["id"] for s in plan["configurations"]]
        # Explicitly check original N=12 prefix -> new N=16/24/32 prefixes.
        for s in plan["configurations"]:
            old = next(r for r in prior_rows if r["requested_views"] == 12 and r["seed"] == s["seed"]
                       and r["long_edge"] == s["long_edge"] and "detail_long_edge" not in r)
            if s["view_ids"][:12] != old["view_ids"]:
                raise ValueError(f"View nesting changed: {scene}/{s['id']}")
        anchors = []
        for anchor in config["timing_anchors"]:
            setting = next(s for s in prior_plan["configurations"] if s["views"] == anchor["views"]
                           and s["long_edge"] == anchor["long_edge"] and s["seed"] == anchor["seed"]
                           and "detail_long_edge" not in s)
            anchors.append(setting)
        random.Random(f"{config['execution_order_seed']}:{scene}:combined").shuffle(plan["configurations"])
        # Anchors execute first; measurement IDs remain the originals for traceability.
        plan["configurations"] = anchors + plan["configurations"]
        plan["extension_ids"] = new_ids
        plan["anchor_ids"] = [s["id"] for s in anchors]
        write_json(OUT / "plans" / (scene+".json"), plan)
        plans.append(plan)
        sources[scene] = {"folder": original.relative_to(ROOT).as_posix(), "plan_sha256": fingerprint(prior_plan),
                          "results_sha256": hashlib.sha256((original / "results.jsonl").read_bytes()).hexdigest(),
                          "available_views": count, "new_configurations": len(new_ids), "timing_anchors": len(anchors),
                          "skipped": plan["skipped"]}
        records.extend(prior_rows)
        model_loads.extend(s["model_load_seconds"] for s in prior_meta["sessions"] if "model_load_seconds" in s)
    freeze = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "status_at_freeze": "extension inference NOT STARTED",
              "scope": "post-hoc extension of previously examined scenes; not a new untouched test set",
              "development_scenes": frozen["development_scenes"], "evaluation_scenes": frozen["evaluation_scenes"],
              "config_sha256": fingerprint(config), "driver_sha256": source_hash(__file__),
              "original_source_hashes": frozen["source_hashes"], "original_sources": sources,
              "plan_sha256": {p["scene"]: fingerprint(p) for p in plans},
              "new_configurations": sum(len(p["extension_ids"]) for p in plans),
              "timing_anchors": sum(len(p["anchor_ids"]) for p in plans),
              "timing_anchor_review": "Report prediction agreement and new/old timing ratios; investigate ratios outside [0.8,1.25] before making combined-cost claims.",
              "runtime_estimate": estimate_runtime(plans, records, model_loads)}
    write_json(FREEZE, freeze)
    print(json.dumps({k: freeze[k] for k in ("new_configurations", "timing_anchors", "runtime_estimate")}, indent=2), flush=True)


def check():
    verify_original()
    freeze = read_json(FREEZE)
    if source_hash(__file__) != freeze["driver_sha256"] or fingerprint(read_json(CONFIG)) != freeze["config_sha256"]:
        raise ValueError("Extension driver/config changed after freeze")
    for scene, original in freeze["original_sources"].items():
        folder = ROOT / original["folder"]
        if hashlib.sha256((folder / "results.jsonl").read_bytes()).hexdigest() != original["results_sha256"]:
            raise ValueError(f"Original measurements changed: {scene}")
        plan = read_json(OUT / "plans" / (scene+".json"))
        if fingerprint(plan) != freeze["plan_sha256"][scene]:
            raise ValueError(f"Extension plan changed: {scene}")
        validate_manifest(plan["manifest"])
    import torch
    if torch.cuda.get_device_name() != old_freeze()["gpu"]:
        raise ValueError("GPU differs from the formal experiment")
    return freeze


def status():
    freeze = read_json(FREEZE)
    count, statuses = 0, Counter()
    for scene, old in freeze["original_sources"].items():
        path = OUT / scene / "results.jsonl"
        # The final record may be mid-write while the child is running.
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True) if path.exists() else []
        rows = [json.loads(s) for s in lines if s.endswith("\n")]
        total = old["new_configurations"] + old["timing_anchors"]
        print(f"{scene}: {len(rows)}/{total}; {dict(Counter(r['status'] for r in rows))}")
        count += len(rows)
        statuses.update(r["status"] for r in rows)
    print(f"TOTAL {count}/{freeze['new_configurations']+freeze['timing_anchors']}: {dict(statuses)}", flush=True)


def run():
    with experiment_lock(OUT):
        freeze = check()
        (OUT / "logs").mkdir(exist_ok=True)
        path = OUT / "logs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+".log")
        with path.open("a", encoding="utf-8") as log:
            for scene in freeze["development_scenes"]+freeze["evaluation_scenes"]:
                plan = read_json(OUT / "plans" / (scene+".json"))
                print(f"Starting/resuming {scene}; log {path}", flush=True)
                command = [sys.executable, "-u", "-m", "vggt_budget", "run", "--resume", "--plan",
                           str(OUT / "plans" / (scene+".json")), "--output", str(OUT / scene)]
                child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1)
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                if child.wait():
                    raise RuntimeError(f"Scene stopped: {scene}; completed rows preserved")
                # Existing recovery only updates metadata after a fully completed child.
                sys.path.insert(0, str(ROOT / "scripts"))
                from formal import recover_completed_metadata
                recover_completed_metadata(OUT / scene, plan)
        status()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "run", "status"))
    args = parser.parse_args()
    {"prepare": prepare, "check": check, "run": run, "status": status}[args.action]()
