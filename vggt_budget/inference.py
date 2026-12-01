"""Sequential, resumable VGGT experiments with explicit timing boundaries."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from .data import letterbox, depth_on_common_grid
from .metrics import pose_errors, depth_errors, vggt_pose_metrics
from .planning import write_json, fingerprint, validate_manifest
from .upstream_patch import UPSTREAM_COMMIT, prepare_upstream, configure_head_cache

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"


def source_hashes():
    return {name: hashlib.sha256((ROOT/"vggt_budget"/name).read_text().encode()).hexdigest()
            for name in ("inference.py", "data.py", "metrics.py", "planning.py", "upstream_patch.py")}


@contextmanager
def experiment_lock(output):
    import fcntl
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/"running.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is already running {output}") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def read_completed(path, repair_tail=False):
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if not repair_tail or i != len(lines)-1 or line.endswith("\n"):
                raise ValueError(f"Corrupt result record {i+1}: {path}") from None
            path.with_suffix(".interrupted_tail.txt").write_text(line)
            path.write_text("".join(lines[:i]))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate completed configuration IDs")
    if repair_tail and lines and len(rows) == len(lines) and not lines[-1].endswith("\n"):
        with path.open("a") as stream:
            stream.write("\n")
    return rows


def run_plan(plan, output, limit=None, weights=None, upstream=None, resume=False):
    with experiment_lock(output):
        return _run_plan(plan, Path(output), limit, weights, upstream, resume)


def _run_plan(plan, output, limit, weights, upstream, resume):
    validate_manifest(plan["manifest"])
    if fingerprint(plan["manifest"]) != plan["manifest_sha256"] or fingerprint(plan["config"]) != plan["config_sha256"]:
        raise ValueError("Plan content changed; regenerate it explicitly")
    config = plan["config"]
    results_path = output/"results.jsonl"
    metadata_path = output/"metadata.json"
    if (results_path.exists() or metadata_path.exists()) and not resume:
        raise FileExistsError("Choose a fresh output directory or explicitly use --resume")
    upstream = Path(upstream or ROOT/"external/RobustVGGT").resolve()
    implementation = config.get("memory_implementation", "all_layers_v1")
    if implementation not in ("head_taps_v1", "all_layers_v1"):
        raise ValueError("Unknown memory implementation")
    patch_record = prepare_upstream(upstream, apply=implementation == "head_taps_v1")
    sources = source_hashes()
    previous = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if previous and (previous.get("plan_sha256") != fingerprint(plan)
                     or previous.get("source_hashes") != sources
                     or previous.get("upstream_patch") != patch_record):
        raise ValueError("Cannot resume a run with changed plan, code or upstream patch")
    existing = read_completed(results_path, repair_tail=resume)
    if existing and previous is None:
        raise ValueError("Results exist without provenance metadata; cannot safely resume")
    if any(r.get("status") == "invalid_prediction_or_evaluation" for r in existing):
        raise ValueError("An invalid result needs investigation before resuming")
    setting_ids = {s["id"] for s in plan["configurations"]}
    if any(r["id"] not in setting_ids for r in existing):
        raise ValueError("Results contain settings outside this plan")
    done = {r["id"] for r in existing}
    pending = [s for s in plan["configurations"] if s["id"] not in done]
    if not pending:
        print(f"Already complete: {plan['scene']} ({len(done)} settings)", flush=True)
        return previous
    configurations = pending[:limit] if limit else pending

    import torch
    from safetensors.torch import load_model
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; use the Linux learning3d environment")
    sys.path.insert(0, str(upstream))
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    weights = Path(weights or ROOT/"checkpoints/VGGT-1B/model.safetensors")
    if not weights.is_file() or weights.stat().st_size != 5026367224:
        raise FileNotFoundError("Pinned checkpoint missing or unexpected size; run bootstrap first")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    requested_cap = int(config["allocator_cap_gib"]*2**30)
    cap_bytes = min(requested_cap, free_bytes-int(0.35*2**30))
    if config.get("strict_memory_cap", False) and cap_bytes < requested_cap:
        raise RuntimeError("Not enough free GPU memory for the frozen cap; close other GPU work and resume")
    if cap_bytes < 5*2**30:
        raise RuntimeError("Less than 5 GiB available after desktop headroom")
    torch.cuda.set_per_process_memory_fraction(cap_bytes/total_bytes)
    session_start = time.perf_counter()
    session = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "new_configurations": 0}
    metadata = {"results_schema_version": 2, "status": "running", "plan_sha256": fingerprint(plan),
                "upstream_commit": UPSTREAM_COMMIT, "upstream_patch": patch_record,
                "weight_revision": WEIGHT_REVISION, "weight_bytes": weights.stat().st_size,
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "allocator_cap_gib": cap_bytes/2**30, "config": config, "source_hashes": sources,
                "source_sha256": sources["inference.py"], "memory_implementation": implementation,
                "timing_scope": "inference_seconds: GPU-resident input through backbone+camera+depth/confidence heads to GPU outputs; transfer and CPU return separate; pipeline_seconds: preprocessing + median(input transfer + forward + CPU return); excludes model loading, metrics and export",
                "sessions": previous.get("sessions", []) if previous else []}
    if previous and previous.get("active_session"):
        metadata["sessions"].append({**previous["active_session"], "interrupted": True})
    metadata["active_session"] = session
    write_json(metadata_path, metadata)
    write_json(output/"plan.json", plan)
    print(f"Loading pinned VGGT ({implementation}); pending {len(configurations)} settings", flush=True)
    start = time.perf_counter()
    model = VGGT().eval().requires_grad_(False)
    load_model(model, str(weights), strict=True, device="cpu")
    model.point_head = None
    model.track_head = None
    metadata["retained_head_taps"] = configure_head_cache(model, implementation == "head_taps_v1")
    gc.collect()
    model = model.cuda()
    torch.cuda.synchronize()
    session["model_load_seconds"] = time.perf_counter()-start

    @torch.inference_mode()
    def forward(images):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        x = torch.from_numpy(images).unsqueeze(0).cuda()
        torch.cuda.synchronize()
        transferred = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, patch_start = model.aggregator(x)
        needed = set(model.depth_head.intermediate_layer_idx) | {len(tokens)-1}
        for i in range(len(tokens)):
            tokens[i] = tokens[i].float() if i in needed else None
        with torch.autocast("cuda", enabled=False):
            pose = model.camera_head(tokens)[-1]
            depth, confidence = model.depth_head(tokens, images=x, patch_start_idx=patch_start, frames_chunk_size=1)
            extrinsics, intrinsics = pose_encoding_to_extri_intri(pose, x.shape[-2:])
        torch.cuda.synchronize()
        predicted = time.perf_counter()
        stats = {"seconds": predicted-transferred, "input_transfer_seconds": transferred-start,
                 "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
                 "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30}
        arrays = {"depth": depth[0, ..., 0].float().cpu().numpy(),
                  "extrinsics_w2c": extrinsics[0].float().cpu().numpy(),
                  "intrinsics": intrinsics[0].float().cpu().numpy()}
        stats["output_transfer_seconds"] = time.perf_counter()-predicted
        if not all(np.isfinite(a).all() for a in arrays.values()) or not torch.isfinite(confidence).all().item():
            raise ValueError("Non-finite predictions")
        return stats, arrays

    lookup = {v["id"]: v for v in plan["manifest"]["views"]}
    for setting in configurations:
        wall_start = time.perf_counter()
        gc.collect()
        torch.cuda.empty_cache()
        row = {**setting, "scene": plan["scene"], "results_schema_version": 2,
               "depth_status": "not_available", "pose_status": "not_available"}
        start = time.perf_counter()
        loaded = [letterbox(lookup[i]["image"], setting["long_edge"],
                            setting.get("detail_long_edge", config.get("detail_long_edge"))) for i in setting["view_ids"]]
        images = np.stack([x[0] for x in loaded])
        transforms = [x[1] for x in loaded]
        row["preprocessing_seconds"] = time.perf_counter()-start
        arrays = None
        try:
            for _ in range(config["warmups"]):
                forward(images)
            runs = []
            for _ in range(config["repeats"]):
                stats, arrays = forward(images)
                runs.append(stats)
            row.update(status="ok", runs=runs,
                       inference_seconds=statistics.median(r["seconds"] for r in runs),
                       inference_seconds_min=min(r["seconds"] for r in runs),
                       inference_seconds_max=max(r["seconds"] for r in runs),
                       input_transfer_seconds=statistics.median(r["input_transfer_seconds"] for r in runs),
                       output_transfer_seconds=statistics.median(r["output_transfer_seconds"] for r in runs),
                       peak_allocated_gib=max(r["peak_allocated_gib"] for r in runs))
            row["pipeline_seconds"] = row["preprocessing_seconds"]+statistics.median(
                r["seconds"]+r["input_transfer_seconds"]+r["output_transfer_seconds"] for r in runs)
            row["feasible_time_budgets"] = [b for b in config["time_budgets_seconds"] if row["inference_seconds"] <= b]
            qi = [setting["view_ids"].index(q) for q in setting["query_ids"]]
            queries = [lookup[q] for q in setting["query_ids"]]
            if all("w2c" in q for q in queries):
                predicted_poses, gt_poses = arrays["extrinsics_w2c"][qi], [q["w2c"] for q in queries]
                row["pose"] = pose_errors(predicted_poses, gt_poses)
                row["pose_vggt"] = vggt_pose_metrics(predicted_poses, gt_poses)
                row["pose_status"] = "evaluated"
            if all("depth_npy" in q for q in queries):
                paired = [depth_on_common_grid(arrays["depth"][idx], np.load(q["depth_npy"], mmap_mode="r", allow_pickle=False),
                                              transforms[idx], config["eval_long_edge"]) for q, idx in zip(queries, qi)]
                row["depth"] = depth_errors([p for p, _ in paired], [g for _, g in paired])
                row["depth_status"] = "evaluated"
            np.savez_compressed(output/f"{setting['id']}.npz", **arrays)
            write_json(output/f"{setting['id']}.transforms.json", transforms)
        except torch.cuda.OutOfMemoryError:
            row["status"] = "oom_under_declared_cap"
        except ValueError as error:
            row.update(status="invalid_prediction_or_evaluation", error=str(error))
        row["wall_seconds"] = time.perf_counter()-wall_start
        with results_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            stream.flush()
        done.add(setting["id"])
        session["new_configurations"] += 1
        session["wall_seconds"] = time.perf_counter()-session_start
        metadata["attempted_configurations"] = len(done)
        write_json(metadata_path, metadata)
        print(json.dumps({"progress": f"{len(done)}/{len(setting_ids)}", **{k: row[k] for k in
                         ("id", "views", "long_edge", "status", "pose_status", "depth_status")}}), flush=True)
        del arrays
        if row["status"] == "invalid_prediction_or_evaluation" and config.get("fail_fast_invalid", False):
            raise RuntimeError(row["error"])
    session["wall_seconds"] = time.perf_counter()-session_start
    session["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["sessions"].append(session)
    metadata.pop("active_session", None)
    metadata["status"] = "completed" if len(done) == len(setting_ids) else "partial"
    metadata["attempted_configurations"] = len(done)
    write_json(metadata_path, metadata)
    return metadata
