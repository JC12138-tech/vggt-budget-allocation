"""Small sequential VGGT runner; GPU imports are isolated from planning/tests."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

from .data import letterbox, depth_on_common_grid
from .metrics import pose_errors, depth_errors
from .planning import write_json, fingerprint, validate_manifest

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "a1dd6310c9447ca6d25cf4efbd5c46fb625d8a58"
WEIGHT_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"


def run_plan(plan, output, limit=None, weights=None, upstream=None):
    import torch
    from safetensors.torch import load_model

    validate_manifest(plan["manifest"])
    if fingerprint(plan["manifest"]) != plan["manifest_sha256"] or fingerprint(plan["config"]) != plan["config_sha256"]:
        raise ValueError("Plan content changed; regenerate the plan explicitly")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; use the Linux learning3d environment")
    config = plan["config"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "results.jsonl"
    if results_path.exists():
        raise FileExistsError("Use a fresh output directory; refusing to overwrite experiment results")
    upstream = Path(upstream or ROOT / "external/RobustVGGT").resolve()
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise RuntimeError("Upstream commit differs from the pinned setup")
    sys.path.insert(0, str(upstream))
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    weights = Path(weights or ROOT / "checkpoints/VGGT-1B/model.safetensors")
    if not weights.is_file():
        raise FileNotFoundError("Run scripts/bootstrap.py --weights first")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    cap_bytes = min(int(config["allocator_cap_gib"]*2**30), free_bytes-int(0.35*2**30))
    if cap_bytes < 5*2**30:
        raise RuntimeError("Less than 5 GiB available after desktop headroom; stop other GPU work")
    torch.cuda.set_per_process_memory_fraction(cap_bytes/total_bytes)
    metadata = {"status": "loading", "plan_sha256": fingerprint(plan), "upstream_commit": commit,
                "weight_revision": WEIGHT_REVISION, "weight_bytes": weights.stat().st_size,
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "allocator_cap_gib": cap_bytes/2**30, "config": config,
                "timing_scope": "CPU preprocessing once + warmed CPU-tensor-to-GPU-predictions median; excludes model loading, metrics and disk export",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "memory_implementation": "pinned RobustVGGT fork, all AA outputs until heads, FP32 head taps, depth chunks=1"}
    write_json(output/"metadata.json", metadata)
    write_json(output/"plan.json", plan)
    print("Loading pinned VGGT; no backbone training", flush=True)
    start = time.perf_counter()
    model = VGGT().eval().requires_grad_(False)
    load_model(model, str(weights), strict=True, device="cpu")
    model.point_head = None
    model.track_head = None
    gc.collect()
    model = model.cuda()
    metadata["model_load_seconds"] = time.perf_counter()-start

    @torch.inference_mode()
    def forward(images):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        x = torch.from_numpy(images).unsqueeze(0).cuda()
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
        seconds = time.perf_counter()-start
        stats = {"seconds": seconds, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
                 "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30}
        arrays = {"depth": depth[0, ..., 0].float().cpu().numpy(),
                  "extrinsics_w2c": extrinsics[0].float().cpu().numpy(),
                  "intrinsics": intrinsics[0].float().cpu().numpy()}
        if not all(np.isfinite(a).all() for a in arrays.values()) or not torch.isfinite(confidence).all().item():
            raise ValueError("Non-finite predictions")
        return stats, arrays

    lookup = {v["id"]: v for v in plan["manifest"]["views"]}
    configurations = plan["configurations"][:limit] if limit else plan["configurations"]
    for setting in configurations:
        gc.collect()
        torch.cuda.empty_cache()
        row = {**setting, "scene": plan["scene"], "depth_status": "not_available", "pose_status": "not_available"}
        start = time.perf_counter()
        loaded = [letterbox(lookup[i]["image"], setting["long_edge"], config.get("detail_long_edge"))
                  for i in setting["view_ids"]]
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
                       peak_allocated_gib=max(r["peak_allocated_gib"] for r in runs))
            row["pipeline_seconds"] = row["preprocessing_seconds"]+row["inference_seconds"]
            row["feasible_time_budgets"] = [b for b in config["time_budgets_seconds"] if row["pipeline_seconds"] <= b]
            qi = [setting["view_ids"].index(q) for q in setting["query_ids"]]
            queries = [lookup[q] for q in setting["query_ids"]]
            if all("w2c" in q for q in queries):
                row["pose"] = pose_errors(arrays["extrinsics_w2c"][qi], [q["w2c"] for q in queries])
                row["pose_status"] = "evaluated"
            if all("depth_npy" in q for q in queries):
                paired = [depth_on_common_grid(arrays["depth"][idx], np.load(q["depth_npy"], allow_pickle=False),
                                              transforms[idx], config["eval_long_edge"]) for q, idx in zip(queries, qi)]
                row["depth"] = depth_errors([p for p, _ in paired], [g for _, g in paired])
                row["depth_status"] = "evaluated"
            np.savez_compressed(output/f"{setting['id']}.npz", **arrays)
            write_json(output/f"{setting['id']}.transforms.json", transforms)
        except torch.cuda.OutOfMemoryError:
            row["status"] = "oom_under_declared_cap"
        except ValueError as error:
            row.update(status="invalid_prediction_or_evaluation", error=str(error))
        with results_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        print(json.dumps({k: row[k] for k in ("id", "views", "long_edge", "status", "pose_status", "depth_status")}), flush=True)
        del arrays
    metadata["status"] = "completed"
    metadata["attempted_configurations"] = len(configurations)
    write_json(output/"metadata.json", metadata)
