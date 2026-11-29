"""Bounded view-count/resolution capacity probe, NOT a geometry benchmark.

Uses all 14 mixed-scene Trevi demo images only to exercise tensor shapes.
The originals are small; upsampling them does not test added visual detail.
Does not modify the upstream model or claim the implementation is optimal.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from PIL import Image

from .run import ROOT, REPO, COMMIT, WEIGHT_REVISION


@torch.inference_mode()
def measure(model, images):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = images.unsqueeze(0).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens, patch_start = model.aggregator(x)
    needed = set(model.depth_head.intermediate_layer_idx) | {len(tokens) - 1}
    for i in range(len(tokens)):
        tokens[i] = tokens[i].float() if i in needed else None
    with torch.autocast("cuda", enabled=False):
        pose = model.camera_head(tokens)[-1]
        depth, confidence = model.depth_head(
            tokens, images=x, patch_start_idx=patch_start, frames_chunk_size=1
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = {
        "seconds": elapsed,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "finite": all(torch.isfinite(t).all().item() for t in (pose, depth, confidence)),
    }
    return result


def main():
    sys.path.insert(0, str(REPO))
    from safetensors.torch import load_model
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images

    torch.manual_seed(0)
    torch.set_num_threads(4)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    # Keep headroom for the desktop; this is a declared allocation cap,
    # not a measurement of the maximum capacity of an otherwise idle 8GB GPU.
    cap_bytes = min(free_bytes - int(0.35 * 2**30), int(6.25 * 2**30))
    if cap_bytes < 5 * 2**30:
        raise RuntimeError("Insufficient free VRAM for a useful bounded capacity probe")
    torch.cuda.set_per_process_memory_fraction(cap_bytes / total_bytes)
    paths = sorted((REPO / "examples/trevi").glob("*.jpeg"), key=lambda p: int(p.stem))
    images = load_and_preprocess_images([str(p) for p in paths])
    output = ROOT / "outputs/budget_feasibility"
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "running",
        "scope": "capacity only; mixed-scene demo; no geometry ground truth",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "upstream_commit": COMMIT,
        "weight_revision": WEIGHT_REVISION,
        "free_before_loading_gib": free_bytes / 2**30,
        "allocator_cap_gib": cap_bytes / 2**30,
        "precision": "FP32 weights, BF16 aggregator autocast, FP32 camera/depth heads",
        "implementation": "existing RobustVGGT fork; all aggregator layers retained until heads; head chunks=1",
        "timing_scope": "preprocessed CPU tensor to GPU camera/depth/confidence; excludes model load, preprocessing, export, ground-truth evaluation",
        "original_sizes": {p.name: list(Image.open(p).size) for p in paths},
        "official_preprocess_shape": list(images.shape),
        "warmups_per_configuration": 1,
        "measured_repeats": 3,
        "configurations": [],
    }

    def save():
        (output / "profile.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    save()
    print("Loading model", flush=True)
    start = time.perf_counter()
    model = VGGT().eval().requires_grad_(False)
    load_model(model, str(ROOT / "checkpoints/VGGT-1B/model.safetensors"), strict=True, device="cpu")
    model.point_head = None
    model.track_head = None
    gc.collect()
    model = model.cuda()
    result["model_load_seconds"] = time.perf_counter() - start
    for width in (224, 336, 518):
        height = round(images.shape[-2] * width / images.shape[-1] / 14) * 14
        resized = images if width == 518 else F.interpolate(
            images, size=(height, width), mode="bilinear", align_corners=False, antialias=True
        )
        for count in (4, 8, 14):
            row = {"views": count, "height": height, "width": width,
                   "patch_tokens": count * (height // 14) * (width // 14)}
            gc.collect()
            torch.cuda.empty_cache()
            try:
                measure(model, resized[:count])
                runs = [measure(model, resized[:count]) for _ in range(3)]
                row.update(status="ok", runs=runs,
                           median_seconds=statistics.median(r["seconds"] for r in runs),
                           peak_allocated_gib=max(r["peak_allocated_gib"] for r in runs),
                           peak_reserved_gib=max(r["peak_reserved_gib"] for r in runs),
                           finite=all(r["finite"] for r in runs))
            except torch.cuda.OutOfMemoryError as error:
                row.update(status="oom_under_declared_cap", error=str(error))
            result["configurations"].append(row)
            save()
            print(json.dumps({k: v for k, v in row.items() if k not in ("runs", "error")}), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            if row["status"] != "ok":
                break
    result["status"] = "completed"
    save()


if __name__ == "__main__":
    main()
