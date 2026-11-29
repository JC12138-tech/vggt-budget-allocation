"""Run a five-image, training-free feasibility experiment on the author's demo.

Run from project root: python -m pilot.run --size 224
Images 1,3,6 depict Trevi; 12,14 are visually labeled distractors for evaluation.
Labels never enter feature scoring or threshold selection. This is a single
convenience sample with no geometry GT, not a benchmark or an accuracy result.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from .scoring import feature_scores, retained_indices

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "external" / "RobustVGGT"
COMMIT = "a1dd6310c9447ca6d25cf4efbd5c46fb625d8a58"
WEIGHT_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save_cloud(path, points, images, confidence):
    """A fixed confidence quantile is visualization only, not geometry evaluation."""
    xyz = points.reshape(-1, 3)
    rgb = (images.transpose(0, 2, 3, 1).reshape(-1, 3) * 255).clip(0, 255).astype(np.uint8)
    conf = confidence.reshape(-1)
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(conf)
    cutoff = float(np.quantile(conf[valid], 0.5)) if valid.any() else None
    mask = valid & (conf >= cutoff) if cutoff is not None else valid
    xyz, rgb = xyz[mask][::4], rgb[mask][::4]
    vertex = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, field in enumerate(("x", "y", "z")):
        vertex[field] = xyz[:, i]
    for i, field in enumerate(("red", "green", "blue")):
        vertex[field] = rgb[:, i]
    with path.open("wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(xyz)}\n"
                 + "property float x\nproperty float y\nproperty float z\n"
                 + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        f.write(vertex.tobytes())
    return {"visualized_points": len(xyz), "visualization_confidence_cutoff": cutoff}


@torch.inference_mode()
def forward(model, images, output, label, probe=False):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = images.unsqueeze(0).cuda()
    # FP32 weights and BF16 autocast: no quantization or training.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens, patch_start = model.aggregator(x)
    scores = []
    if probe:
        for layer in tokens:
            dim = layer.shape[-1] // 2
            scores.append(feature_scores(layer[0, :, patch_start:, dim:]).cpu().numpy())

    # Only the four DPT taps and final camera tap are consumed by these heads.
    # Free other layer outputs before running heads; values are unmodified.
    needed = set(model.depth_head.intermediate_layer_idx) | {len(tokens) - 1}
    for i in range(len(tokens)):
        tokens[i] = tokens[i].float() if i in needed else None
    with torch.autocast("cuda", enabled=False):
        pose = model.camera_head(tokens)[-1]
        depth, confidence = model.depth_head(tokens, images=x, patch_start_idx=patch_start,
                                            frames_chunk_size=1)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(pose, x.shape[-2:])
    torch.cuda.synchronize()
    runtime = time.perf_counter() - start
    stats = {"seconds": runtime,
             "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
             "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
             "views": len(images)}
    arrays = {"depth": depth[0].float().cpu().numpy(),
              "confidence": confidence[0].float().cpu().numpy(),
              "extrinsics_w2c": extrinsics[0].float().cpu().numpy(),
              "intrinsics": intrinsics[0].float().cpu().numpy(),
              "images": images.cpu().numpy()}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise RuntimeError(f"{label}: non-finite predictions")
    points = unproject_depth_map_to_point_map(arrays["depth"], arrays["extrinsics_w2c"], arrays["intrinsics"])
    np.savez_compressed(output / f"{label}.npz", **arrays)
    stats.update(save_cloud(output / f"{label}.ply", points, arrays["images"], arrays["confidence"]))
    stats["median_depth_confidence"] = float(np.median(arrays["confidence"]))
    print(label, json.dumps(stats), flush=True)
    return stats, np.asarray(scores)


def make_figure(output, images, names, scores, kept, labels, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 7.5), layout="constrained")
    grid = fig.add_gridspec(2, len(names), height_ratios=[1, 1.3])
    for i, name in enumerate(names):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(images[i].permute(1, 2, 0).numpy().clip(0, 1))
        ax.set_title(f"{name}: {scores[-1, i]:.3f}\n{'KEEP' if i in kept else 'REJECT'}"
                     + (" / anchor" if i == 0 else ""), fontsize=10)
        ax.axis("off")
    ax = fig.add_subplot(grid[1, :3])
    for i, name in enumerate(names):
        ax.plot(np.arange(1, len(scores) + 1), scores[:, i],
                label=f"{name} ({labels[i]})", linestyle="--" if labels[i] == "distractor" else "-")
    ax.axhline(threshold, color="gray", linestyle=":", label=f"threshold {threshold}")
    ax.set(xlabel="Alternating-attention layer (1-based)", ylabel="Mean patch-pair cosine",
           title="Single-set layer probe (no ground-truth geometry)")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(grid[1, 3:])
    ax.bar(np.arange(len(names)), scores[-1], color=["#1b9e77" if i in kept else "#d95f02" for i in range(len(names))])
    ax.axhline(threshold, color="gray", linestyle=":")
    ax.set_xticks(range(len(names)), names, rotation=25)
    ax.set(title="Final-layer selection", ylabel="Feature score", ylim=(-0.05, 1.05))
    fig.suptitle("RobustVGGT-F feasibility pilot — reduced sample, not a benchmark", fontsize=14)
    fig.savefig(output / "pilot_summary.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=224, help="Width after official preprocessing; 518 = original")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints/VGGT-1B/model.safetensors")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.size < 112 or args.size % 14:
        parser.error("size must be a multiple of 14, at least 112")
    if not -1 <= args.threshold <= 1:
        parser.error("threshold must be between -1 and 1")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this bounded pilot; use the Linux learning3d environment")
    if not args.weights.is_file():
        parser.error(f"Missing weights: {args.weights}")
    output = args.output or ROOT / f"outputs/pilot/size_{args.size}"
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from safetensors.torch import load_model

    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(4)
    names = ["1.jpeg", "3.jpeg", "6.jpeg", "12.jpeg", "14.jpeg"]
    labels = ["clean", "clean", "clean", "distractor", "distractor"]
    paths = [REPO / "examples/trevi" / name for name in names]
    images = load_and_preprocess_images([str(p) for p in paths])
    original_shape = list(images.shape)
    if args.size != 518:
        h = max(14, round(images.shape[-2] * args.size / 518 / 14) * 14)
        images = F.interpolate(images, size=(h, args.size), mode="bilinear", align_corners=False, antialias=True)
    try:
        commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    if commit != COMMIT:
        raise RuntimeError(f"Upstream revision mismatch: expected {COMMIT}, got {commit}")
    result = {"status": "started", "scope": "five-image feasibility pilot; no geometry ground truth",
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(), "upstream_commit": commit,
              "weight_revision": WEIGHT_REVISION, "weights": str(args.weights.resolve()),
              "precision": "FP32 weights, BF16 aggregator autocast, FP32 camera/depth heads",
              "shape": list(images.shape), "official_preprocess_shape": original_shape,
              "threshold": args.threshold, "anchor": names[0],
              "inputs": [{"file": str(p.relative_to(ROOT)), "evaluation_label": label,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p, label in zip(paths, labels)]}
    write_json(output / "results.json", result)
    print("Loading model and checkpoint", flush=True)
    t0 = time.perf_counter()
    model = VGGT().eval().requires_grad_(False)
    load_model(model, str(args.weights), strict=True, device="cpu")
    # Neither head is used for pose + unprojected depth; discard their weights.
    model.point_head = None
    model.track_head = None
    gc.collect()
    model = model.cuda()
    result["model_load_seconds"] = time.perf_counter() - t0
    try:
        result["noisy"], scores = forward(model, images, output, "noisy", probe=True)
        np.save(output / "layer_scores.npy", scores)
        kept = retained_indices(torch.from_numpy(scores[-1]), args.threshold)
        result["kept_indices"] = kept
        result["kept_names"] = [names[i] for i in kept]
        result["final_scores"] = dict(zip(names, map(float, scores[-1])))
        result["evaluation_only"] = {
            "distractor_rejection_rate": sum(i not in kept for i in [3, 4]) / 2,
            "clean_context_retention_rate": sum(i in kept for i in [1, 2]) / 2,
            "at_least_two_views": len(kept) >= 2,
            "geometry_accuracy": "unmeasured: no ground-truth poses/depth"}
        with (output / "layer_scores.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["layer_1_based"] + names)
            writer.writerows([[i + 1] + row.tolist() for i, row in enumerate(scores)])
        make_figure(output, images, names, scores, kept, labels, args.threshold)
        write_json(output / "results.json", result)
        if len(kept) >= 2:
            result["filtered"], _ = forward(model, images[kept], output, "filtered")
            result["two_pass_seconds"] = result["noisy"]["seconds"] + result["filtered"]["seconds"]
        else:
            result["filtered"] = {"status": "insufficient_views", "views": len(kept)}
        # Oracle is an evaluation reference only; labels never choose the filter.
        result["clean_oracle"], _ = forward(model, images[:3], output, "clean_oracle")
        result["status"] = "completed"
    except torch.cuda.OutOfMemoryError as error:
        result["status"] = "cuda_out_of_memory"
        result["error"] = str(error)
        write_json(output / "results.json", result)
        raise
    write_json(output / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
