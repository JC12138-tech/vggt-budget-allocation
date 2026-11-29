"""Evaluation-only geometry; no ground truth is passed into VGGT."""
from __future__ import annotations

from itertools import combinations
import numpy as np


def quaternion_rotation(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Invalid Hamilton quaternion [w,x,y,z]")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ])


def pose_errors(predicted_w2c, truth_w2c, eps=1e-8):
    predicted, truth = np.asarray(predicted_w2c), np.asarray(truth_w2c)
    if predicted.shape != truth.shape or predicted.ndim != 3 or predicted.shape[1:] != (3, 4):
        raise ValueError("Camera arrays must both be [N,3,4]")
    if len(truth) < 2 or not np.isfinite(predicted).all() or not np.isfinite(truth).all():
        raise ValueError("At least two finite camera poses required")
    pairs = []
    for i, j in combinations(range(len(truth)), 2):
        rp = predicted[j, :, :3] @ predicted[i, :, :3].T
        rg = truth[j, :, :3] @ truth[i, :, :3].T
        tp = predicted[j, :, 3] - rp @ predicted[i, :, 3]
        tg = truth[j, :, 3] - rg @ truth[i, :, 3]
        rot = np.degrees(np.arccos(np.clip((np.trace(rp @ rg.T) - 1) / 2, -1, 1)))
        normp, normg = np.linalg.norm(tp), np.linalg.norm(tg)
        trans = None if min(normp, normg) < eps else float(np.degrees(
            np.arccos(np.clip(np.dot(tp, tg) / (normp * normg), -1, 1))))
        pairs.append({"i": i, "j": j, "rotation_deg": float(rot), "translation_direction_deg": trans})
    translations = [p["translation_direction_deg"] for p in pairs if p["translation_direction_deg"] is not None]
    return {"rotation_mean_deg": float(np.mean([p["rotation_deg"] for p in pairs])),
            "translation_direction_mean_deg": float(np.mean(translations)) if translations else None,
            "degenerate_translation_pairs": len(pairs) - len(translations), "pairs": pairs}


def depth_errors(predictions, truths):
    if len(predictions) != len(truths) or not truths:
        raise ValueError("Matched nonempty lists of query depth maps required")
    valid_pairs = []
    for pred, truth in zip(predictions, truths):
        pred, truth = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
        if pred.shape != truth.shape:
            raise ValueError("Depth grids must match")
        valid = np.isfinite(truth) & (truth > 0)
        if not valid.any():
            raise ValueError("Query has no valid ground-truth depth")
        if not (np.isfinite(pred[valid]) & (pred[valid] > 0)).all():
            raise ValueError("Invalid predicted depth on the fixed GT mask; cannot drop difficult pixels")
        valid_pairs.append((pred[valid], truth[valid]))
    # One shared positive scale, never independently aligned per image.
    scale = float(np.median(np.concatenate([g / p for p, g in valid_pairs])))
    rows = []
    for p, g in valid_pairs:
        aligned = scale * p
        rows.append({"abs_rel": float(np.mean(np.abs(aligned - g) / g)),
                     "delta_1_25": float(np.mean(np.maximum(aligned / g, g / aligned) < 1.25)),
                     "valid_pixels": len(g)})
    return {"shared_scale": scale, "abs_rel": float(np.mean([r["abs_rel"] for r in rows])),
            "delta_1_25": float(np.mean([r["delta_1_25"] for r in rows])), "queries": rows}
