"""Geometry for common-query evaluation. Does not modify frozen inference code."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def unproject(uv, depth, intrinsics, w2c):
    """uv and K must use the same pixel-center convention; depth is optical z."""
    uv, depth = np.asarray(uv, dtype=np.float64), np.asarray(depth, dtype=np.float64)
    k, pose = np.asarray(intrinsics, dtype=np.float64), np.asarray(w2c, dtype=np.float64)
    if uv.shape != (len(depth), 2) or k.shape != (3, 3) or pose.shape != (3, 4):
        raise ValueError("Unexpected geometry dimensions")
    if not all(np.isfinite(x).all() for x in (uv, depth, k, pose)) or (depth <= 0).any():
        raise ValueError("Invalid geometry on the fixed evaluation mask")
    if not np.allclose(pose[:, :3] @ pose[:, :3].T, np.eye(3), atol=1e-5):
        raise ValueError("Camera rotation is not orthonormal")
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T
    camera = rays * (depth / rays[:, 2])[:, None]
    return (camera-pose[:, 3]) @ pose[:, :3]


def truth_samples(truth, view, edge=518):
    """Same grid/mask as frozen depth scoring; native COLMAP centers use +0.5."""
    ow, oh = view["width"], view["height"]
    if truth.shape != (oh, ow):
        raise ValueError("Native GT dimensions disagree")
    ew, eh = max(1, round(ow*edge/max(ow, oh))), max(1, round(oh*edge/max(ow, oh)))
    xs, ys = (np.arange(ew)+.5)*ow/ew-.5, (np.arange(eh)+.5)*oh/eh-.5
    gt = truth[np.clip(np.rint(ys).astype(int), 0, oh-1)[:, None],
               np.clip(np.rint(xs).astype(int), 0, ow-1)[None, :]]
    valid = np.isfinite(gt) & (gt > 0)
    if not valid.any():
        raise ValueError("No valid query GT")
    uu, vv = np.meshgrid(xs+.5, ys+.5)
    uv = np.column_stack((uu[valid], vv[valid]))
    z = gt[valid].astype(np.float64)
    return {"uv_native": uv, "depth": z, "valid_flat": np.flatnonzero(valid),
            "grid_shape": (eh, ew), "points": unproject(uv, z, view["K"], view["w2c"])}


def predicted_samples(depth, transform, uv_native, intrinsics, w2c):
    """Sample depth with frozen edge replication; rays retain common pixel centers."""
    if depth.shape != (transform["long_edge"],)*2:
        raise ValueError("Saved depth shape does not match transform")
    scale = np.array([transform["resized_width"]/transform["original_width"],
                      transform["resized_height"]/transform["original_height"]])
    offset = np.array([transform["left"], transform["top"]])
    uv = uv_native*scale-.5+offset
    sample = np.clip(uv, offset, offset+np.array([transform["resized_width"], transform["resized_height"]])-1)
    x0, y0 = np.floor(sample).astype(int).T
    x1, y1 = np.minimum(x0+1, depth.shape[1]-1), np.minimum(y0+1, depth.shape[0]-1)
    wx, wy = (sample-np.floor(sample)).T
    z = (1-wy)*((1-wx)*depth[y0, x0]+wx*depth[y0, x1])+wy*((1-wx)*depth[y1, x0]+wx*depth[y1, x1])
    return unproject(uv, z, intrinsics, w2c), z


def align_similarity(predicted, truth):
    """Umeyama: one Sim(3), no reflections, using all known pixel correspondences."""
    x, y = np.asarray(predicted, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError("Matched 3D points required")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite alignment points")
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x-mx, y-my
    cov = yc.T @ xc / len(x)
    u, singular, vt = np.linalg.svd(cov)
    if singular[0] <= 0 or singular[1] < singular[0]*1e-12:
        raise ValueError("Degenerate alignment: fewer than two independent directions")
    signs = np.ones(3)
    signs[-1] = 1 if np.linalg.det(u @ vt) > 0 else -1
    rotation = (u*signs) @ vt
    scale = float(np.dot(singular, signs) / np.mean(np.sum(xc*xc, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Nonpositive alignment scale")
    translation = my-scale*(rotation @ mx)
    aligned = scale*(x @ rotation.T)+translation
    return aligned, {"scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist(),
                     "singular_values": singular.tolist(), "det_rotation": float(np.linalg.det(rotation))}


def distances(aligned, truth, workers=1, truth_tree=None):
    """Exact bidirectional NN, with unsquared distances and no rejection threshold."""
    p, g = np.asarray(aligned, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if not len(p) or not len(g) or not np.isfinite(p).all() or not np.isfinite(g).all():
        raise ValueError("Nonempty finite point sets required")
    tree = cKDTree(g) if truth_tree is None else truth_tree
    accuracy = tree.query(p, k=1, eps=0, p=2, workers=workers)[0]
    completeness = cKDTree(p).query(g, k=1, eps=0, p=2, workers=workers)[0]
    return accuracy, completeness
