"""Validate and remap official distorted ETH3D depth to pinhole query images.

COLMAP image coordinates put the first pixel center at (0.5, 0.5).
Depth is optical-axis z, so identical camera poses need no depth rescaling.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from .data import import_eth3d
from .metrics import quaternion_rotation
from .planning import write_json


def read_calibration(folder):
    import pycolmap
    folder = Path(folder)
    cameras, images = {}, {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        cameras[int(f[0])] = pycolmap.Camera(model=f[1], width=int(f[2]), height=int(f[3]),
                                           params=list(map(float, f[4:])))
    lines = iter((folder / "images.txt").read_text().splitlines())
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split(maxsplit=9)
        next(lines, None)
        images[Path(f[9]).name] = {
            "camera_id": int(f[8]), "name": f[9],
            "w2c": np.column_stack([quaternion_rotation(list(map(float, f[1:5]))),
                                    list(map(float, f[5:8]))])}
    return cameras, images


def original_coordinates(pinhole, distorted, x_indices, y_indices):
    """Map array pixel indices to distorted array coordinates (zero-centered)."""
    centers = np.stack(np.broadcast_arrays(x_indices + 0.5, y_indices + 0.5), axis=-1)
    shape = centers.shape
    rays = pinhole.cam_from_img(centers.reshape(-1, 2))
    rays = np.column_stack([rays, np.ones(len(rays))])
    return (distorted.img_from_cam(rays) - 0.5).reshape(shape)


def nearest_depth(depth, coordinates):
    """Never clamp missing geometry onto the image edge or fill invalid holes."""
    finite = np.isfinite(coordinates).all(axis=-1)
    indices = np.floor(np.where(finite[..., None], coordinates, -2) + 0.5).astype(np.int64)
    x, y = indices[..., 0], indices[..., 1]
    valid = finite & (x >= 0) & (x < depth.shape[1]) & (y >= 0) & (y < depth.shape[0])
    result = np.full(valid.shape, np.inf, dtype=np.float32)
    result[valid] = depth[y[valid], x[valid]]
    result[~np.isfinite(result) | (result <= 0)] = np.inf
    return result


def photometric_check(original_path, undistorted_path, pinhole, distorted):
    """Independent RGB check against the provider's undistorted image."""
    with Image.open(original_path) as image:
        original = np.asarray(image.convert("RGB"))
    with Image.open(undistorted_path) as image:
        target = np.asarray(image.convert("RGB"))
    if original.shape[:2] != (distorted.height, distorted.width):
        raise ValueError("Original RGB and distorted calibration disagree")
    xx, yy = np.meshgrid(np.arange(8, pinhole.width-8, 16), np.arange(8, pinhole.height-8, 16))
    xy = original_coordinates(pinhole, distorted, xx, yy)
    valid = (np.isfinite(xy).all(axis=-1) & (xy[..., 0] >= 1) & (xy[..., 1] >= 1)
             & (xy[..., 0] < original.shape[1]-2) & (xy[..., 1] < original.shape[0]-2))
    x, y = xy[valid].T
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    wx, wy = (x-x0)[:, None], (y-y0)[:, None]
    sampled = ((1-wy)*((1-wx)*original[y0, x0] + wx*original[y0, x0+1])
               + wy*((1-wx)*original[y0+1, x0] + wx*original[y0+1, x0+1]))
    error = np.abs(sampled-target[yy[valid], xx[valid]])
    centers = np.column_stack([xx[valid], yy[valid]]) + 0.5
    rays = distorted.cam_from_img(xy[valid]+0.5)
    back = pinhole.img_from_cam(np.column_stack([rays, np.ones(len(rays))]))
    roundtrip = np.linalg.norm(back-centers, axis=1)
    record = {"sampled_pixels": int(valid.sum()), "rgb_mae_255": float(error.mean()),
              "rgb_p95_abs_255": float(np.percentile(error, 95)),
              "ray_roundtrip_max_pixels": float(roundtrip.max())}
    # Conservative gross-misalignment gates, fixed before any model evaluation.
    if record["rgb_mae_255"] > 10 or record["ray_roundtrip_max_pixels"] > 0.01:
        raise ValueError(f"Depth coordinate validation failed: {record}")
    return record


def prepare_scene(root, scene, output, query_count=3):
    import pycolmap
    root, output = Path(root).resolve(), Path(output).resolve()
    u = root/scene/"dslr_undistorted"/scene
    d = root/scene/"dslr_jpg"/scene
    g = root/scene/"dslr_depth"/scene/"ground_truth_depth"
    manifest = import_eth3d(scene, u/"dslr_calibration_undistorted/cameras.txt",
                            u/"dslr_calibration_undistorted/images.txt", u/"images", query_count)
    uc, ui = read_calibration(u/"dslr_calibration_undistorted")
    dc, di = read_calibration(d/"dslr_calibration_jpg")
    aligned = root/scene/"aligned_queries"
    aligned.mkdir(parents=True, exist_ok=True)
    checks = []
    for view in manifest["views"]:
        name = Path(view["name"]).name
        original, target = di[name], ui[name]
        if not np.allclose(original["w2c"], target["w2c"], rtol=0, atol=1e-8):
            raise ValueError("Depth remapping requires identical camera poses")
        if view["id"] not in manifest["query_ids"]:
            continue
        pinhole, distorted = uc[target["camera_id"]], dc[original["camera_id"]]
        check = photometric_check(d/"images"/original["name"], view["image"], pinhole, distorted)
        raw_path = g/original["name"]
        if raw_path.stat().st_size != distorted.width*distorted.height*4:
            raise ValueError("ETH3D raw float32 depth dimensions disagree")
        depth = np.memmap(raw_path, mode="r", dtype="<f4", shape=(distorted.height, distorted.width))
        path = aligned/f"{name}.npy"
        result = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                           shape=(pinhole.height, pinhole.width))
        for start in range(0, pinhole.height, 64):
            ys = np.arange(start, min(start+64, pinhole.height))[:, None]
            xs = np.arange(pinhole.width)[None, :]
            result[start:start+len(ys)] = nearest_depth(depth, original_coordinates(pinhole, distorted, xs, ys))
        result.flush()
        valid = np.isfinite(result) & (result > 0)
        check.update(view_id=view["id"], name=name, native_shape=list(result.shape),
                     valid_depth_fraction=float(valid.mean()),
                     depth_p01_p99=np.percentile(result[valid], [1, 99]).tolist())
        if valid.mean() < 0.01:
            raise ValueError("Insufficient valid GT; inspect data instead of silently evaluating")
        checks.append(check)
        view.update(depth_npy=str(path), depth_alignment_verified=True)
        print({"scene": scene, **check}, flush=True)
        del result, depth
    manifest["ground_truth"] = "camera poses and distortion-aware optical-z depth on common query images"
    manifest["depth_alignment"] = {
        "method": "pinhole pixel centers -> rays -> original distorted camera; nearest depth, no hole filling",
        "pycolmap": pycolmap.__version__, "checks": checks,
        "validation": "identical poses for every image; provider RGB warp and inverse-ray roundtrip for each query"}
    write_json(output, manifest)
    write_json(output.with_suffix(".alignment.json"), manifest["depth_alignment"])
    return manifest
