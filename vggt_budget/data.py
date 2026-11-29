"""Undistorted RGB/camera import and explicit pixel transforms."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from .metrics import quaternion_rotation


def import_eth3d(scene, cameras_path, images_path, image_root, query_count=3):
    cameras = {}
    for line in Path(cameras_path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        camera_id, model, width, height = fields[:4]
        if model not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError("Use ETH3D UNDISTORTED RGB/calibration. Distorted cameras are not accepted.")
        params = list(map(float, fields[4:]))
        fx, fy, cx, cy = params if model == "PINHOLE" else (params[0], params[0], params[1], params[2])
        cameras[int(camera_id)] = {"width": int(width), "height": int(height),
                                   "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]}
    lines = iter(Path(images_path).read_text().splitlines())
    views = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split(maxsplit=9)
        if len(f) != 10:
            raise ValueError("Invalid COLMAP images.txt pose line")
        # The next physical line is observations; it may be empty.
        next(lines, None)
        camera = cameras[int(f[8])]
        image = (Path(image_root) / f[9]).resolve()
        if not image.is_file():
            raise FileNotFoundError(f"Image root must resolve the COLMAP name {f[9]}: {image}")
        with Image.open(image) as pil:
            if pil.size != (camera["width"], camera["height"]):
                raise ValueError(f"RGB and calibration dimensions disagree: {image}")
        rt = np.column_stack([quaternion_rotation(list(map(float, f[1:5]))), list(map(float, f[5:8]))])
        views.append({"id": f[0], "image": str(image), "name": f[9], "K": camera["K"],
                      "width": camera["width"], "height": camera["height"], "w2c": rt.tolist()})
    views.sort(key=lambda v: int(v["id"]))
    if len(views) < query_count:
        raise ValueError("Too few images for common query views")
    # Transparent starting rule; inspect and freeze during development before testing.
    query_indices = np.linspace(0, len(views)-1, query_count).round().astype(int)
    return {"schema_version": 1, "scene": scene, "dataset": "ETH3D high-res training",
            "ground_truth": "camera-only; depth alignment not yet verified",
            "query_ids": [views[i]["id"] for i in query_indices], "views": views}


def letterbox(image_path, long_edge, detail_long_edge=None):
    """Resize directly from native RGB, preserve aspect, white-pad to a square.

    Pixel-center mapping is x'=(x+0.5)*scale_x-0.5+left (likewise y).
    This avoids changing field of view across input resolutions.
    """
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        width, height = image.size
        factor = long_edge / max(width, height)
        new_w, new_h = max(1, round(width*factor)), max(1, round(height*factor))
        left, top = (long_edge-new_w)//2, (long_edge-new_h)//2
        if detail_long_edge is not None:
            if not 1 <= detail_long_edge < long_edge:
                raise ValueError("Detail-control edge must be smaller than the input canvas")
            low_scale = detail_long_edge / max(width, height)
            image = image.resize((max(1, round(width*low_scale)), max(1, round(height*low_scale))),
                                 Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (long_edge, long_edge), color=(255, 255, 255))
        canvas.paste(image.resize((new_w, new_h), Image.Resampling.BICUBIC), (left, top))
        pixels = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0
    transform = {"original_width": width, "original_height": height,
                 "resized_width": new_w, "resized_height": new_h,
                 "left": left, "top": top, "long_edge": long_edge}
    if detail_long_edge is not None:
        transform["detail_long_edge"] = detail_long_edge
    return pixels, transform


def depth_on_common_grid(prediction, truth, transform, eval_long_edge):
    """Evaluate all resolutions at the same native-image coordinates.

    GT uses nearest-neighbor (preserving invalid samples); prediction uses
    bilinear sampling. Requires a depth map already aligned to undistorted RGB.
    """
    ow, oh = transform["original_width"], transform["original_height"]
    if truth.shape != (oh, ow):
        raise ValueError("Depth is not aligned to the native RGB dimensions")
    if prediction.shape != (transform["long_edge"],)*2:
        raise ValueError("Prediction shape differs from the recorded input canvas")
    ew, eh = max(1, round(ow*eval_long_edge/max(ow, oh))), max(1, round(oh*eval_long_edge/max(ow, oh)))
    xs, ys = (np.arange(ew)+0.5)*ow/ew-0.5, (np.arange(eh)+0.5)*oh/eh-0.5
    truth_grid = truth[np.clip(np.rint(ys).astype(int), 0, oh-1)[:, None],
                       np.clip(np.rint(xs).astype(int), 0, ow-1)[None, :]]
    xp = (xs+0.5)*transform["resized_width"]/ow-0.5+transform["left"]
    yp = (ys+0.5)*transform["resized_height"]/oh-0.5+transform["top"]
    # Edge replication within the image content, not the padded border.
    xp = np.clip(xp, transform["left"], transform["left"]+transform["resized_width"]-1)
    yp = np.clip(yp, transform["top"], transform["top"]+transform["resized_height"]-1)
    x0, y0 = np.floor(xp).astype(int), np.floor(yp).astype(int)
    x1, y1 = np.minimum(x0+1, prediction.shape[1]-1), np.minimum(y0+1, prediction.shape[0]-1)
    wx, wy = (xp-x0)[None, :], (yp-y0)[:, None]
    sampled = ((1-wy)*((1-wx)*prediction[y0[:, None], x0]+wx*prediction[y0[:, None], x1])
               + wy*((1-wx)*prediction[y1[:, None], x0]+wx*prediction[y1[:, None], x1]))
    return sampled, truth_grid
