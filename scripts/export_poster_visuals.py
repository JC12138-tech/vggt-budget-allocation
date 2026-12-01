"""Real saved VGGT predictions -> colored point clouds and poster illustrations.

CPU post-processing only. Never modifies the frozen experiment or fits geometry
to ground truth. PLY files contain points (no surface triangles).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.data import letterbox, depth_on_common_grid

SCENES = ("office", "terrace", "relief", "playground", "delivery_area", "electro")
DEST = ROOT / "results/poster_visuals"
LOCAL = ROOT / "outputs/poster_visuals"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows_for(scene):
    directory = ROOT / "outputs/formal_v1" / scene
    return [json.loads(x) for x in (directory / "results.jsonl").read_text(encoding="utf-8").splitlines()]


def setting(scene, views=8, edge=518, detail=None):
    return next(r for r in rows_for(scene) if r["status"] == "ok" and r["views"] == views
                and r["long_edge"] == edge and r["seed"] == 0 and r.get("detail_long_edge") == detail)


def unproject(depth, k, w2c, u, v):
    z = depth[v, u]
    camera = np.column_stack(((u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z))
    return (camera-w2c[:, 3]) @ w2c[:, :3]


def cloud(scene, row, step=2, query_only=False, first_only=False):
    folder = ROOT / "outputs/formal_v1" / scene
    plan = read(folder / "plan.json")
    lookup = {v["id"]: v for v in plan["manifest"]["views"]}
    transforms = read(folder / (row["id"]+".transforms.json"))
    with np.load(folder / (row["id"]+".npz")) as arrays:
        depths = arrays["depth"]
        extrinsics, intrinsics = arrays["extrinsics_w2c"], arrays["intrinsics"]
        xyz, colors = [], []
        for i, vid in enumerate(row["view_ids"]):
            if first_only and i != 0:
                continue
            if query_only and vid not in row["query_ids"]:
                continue
            rgb, transform = letterbox(lookup[vid]["image"], row["long_edge"], row.get("detail_long_edge"))
            assert transform == transforms[i], "RGB preprocessing must match the saved prediction"
            tr = transforms[i]
            vv, uu = np.mgrid[tr["top"]:tr["top"]+tr["resized_height"]:step,
                              tr["left"]:tr["left"]+tr["resized_width"]:step]
            u, v = uu.ravel(), vv.ravel()
            valid = np.isfinite(depths[i, v, u]) & (depths[i, v, u] > 1e-8)
            u, v = u[valid], v[valid]
            points = unproject(depths[i], intrinsics[i], extrinsics[i], u, v)
            # Check reprojection against original pixel/depth coordinates.
            reproj = points @ extrinsics[i, :, :3].T + extrinsics[i, :, 3]
            assert np.max(np.abs(reproj[:, 2]-depths[i, v, u])) < 1e-4*max(1, float(depths[i].max()))
            assert np.max(np.abs(reproj[:, 0]/reproj[:, 2]*intrinsics[i, 0, 0]+intrinsics[i, 0, 2]-u)) < .002
            assert np.max(np.abs(reproj[:, 1]/reproj[:, 2]*intrinsics[i, 1, 1]+intrinsics[i, 1, 2]-v)) < .002
            xyz.append(points)
            colors.append(np.rint(rgb[:, v, u].T*255).astype(np.uint8))
        first_points = len(xyz[0])
        xyz, colors = np.concatenate(xyz), np.concatenate(colors)
        # Canonical display coordinates: first predicted camera, median depth = 1.
        first = transforms[0]
        d0 = depths[0, first["top"]:first["top"]+first["resized_height"],
                    first["left"]:first["left"]+first["resized_width"]]
        scale = float(np.median(d0[np.isfinite(d0) & (d0 > 1e-8)]))
        canonical = (xyz @ extrinsics[0, :, :3].T + extrinsics[0, :, 3]) / scale
    return canonical.astype(np.float32), colors, {"median_first_camera_depth": scale,
            "first_camera_w2c": extrinsics[0].tolist(), "sampling_stride": step,
            "query_only": query_only, "first_only": first_only, "points": len(xyz),
            "first_view_points": first_points, "setting_id": row["id"]}


def projected(points, yaw=12., pitch=-5., distance=1.25):
    a, b = np.deg2rad([yaw, pitch])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    camera = (points-np.array([0., 0., 1.])) @ (rx@ry).T
    camera[:, 2] += distance
    good = camera[:, 2] > .05
    return camera[good, :2]/camera[good, 2:], camera[good, 2], good


def display_bounds(points):
    xy, _, _ = projected(points)
    low, high = np.percentile(xy, [1, 99], axis=0)
    middle = (low+high)/2
    size = (high-low)*1.12
    return np.r_[middle, size].tolist()


def render(points, colors, size=(1600, 1200), bounds=None, yaw=12., pitch=-5., distance=1.25, dark=False):
    """Perspective point splats with a depth buffer; no mesh or inpainting."""
    xy, depth, good = projected(points, yaw, pitch, distance)
    color = colors[good]
    bounds = display_bounds(points) if bounds is None else bounds
    cx, cy, sx, sy = bounds
    width, height = size
    zoom = min((width-60)/sx, (height-60)/sy)
    u = np.rint((xy[:, 0]-cx)*zoom+width/2).astype(int)
    v = np.rint((xy[:, 1]-cy)*zoom+height/2).astype(int)
    radius = max(2, round(width/450))
    valid = (u >= radius) & (u < width-radius) & (v >= radius) & (v < height-radius)
    u, v, z, c = u[valid], v[valid], depth[valid].astype(np.float32), color[valid]
    # Sorting far to near makes the final assignment at a pixel the nearest point.
    order = np.argsort(-z, kind="stable")
    u, v, c, z = u[order], v[order], c[order], z[order]
    zbuf = np.full(width*height, np.inf, dtype=np.float32)
    bg = (15, 23, 37) if dark else (247, 249, 252)
    out = np.empty((width*height, 3), np.uint8)
    out[:] = bg
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            index = (v+dy)*width+u+dx
            np.minimum.at(zbuf, index, z)
            closer = z <= zbuf[index]
            out[index[closer]] = c[closer]
    return Image.fromarray(out.reshape(height, width, 3))


def write_ply(path, points, colors):
    data = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, name in enumerate(("x", "y", "z")):
        data[name] = points[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        data[name] = colors[:, i]
    header = ("ply\nformat binary_little_endian 1.0\ncomment VGGT predicted colored points; no mesh faces; "
              "first predicted camera frame; median depth normalized to 1\n"
              f"element vertex {len(data)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(data.tobytes())
    assert path.stat().st_size == len(header.encode("ascii"))+15*len(points)


def preview():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    LOCAL.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(18, 11), layout="constrained")
    for i, scene in enumerate(SCENES):
        row = setting(scene)
        points, colors, meta = cloud(scene, row)
        np.savez_compressed(LOCAL / (scene+"_preview.npz"), points=points, colors=colors)
        folder = ROOT / "outputs/formal_v1" / scene
        plan = read(folder / "plan.json")
        rgb = next(v["image"] for v in plan["manifest"]["views"] if v["id"] == row["query_ids"][0])
        with Image.open(rgb) as im:
            image = im.convert("RGB")
            image.thumbnail((850, 600))
        r, c = i//2, (i%2)*2
        axes[r, c].imshow(image)
        axes[r, c].set_title(scene+" | input view 1")
        axes[r, c+1].imshow(render(points, colors, (850, 640)))
        axes[r, c+1].set_title(f"8 views / 518 | {len(points):,} points")
        print(scene, row["id"], meta, flush=True)
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.savefig(LOCAL / "contact_sheet.png", dpi=120)
    plt.close(fig)


def angles():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), layout="constrained")
    for i, scene in enumerate(("office", "terrace", "relief")):
        row = setting(scene)
        points, colors, meta = cloud(scene, row)
        count = len(points)//row["views"]
        bounds = display_bounds(points[:count])
        for j, (yaw, distance, first) in enumerate(((12, 1.25, False), (0, 1., False), (12, 1.25, True), (-12, 1.25, True))):
            p, c = (points[:count], colors[:count]) if first else (points, colors)
            axes[i, j].imshow(render(p, c, (900, 700), bounds=bounds, yaw=yaw, distance=distance))
            axes[i, j].set_title(f"{scene}: {'first' if first else 'all'} | yaw {yaw} | d {distance}")
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.savefig(LOCAL / "angles.png", dpi=100)
    plt.close(fig)


def plot_modules():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "figure.facecolor": "white", "savefig.facecolor": "white"})
    return plt


def save_figure(fig, name):
    fig.savefig(DEST / (name+".png"), dpi=240)
    fig.savefig(DEST / (name+".pdf"), dpi=240)


def query_data(scene, row):
    folder = ROOT / "outputs/formal_v1" / scene
    plan = read(folder / "plan.json")
    query = next(v for v in plan["manifest"]["views"] if v["id"] == row["query_ids"][0])
    index = row["view_ids"].index(query["id"])
    transform = read(folder / (row["id"]+".transforms.json"))[index]
    with np.load(folder / (row["id"]+".npz")) as arrays:
        pred, gt = depth_on_common_grid(arrays["depth"][index], np.load(query["depth_npy"], mmap_mode="r"), transform, 518)
    pred = pred * row["depth"]["shared_scale"]
    valid = np.isfinite(gt) & (gt > 0)
    error = np.full_like(pred, np.nan)
    error[valid] = np.abs(pred[valid]-gt[valid])/gt[valid]
    with Image.open(query["image"]) as image:
        rgb = image.convert("RGB").resize((gt.shape[1], gt.shape[0]), Image.Resampling.BICUBIC)
    return rgb, pred, gt, error


def budget_comparison():
    plt = plot_modules()
    choices = read(ROOT / "results/formal_v1/policy_choices.json")
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.5))
    fig.subplots_adjust(top=.78, bottom=.16, left=.018, right=.915, wspace=.10, hspace=.45)
    records = []
    for i, scene in enumerate(("relief", "delivery_area")):
        selected = [next(x for x in choices if x["scene"] == scene and x["seed"] == 0
                         and x["budget_seconds"] == 2 and x["policy"] == policy)
                    for policy in ("more_views", "more_pixels")]
        rows = [next(r for r in rows_for(scene) if r["id"] == x["selected_id"]) for x in selected]
        data = [query_data(scene, r) for r in rows]
        gt = data[0][2]
        lo, hi = np.percentile(gt[np.isfinite(gt) & (gt > 0)], [1, 99])
        axes[i, 0].imshow(data[0][0])
        axes[i, 0].set_title(scene.replace("_", " ")+"\nSame query image", loc="left", weight="bold")
        for j, (r, (_, pred, _, error)) in enumerate(zip(rows, data)):
            axes[i, j+1].imshow(pred, cmap="viridis", vmin=lo, vmax=hi)
            label = "More views" if j == 0 else "Larger input"
            axes[i, j+1].set_title(f"{label}: {r['views']} × {r['long_edge']}\n{r['inference_seconds']:.2f} s | AbsRel {r['depth']['abs_rel']:.3f}")
            cmap = plt.colormaps["magma"].copy()
            cmap.set_bad("#dce1e8")
            artist = axes[i, j+3].imshow(error, cmap=cmap, vmin=0, vmax=.5)
            axes[i, j+3].set_title(f"{label}: relative error\nThis view: {np.nanmean(error):.3f}")
            records.append({"scene": scene, "setting_id": r["id"], "policy": selected[j]["policy"],
                            "first_query_abs_rel": float(np.nanmean(error)), "three_query_abs_rel": r["depth"]["abs_rel"]})
    for ax in axes.ravel():
        ax.set_axis_off()
    cbax = fig.add_axes([.935, .23, .008, .50])
    fig.colorbar(artist, cax=cbax, extend="max", label="Relative depth error")
    fig.suptitle("Same 2-second budget cap, different allocations", x=.018, ha="left", fontsize=23, weight="bold")
    fig.text(.018, .885, "Saved formal predictions · seed 0 · one favorable example and the scene-level exception", fontsize=12, color="#526278")
    fig.text(.018, .065, "Depth colors share a range within each scene. Error uses the same GT pixels; gray = missing GT.\n"
             "AbsRel under configuration labels averages all 3 fixed queries. Displayed depth uses the frozen shared query scale.\n"
             "Both configurations satisfy the same time cap; their measured runtimes are not identical. Figures do not evaluate mesh quality.", fontsize=10, linespacing=1.5)
    save_figure(fig, "budget_comparison")
    plt.close(fig)
    return records


def detail_comparison():
    plt = plot_modules()
    scene = "relief"
    rows = [setting(scene, 4, 336), setting(scene, 4, 518, 336), setting(scene, 4, 518)]
    data = [query_data(scene, r) for r in rows]
    gt = data[0][2]
    lo, hi = np.percentile(gt[np.isfinite(gt) & (gt > 0)], [1, 99])
    labels = ["336 input\nnative detail", "518 input\n336-detail image upsampled", "518 input\nnative detail"]
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.1))
    fig.subplots_adjust(top=.75, bottom=.16, left=.03, right=.89, wspace=.08, hspace=.32)
    for j, (row, (_, pred, _, error)) in enumerate(zip(rows, data)):
        axes[0, j].imshow(pred, cmap="viridis", vmin=lo, vmax=hi)
        axes[0, j].set_title(labels[j]+f"\n3-query AbsRel {row['depth']['abs_rel']:.3f}")
        cmap = plt.colormaps["magma"].copy()
        cmap.set_bad("#dce1e8")
        artist = axes[1, j].imshow(error, cmap=cmap, vmin=0, vmax=.5)
        axes[1, j].set_title(f"Relative depth error | this view {np.nanmean(error):.3f}", fontsize=10)
    for ax in axes.ravel():
        ax.set_axis_off()
    cbax = fig.add_axes([.915, .20, .012, .50])
    fig.colorbar(artist, cax=cbax, extend="max", label="Relative depth error")
    fig.suptitle("Bigger input can help without new image detail", x=.03, ha="left", fontsize=20, weight="bold")
    fig.text(.03, .865, "relief · identical 4 images and order · seed 0 · same query and evaluation pixels", fontsize=11, color="#526278")
    fig.text(.03, .045, "Left → middle changes input size while retaining 336-level source detail. Middle → right changes source detail.\n"
             "This illustrates input-pipeline sensitivity; it does not identify a unique internal mechanism.\n"
             "The 518-input runs cost more. This panel is a controlled diagnostic, not an equal-cost comparison.", fontsize=10, linespacing=1.5)
    save_figure(fig, "detail_size_comparison")
    plt.close(fig)
    return [{"scene": scene, "setting_id": r["id"], "views": r["views"], "edge": r["long_edge"],
             "detail_edge": r.get("detail_long_edge"), "three_query_abs_rel": r["depth"]["abs_rel"]} for r in rows]


def build():
    plt = plot_modules()
    DEST.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    models, provenance = {}, {"kind": "post-processing saved formal predictions; no new inference", "clouds": []}
    fig, axes = plt.subplots(3, 4, figsize=(17.5, 10.5))
    fig.subplots_adjust(top=.86, bottom=.10, left=.015, right=.985, wspace=.045, hspace=.22)
    for i, scene in enumerate(SCENES):
        row = setting(scene)
        points, colors, meta = cloud(scene, row)
        first = points[:meta["first_view_points"]]
        bounds = display_bounds(first)
        ply = LOCAL / (scene+"_8views_518.ply")
        write_ply(ply, points, colors)
        rendered = render(points, colors, (1800, 1350), bounds=bounds)
        rendered.save(DEST / (scene+"_pointcloud.png"), dpi=(300, 300))
        folder = ROOT / "outputs/formal_v1" / scene
        plan = read(folder / "plan.json")
        rgb = next(v["image"] for v in plan["manifest"]["views"] if v["id"] == row["query_ids"][0])
        with Image.open(rgb) as image:
            image = image.convert("RGB")
            image.thumbnail((1200, 900))
        r, c = i//2, (i%2)*2
        axes[r, c].imshow(image)
        axes[r, c].set_title(scene.replace("_", " ")+" | one input", loc="left", weight="bold")
        axes[r, c+1].imshow(rendered)
        axes[r, c+1].set_title("Predicted 3D | local view", loc="left", color="#146d94")
        step = max(1, int(np.ceil(len(points)/120000)))
        models[scene] = {"id": row["id"], "points": len(points), "viewer_points": len(points[::step]),
                         "ply": ply.name, "local_bounds": bounds, "whole_bounds": display_bounds(points),
                         "xyz": base64.b64encode(points[::step].astype("<f4").tobytes()).decode(),
                         "rgb": base64.b64encode(colors[::step].tobytes()).decode()}
        meta.update(scene=scene, views=row["views"], long_edge=row["long_edge"], seed=row["seed"],
                    ply_file=ply.relative_to(ROOT).as_posix(), ply_sha256=hashlib.sha256(ply.read_bytes()).hexdigest(),
                    prediction_sha256=hashlib.sha256((folder / (row["id"]+".npz")).read_bytes()).hexdigest(),
                    render_bounds=bounds, yaw_degrees=12, pitch_degrees=-5, orbit_distance=1.25)
        provenance["clouds"].append(meta)
        if scene == "office":
            frames = [render(points, colors, (800, 600), bounds=bounds, yaw=float(a))
                      for a in np.r_[np.linspace(-12, 18, 12), np.linspace(18, -12, 12)]]
            frames[0].save(LOCAL / "office_orbit.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
        print(f"Exported {scene}: {len(points):,} colored points", flush=True)
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.suptitle("From real images to predicted 3D", x=.015, ha="left", fontsize=25, weight="bold")
    fig.text(.015, .907, "Six formal ETH3D scenes · frozen VGGT · 8 input images per scene · 518 × 518 canvas · seed 0", fontsize=12, color="#526278")
    fig.text(.015, .04, "Colored points = predicted depth + predicted cameras + input RGB. Local views of all 8 back-projected images; no mesh, GT alignment, or hole filling.\n"
             "All scenes use the same view rotation, point sampling and splat rule. Ghosting and missing surfaces remain visible; these previews are not a quality metric.", fontsize=10, linespacing=1.5)
    save_figure(fig, "reconstructions")
    plt.close(fig)
    template = (ROOT / "scripts/pointcloud_viewer.html").read_text(encoding="utf-8")
    (LOCAL / "viewer.html").write_text(template.replace("__MODELS__", json.dumps(models, separators=(",", ":"))), encoding="utf-8")
    provenance["budget_examples"] = budget_comparison()
    print("Rendered budget comparison", flush=True)
    provenance["detail_examples"] = detail_comparison()
    provenance["display_protocol"] = {"geometry": "predicted depth and predicted K/w2c only; OpenCV optical-axis depth",
        "normalization": "first predicted camera; divide by its median content depth, no GT",
        "filter": "only finite positive depths; remove letterbox padding; no confidence available",
        "sampling": "stride 2 in both pixel axes, same for all six hero clouds",
        "renderer": "perspective depth-buffered square point splats; no triangles, smoothing or inpainting",
        "local_crop": "bounds from 1st/99th projected percentiles of first camera points, 12% margin",
        "comparison_gt": "GT is used only for frozen scale-adjusted depth/error panels; never for cloud geometry",
        "selection": "all six scenes for gallery; relief plus delivery_area exception for budget examples; seed 0 throughout"}
    provenance["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (DEST / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
    print("Poster figures, PLYs and standalone offline viewer complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--angles", action="store_true")
    parser.add_argument("--panels-only", action="store_true", help="Re-render comparison panels after layout changes")
    args = parser.parse_args()
    if args.panels_only:
        provenance = read(DEST / "provenance.json")
        provenance["budget_examples"] = budget_comparison()
        provenance["detail_examples"] = detail_comparison()
        provenance["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (DEST / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
    elif args.angles:
        angles()
    elif args.preview:
        preview()
    else:
        build()
