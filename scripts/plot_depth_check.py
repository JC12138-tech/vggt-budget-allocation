"""Local-only RGB/GT/prediction inspection; not a surface reconstruction metric."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_budget.data import depth_on_common_grid
from vggt_budget.planning import read_json


def plot(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plan = read_json(directory/"plan.json")
    rows = [json.loads(line) for line in (directory/"results.jsonl").read_text().splitlines()]
    examples = [next(r for r in rows if r["status"] == "ok" and r["views"] == 4
                     and r["seed"] == 0 and r["long_edge"] == edge) for edge in (224, 518)]
    lookup = {v["id"]: v for v in plan["manifest"]["views"]}
    grids = []
    for row in examples:
        with np.load(directory/f"{row['id']}.npz") as arrays:
            transforms = read_json(directory/f"{row['id']}.transforms.json")
            group = []
            for q in row["query_ids"]:
                index = row["view_ids"].index(q)
                pred, gt = depth_on_common_grid(arrays["depth"][index], np.load(lookup[q]["depth_npy"], mmap_mode="r"),
                                                transforms[index], plan["config"]["eval_long_edge"])
                group.append((pred*row["depth"]["shared_scale"], gt))
            grids.append(group)
    values = np.concatenate([g[np.isfinite(g)] for _, g in grids[0]])
    vmin, vmax = np.percentile(values, [1, 99])
    fig, axes = plt.subplots(3, 4, figsize=(14, 7.8), layout="constrained")
    cmap = plt.colormaps["viridis"].copy()
    cmap.set_bad("#cccccc")
    for i, q in enumerate(examples[0]["query_ids"]):
        gt = grids[0][i][1]
        with Image.open(lookup[q]["image"]) as im:
            rgb = im.convert("RGB").resize((gt.shape[1], gt.shape[0]), Image.Resampling.BICUBIC)
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title(f"Query {q}: RGB")
        artists = [np.ma.masked_invalid(gt), grids[0][i][0], grids[1][i][0]]
        labels = ["Laser GT (gray = missing)", "4 views, R=224", "4 views, R=518"]
        for j, (array, label) in enumerate(zip(artists, labels), 1):
            img = axes[i, j].imshow(array, vmin=vmin, vmax=vmax, cmap=cmap)
            axes[i, j].set_title(label)
        for ax in axes[i]:
            ax.set_axis_off()
    fig.colorbar(img, ax=axes[:, 1:].ravel().tolist(), shrink=0.75, label="Optical-axis depth (m)")
    fig.suptitle(f"{plan['scene']}: fixed seed 0; one shared depth scale across queries per setting", fontsize=13)
    fig.savefig(directory/"depth_check.png", dpi=150)
    plt.close(fig)
    print(directory/"depth_check.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    plot(parser.parse_args().run)
