"""Paired analysis of the fixed-input-size detail intervention."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_budget.planning import read_json, write_json


def load_rows(directory):
    if read_json(directory/"metadata.json")["status"] != "completed":
        raise ValueError(f"Incomplete run: {directory}")
    return [json.loads(line) for line in (directory/"results.jsonl").read_text().splitlines()]


def analyze(pilot, controls, output, scenes):
    rows, regression, provenance = [], {}, {}
    for scene in scenes:
        base = load_rows(pilot/scene)
        ref = next(r for r in base if r["views"] == 4 and r["long_edge"] == 518 and r["seed"] == 0)
        repeated = load_rows(controls/scene/"native_repeat")[0]
        if repeated["status"] != "ok":
            raise ValueError("Native numerical regression reference failed")
        deviations = {}
        with np.load(pilot/scene/f"{ref['id']}.npz") as old, np.load(controls/scene/"native_repeat"/f"{repeated['id']}.npz") as new:
            for key in old.files:
                deviations[key] = float(np.max(np.abs(old[key]-new[key])))
                np.testing.assert_allclose(old[key], new[key], rtol=1e-5, atol=1e-6)
        regression[scene] = {"maximum_absolute_array_differences": deviations,
                             "depth_absrel_difference": repeated["depth"]["abs_rel"]-ref["depth"]["abs_rel"]}
        for detail in (224, 336):
            directory = controls/scene/f"detail_{detail}"
            provenance[f"{scene}_detail_{detail}"] = read_json(directory/"metadata.json")
            for row in load_rows(directory):
                if row["status"] != "ok":
                    raise ValueError("A detail control failed; report it explicitly")
                native = next(r for r in base if r["views"] == 4 and r["long_edge"] == 518 and r["seed"] == row["seed"])
                small = next(r for r in base if r["views"] == 4 and r["long_edge"] == detail and r["seed"] == row["seed"])
                if not row["view_ids"] == native["view_ids"] == small["view_ids"]:
                    raise ValueError("Paired detail control changed the input subset/order")
                masks = [tuple(q["valid_pixels"] for q in r["depth"]["queries"]) for r in (row, native, small)]
                if len(set(masks)) != 1:
                    raise ValueError("Paired detail control changed the GT mask")
                rows.append({"scene": scene, "seed": row["seed"], "detail_long_edge": detail,
                             "native_518_absrel": native["depth"]["abs_rel"],
                             "low_detail_at_518_absrel": row["depth"]["abs_rel"],
                             "native_small_canvas_absrel": small["depth"]["abs_rel"],
                             "detail_loss_effect": row["depth"]["abs_rel"]-native["depth"]["abs_rel"],
                             "resize_to_518_effect": row["depth"]["abs_rel"]-small["depth"]["abs_rel"],
                             "control_row": row})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"detail_controls.json", {"interpretation": "development diagnostic, not an equal-budget method comparison",
                                              "native_regression": regression, "metadata": provenance, "pairs": rows})
    fields = [k for k in rows[0] if k != "control_row"]
    with (output/"detail_controls.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)
    for scene in scenes:
        for detail in (224, 336):
            group = [r for r in rows if r["scene"] == scene and r["detail_long_edge"] == detail]
            print(scene, detail, {k: round(float(np.mean([r[k] for r in group])), 5)
                                 for k in ("native_518_absrel", "low_detail_at_518_absrel", "native_small_canvas_absrel")})
    print("Native repeats passed numerical equivalence:", regression)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(scenes), figsize=(13, 4.8), sharey=True, squeeze=False)
    for ax, scene in zip(axes[0], scenes):
        a = [r for r in rows if r["scene"] == scene and r["detail_long_edge"] == 224]
        b = [r for r in rows if r["scene"] == scene and r["detail_long_edge"] == 336]
        values = [[r[key] for r in group] for group, key in (
            (a, "native_small_canvas_absrel"), (a, "low_detail_at_518_absrel"),
            (b, "native_small_canvas_absrel"), (b, "low_detail_at_518_absrel"), (a, "native_518_absrel"))]
        means = np.mean(values, axis=1)
        ranges = np.array([means-np.min(values, axis=1), np.max(values, axis=1)-means])
        ax.bar(np.arange(5), means, yerr=ranges, capsize=4,
               color=["#9ca3af", "#2878b5", "#9ca3af", "#2878b5", "#8a4daf"], alpha=0.85)
        for i, group in enumerate(values):
            ax.scatter(i+np.linspace(-0.08, 0.08, len(group)), group, s=25, c="black", zorder=3)
        ax.set_xticks(np.arange(5), ["224 input\nnative", "224 detail\n518 input", "336 input\nnative",
                                    "336 detail\n518 input", "518 input\nnative"], fontsize=9)
        ax.set_title(scene)
        ax.set_ylabel("Query depth AbsRel (lower is better)")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Same 4 views: input-grid effects persist without added scene detail")
    fig.text(0.5, 0.02, "Bars: mean of 3 subsets; dots: seeds; whiskers: min/max, not confidence intervals. Enlarged inputs still pay 518-size compute.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.savefig(output/"detail_controls.png", dpi=180)
    fig.savefig(output/"detail_controls.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, default=Path("outputs/pilot_v1"))
    parser.add_argument("--controls", type=Path, default=Path("outputs/detail_controls_v1"))
    parser.add_argument("--output", type=Path, default=Path("results/pilot_20261128"))
    parser.add_argument("--scenes", nargs="+", default=["pipes", "courtyard"])
    args = parser.parse_args()
    analyze(args.pilot, args.controls, args.output, args.scenes)
