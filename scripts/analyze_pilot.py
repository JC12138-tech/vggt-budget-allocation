"""Curate completed pilot runs and draw scientific figures without selecting a policy."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_budget.planning import read_json, write_json


def analyze(directories, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    destination.mkdir(parents=True, exist_ok=True)
    rows, provenance = [], {}
    for directory in directories:
        metadata, plan = read_json(directory/"metadata.json"), read_json(directory/"plan.json")
        if metadata["status"] != "completed":
            raise ValueError(f"Run incomplete: {directory}")
        raw = (directory/"results.jsonl").read_bytes()
        records = [json.loads(line) for line in raw.splitlines() if line]
        if len(records) != len(plan["configurations"]):
            raise ValueError("Curate the full pilot grid, including failed configurations")
        if any(r["status"] == "ok" and (r["depth_status"] != "evaluated" or r["pose_status"] != "evaluated") for r in records):
            raise ValueError("Successful real-data rows must include geometry metrics")
        # Masks must stay identical for every successful setting in a scene.
        masks = {tuple(q["valid_pixels"] for q in r["depth"]["queries"]) for r in records if r["status"] == "ok"}
        if len(masks) != 1:
            raise ValueError("Query GT masks changed between settings")
        rows.extend(records)
        scene = plan["scene"]
        provenance[scene] = {"metadata": metadata, "available_views": len(plan["manifest"]["views"]),
                             "query_ids": plan["manifest"]["query_ids"], "fixed_valid_pixels": list(next(iter(masks))),
                             "alignment": plan["manifest"]["depth_alignment"],
                             "raw_results_sha256": hashlib.sha256(raw).hexdigest(),
                             "status_counts": dict(Counter(r["status"] for r in records))}
    write_json(destination/"measurements.json", {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                                                "scope": "development pilot only; no held-out generalization claim",
                                                "provenance": provenance, "rows": rows})
    groups = defaultdict(list)
    for row in rows:
        groups[row["scene"], row["views"], row["long_edge"]].append(row)
    summary = []
    for (scene, views, edge), group in sorted(groups.items()):
        ok = [r for r in group if r["status"] == "ok"]
        item = {"scene": scene, "views": views, "long_edge": edge, "attempted": len(group), "ok": len(ok)}
        if ok:
            for key in ("pipeline_seconds", "inference_seconds", "preprocessing_seconds", "peak_allocated_gib"):
                item[key+"_median"] = float(np.median([r[key] for r in ok]))
            for category, key in (("depth", "abs_rel"), ("depth", "delta_1_25"), ("pose", "rotation_mean_deg"),
                                  ("pose", "translation_direction_mean_deg")):
                values = np.array([r[category][key] for r in ok])
                item[key+"_mean"] = float(values.mean())
                item[key+"_min"], item[key+"_max"] = float(values.min()), float(values.max())
        summary.append(item)
    write_json(destination/"grouped.json", summary)
    fields = list(dict.fromkeys(k for row in summary for k in row))
    with (destination/"grouped.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    colors = {224: "#2878b5", 336: "#d97706", 518: "#8a4daf"}
    scenes = sorted(provenance)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(scenes), 3, figsize=(14, 4.1*len(scenes)), squeeze=False)
    for i, scene in enumerate(scenes):
        successful = [r for r in rows if r["scene"] == scene and r["status"] == "ok"]
        for j, (cost, xlabel) in enumerate((("views", "Input views"), ("inference_seconds", "Warmed inference (s)"),
                                           ("pipeline_seconds", "Preprocessing + inference (s)"))):
            ax = axes[i, j]
            for edge, color in colors.items():
                selected = [r for r in successful if r["long_edge"] == edge]
                ax.scatter([r[cost] for r in selected], [r["depth"]["abs_rel"] for r in selected],
                           color=color, alpha=0.35, s=24, label=f"R={edge}")
                means = [r for r in summary if r["scene"] == scene and r["long_edge"] == edge and r["ok"]]
                xkey = "views" if cost == "views" else cost+"_median"
                means.sort(key=lambda r: r[xkey])
                ax.plot([r[xkey] for r in means], [r["abs_rel_mean"] for r in means], color=color, marker="o", lw=1.2)
                if j == 1:
                    for row in means:
                        ax.annotate(f"N={row['views']}", (row[xkey], row["abs_rel_mean"]), xytext=(4, 4),
                                    textcoords="offset points", fontsize=8, color=color)
            ax.set(xlabel=xlabel, ylabel="Query depth AbsRel (lower is better)", title=scene)
            ax.grid(alpha=0.2)
            if i == 0 and j == 0:
                ax.legend()
    fig.suptitle("Frozen VGGT development pilot: same query images and GT masks", fontsize=14)
    fig.text(0.5, 0.012, "Faint dots: individual subsets; solid points: means across up to 3 seeds. All-view settings have one subset. OOM excluded from quality.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(destination/"tradeoffs.png", dpi=180)
    fig.savefig(destination/"tradeoffs.pdf")
    plt.close(fig)
    print(json.dumps({"scenes": scenes,
                      "status_counts": {s: provenance[s]["status_counts"] for s in scenes},
                      "groups": len(summary)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/pilot_20261128"))
    args = parser.parse_args()
    analyze(args.runs, args.output)
