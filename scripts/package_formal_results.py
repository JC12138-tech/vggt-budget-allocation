"""Audit and package completed formal results; no model inference or retuning.

The frozen runner/analyzer are intentionally unchanged. This adds a portable
execution record, paired detail/size summaries and figures from saved results.
"""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.planning import read_json, write_json, fingerprint
from vggt_budget.protocol import expand_seed_aliases

DEST = ROOT/"results/formal_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    freeze = read_json(ROOT/"results/preflight_20261129/freeze.json")
    for name, expected in freeze["source_hashes"].items():
        actual = hashlib.sha256((ROOT/name).read_text(encoding="utf-8").encode()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen source changed: {name}")
    config = read_json(ROOT/"configs/formal_v1.json")
    assert fingerprint(config) == freeze["config_sha256"]
    rows, logical, scenes, sessions = [], [], {}, []
    for scene in freeze["evaluation_scenes"]:
        folder = ROOT/"outputs/formal_v1"/scene
        plan, meta = read_json(folder/"plan.json"), read_json(folder/"metadata.json")
        import json
        records = [json.loads(line) for line in (folder/"results.jsonl").read_text(encoding="utf-8").splitlines()]
        assert meta["status"] == "completed"
        assert fingerprint(plan) == meta["plan_sha256"] == freeze["plan_sha256"][scene]
        assert meta["upstream_patch"] == freeze["upstream_patch"]
        assert all(value == freeze["source_hashes"]["vggt_budget/"+name] for name, value in meta["source_hashes"].items())
        assert len(records) == len({r["id"] for r in records}) == len(plan["configurations"])
        assert {r["id"] for r in records} == {r["id"] for r in plan["configurations"]}
        assert all(r["status"] in ("ok", "oom_under_declared_cap") for r in records)
        valid = [r for r in records if r["status"] == "ok"]
        assert all(r["depth_status"] == r["pose_status"] == "evaluated" for r in valid)
        masks = {tuple(q["valid_pixels"] for q in r["depth"]["queries"]) for r in valid}
        assert len(masks) == 1
        files = []
        for row in valid:
            for suffix in (".npz", ".transforms.json"):
                path = folder/(row["id"]+suffix)
                assert path.is_file() and path.stat().st_size > 0
                files.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size})
        scenes[scene] = {"available_views": len(plan["manifest"]["views"]), "query_ids": plan["manifest"]["query_ids"],
                         "status_counts": dict(Counter(r["status"] for r in records)),
                         "fixed_valid_pixels": list(next(iter(masks))), "metadata": meta,
                         "raw_results_sha256": digest(folder/"results.jsonl"),
                         "raw_metadata_sha256": digest(folder/"metadata.json"),
                         "local_prediction_files": files}
        rows.extend(records)
        logical.extend(expand_seed_aliases(records, plan))
        sessions.extend(meta["sessions"])
    assert rows == read_json(DEST/"measurements.json")["rows"]
    start = min(datetime.fromisoformat(s["started_at_utc"]) for s in sessions)
    end = max(datetime.fromisoformat(s["finished_at_utc"]) for s in sessions)
    result = {"scope": "completed frozen six-scene formal evaluation", "status": "completed",
              "inference_started_at_utc": start.isoformat(), "inference_finished_at_utc": end.isoformat(),
              "elapsed_minutes": (end-start).total_seconds()/60,
              "physical_configurations": len(rows), "logical_configurations": len(logical),
              "status_counts": dict(Counter(r["status"] for r in rows)), "scenes": scenes,
              "checks": {"frozen_sources_and_plans_match": True, "curated_measurements_match_raw": True,
                         "fixed_query_masks_match": True, "prediction_and_transform_files_present": True,
                         "dense_files_content_rehashed": False},
              "local_only_note": "Datasets, checkpoints and dense predictions remain local. File presence/byte sizes checked; dense arrays not re-evaluated or cryptographically rehashed by this packaging step."}
    write_json(DEST/"execution_provenance.json", result)
    return rows, logical, result


def summarize(logical):
    groups = defaultdict(list)
    for row in logical:
        if row["status"] == "ok":
            groups[row["scene"], row["requested_views"], row["long_edge"], row.get("detail_long_edge", 0)].append(row)
    grouped = []
    for (scene, count, edge, detail), rows in sorted(groups.items(), key=lambda item: str(item[0])):
        grouped.append({"scene": scene, "requested_views": count, "views": rows[0]["views"], "long_edge": edge,
                        "detail_long_edge": detail, "seed_slots": len(rows), "unique_measurements": len({r["id"] for r in rows}),
                        "abs_rel": mean(r["depth"]["abs_rel"] for r in rows),
                        "delta_1_25": mean(r["depth"]["delta_1_25"] for r in rows),
                        "auc_30": mean(r["pose_vggt"]["auc_30"] for r in rows),
                        "forward_seconds": mean(r["inference_seconds"] for r in rows),
                        "peak_gib": max(r["peak_allocated_gib"] for r in rows)})
    write_json(DEST/"scene_configurations.json", grouped)
    with (DEST/"scene_configurations.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(grouped[0]))
        writer.writeheader()
        writer.writerows(grouped)
    four = [r for r in grouped if r["requested_views"] == 4]
    conditions = [(224, 0), (336, 0), (518, 0), (518, 224), (518, 336)]
    means = []
    for edge, detail in conditions:
        records = [r for r in four if r["long_edge"] == edge and r["detail_long_edge"] == detail]
        assert len(records) == 6
        means.append({"input_edge": edge, "detail_edge": detail or edge, "downsample_then_upsample": bool(detail),
                      **{key: mean(r[key] for r in records) for key in ("abs_rel", "delta_1_25", "auc_30", "forward_seconds")}})
    comparisons = []
    # Two prespecified contrasts: fixed canvas with changed detail; fixed source
    # detail with changed canvas. Neither identifies a unique internal cause.
    for detail in (224, 336):
        for contrast in ("reduced_detail_vs_native518", "larger_canvas_same_source_detail"):
            values = []
            for scene in sorted({r["scene"] for r in four}):
                control = next(r for r in four if r["scene"] == scene and r["long_edge"] == 518 and r["detail_long_edge"] == detail)
                reference_edge = 518 if contrast == "reduced_detail_vs_native518" else detail
                reference = next(r for r in four if r["scene"] == scene and r["long_edge"] == reference_edge and r["detail_long_edge"] == 0)
                values.append({"scene": scene, "reference_abs_rel": reference["abs_rel"], "control_abs_rel": control["abs_rel"],
                               "difference": control["abs_rel"]-reference["abs_rel"]})
            comparisons.append({"contrast": contrast, "detail_edge": detail, "scenes": values,
                                "scene_equal_difference": mean(v["difference"] for v in values),
                                "better_scenes": sum(v["difference"] < -1e-8 for v in values),
                                "tied_scenes": sum(abs(v["difference"]) <= 1e-8 for v in values),
                                "worse_scenes": sum(v["difference"] > 1e-8 for v in values)})
    result = {"scope": "4 matched views, six held-out scenes, seed slots averaged within scene then scenes equally",
              "means": means, "comparisons": comparisons,
              "limits": "Bicubic filtering/upsampling also changes frequency content, grid, padding and model computation; this diagnostic does not isolate a unique cause or estimate an additive percentage contribution."}
    write_json(DEST/"detail_size_analysis.json", result)
    return grouped, result


def figures(grouped, detail):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    summary = read_json(DEST/"policy_summary.json")
    for policy, name, color in (("more_views", "More views", "#d97706"), ("more_pixels", "Larger input", "#2878b5"),
                                 ("fixed", "Dev-selected fixed", "#27845b"), ("oracle", "GT oracle (bound)", "#777777")):
        points = sorted([r for r in summary if r["policy"] == policy], key=lambda r: r["budget_seconds"])
        assert all(r["covered_scenes"] == 6 for r in points)
        axes[0].plot([r["budget_seconds"] for r in points], [r["abs_rel"] for r in points], marker="o",
                     linestyle="--" if policy in ("fixed", "oracle") else "-", label=name, color=color)
    axes[0].set(xlabel="Full-forward budget (seconds)", ylabel="Depth AbsRel (lower is better)", title="Budget allocation: all six scenes")
    axes[0].set_xticks([.5, 1, 2, 4])
    axes[0].set_ylim(.035, .28)
    axes[0].legend(fontsize=8)
    labels = ["Native\n224", "Native\n336", "Native\n518", "224 detail\n→ 518", "336 detail\n→ 518"]
    means = detail["means"]
    bars = axes[1].bar(range(5), [r["abs_rel"] for r in means], color=["#9fb6d0", "#9fb6d0", "#2878b5", "#e4ad68", "#d97706"])
    for bar, row in zip(bars, means):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+.005, f"{row['abs_rel']:.3f}", ha="center", fontsize=9)
    axes[1].set_xticks(range(5), labels)
    axes[1].set(ylabel="Depth AbsRel (lower is better)", title="Detail vs input size: four matched views")
    axes[1].set_ylim(0, max(r["abs_rel"] for r in means)*1.18)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Frozen VGGT: formal ETH3D evaluation (six scenes)")
    fig.text(.5, .015, "Means weight scenes equally after averaging seed slots. Shared subsets are not independent replicates. Right panel is a diagnostic, not equal-cost.", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, .05, 1, .94])
    fig.savefig(DEST/"overview.png", dpi=180)
    fig.savefig(DEST/"overview.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    scenes = sorted({r["scene"] for r in grouped})
    colors = plt.get_cmap("tab10").colors
    for index, scene in enumerate(scenes):
        selected = [r for r in grouped if r["scene"] == scene and r["requested_views"] == 4]
        full = next(r for r in selected if r["long_edge"] == 518 and r["detail_long_edge"] == 0)
        ratios = [next(r for r in selected if r["long_edge"] == 518 and r["detail_long_edge"] == d)["abs_rel"]/full["abs_rel"]
                  for d in (224, 336, 0)]
        axes[0].plot(range(3), ratios, "o-", label=scene, color=colors[index])
        same_detail = []
        for edge in (224, 336):
            reduced = next(r for r in selected if r["long_edge"] == 518 and r["detail_long_edge"] == edge)
            small = next(r for r in selected if r["long_edge"] == edge and r["detail_long_edge"] == 0)
            same_detail.append(reduced["abs_rel"]/small["abs_rel"])
        axes[1].plot(range(2), same_detail, "o-", color=colors[index], label=scene)
    axes[0].set_xticks(range(3), ["224 detail", "336 detail", "Native 518"])
    axes[0].set(title="Fixed input 518: detail effects vary by scene", ylabel="AbsRel / native-518 AbsRel")
    axes[1].set_xticks(range(2), ["224 → 518", "336 → 518"])
    axes[1].set(title="Same source detail: enlargement helps all scenes", ylabel="AbsRel after / before enlargement", ylim=(0, 1.1))
    for ax in axes:
        ax.axhline(1, color="#555555", linestyle="--", linewidth=1)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Prespecified detail/size controls: four matched views per scene")
    fig.text(.5, .015, "Ratios below 1 favor the modified input. Scene values average seed slots. These are depth diagnostics, not equal-cost comparisons or causal decomposition.", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, .05, 1, .94])
    fig.savefig(DEST/"detail_scene_contrasts.png", dpi=180)
    fig.savefig(DEST/"detail_scene_contrasts.pdf")
    plt.close(fig)


if __name__ == "__main__":
    rows, logical, provenance = audit()
    grouped, detail = summarize(logical)
    figures(grouped, detail)
    print({"status_counts": provenance["status_counts"], "elapsed_minutes": provenance["elapsed_minutes"]})
    print(detail)
