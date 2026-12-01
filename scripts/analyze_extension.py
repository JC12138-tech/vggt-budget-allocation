"""Analyze additive view-count/budget experiments without changing formal v1.

Two axes are reported separately: original grid with wider budgets, then an
expanded grid with the same budgets. Timing anchors are not extra quality seeds.
"""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.inference import read_completed
from vggt_budget.planning import fingerprint, make_plan, read_json, write_json
from vggt_budget.protocol import choose_fixed, expand_seed_aliases, native, select_policy

DEST = ROOT / "results/extension_v1"
OUT = ROOT / "outputs/extension_v1"
POLICIES = ("fixed", "more_views", "more_pixels", "all_views", "oracle")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assemble():
    import numpy as np
    freeze, config = read_json(DEST / "freeze.json"), read_json(ROOT / "configs/extension_v1.json")
    assert fingerprint(config) == freeze["config_sha256"]
    for name, value in freeze["original_source_hashes"].items():
        assert hashlib.sha256((ROOT/name).read_text(encoding="utf-8").encode()).hexdigest() == value
    base, expanded, additions, anchors, sources, measurements, roles = {}, {}, [], [], {}, [], {}
    for scene, original in freeze["original_sources"].items():
        old_folder, folder = ROOT / original["folder"], OUT / scene
        assert digest(old_folder / "results.jsonl") == original["results_sha256"]
        old_rows, rows = read_completed(old_folder / "results.jsonl"), read_completed(folder / "results.jsonl")
        old_plan, plan, meta = read_json(old_folder / "plan.json"), read_json(OUT / "plans" / (scene+".json")), read_json(folder / "metadata.json")
        assert meta["status"] == "completed", f"Incomplete scene: {scene}"
        assert fingerprint(plan) == freeze["plan_sha256"][scene] == meta["plan_sha256"]
        assert len(rows) == len(plan["configurations"])
        assert {r["id"] for r in rows} == {r["id"] for r in plan["configurations"]}
        assert all(r["status"] in ("ok", "oom_under_declared_cap") for r in rows)
        new = [r for r in rows if r["id"] in plan["extension_ids"]]
        measurements.extend(rows)
        roles[scene] = {"extension_ids": plan["extension_ids"], "anchor_ids": plan["anchor_ids"]}
        for r in rows:
            if r["status"] == "ok":
                for suffix in (".npz", ".transforms.json"):
                    assert (folder / (r["id"]+suffix)).is_file()
        masks = {tuple(q["valid_pixels"] for q in r["depth"]["queries"]) for r in old_rows+new if r["status"] == "ok"}
        assert len(masks) == 1, f"Evaluation masks changed: {scene}"
        base[scene] = native(expand_seed_aliases(old_rows, old_plan))
        combined_config = {**config, "view_counts": [4, 8, 12, 16, 24, 32, "all"]}
        combined = make_plan(plan["manifest"], combined_config, check_files=False)
        expanded[scene] = expand_seed_aliases(native(old_rows)+new, combined)
        additions.extend(new)
        for r in rows:
            if r["id"] not in plan["anchor_ids"]:
                continue
            old = next(x for x in old_rows if x["id"] == r["id"])
            item = {"scene": scene, "id": r["id"], "views": r["views"], "long_edge": r["long_edge"], "status": r["status"]}
            if r["status"] == "ok":
                differences, equal = {}, True
                with np.load(folder / (r["id"]+".npz")) as a, np.load(old_folder / (r["id"]+".npz")) as b:
                    for key in a.files:
                        equal &= bool(np.array_equal(a[key], b[key]))
                        differences[key] = float(np.max(np.abs(a[key]-b[key])))
                ratio = r["inference_seconds"]/old["inference_seconds"]
                item.update(old_seconds=old["inference_seconds"], new_seconds=r["inference_seconds"], ratio=ratio,
                            outside_review_band=not (.8 <= ratio <= 1.25), arrays_bitwise_equal=equal,
                            maximum_absolute_difference=differences, depth_abs_rel_difference=r["depth"]["abs_rel"]-old["depth"]["abs_rel"])
            anchors.append(item)
        sources[scene] = {"original": original, "extension_status": dict(Counter(r["status"] for r in new)),
                          "anchor_status": dict(Counter(r["status"] for r in rows if r["id"] in plan["anchor_ids"])),
                          "extension_results_sha256": digest(folder / "results.jsonl"), "metadata": meta,
                          "fixed_query_valid_pixels": list(next(iter(masks)))}
    assert len(additions) == freeze["new_configurations"]
    assert len(anchors) == freeze["timing_anchors"]
    write_json(DEST / "measurements.json", {"rows": measurements, "row_roles": roles,
        "note": "All 169 attempts in per-scene execution order. Timing-anchor repeats are excluded from quality/policy selection; original measurements are referenced, not overwritten."})
    write_json(DEST / "timing_anchors.json", anchors)
    sessions = [s for item in sources.values() for s in item["metadata"]["sessions"]]
    start = min(datetime.fromisoformat(s["started_at_utc"]) for s in sessions)
    end = max(datetime.fromisoformat(s["finished_at_utc"]) for s in sessions)
    write_json(DEST / "execution_provenance.json", {"sources": sources, "status": "complete", "new_configurations": len(additions),
               "new_status": dict(Counter(r["status"] for r in additions)), "timing_anchors": len(anchors),
               "started_at_utc": start.isoformat(), "finished_at_utc": end.isoformat(), "elapsed_minutes": (end-start).total_seconds()/60,
               "timing_anchor_review_required": any(r["status"] != "ok" or r.get("outside_review_band") or not r.get("arrays_bitwise_equal") for r in anchors),
               "scope": freeze["scope"], "frozen_original_sources_unchanged": True})
    return freeze, config, base, expanded, additions, anchors


def policy_records(by_scene, fixed, scenes, budgets, seeds, grid):
    records = []
    for scene in scenes:
        for budget in budgets:
            for seed in seeds:
                for policy in POLICIES:
                    row, status = select_policy(by_scene[scene], seed, budget, policy, fixed[str(budget)])
                    item = dict(grid=grid, scene=scene, budget_seconds=budget, seed=seed, policy=policy, status=status)
                    if row:
                        item.update(selected_id=row["id"], views=row["views"], requested_views=row["requested_views"], long_edge=row["long_edge"],
                            abs_rel=row["depth"]["abs_rel"], delta_1_25=row["depth"]["delta_1_25"], auc_30=row["pose_vggt"]["auc_30"],
                            inference_seconds=row["inference_seconds"], pipeline_seconds=row["pipeline_seconds"],
                            peak_allocated_gib=row["peak_allocated_gib"])
                    records.append(item)
    return records


def summarize(records, scenes):
    groups, summary = defaultdict(list), []
    for r in records:
        groups[r["grid"], r["budget_seconds"], r["policy"]].append(r)
    for (grid, budget, policy), rows in sorted(groups.items()):
        covered = [s for s in scenes if all(r["status"] == "ok" for r in rows if r["scene"] == s)]
        item = dict(grid=grid, budget_seconds=budget, policy=policy, covered_scenes=len(covered), total_scenes=len(scenes),
                    feasible_seed_slots=sum(r["status"] == "ok" for r in rows))
        for metric in ("abs_rel", "delta_1_25", "auc_30", "inference_seconds", "pipeline_seconds"):
            item[metric] = mean(mean(r[metric] for r in rows if r["scene"] == s) for s in covered) if covered else None
        summary.append(item)
    return summary


def paired(records, scenes, budgets):
    output = []
    lookup = {(r["grid"], r["scene"], r["budget_seconds"], r["policy"], r["seed"]): r for r in records}
    for grid in ("original", "expanded"):
        for budget in budgets:
            for scene in scenes:
                a = [lookup[grid, scene, budget, "more_views", s] for s in (0, 1, 2)]
                b = [lookup[grid, scene, budget, "more_pixels", s] for s in (0, 1, 2)]
                if all(r["status"] == "ok" for r in a+b):
                    output.append(dict(grid=grid, scene=scene, budget_seconds=budget,
                        more_views_abs_rel=mean(r["abs_rel"] for r in a), more_pixels_abs_rel=mean(r["abs_rel"] for r in b),
                        difference_pixels_minus_views=mean(r["abs_rel"] for r in b)-mean(r["abs_rel"] for r in a)))
    return output


def count_curves(expanded, scenes):
    groups, result = defaultdict(list), []
    for scene in scenes:
        for row in expanded[scene]:
            groups[scene, str(row["requested_views"]), row["long_edge"]].append(row)
    for (scene, count, edge), rows in sorted(groups.items()):
        okay = all(r["status"] == "ok" for r in rows)
        result.append({"scene": scene, "requested_views": count, "views": rows[0]["views"], "long_edge": edge,
                       "seed_slots": len(rows), "unique_measurements": len({r["id"] for r in rows}),
                       "all_slots_ok": okay, "oom_slots": sum(r["status"] == "oom_under_declared_cap" for r in rows),
                       "abs_rel": mean(r["depth"]["abs_rel"] for r in rows) if okay else None,
                       "auc_30": mean(r["pose_vggt"]["auc_30"] for r in rows) if okay else None,
                       "seconds": mean(r["inference_seconds"] for r in rows) if okay else None})
    return result


def timing_checks(expanded, scenes, budgets):
    output = []
    for scene in scenes:
        unique = {r["id"]: r for r in expanded[scene] if r["status"] == "ok"}
        for row in unique.values():
            for budget in budgets:
                output.append(dict(scene=scene, id=row["id"], budget_seconds=budget,
                    median_feasible=row["inference_seconds"] <= budget,
                    all_repeats_feasible=row["inference_seconds_max"] <= budget,
                    timing_crosses_budget=row["inference_seconds_min"] <= budget < row["inference_seconds_max"]))
    return output


def figures(summary, curves, scenes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    colors = {"more_views": "#d66b24", "more_pixels": "#147b9e", "fixed": "#6961a7", "oracle": "#6b7280"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained", sharey=True)
    for ax, grid in zip(axes, ("original", "expanded")):
        for policy, color in colors.items():
            rows = sorted([r for r in summary if r["grid"] == grid and r["policy"] == policy], key=lambda r: r["budget_seconds"])
            ax.plot([r["budget_seconds"] for r in rows], [r["abs_rel"] for r in rows], "o-", color=color, label=policy.replace("_", " "))
        ax.set(title=("Original grid: 4 / 8 / 12 / all" if grid == "original" else "Expanded grid: +16 / 24 / 32"),
               xlabel="Measured full-forward budget (s)", ylabel="Scene-equal mean depth AbsRel ↓")
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
    fig.suptitle("Wider budgets and denser view counts | same six scenes, post-hoc extension")
    for ext in ("png", "pdf"):
        fig.savefig(DEST / ("budget_extension."+ext), dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    for ax, scene in zip(axes.ravel(), scenes):
        for edge, color in zip((224, 336, 518), ("#d66b24", "#147b9e", "#6961a7")):
            rows = sorted([r for r in curves if r["scene"] == scene and r["long_edge"] == edge and r["all_slots_ok"]], key=lambda r: r["views"])
            ax.plot([r["views"] for r in rows], [r["abs_rel"] for r in rows], "o-", color=color, label=f"R={edge}")
        ax.set(title=scene, xlabel="Input images", ylabel="Query-depth AbsRel ↓")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Fixed-resolution view-count curves | mean seed slots; unavailable/OOM settings omitted")
    for ext in ("png", "pdf"):
        fig.savefig(DEST / ("view_count_curves."+ext), dpi=200)
    plt.close(fig)


def sensitivity(expanded, base, anchors, scenes, budgets):
    """Descriptive robustness, not calibrated replacement for measured costs."""
    ratios = [r["ratio"] for r in anchors if r["status"] == "ok"]
    variants = [("repeat_min", "inference_seconds_min", 1.), ("repeat_max", "inference_seconds_max", 1.),
                ("old_costs_times_min_anchor_ratio", "inference_seconds", min(ratios)),
                ("old_costs_times_max_anchor_ratio", "inference_seconds", max(ratios))]
    result = []
    for name, key, old_factor in variants:
        for budget in budgets:
            differences = []
            for scene in scenes:
                old_ids = {r["id"] for r in base[scene]}
                changed = [{**r, "inference_seconds": r[key]*(old_factor if r["id"] in old_ids else 1.)}
                           if r["status"] == "ok" else r for r in expanded[scene]]
                values = []
                for seed in (0, 1, 2):
                    a, sa = select_policy(changed, seed, budget, "more_views", None)
                    b, sb = select_policy(changed, seed, budget, "more_pixels", None)
                    if sa == sb == "ok":
                        values.append(b["depth"]["abs_rel"]-a["depth"]["abs_rel"])
                if len(values) == 3:
                    differences.append(mean(values))
            result.append(dict(variant=name, budget_seconds=budget, common_scenes=len(differences),
                old_cost_factor=old_factor, mean_pixels_minus_views=mean(differences) if differences else None,
                better_scenes=sum(x < -1e-8 for x in differences), worse_scenes=sum(x > 1e-8 for x in differences)))
    return result


def analyze():
    freeze, config, base, expanded, additions, anchors = assemble()
    scenes, development = freeze["evaluation_scenes"], freeze["development_scenes"]
    records, fixed = [], {}
    for name, data in (("original", base), ("expanded", expanded)):
        fixed[name] = choose_fixed([r for s in development for r in data[s]], config["time_budgets_seconds"])
        records.extend(policy_records(data, fixed[name], scenes, config["time_budgets_seconds"], config["seeds"], name))
    # Prove that adding analysis did not change the original published selections.
    previous = read_json(ROOT / "results/formal_v1/policy_choices.json")
    lookup = {(r["scene"], r["budget_seconds"], r["seed"], r["policy"]): r for r in records if r["grid"] == "original"}
    for r in previous:
        current = lookup[r["scene"], r["budget_seconds"], r["seed"], r["policy"]]
        assert current["status"] == r["status"]
        if r["status"] == "ok":
            assert current["selected_id"] == r["selected_id"] and current["abs_rel"] == r["abs_rel"]
    summary = summarize(records, scenes)
    pairs = paired(records, scenes, config["time_budgets_seconds"])
    curves = count_curves(expanded, scenes)
    write_json(DEST / "timing_sensitivity.json", {"note": "Auxiliary selection sensitivity only. Original costs remain unchanged; anchor extrema are scenario factors, not confidence bounds or measured new costs.",
               "rows": sensitivity(expanded, base, anchors, scenes, config["time_budgets_seconds"])})
    marginal = []
    for scene in scenes:
        for edge in config["long_edges"]:
            eligible = [r for r in curves if r["scene"] == scene and r["long_edge"] == edge and r["all_slots_ok"]]
            previous = min((r for r in eligible if r["requested_views"] not in ("16", "24", "32")), key=lambda r: r["abs_rel"])
            current = min(eligible, key=lambda r: r["abs_rel"])
            marginal.append(dict(scene=scene, long_edge=edge, previous_count=previous["requested_views"],
                expanded_count=current["requested_views"], previous_abs_rel=previous["abs_rel"], expanded_abs_rel=current["abs_rel"],
                difference=current["abs_rel"]-previous["abs_rel"]))
    write_json(DEST / "best_count_comparison.json", {"note": "Test-GT best count after averaging seed slots; descriptive oracle, not an online selection method. Tiny improvements are not statistical-significance claims.", "rows": marginal})
    write_json(DEST / "fixed_development_choices.json", fixed)
    write_json(DEST / "policy_choices.json", records)
    write_json(DEST / "policy_summary.json", summary)
    write_json(DEST / "paired_scene_differences.json", pairs)
    write_json(DEST / "view_count_curves.json", curves)
    write_json(DEST / "timing_boundary_checks.json", timing_checks(expanded, scenes, config["time_budgets_seconds"]))
    for name, rows in (("policy_summary", summary), ("view_count_curves", curves)):
        with (DEST / (name+".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    figures(summary, curves, scenes)
    status = Counter(r["status"] for r in additions)
    lines = ["# View-count and budget extension", "", f"New settings: {len(additions)}; status: {dict(status)}. Timing anchors: {len(anchors)}.", "",
        "This is a post-hoc extension on already examined scenes, not a fresh untouched test set. Original v1 is unchanged.", "",
        "## Budget comparisons", "", "| Grid | Budget (s) | Rule | Coverage | AbsRel ↓ | AUC@30 ↑ |", "| --- | ---: | --- | --- | ---: | ---: |"]
    for r in summary:
        error = "—" if r["abs_rel"] is None else f"{r['abs_rel']:.5f}"
        auc = "—" if r["auc_30"] is None else f"{r['auc_30']:.5f}"
        lines.append(f"| {r['grid']} | {r['budget_seconds']} | {r['policy']} | {r['covered_scenes']}/6 | {error} | {auc} |")
    lines += ["", "## Paired scene counts: larger input vs more views", "", "Negative differences favor larger input; equal scene weights after averaging seed slots.", ""]
    for grid in ("original", "expanded"):
        for budget in config["time_budgets_seconds"]:
            values = [r["difference_pixels_minus_views"] for r in pairs if r["grid"] == grid and r["budget_seconds"] == budget]
            if values:
                lines.append(f"- {grid}, {budget:g}s: mean difference {mean(values):+.5f}; better/tied/worse = {sum(x < -1e-8 for x in values)}/{sum(abs(x) <= 1e-8 for x in values)}/{sum(x > 1e-8 for x in values)}.")
    lines += ["", "## Timing and interpretation", "",
        "- Budgets constrain median GPU-resident camera+depth forward time, not end-to-end runtime or a hard timeout. Min/max repeats are preserved.",
        "- Original and extension costs were measured in separate sessions. Inspect timing_anchors.json before treating their concatenation as a stable cost ranking.",
        "- Timing anchors are not extra seeds and do not replace original quality measurements. New fixed baselines use development data only.",
        "- Pipes has only 14 images, so fixed counts 16/24/32 cannot cover both development scenes; they are not eligible as a universal fixed-count baseline. Scene-relative 'all' remains eligible.",
        "- Every configuration retains the same query IDs/GT masks; added counts extend the same seed-specific N=12 context prefix.",
        "- No 100+ image experiment, learned selector, extra resolution or surface benchmark was added.", ""]
    (DEST / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Extension analyzed: {len(additions)} new measurements, {len(records)} policy seed slots; all 360 original choices reproduced.")


if __name__ == "__main__":
    analyze()
