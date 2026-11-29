"""Summarize only complete frozen runs; never start model inference."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.inference import read_completed
from vggt_budget.planning import read_json, write_json
from vggt_budget.protocol import select_policy, expand_seed_aliases


def analyze():
    freeze = read_json(ROOT/"results/preflight_20261129/freeze.json")
    config = read_json(ROOT/"configs/formal_v1.json")
    rows, policies, logical_rows = [], [], []
    for scene in freeze["evaluation_scenes"]:
        folder = ROOT/"outputs/formal_v1"/scene
        plan, metadata = read_json(folder/"plan.json"), read_json(folder/"metadata.json")
        records = read_completed(folder/"results.jsonl")
        if metadata["status"] != "completed" or {r["id"] for r in records} != {s["id"] for s in plan["configurations"]}:
            raise ValueError(f"Scene is incomplete: {scene}")
        if any(r["status"] not in ("ok", "oom_under_declared_cap") for r in records):
            raise ValueError(f"Scene contains invalid predictions/evaluation: {scene}")
        masks = {tuple(q["valid_pixels"] for q in r["depth"]["queries"]) for r in records if r["status"] == "ok"}
        if len(masks) != 1:
            raise ValueError(f"GT masks changed or no successful geometry: {scene}")
        rows.extend(records)
        scored = expand_seed_aliases(records, plan)
        logical_rows.extend(scored)
        for budget in config["time_budgets_seconds"]:
            fixed = freeze["fixed_development_choices"][str(budget)]
            for seed in config["seeds"]:
                for policy in ("fixed", "more_views", "more_pixels", "all_views", "oracle"):
                    selected, status = select_policy(scored, seed, budget, policy, fixed)
                    item = {"scene": scene, "budget_seconds": budget, "seed": seed, "policy": policy, "status": status}
                    if selected:
                        item.update(selected_id=selected["id"], views=selected["views"], long_edge=selected["long_edge"],
                                    abs_rel=selected["depth"]["abs_rel"], delta_1_25=selected["depth"]["delta_1_25"],
                                    auc_5=selected["pose_vggt"]["auc_5"], auc_30=selected["pose_vggt"]["auc_30"],
                                    inference_seconds=selected["inference_seconds"], pipeline_seconds=selected["pipeline_seconds"])
                    policies.append(item)
    destination = ROOT/"results/formal_v1"
    write_json(destination/"measurements.json", {"rows": rows, "scope": "frozen local six-scene evaluation"})
    write_json(destination/"policy_choices.json", policies)
    groups = defaultdict(list)
    for row in policies:
        groups[row["budget_seconds"], row["policy"]].append(row)
    summary = []
    for (budget, policy), records in sorted(groups.items()):
        # Report quality only for scenes with all subset replicates feasible;
        # coverage is always explicit. Pairwise claims use common feasible scenes.
        covered = [s for s in freeze["evaluation_scenes"]
                   if all(r["status"] == "ok" for r in records if r["scene"] == s)]
        item = {"budget_seconds": budget, "policy": policy, "covered_scenes": len(covered),
                "total_scenes": len(freeze["evaluation_scenes"]), "feasible_seed_slots": sum(r["status"] == "ok" for r in records)}
        for metric in ("abs_rel", "delta_1_25", "auc_5", "auc_30", "inference_seconds", "pipeline_seconds"):
            item[metric] = mean(mean(r[metric] for r in records if r["scene"] == s) for s in covered) if covered else None
        summary.append(item)
    write_json(destination/"policy_summary.json", summary)
    paired = []
    for budget in config["time_budgets_seconds"]:
        for policy in ("more_views", "more_pixels", "all_views", "oracle"):
            for scene in freeze["evaluation_scenes"]:
                chosen = [r for r in policies if r["scene"] == scene and r["budget_seconds"] == budget and r["policy"] == policy]
                baseline = [r for r in policies if r["scene"] == scene and r["budget_seconds"] == budget and r["policy"] == "fixed"]
                if not all(r["status"] == "ok" for r in chosen+baseline):
                    continue
                paired.append({"scene": scene, "budget_seconds": budget, "policy": policy,
                               "abs_rel_difference_vs_fixed": mean(r["abs_rel"] for r in chosen)-mean(r["abs_rel"] for r in baseline),
                               "auc30_difference_vs_fixed": mean(r["auc_30"] for r in chosen)-mean(r["auc_30"] for r in baseline)})
    write_json(destination/"paired_scene_differences.json", paired)
    controls = []
    for row in logical_rows:
        if "detail_long_edge" not in row or row["status"] != "ok":
            continue
        reference = next(r for r in rows if r["scene"] == row["scene"] and r["view_ids"] == row["view_ids"]
                         and r["long_edge"] == row["long_edge"] and "detail_long_edge" not in r)
        if reference["status"] == "ok":
            controls.append({"scene": row["scene"], "seed": row["seed"], "detail_long_edge": row["detail_long_edge"],
                             "native_abs_rel": reference["depth"]["abs_rel"], "control_abs_rel": row["depth"]["abs_rel"],
                             "difference_vs_native": row["depth"]["abs_rel"]-reference["depth"]["abs_rel"]})
    write_json(destination/"detail_controls.json", controls)
    timing = []
    for budget in config["time_budgets_seconds"]:
        for row in rows:
            if row["status"] != "ok" or "detail_long_edge" in row:
                continue
            low = row.get("inference_seconds_min", row["inference_seconds"])
            high = row.get("inference_seconds_max", row["inference_seconds"])
            timing.append({"scene": row["scene"], "id": row["id"], "budget_seconds": budget,
                           "median_feasible": row["inference_seconds"] <= budget,
                           "all_repeats_feasible": high <= budget,
                           "timing_crosses_budget": low <= budget < high})
    write_json(destination/"timing_boundary_checks.json", timing)
    fields = list(summary[0])
    with (destination/"policy_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    report = ["# Frozen formal evaluation", "", "Quality means weight scenes equally after averaging subset seed slots. All-view outputs and coincident randomly drawn subsets reuse the same saved measurement (same ID); they are not independent repeats.", "",
              "Budget feasibility uses offline measured full-forward cost. Profiling overhead is excluded, so these are benchmark allocation rules, not deployable online selectors. Oracle consults test GT and is an analysis bound only.", "",
              "| Budget (s) | Rule | Full-seed scene coverage | AbsRel ↓ | AUC@30 ↑ |",
              "| --- | --- | --- | --- | --- |"]
    for row in summary:
        rel = "—" if row["abs_rel"] is None else f"{row['abs_rel']:.4f}"
        auc = "—" if row["auc_30"] is None else f"{row['auc_30']:.4f}"
        report.append(f"| {row['budget_seconds']} | {row['policy']} | {row['covered_scenes']}/{row['total_scenes']} | {rel} | {auc} |")
    report += ["", "Compare quality only on common feasible scenes; coverage differences can bias the table. OOM means infeasible, not a numerical quality score. Dense predictions remain in outputs/formal_v1; detail controls are in measurements.json and are excluded from policy selection.", ""]
    report += ["## Paired comparison against the frozen fixed rule", "",
               "Negative AbsRel differences favor the named rule. Each point is one scene, with subset seeds averaged first.", "",
               "| Budget (s) | Rule | Common scenes | Mean AbsRel difference | Better / tied / worse scenes |",
               "| --- | --- | --- | --- | --- |"]
    for budget in config["time_budgets_seconds"]:
        for policy in ("more_views", "more_pixels", "all_views", "oracle"):
            values = [r["abs_rel_difference_vs_fixed"] for r in paired if r["budget_seconds"] == budget and r["policy"] == policy]
            if values:
                counts = f"{sum(x < -1e-8 for x in values)} / {sum(abs(x) <= 1e-8 for x in values)} / {sum(x > 1e-8 for x in values)}"
                report.append(f"| {budget} | {policy} | {len(values)} | {mean(values):+.4f} | {counts} |")
    report += ["", "## Detail control", "", "Matched source-detail reduction followed by upsampling to 518. Negative differences favor the reduced-detail input.", ""]
    for edge in config["detail_controls"]["detail_long_edges"]:
        selected = [r for r in controls if r["detail_long_edge"] == edge]
        scenes = sorted({r["scene"] for r in selected})
        if scenes:
            delta = mean(mean(r["difference_vs_native"] for r in selected if r["scene"] == s) for s in scenes)
            report.append(f"- Detail {edge} → 518: scene-equal AbsRel difference {delta:+.4f}, {len(scenes)} scenes. This does not identify a unique internal mechanism.")
    report.append("")
    report += ["## Timing sensitivity", "", "Feasibility uses the median of three repeats. Counts below flag settings whose repeat range crosses the budget; rankings at such boundaries should not be interpreted as stable timing advantages.", ""]
    for budget in config["time_budgets_seconds"]:
        selected = [r for r in timing if r["budget_seconds"] == budget]
        report.append(f"- {budget} seconds: {sum(r['timing_crosses_budget'] for r in selected)}/{len(selected)} valid native settings cross the threshold across repeats.")
    report.append("")
    (destination/"report.md").write_text("\n".join(report))
    print(f"Saved {len(rows)} measurements and {len(policies)} policy slots to {destination}")


if __name__ == "__main__":
    analyze()
