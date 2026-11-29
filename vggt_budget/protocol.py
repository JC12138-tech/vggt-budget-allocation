"""Frozen benchmark policies. Quality is consulted only for dev selection/oracle."""
from collections import defaultdict
from statistics import mean, median

from .planning import make_plan


def expand_seed_aliases(rows, plan):
    """Reuse deduplicated measurements for coincident randomly drawn subsets.

    A seed slot is not an independent scene or a new measurement. The source ID
    stays unchanged so reuse is visible. Full-view inputs remain one row.
    """
    def identity(row):
        return tuple(row["view_ids"]), row["long_edge"], row.get("detail_long_edge")
    lookup = {identity(r): r for r in rows}
    expanded = [r for r in rows if r["requested_views"] == "all"]
    for seed in plan["config"]["seeds"]:
        single = make_plan(plan["manifest"], {**plan["config"], "seeds": [seed], "execution_order_seed": None}, check_files=False)
        for setting in single["configurations"]:
            if setting["requested_views"] == "all":
                continue
            measured = lookup[identity(setting)]
            expanded.append({**measured, "seed": seed, "measurement_seed": measured["seed"]})
    return expanded


def native(rows):
    return [r for r in rows if "detail_long_edge" not in r]


def config_key(row):
    return str(row["requested_views"]), row["long_edge"]


def choose_fixed(development_rows, budgets):
    scenes = {r["scene"] for r in development_rows}
    grouped = defaultdict(list)
    for row in native(development_rows):
        grouped[config_key(row)].append(row)
    choices = {}
    for budget in budgets:
        eligible = []
        for (views, resolution), rows in grouped.items():
            if {r["scene"] for r in rows} != scenes or any(
                    r["status"] != "ok" or r["inference_seconds"] > budget for r in rows):
                continue
            score = mean(mean(r["depth"]["abs_rel"] for r in rows if r["scene"] == scene) for scene in scenes)
            eligible.append((score, max(r["inference_seconds"] for r in rows), resolution, views))
        if not eligible:
            choices[str(budget)] = None
            continue
        score, cost, resolution, views = min(eligible)
        choices[str(budget)] = {"requested_views": "all" if views == "all" else int(views),
                                "long_edge": resolution, "development_abs_rel": score,
                                "maximum_development_forward_seconds": cost}
    return choices


def select_policy(rows, seed, budget, policy, fixed):
    candidates = [r for r in native(rows) if r["seed"] == seed or r["requested_views"] == "all"]
    if policy == "fixed":
        if fixed is None:
            return None, "no_development_configuration"
        match = [r for r in candidates if r["requested_views"] == fixed["requested_views"]
                 and r["long_edge"] == fixed["long_edge"]]
        if len(match) != 1:
            return None, "missing_fixed_configuration"
        row = match[0]
        if row["status"] != "ok":
            return None, row["status"]
        if row["inference_seconds"] > budget:
            return None, "budget_exceeded"
        return row, "ok"
    feasible = [r for r in candidates if r["status"] == "ok" and r["inference_seconds"] <= budget]
    if policy == "all_views":
        feasible = [r for r in feasible if r["requested_views"] == "all"]
    if not feasible:
        return None, "no_feasible_configuration"
    if policy in ("more_pixels", "all_views"):
        key = lambda r: (-r["long_edge"], -r["views"], r["inference_seconds"], r["id"])
    elif policy == "more_views":
        key = lambda r: (-r["views"], -r["long_edge"], r["inference_seconds"], r["id"])
    elif policy == "oracle":
        key = lambda r: (r["depth"]["abs_rel"], r["inference_seconds"], r["id"])
    else:
        raise ValueError(policy)
    return min(feasible, key=key), "ok"


def estimate_runtime(plans, development_rows, model_load_seconds):
    """Use full measured wall time, not just one model forward.

    Unseen N uses a conservative quadratic N scaling of the largest measured
    same-resolution case. OOM settings still include image preparation costs.
    """
    estimates = []
    for plan in plans:
        seconds = median(model_load_seconds)
        for setting in plan["configurations"]:
            matched = [r for r in development_rows if r["views"] == setting["views"]
                       and r["long_edge"] == setting["long_edge"]
                       and r.get("detail_long_edge") == setting.get("detail_long_edge")]
            factor = 1.
            if not matched:
                candidates = [r for r in development_rows if r["long_edge"] == setting["long_edge"]
                              and r.get("detail_long_edge") == setting.get("detail_long_edge")]
                largest = max(r["views"] for r in candidates)
                matched = [r for r in candidates if r["views"] == largest]
                factor = max(1., (setting["views"]/largest)**2)
            seconds += median(r["wall_seconds"] for r in matched)*factor
        estimates.append({"scene": plan["scene"], "configurations": len(plan["configurations"]),
                          "estimated_seconds": seconds})
    total = sum(r["estimated_seconds"] for r in estimates)
    return {"scenes": estimates, "estimated_seconds": total, "planning_range_seconds": [total*.8, total*1.8],
            "method": "Development per-setting wall time includes 1 warmup, 3 repeats, preprocessing, metrics/export; adds per-scene model load. Unseen view counts extrapolate quadratically. 0.8x-1.8x is a planning range, not a confidence interval; data download/preparation already completed."}
