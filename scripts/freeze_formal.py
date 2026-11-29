"""Freeze plans from development evidence and verified data; no model inference."""
from collections import Counter
from datetime import datetime, timezone
import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.inference import read_completed, source_hashes
from vggt_budget.planning import fingerprint, make_plan, read_json, write_json
from vggt_budget.protocol import choose_fixed, estimate_runtime
from vggt_budget.upstream_patch import prepare_upstream
from formal import frozen_source_hashes, FREEZE, OUTPUT


def main():
    split = read_json(ROOT/"configs/scenes.json")
    if any((OUTPUT/s/"results.jsonl").exists() for s in split["evaluation"]):
        raise ValueError("Held-out inference has started; refuse to change the preregistered protocol")
    if FREEZE.exists():
        raise FileExistsError("Freeze already exists; review changes explicitly, do not silently overwrite")
    assert read_json(ROOT/"results/preflight_20261129/development_v2_equivalence.json")["settings_checked"] == 44
    assert read_json(ROOT/"results/preflight_20261129/auc_reference.json")["auc5_and_auc30_exact_match"]
    rows, loads, development = [], [], {}
    for scene in split["development"]:
        folder = ROOT/"outputs/development_v2"/scene
        metadata, plan = read_json(folder/"metadata.json"), read_json(folder/"plan.json")
        records = read_completed(folder/"results.jsonl")
        if metadata["status"] != "completed" or len(records) != len(plan["configurations"]):
            raise ValueError(f"Development run incomplete: {scene}")
        if any(r["status"] not in ("ok", "oom_under_declared_cap") for r in records):
            raise ValueError(f"Invalid development measurements: {scene}")
        rows.extend(records)
        loads.extend(s["model_load_seconds"] for s in metadata["sessions"])
        development[scene] = {"metadata": metadata, "status_counts": dict(Counter(r["status"] for r in records)),
                              "query_ids": plan["manifest"]["query_ids"], "available_views": len(plan["manifest"]["views"])}
    config = read_json(ROOT/"configs/formal_v1.json")
    expected_config = {k: v for k, v in config.items() if k != "name"}
    for record in development.values():
        metadata = record["metadata"]
        if metadata["source_hashes"] != source_hashes():
            raise ValueError("Inference implementation changed since development calibration")
        if {k: v for k, v in metadata["config"].items() if k != "name"} != expected_config:
            raise ValueError("Formal settings differ from the calibrated development protocol")
    plans, sizes, data_checks = [], {}, {}
    for scene in split["evaluation"]:
        manifest = read_json(ROOT/"data/manifests"/f"{scene}.json")
        plan = make_plan(manifest, config)
        plans.append(plan)
        write_json(OUTPUT/"plans"/f"{scene}.json", plan)
        data_checks[scene] = {"available_views": len(manifest["views"]), "query_ids": manifest["query_ids"],
                              "depth_alignment": manifest["depth_alignment"]}
        for view in manifest["views"]:
            for key in ("image", "depth_npy"):
                if key in view:
                    path = Path(view[key])
                    sizes[str(path.relative_to(ROOT))] = path.stat().st_size
    import torch
    freeze = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "status_at_freeze": "formal inference NOT STARTED",
              "development_scenes": split["development"], "evaluation_scenes": split["evaluation"],
              "source_hashes": frozen_source_hashes(), "config_sha256": fingerprint(config),
              "plan_sha256": {p["scene"]: fingerprint(p) for p in plans}, "data_file_bytes": sizes,
              "checkpoint_bytes": (ROOT/"checkpoints/VGGT-1B/model.safetensors").stat().st_size,
              "upstream_patch": prepare_upstream(ROOT/"external/RobustVGGT"),
              "gpu": torch.cuda.get_device_name(),
              "versions": {m: importlib.import_module(m).__version__ for m in ("numpy", "PIL", "torch", "safetensors", "einops")},
              "fixed_development_choices": choose_fixed(rows, config["time_budgets_seconds"]),
              "runtime": estimate_runtime(plans, rows, loads),
              "data_verification": "Recorded archive SHA256 and validated geometry at preparation; launch verifies manifests and byte sizes, not a full content rehash."}
    write_json(ROOT/"results/preflight_20261129/development_measurements.json", {"provenance": development, "rows": rows})
    write_json(ROOT/"results/preflight_20261129/heldout_data_checks.json", data_checks)
    archives = [read_json(p) for p in sorted((ROOT/"data/eth3d/archives").glob("*.download.json"))]
    write_json(ROOT/"results/preflight_20261129/archive_provenance.json", archives)
    write_json(FREEZE, freeze)
    print(freeze["runtime"])
    print("Fixed development choices:", freeze["fixed_development_choices"])
    print("Frozen. Formal inference NOT STARTED.")


if __name__ == "__main__":
    main()
