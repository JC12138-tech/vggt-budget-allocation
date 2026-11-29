"""CPU-only comparison with pinned, separately downloaded official VGGT code."""
import ast
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"external/RobustVGGT"))
from vggt.utils.rotation import mat_to_quat
from vggt.utils.geometry import closed_form_inverse_se3
from vggt_budget.metrics import vggt_pose_metrics
from vggt_budget.planning import read_json, write_json
from vggt_budget.inference import read_completed


def main():
    source = ROOT/"external/evaluation_reference/test_co3d.py"
    names = {"build_pair_index", "rotation_angle", "translation_angle", "compare_translation_by_angle",
             "calculate_auc_np", "se3_to_relative_pose_error"}
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {f.name for f in functions} == names
    namespace = {"np": np, "torch": torch, "mat_to_quat": mat_to_quat,
                 "closed_form_inverse_se3": closed_form_inverse_se3}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    checked, max_rotation_difference, max_translation_difference = 0, 0., 0.
    for scene in ("pipes", "courtyard"):
        folder = ROOT/"outputs/pilot_v1"/scene
        plan = read_json(folder/"plan.json")
        lookup = {v["id"]: v for v in plan["manifest"]["views"]}
        for row in read_completed(folder/"results.jsonl"):
            if row["status"] != "ok":
                continue
            indices = [row["view_ids"].index(q) for q in row["query_ids"]]
            with np.load(folder/f"{row['id']}.npz") as arrays:
                pred = arrays["extrinsics_w2c"][indices].astype(np.float64)
            truth = np.array([lookup[q]["w2c"] for q in row["query_ids"]])
            ours = vggt_pose_metrics(pred, truth)
            pred44, truth44 = np.tile(np.eye(4), (len(pred), 1, 1)), np.tile(np.eye(4), (len(pred), 1, 1))
            pred44[:, :3], truth44[:, :3] = pred, truth
            r, t = namespace["se3_to_relative_pose_error"](torch.from_numpy(pred44), torch.from_numpy(truth44), len(pred))
            r, t = r.numpy(), t.numpy()
            for threshold in (5, 30):
                reference = namespace["calculate_auc_np"](r, t, threshold)[0]
                assert ours[f"auc_{threshold}"] == reference, (scene, row["id"], threshold, ours, reference)
            max_rotation_difference = max(max_rotation_difference, float(np.max(abs(r-[p["rotation_deg"] for p in ours["pairs"]]))))
            max_translation_difference = max(max_translation_difference, float(np.max(abs(t-[p["translation_ambiguous_deg"] for p in ours["pairs"]]))))
            checked += 1
    assert checked == 44
    assert max_rotation_difference < .005 and max_translation_difference < 1e-6
    result = {"reference_commit": "4b8be14b574b58c91ecd699122daf3d8004901d4",
              "reference_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "settings_checked": checked, "auc5_and_auc30_exact_match": True,
              "max_rotation_difference_degrees": max_rotation_difference,
              "max_translation_difference_degrees": max_translation_difference,
              "note": "float64 oracle; trace vs quaternion rotation rounding may differ near zero"}
    write_json(ROOT/"results/preflight_20261129/auc_reference.json", result)
    print(result)


if __name__ == "__main__":
    main()
