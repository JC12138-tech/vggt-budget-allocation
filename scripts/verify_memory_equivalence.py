"""Compare revised outputs with the archived all-layer implementation."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_budget.inference import read_completed
from vggt_budget.planning import write_json


def key(row):
    return tuple(row["view_ids"]), row["long_edge"], row.get("detail_long_edge")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="memory_smoke_v2", choices=("memory_smoke_v2", "development_v2"))
    args = parser.parse_args()
    comparisons = []
    for scene in ("pipes", "courtyard"):
        old_folder, new_folder = Path("outputs/pilot_v1")/scene, Path("outputs")/args.run/scene
        old = {key(r): r for r in read_completed(old_folder/"results.jsonl") if r["status"] == "ok"}
        for row in read_completed(new_folder/"results.jsonl"):
            if key(row) not in old:
                continue
            previous = old[key(row)]
            assert row["status"] == "ok", row
            with np.load(new_folder/f"{row['id']}.npz") as a, np.load(old_folder/f"{previous['id']}.npz") as b:
                differences = {k: float(np.max(abs(a[k]-b[k]))) for k in a.files}
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
            comparisons.append({"scene": scene, "views": row["views"], "long_edge": row["long_edge"],
                                "seed": row["seed"], "max_absolute_difference": differences,
                                "old_peak_gib": previous["peak_allocated_gib"], "new_peak_gib": row["peak_allocated_gib"]})
    expected = 6 if args.run == "memory_smoke_v2" else 44
    assert len(comparisons) == expected, (len(comparisons), expected)
    write_json(Path("results/preflight_20261129")/f"{args.run}_equivalence.json",
               {"bitwise_equal": True, "settings_checked": expected, "comparisons": comparisons})
    print(f"Bitwise equal depth, cameras and intrinsics: {expected} settings")


if __name__ == "__main__":
    main()
