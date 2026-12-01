"""Run predeclared detail-loss controls after completing the native-RGB pilot.

The native reference is repeated to check numerical regression; low-detail
conditions keep N, subset/order, input canvas and evaluation coordinates fixed.
"""
import argparse
import copy
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_budget.planning import fingerprint, make_plan, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", default=["pipes", "courtyard"])
    parser.add_argument("--output", type=Path, default=Path("outputs/detail_controls_v1"))
    args = parser.parse_args()
    for scene in args.scenes:
        manifest = read_json(Path("data/manifests")/f"{scene}.json")
        for detail in (None, 224, 336):
            config = copy.deepcopy(read_json("configs/pilot.json"))
            config.update(name="detail-control-v1", long_edges=[518], view_counts=[4],
                          seeds=[0] if detail is None else [0, 1, 2],
                          diagnostic="detail loss at fixed input canvas; not a low-compute method")
            if detail is not None:
                config["detail_long_edge"] = detail
            plan = make_plan(manifest, config)
            label = "native_repeat" if detail is None else f"detail_{detail}"
            output = args.output/scene/label
            plan_path = args.output/"plans"/f"{scene}_{label}.json"
            write_json(plan_path, plan)
            if (output/"metadata.json").exists():
                previous = read_json(output/"metadata.json")
                if previous["status"] == "completed" and previous["plan_sha256"] == fingerprint(plan):
                    print(f"Reusing completed {scene}/{label}", flush=True)
                    continue
            # A fresh process releases CUDA allocator reservations between runs.
            subprocess.run([sys.executable, "-u", "-m", "vggt_budget", "run", "--plan", str(plan_path),
                            "--output", str(output)], check=True)


if __name__ == "__main__":
    main()
