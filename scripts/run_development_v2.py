"""Development scenes only. Held-out scenes cannot be passed to this driver."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_budget.planning import make_plan, read_json, write_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scenes", nargs="+", choices=("pipes", "courtyard"), default=["pipes", "courtyard"])
    args = parser.parse_args()
    for scene in args.scenes:
        config = read_json("configs/development_v2.json")
        if args.smoke:
            config.update(name="head-tap-equivalence-smoke", view_counts=[4], seeds=[0], execution_order_seed=None)
            config.pop("detail_controls")
        plan = make_plan(read_json(Path("data/manifests")/f"{scene}.json"), config)
        label = "memory_smoke_v2" if args.smoke else "development_v2"
        path = Path("outputs")/label/"plans"/f"{scene}.json"
        write_json(path, plan)
        subprocess.run([sys.executable, "-u", "-m", "vggt_budget", "run", "--plan", str(path),
                        "--output", str(Path("outputs")/label/scene), "--resume"], check=True)
