"""Prepare verified query depth and a portable-to-regenerate scene manifest."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_budget.eth3d import prepare_scene

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", default=["pipes", "courtyard"])
    parser.add_argument("--root", type=Path, default=Path("data/eth3d"))
    parser.add_argument("--output-root", type=Path, default=Path("data/manifests"))
    args = parser.parse_args()
    for scene in args.scenes:
        prepare_scene(args.root, scene, args.output_root/f"{scene}.json")
