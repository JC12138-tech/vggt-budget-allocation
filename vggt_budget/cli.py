from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path
import sys

from .planning import make_plan, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="More Views or More Pixels? VGGT experiment setup")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Inspect environment without changing it")
    demo = commands.add_parser("demo-manifest", help="Prepare a no-GT smoke-test manifest")
    demo.add_argument("--output", type=Path, required=True)
    imp = commands.add_parser("import-eth3d", help="Import undistorted RGB and COLMAP camera truth")
    imp.add_argument("--scene", required=True)
    imp.add_argument("--cameras", type=Path, required=True)
    imp.add_argument("--images-txt", type=Path, required=True)
    imp.add_argument("--image-root", type=Path, required=True)
    imp.add_argument("--output", type=Path, required=True)
    plan = commands.add_parser("plan", help="Freeze common queries, nested subsets and resolution grid")
    plan.add_argument("--manifest", type=Path, required=True)
    plan.add_argument("--config", type=Path, default=ROOT/"configs/pilot.json")
    plan.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run", help="Run a frozen plan on CUDA, one configuration at a time")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--limit", type=int)
    run.add_argument("--weights", type=Path)
    run.add_argument("--upstream", type=Path)
    run.add_argument("--resume", action="store_true", help="Continue the identical plan without repeating completed settings")
    summary = commands.add_parser("summarize", help="Export transparent result rows to CSV")
    summary.add_argument("results", type=Path)
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "doctor":
        result = {"python": sys.version.split()[0], "platform": sys.platform,
                  "weights_present": (ROOT/"checkpoints/VGGT-1B/model.safetensors").is_file(),
                  "source_present": (ROOT/"external/RobustVGGT/vggt/models/vggt.py").is_file()}
        for name in ("numpy", "PIL", "torch", "torchvision", "safetensors", "huggingface_hub", "einops"):
            try:
                module = importlib.import_module(name)
                result[name] = getattr(module, "__version__", "installed")
                if name == "torch":
                    result["cuda_available"] = module.cuda.is_available()
                    if result["cuda_available"]:
                        result["gpu"] = module.cuda.get_device_name()
            except ImportError:
                result[name] = "missing"
        print(json.dumps(result, indent=2))
    elif args.command == "demo-manifest":
        # Reuse existing demo only to verify software. Do not assign geometry labels.
        ids = ["1", "3", "6", "7"]
        manifest = {"schema_version": 1, "scene": "trevi-demo-smoke", "ground_truth": "none",
                    "query_ids": ids[:3], "views": [
                        {"id": i, "image": str((ROOT/f"external/RobustVGGT/examples/trevi/{i}.jpeg").resolve())}
                        for i in ids]}
        write_json(args.output, manifest)
        print(f"Wrote {args.output}; no geometry accuracy can be measured on this demo")
    elif args.command == "import-eth3d":
        from .data import import_eth3d
        manifest = import_eth3d(args.scene, args.cameras, args.images_txt, args.image_root)
        write_json(args.output, manifest)
        print(f"Imported {len(manifest['views'])} views; camera GT available, depth not yet aligned")
    elif args.command == "plan":
        value = make_plan(read_json(args.manifest), read_json(args.config))
        write_json(args.output, value)
        print(f"Wrote {len(value['configurations'])} configurations to {args.output}")
    elif args.command == "run":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        from .inference import run_plan
        run_plan(read_json(args.plan), args.output, args.limit, args.weights, args.upstream, args.resume)
    elif args.command == "summarize":
        rows = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
        fields = ["scene", "id", "views", "long_edge", "seed", "status", "pipeline_seconds", "inference_seconds",
                  "peak_allocated_gib", "pose_status", "depth_status", "rotation_mean_deg", "translation_direction_mean_deg", "abs_rel"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                flat = {**row, **row.get("pose", {}), **row.get("depth", {})}
                writer.writerow({key: flat.get(key) for key in fields})
        print(f"Wrote {len(rows)} rows to {args.output}; missing metrics remain blank")


if __name__ == "__main__":
    main()
