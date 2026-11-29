"""Fetch pinned upstream source; weights require an explicit --weights flag."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "a1dd6310c9447ca6d25cf4efbd5c46fb625d8a58"
REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"

parser = argparse.ArgumentParser()
parser.add_argument("--weights", action="store_true", help="Download the ~5GB VGGT checkpoint if missing")
args = parser.parse_args()
source = ROOT/"external/RobustVGGT"
if not source.exists():
    source.parent.mkdir(exist_ok=True)
    subprocess.run(["git", "clone", "https://github.com/cvlab-kaist/RobustVGGT.git", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--detach", COMMIT], check=True)
actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
if actual != COMMIT:
    raise SystemExit("Existing upstream checkout differs; refusing to reset your source changes")
print("Pinned source ready:", COMMIT)
if args.weights:
    destination = ROOT/"checkpoints/VGGT-1B"
    weights = destination/"model.safetensors"
    if weights.is_file():
        if weights.stat().st_size != 5026367224:
            raise SystemExit("Existing checkpoint size differs; refusing to overwrite it")
        print("Existing checkpoint retained (file size checked; not a cryptographic verification)")
    else:
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo_id="facebook/VGGT-1B", filename="model.safetensors", revision=REVISION,
                        local_dir=str(destination))
        print("Pinned checkpoint ready:", REVISION)
