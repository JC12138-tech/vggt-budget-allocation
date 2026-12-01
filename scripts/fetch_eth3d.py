"""Download official ETH3D RGB/calibration/depth archives with recorded hashes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SCENES = {"pipes", "courtyard", "office", "terrace", "relief", "playground", "delivery_area", "electro"}
KINDS = ("dslr_undistorted", "dslr_jpg", "dslr_depth")


def fetch(scene, kind, destination):
    name = f"{scene}_{kind}.7z"
    target = destination/"archives"/name
    record = target.with_suffix(".download.json")
    url = "https://www.eth3d.net/data/" + name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and record.exists():
        return json.loads(record.read_text())
    partial = target.with_suffix(".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "CMU-3D-course-research/1.0"})
    start, last = time.monotonic(), time.monotonic()
    digest, size = hashlib.sha256(), 0
    print(f"Downloading {name}", flush=True)
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as stream:
        expected = int(response.headers.get("Content-Length", 0))
        while chunk := response.read(1024*1024):
            stream.write(chunk)
            digest.update(chunk)
            size += len(chunk)
            if time.monotonic()-last > 20:
                print(f"{name}: {size/2**20:.0f}/{expected/2**20:.0f} MiB", flush=True)
                last = time.monotonic()
    if expected and size != expected:
        raise RuntimeError(f"Incomplete archive: {name}")
    partial.replace(target)
    result = {"scene": scene, "kind": kind, "url": url, "filename": name,
              "bytes": size, "sha256": digest.hexdigest(), "download_seconds": time.monotonic()-start,
              "hash_note": "locally computed transfer record; no provider checksum was supplied"}
    record.write_text(json.dumps(result, indent=2)+"\n")
    print(f"Downloaded {name}: {size/2**20:.1f} MiB", flush=True)
    return result


def extract(record, destination):
    import py7zr
    archive = destination/"archives"/record["filename"]
    target = destination/record["scene"]/record["kind"]
    marker = target/".extracted.json"
    if marker.exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive.name}", flush=True)
    with py7zr.SevenZipFile(archive, "r") as compressed:
        names = compressed.getnames()
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in names):
            raise ValueError("Unsafe archive member path")
        compressed.extractall(path=target)
    marker.write_text(json.dumps({"archive_sha256": record["sha256"], "members": len(names)}, indent=2)+"\n")
    print(f"Extracted {archive.name} ({len(names)} members)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", default=["pipes", "courtyard"], choices=sorted(SCENES))
    parser.add_argument("--root", type=Path, default=ROOT/"data/eth3d")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    tasks = [(scene, kind) for scene in args.scenes for kind in KINDS]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, scene, kind, args.root) for scene, kind in tasks]
        records = [future.result() for future in futures]
    if not args.download_only:
        for record in records:
            extract(record, args.root)


if __name__ == "__main__":
    main()
