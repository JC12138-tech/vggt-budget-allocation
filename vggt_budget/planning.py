"""GPU-free, deterministic manifests and nested view subsets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_manifest(manifest, check_files=True):
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema")
    views = manifest.get("views", [])
    ids = [v["id"] for v in views]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("View IDs must be nonempty and unique")
    queries = manifest.get("query_ids", [])
    if len(queries) < 2 or len(queries) != len(set(queries)) or not set(queries) <= set(ids):
        raise ValueError("At least two unique query IDs must reference existing views")
    if check_files:
        for view in views:
            if not Path(view["image"]).is_file():
                raise FileNotFoundError(view["image"])
            if "depth_npy" in view:
                if view.get("depth_alignment_verified") is not True:
                    raise ValueError("Depth must be explicitly verified in this RGB image's pixel coordinates")
                if not Path(view["depth_npy"]).is_file():
                    raise FileNotFoundError(view["depth_npy"])
    return manifest


def make_plan(manifest, config, check_files=True):
    validate_manifest(manifest, check_files=check_files)
    queries = manifest["query_ids"]
    if len(queries) != config["query_count"]:
        raise ValueError("Manifest query count differs from experiment config")
    if config["schema_version"] != 1 or config["repeats"] < 1 or config["warmups"] < 0:
        raise ValueError("Invalid configuration")
    if any(r < 112 or r % 14 for r in config["long_edges"]):
        raise ValueError("Resolutions must be multiples of 14 and at least 112")
    detail = config.get("detail_long_edge")
    if detail is not None and (not isinstance(detail, int) or detail < 1 or detail >= min(config["long_edges"])):
        raise ValueError("Detail-control edge must be smaller than every input canvas")
    context = sorted(v["id"] for v in manifest["views"] if v["id"] not in queries)
    count = len(manifest["views"])
    configs, skipped, seen = [], [], set()
    for seed in config["seeds"]:
        shuffled = list(context)
        random.Random(seed).shuffle(shuffled)
        for requested in config["view_counts"]:
            n = count if requested == "all" else requested
            if not isinstance(n, int) or n < len(queries):
                raise ValueError("Every configuration must retain all query views")
            if n > count:
                skipped.append({"seed": seed, "requested": requested, "reason": "not_enough_images"})
                continue
            # Keep full-scene order fixed: repeated seeds must not duplicate the
            # all-view experiment or introduce an image-order confound.
            selected = queries + (context if n == count else shuffled[:n - len(queries)])
            for resolution in config["long_edges"]:
                key = (tuple(selected), resolution)
                if key in seen:
                    continue
                seen.add(key)
                setting = {"view_ids": selected, "query_ids": queries, "views": n,
                           "long_edge": resolution, "seed": seed}
                if config.get("protocol_version", 1) >= 2:
                    setting["requested_views"] = requested
                if detail is not None:
                    setting["detail_long_edge"] = detail
                setting["id"] = fingerprint(setting)[:12]
                configs.append(setting)
    control = config.get("detail_controls")
    if control:
        for detail_edge in control["detail_long_edges"]:
            detail_config = {**config, "long_edges": [control["input_long_edge"]],
                             "view_counts": [control["view_count"]], "detail_long_edge": detail_edge}
            detail_config.pop("detail_controls")
            configs.extend(make_plan(manifest, detail_config, check_files=False)["configurations"])
    if config.get("execution_order_seed") is not None:
        random.Random(f"{config['execution_order_seed']}:{manifest['scene']}").shuffle(configs)
    if not configs:
        raise ValueError("No valid experimental configurations")
    return {"schema_version": 1, "scene": manifest["scene"], "manifest": manifest,
            "manifest_sha256": fingerprint(manifest), "config": config,
            "config_sha256": fingerprint(config), "configurations": configs, "skipped": skipped}
