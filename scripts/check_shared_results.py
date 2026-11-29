"""Validate the Git-shareable result snapshot without GPU, images or weights."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/"results/formal_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    freeze = read(ROOT/"results/preflight_20261129/freeze.json")
    provenance = read(DEST/"execution_provenance.json")
    rows = read(DEST/"measurements.json")["rows"]
    assert len(rows) == len({(r["scene"], r["id"]) for r in rows}) == 206
    assert Counter(r["status"] for r in rows) == {"ok": 200, "oom_under_declared_cap": 6}
    for source, expected in freeze["source_hashes"].items():
        assert hashlib.sha256((ROOT/source).read_text(encoding="utf-8").encode()).hexdigest() == expected, source
    for scene in freeze["evaluation_scenes"]:
        selected = [r for r in rows if r["scene"] == scene]
        record = provenance["scenes"][scene]
        assert record["metadata"]["status"] == "completed"
        assert record["metadata"]["plan_sha256"] == freeze["plan_sha256"][scene]
        assert dict(Counter(r["status"] for r in selected)) == record["status_counts"]
        # Reconstruct the original runner's JSONL serialization from published
        # full measurements, then compare its independently recorded hash.
        raw = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in selected)
        assert hashlib.sha256(raw.encode()).hexdigest() == record["raw_results_sha256"], scene
        for row in selected:
            if row["status"] == "ok":
                assert row["depth_status"] == row["pose_status"] == "evaluated"
                assert [q["valid_pixels"] for q in row["depth"]["queries"]] == record["fixed_valid_pixels"]
            else:
                assert row["requested_views"] == "all" and row["long_edge"] == 518
    choices = read(DEST/"policy_choices.json")
    assert len(choices) == len({(r["scene"], r["budget_seconds"], r["seed"], r["policy"]) for r in choices}) == 360
    lookup = {(r["scene"], r["id"]): r for r in rows}
    for choice in choices:
        if choice["status"] == "ok":
            selected = lookup[choice["scene"], choice["selected_id"]]
            assert selected["status"] == "ok" and "detail_long_edge" not in selected
            assert selected["inference_seconds"] <= choice["budget_seconds"]
            assert choice["abs_rel"] == selected["depth"]["abs_rel"]
    for summary in read(DEST/"policy_summary.json"):
        selected = [r for r in choices if (r["budget_seconds"], r["policy"]) == (summary["budget_seconds"], summary["policy"])]
        assert len(selected) == 18
        covered = [s for s in freeze["evaluation_scenes"] if all(r["status"] == "ok" for r in selected if r["scene"] == s)]
        assert len(covered) == summary["covered_scenes"]
        if covered:
            expected = sum(sum(r["abs_rel"] for r in selected if r["scene"] == s)/3 for s in covered)/len(covered)
            assert abs(summary["abs_rel"]-expected) < 1e-12
    controls = read(DEST/"detail_controls.json")
    assert len(controls) == 36
    detail = read(DEST/"detail_size_analysis.json")
    assert len(detail["means"]) == 5 and len(detail["comparisons"]) == 4
    for comparison in detail["comparisons"]:
        assert len(comparison["scenes"]) == 6
        assert comparison["better_scenes"] == sum(r["difference"] < -1e-8 for r in comparison["scenes"])
        assert comparison["worse_scenes"] == sum(r["difference"] > 1e-8 for r in comparison["scenes"])
    print("Shared results PASS: 206 raw records/hash matches, 200 valid + 6 OOM, 360 policy slots, 36 control slots; frozen source unchanged.")


if __name__ == "__main__":
    main()
