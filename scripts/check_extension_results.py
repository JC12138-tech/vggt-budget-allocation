"""CPU-only audit of the published extension; no local images/checkpoints needed."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/extension_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    freeze = read(DEST / "freeze.json")
    data = read(DEST / "measurements.json")
    rows, roles = data["rows"], data["row_roles"]
    assert len(rows) == len({(r["scene"], r["id"]) for r in rows}) == 169
    new = [r for r in rows if r["id"] in roles[r["scene"]]["extension_ids"]]
    assert len(new) == 153 and Counter(r["status"] for r in new) == {"ok": 123, "oom_under_declared_cap": 30}
    assert len(rows)-len(new) == 16
    assert all(r["views"] in (24, 32) and r["long_edge"] == 518 for r in new if r["status"] != "ok")
    provenance = read(DEST / "execution_provenance.json")
    for name, expected in freeze["original_source_hashes"].items():
        assert hashlib.sha256((ROOT/name).read_text(encoding="utf-8").encode()).hexdigest() == expected, name
    assert hashlib.sha256((ROOT/"scripts/extend_budget.py").read_text(encoding="utf-8").encode()).hexdigest() == freeze["driver_sha256"]
    for scene, source in provenance["sources"].items():
        selected = [r for r in rows if r["scene"] == scene]
        raw = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in selected)
        assert hashlib.sha256(raw.encode()).hexdigest() == source["extension_results_sha256"]
        assert source["metadata"]["status"] == "completed"
        for row in selected:
            if row["status"] == "ok":
                assert [q["valid_pixels"] for q in row["depth"]["queries"]] == source["fixed_query_valid_pixels"]
                assert len(row["runs"]) == 3
    anchors = read(DEST/"timing_anchors.json")
    assert len(anchors) == 16
    assert all(r["status"] == "ok" and r["arrays_bitwise_equal"] and not r["outside_review_band"] for r in anchors)
    original = read(ROOT/"results/formal_v1/measurements.json")["rows"]
    lookup = {(r["scene"], r["id"]): r for r in original+new}
    choices = read(DEST/"policy_choices.json")
    assert len(choices) == len({(r["grid"],r["scene"],r["budget_seconds"],r["seed"],r["policy"]) for r in choices}) == 1080
    for r in choices:
        if r["status"] == "ok":
            m = lookup[r["scene"],r["selected_id"]]
            assert m["status"] == "ok" and "detail_long_edge" not in m
            assert m["inference_seconds"] <= r["budget_seconds"] and r["abs_rel"] == m["depth"]["abs_rel"]
            if r["grid"] == "original":
                assert m["requested_views"] not in (16,24,32)
    old_choices = read(ROOT/"results/formal_v1/policy_choices.json")
    old_lookup = {(r["scene"],r["budget_seconds"],r["seed"],r["policy"]):r for r in choices if r["grid"] == "original"}
    for r in old_choices:
        n = old_lookup[r["scene"],r["budget_seconds"],r["seed"],r["policy"]]
        assert n["status"] == r["status"]
        assert n.get("selected_id") == r.get("selected_id")
    for s in read(DEST/"policy_summary.json"):
        rs = [r for r in choices if (r["grid"],r["budget_seconds"],r["policy"]) == (s["grid"],s["budget_seconds"],s["policy"])]
        assert len(rs) == 18
        scenes = [scene for scene in freeze["evaluation_scenes"] if all(r["status"] == "ok" for r in rs if r["scene"] == scene)]
        assert len(scenes) == s["covered_scenes"]
        if scenes:
            for metric in ("abs_rel", "auc_30", "inference_seconds"):
                expected = mean(mean(r[metric] for r in rs if r["scene"] == scene) for scene in scenes)
                assert abs(expected-s[metric]) < 1e-12
    print("Extension publication PASS: 169 raw hashes/records, 153 new + 16 identical anchors, 1080 policy slots, 360 original selections unchanged.")


if __name__ == "__main__":
    main()
