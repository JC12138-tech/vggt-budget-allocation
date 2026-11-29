import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from vggt_budget.inference import read_completed
from vggt_budget.metrics import vggt_histogram_auc, vggt_pose_metrics, pose_errors
from vggt_budget.planning import make_plan, read_json
from vggt_budget.protocol import choose_fixed, select_policy, expand_seed_aliases


class ProtocolTests(unittest.TestCase):
    def test_colliding_seed_subsets_reuse_measurement_without_missing_slots(self):
        manifest = {"schema_version": 1, "scene": "office", "query_ids": ["1", "13", "26"],
                    "views": [{"id": str(i), "image": "unused"} for i in range(1, 27)]}
        config = read_json(Path(__file__).resolve().parents[1]/"configs/development_v2.json")
        plan = make_plan(manifest, config, check_files=False)
        self.assertEqual(len(plan["configurations"]), 31)
        rows = [{**s, "status": "ok", "scene": "office", "inference_seconds": .1, "depth": {"abs_rel": .2}}
                for s in plan["configurations"]]
        expanded = expand_seed_aliases(rows, plan)
        self.assertEqual(len(expanded), 36)
        self.assertEqual(len({r["id"] for r in expanded}), 31)
        for seed in config["seeds"]:
            selected, status = select_policy(expanded, seed, 1., "fixed", {"requested_views": 4, "long_edge": 518})
            self.assertEqual(status, "ok")
            self.assertEqual(selected["seed"], seed)

    def test_budget_rules_use_cost_and_fixed_rule_does_not_fallback(self):
        rows = [dict(id=str(i), scene="toy", seed=0, status="ok", views=n, requested_views=n,
                     long_edge=r, inference_seconds=t, depth={"abs_rel": error})
                for i, (n, r, t, error) in enumerate([(4, 518, 1.2, .1), (8, 336, .9, .2), (12, 224, .6, .3)])]
        self.assertEqual(select_policy(rows, 0, 2., "more_views", None)[0]["views"], 12)
        self.assertEqual(select_policy(rows, 0, 2., "more_pixels", None)[0]["long_edge"], 518)
        fixed = choose_fixed(rows, [2.])["2.0"]
        self.assertEqual(fixed["requested_views"], 4)
        self.assertEqual(select_policy(rows, 0, 1., "fixed", fixed), (None, "budget_exceeded"))
        # Feasibility-based rules cannot look at quality; oracle deliberately can.
        changed = [{**r, "depth": {"abs_rel": 100-r["views"]}} for r in rows]
        self.assertEqual(select_policy(changed, 0, 2., "more_pixels", None)[0]["id"], "0")
        self.assertEqual(select_policy(changed, 0, 2., "oracle", None)[0]["views"], 12)

    def test_histogram_boundary_matches_released_estimator(self):
        self.assertAlmostEqual(vggt_histogram_auc([0, 4.9, 5, 6], [0]*4, 5), .35)
        with self.assertRaises(ValueError):
            vggt_histogram_auc([np.nan], [0], 5)

    def test_ambiguous_translation_and_degenerate_failure(self):
        truth = np.repeat(np.eye(4)[None, :3], 2, axis=0)
        truth[1, 0, 3] = 1
        pred = truth.copy()
        pred[1, 0, 3] = -1
        self.assertEqual(vggt_pose_metrics(pred, truth)["auc_30"], 1)
        self.assertEqual(pose_errors(pred, truth)["translation_direction_mean_deg"], 180)
        pred[1, 0, 3] = 0
        metrics = vggt_pose_metrics(pred, truth)
        self.assertEqual(metrics["auc_30"], 0)
        self.assertEqual(metrics["degenerate_translation_pairs"], 1)

    def test_native_and_detail_controls_share_samples_without_duplicates(self):
        manifest = {"schema_version": 1, "scene": "synthetic", "query_ids": ["0", "1", "2"],
                    "views": [{"id": str(i), "image": "unused"} for i in range(38)]}
        config = read_json(Path(__file__).resolve().parents[1]/"configs/development_v2.json")
        plan = make_plan(manifest, config, check_files=False)
        settings = plan["configurations"]
        self.assertEqual(len(settings), 36)
        self.assertEqual(len({s["id"] for s in settings}), 36)
        for control in (s for s in settings if "detail_long_edge" in s):
            native = next(s for s in settings if s["views"] == 4 and s["long_edge"] == 518
                          and s["seed"] == control["seed"] and "detail_long_edge" not in s)
            self.assertEqual(native["view_ids"], control["view_ids"])
        self.assertEqual(plan, make_plan(manifest, config, check_files=False))

    def test_interrupted_last_write_is_recoverable_but_corruption_is_not(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"results.jsonl"
            path.write_text('{"id":"a"}\n{"id":')
            self.assertEqual(read_completed(path, repair_tail=True), [{"id": "a"}])
            self.assertEqual(path.with_suffix(".interrupted_tail.txt").read_text(), '{"id":')
            path.write_text('{"id":"a"}')
            read_completed(path, repair_tail=True)
            with path.open("a") as out:
                out.write('{"id":"b"}\n')
            self.assertEqual(len(read_completed(path)), 2)
            path.write_text('{"id":"a"}\nbroken\n')
            with self.assertRaises(ValueError):
                read_completed(path, repair_tail=True)
            path.write_text('{"id":"a"}\n{"id":"a"}\n')
            with self.assertRaises(ValueError):
                read_completed(path, repair_tail=True)


if __name__ == "__main__":
    unittest.main()
