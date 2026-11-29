"""Exercise completed-result aggregation without any images, weights or CUDA."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import os
from unittest.mock import patch

from vggt_budget.planning import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("formal_analysis", ROOT/"scripts/analyze_formal.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
driver_spec = importlib.util.spec_from_file_location("formal_driver", ROOT/"scripts/formal.py")
driver = importlib.util.module_from_spec(driver_spec)
driver_spec.loader.exec_module(driver)


class FormalAnalysisTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "The experiment lock runs in Linux")
    def test_final_record_survives_interrupted_metadata_finalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder/"results.jsonl").write_text('{"id":"a","status":"ok"}\n')
            write_json(folder/"metadata.json", {"status": "running", "sessions": [],
                                                "active_session": {"new_configurations": 1}})
            with self.assertRaises(ValueError):
                driver.recover_completed_metadata(folder, {"configurations": [{"id": "a"}, {"id": "b"}]})
            self.assertEqual(read_json(folder/"metadata.json")["status"], "running")
            driver.recover_completed_metadata(folder, {"configurations": [{"id": "a"}]})
            self.assertEqual(read_json(folder/"metadata.json")["status"], "completed")
            self.assertEqual((folder/"results.jsonl").read_text(), '{"id":"a","status":"ok"}\n')

    def test_coverage_and_pairing_exclude_budget_violations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_json(root/"configs/formal_v1.json", {"time_budgets_seconds": [1.], "seeds": [0],
                                                       "detail_controls": {"detail_long_edges": []}})
            write_json(root/"results/preflight_20261129/freeze.json", {
                "evaluation_scenes": ["a", "b"], "fixed_development_choices": {
                    "1.0": {"requested_views": 4, "long_edge": 518}}})
            import json
            for scene in ("a", "b"):
                folder = root/"outputs/formal_v1"/scene
                rows = [dict(id=str(i), scene=scene, seed=0, status="ok", views=n, requested_views=n,
                             view_ids=list(range(n)), long_edge=r, inference_seconds=t, pipeline_seconds=t+1,
                             depth={"abs_rel": error, "delta_1_25": .8, "queries": [{"valid_pixels": 20}]},
                             pose_vggt={"auc_5": .2, "auc_30": .5})
                        for i, (n, r, t, error) in enumerate([(4, 518, .9 if scene == "a" else 1.1, .1), (8, 336, .8, .2)])]
                write_json(folder/"metadata.json", {"status": "completed"})
                write_json(folder/"plan.json", {"configurations": [{"id": r["id"]} for r in rows]})
                (folder/"results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            with patch.object(analysis, "ROOT", root), patch.object(analysis, "expand_seed_aliases", lambda rows, plan: rows):
                analysis.analyze()
            results = read_json(root/"results/formal_v1/policy_summary.json")
            self.assertEqual(next(r for r in results if r["policy"] == "fixed")["covered_scenes"], 1)
            self.assertEqual(next(r for r in results if r["policy"] == "more_views")["covered_scenes"], 2)
            paired = read_json(root/"results/formal_v1/paired_scene_differences.json")
            self.assertEqual({r["scene"] for r in paired}, {"a"})


if __name__ == "__main__":
    unittest.main()
