import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from vggt_budget.data import depth_on_common_grid, import_eth3d, letterbox
from vggt_budget.eth3d import nearest_depth, original_coordinates
from vggt_budget.metrics import depth_errors, pose_errors, quaternion_rotation
from vggt_budget.planning import make_plan, validate_manifest


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"schema_version": 1, "scene": "synthetic", "query_ids": ["0", "1", "2"],
                         "views": [{"id": str(i), "image": "unused"} for i in range(10)]}
        self.config = {"schema_version": 1, "query_count": 3, "long_edges": [224, 518],
                       "view_counts": [4, 8, "all"], "seeds": [0, 1], "repeats": 3, "warmups": 1}

    def test_nested_subsets_shared_across_resolutions(self):
        a = make_plan(self.manifest, self.config, check_files=False)
        b = make_plan(self.manifest, self.config, check_files=False)
        self.assertEqual(a, b)
        settings = a["configurations"]
        for seed in [0, 1]:
            selected = [s for s in settings if s["seed"] == seed and s["views"] in [4, 8]]
            for count in [4, 8]:
                paired = [s for s in selected if s["views"] == count]
                self.assertEqual(paired[0]["view_ids"], paired[1]["view_ids"])
            four = next(s for s in selected if s["views"] == 4)
            eight = next(s for s in selected if s["views"] == 8)
            self.assertEqual(four["view_ids"], eight["view_ids"][:4])
        self.assertEqual(sum(s["views"] == 10 for s in settings), 2)

    def test_duplicate_queries_rejected(self):
        self.manifest["query_ids"] = ["0", "0", "1"]
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest, check_files=False)

    def test_detail_control_has_distinct_ids_and_identical_subsets(self):
        self.config["long_edges"] = [518]
        native = make_plan(self.manifest, self.config, check_files=False)
        self.config["detail_long_edge"] = 224
        control = make_plan(self.manifest, self.config, check_files=False)
        for a, b in zip(native["configurations"], control["configurations"]):
            self.assertNotEqual(a["id"], b["id"])
            self.assertEqual(a["view_ids"], b["view_ids"])
        self.config["detail_long_edge"] = 518
        with self.assertRaises(ValueError):
            make_plan(self.manifest, self.config, check_files=False)

    def test_missing_depth_alignment_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory)/"image.png"
            Image.new("RGB", (5, 5)).save(image)
            for view in self.manifest["views"]:
                view["image"] = str(image)
            self.manifest["views"][0]["depth_npy"] = "unaligned_depth.npy"
            with self.assertRaisesRegex(ValueError, "explicitly verified"):
                validate_manifest(self.manifest)


class GeometryTests(unittest.TestCase):
    def test_detail_control_keeps_geometry_but_removes_fine_detail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"detail.png"
            checker = ((np.indices((260, 518)).sum(axis=0) % 2)*255).astype(np.uint8)
            Image.fromarray(checker).convert("RGB").save(path)
            original, transform = letterbox(path, 518)
            degraded, control = letterbox(path, 518, detail_long_edge=224)
            self.assertEqual(transform, {k: v for k, v in control.items() if k != "detail_long_edge"})
            y = transform["top"]
            self.assertGreater(original[:, y+8:y+252, 8:-8].std(), 0.4)
            self.assertLess(degraded[:, y+8:y+252, 8:-8].std(), 0.02)
            np.testing.assert_array_equal(original[:, :y], degraded[:, :y])

    def test_depth_remap_preserves_holes_and_rejects_outside(self):
        depth = np.array([[2, np.inf], [4, 5]], dtype=np.float32)
        points = np.array([[0, 0], [1, 0], [-1, 0], [2, 0], [np.nan, 1], [0.49, 1]])
        actual = nearest_depth(depth, points)
        np.testing.assert_array_equal(actual, [2, np.inf, np.inf, np.inf, np.inf, 4])

    def test_camera_mapping_respects_half_pixel_centers(self):
        class Camera:
            def __init__(self, focal, center):
                self.focal, self.center = focal, np.array(center)
            def cam_from_img(self, xy):
                return (xy-self.center)/self.focal
            def img_from_cam(self, rays):
                return rays[:, :2]/rays[:, 2:]*self.focal+self.center
        # Source focal length is twice target: array coordinate x maps to 2x+0.5.
        target, source = Camera(10, [0, 0]), Camera(20, [0, 0])
        actual = original_coordinates(target, source, np.array([0, 2]), np.array([0, 3]))
        np.testing.assert_allclose(actual, [[0.5, 0.5], [4.5, 6.5]])

    def test_pose_metrics_invariant_to_world_gauge_and_positive_scale(self):
        truth = np.repeat(np.eye(4)[None, :3], 3, axis=0)
        truth[1, 0, 3] = -1
        truth[2, 1, 3] = -2
        gauge = quaternion_rotation([0.9, 0.1, 0.2, -0.3])
        pred = truth.copy()
        pred[:, :, :3] = truth[:, :, :3] @ gauge.T
        pred[:, :, 3] = 2.5*truth[:, :, 3] - np.einsum("nij,j->ni", pred[:, :, :3], [3, 4, 5])
        result = pose_errors(pred, truth)
        self.assertLess(result["rotation_mean_deg"], 1e-5)
        self.assertLess(result["translation_direction_mean_deg"], 1e-5)

    def test_translation_sign_and_degeneracy_are_not_hidden(self):
        truth = np.repeat(np.eye(4)[None, :3], 2, axis=0)
        truth[1, 0, 3] = 1
        pred = truth.copy()
        pred[1, 0, 3] = -1
        self.assertAlmostEqual(pose_errors(pred, truth)["translation_direction_mean_deg"], 180)
        pred[1, 0, 3] = 0
        result = pose_errors(pred, truth)
        self.assertEqual(result["degenerate_translation_pairs"], 1)
        self.assertIsNone(result["translation_direction_mean_deg"])

    def test_shared_depth_scale_does_not_hide_cross_view_inconsistency(self):
        truth = [np.ones((3, 3)), np.ones((3, 3))]
        self.assertAlmostEqual(depth_errors([t*2 for t in truth], truth)["abs_rel"], 0)
        self.assertGreater(depth_errors([truth[0], truth[1]*3], truth)["abs_rel"], 0.1)
        with self.assertRaises(ValueError):
            depth_errors([truth[0]*np.nan, truth[1]], truth)

    def test_pixel_mapping_uses_the_same_native_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"image.png"
            Image.new("RGB", (200, 100)).save(path)
            truth = np.ones((100, 200), dtype=np.float32)
            for edge in (224, 518):
                _, transform = letterbox(path, edge)
                xx = np.arange(edge)
                # Synthetic depth linear in native x; bilinear interpolation is exact away from edges.
                native_x = (xx-transform["left"]+0.5)*200/transform["resized_width"]-0.5
                prediction = np.broadcast_to(3+native_x/200, (edge, edge))
                sample, grid = depth_on_common_grid(prediction, truth, transform, 140)
                expected = 3+((np.arange(140)+0.5)*200/140-0.5)/200
                np.testing.assert_allclose(sample[:, 1:-1], np.broadcast_to(expected, sample.shape)[:, 1:-1], atol=1e-6)
                self.assertEqual(grid.shape, (70, 140))

    def test_colmap_blank_observation_lines_and_distorted_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"cameras.txt").write_text("1 PINHOLE 20 10 15 15 10 5\n")
            lines = []
            for i in range(3):
                Image.new("RGB", (20, 10)).save(root/f"{i}.png")
                lines.append(f"{i} 1 0 0 0 {i} 0 0 1 {i}.png\n\n")
            (root/"images.txt").write_text("".join(lines))
            manifest = import_eth3d("toy", root/"cameras.txt", root/"images.txt", root)
            self.assertEqual(len(manifest["views"]), 3)
            self.assertEqual(manifest["views"][2]["w2c"][0][3], 2)
            (root/"cameras.txt").write_text("1 THIN_PRISM_FISHEYE 20 10 1 2 3\n")
            with self.assertRaisesRegex(ValueError, "UNDISTORTED"):
                import_eth3d("toy", root/"cameras.txt", root/"images.txt", root)


if __name__ == "__main__":
    unittest.main()
