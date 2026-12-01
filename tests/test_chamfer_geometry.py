"""Analytic geometry/metric checks; no images, weights or CUDA required."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from chamfer_geometry import align_similarity, distances, predicted_samples, truth_samples, unproject
from vggt_budget.data import depth_on_common_grid


class ChamferTests(unittest.TestCase):
    def test_bidirectional_unsquared_distance_matches_brute_force(self):
        p = np.array([[0., 0, 0], [4, 0, 0]])
        g = np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0]])
        a, c = distances(p, g)
        np.testing.assert_allclose(a, cdist(p, g).min(1))
        np.testing.assert_allclose(c, cdist(p, g).min(0))
        self.assertAlmostEqual(a.mean(), 1)
        self.assertAlmostEqual(c.mean(), 1)

    def test_similarity_recovers_known_scale_rotation_translation(self):
        x = np.random.default_rng(7).normal(size=(100, 3))
        r = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        y = 2.3*x@r.T+np.array([4, -2, 1])
        aligned, tr = align_similarity(x, y)
        np.testing.assert_allclose(aligned, y, atol=1e-12)
        self.assertAlmostEqual(tr['scale'], 2.3)
        self.assertAlmostEqual(tr['det_rotation'], 1)

    def test_alignment_cannot_hide_reflection_or_independent_view_warp(self):
        x = np.random.default_rng(11).normal(size=(120, 3))
        reflected = x*np.array([-1, 1, 1])
        aligned, tr = align_similarity(reflected, x)
        self.assertAlmostEqual(tr['det_rotation'], 1)
        self.assertGreater(np.linalg.norm(aligned-x, axis=1).mean(), .1)
        warped = x.copy()
        warped[:40] += [1, 0, 0]
        aligned, _ = align_similarity(warped, x)
        self.assertGreater(np.linalg.norm(aligned-x, axis=1).mean(), .1)

    def test_depth_sampling_and_mask_match_frozen_evaluator(self):
        truth = np.arange(80*120, dtype=float).reshape(80, 120)+1
        truth[::3, ::5] = np.inf
        view = dict(width=120, height=80, K=[[90, 0, 60], [0, 90, 40], [0, 0, 1]], w2c=np.eye(4)[:3])
        gt = truth_samples(truth, view, 70)
        tr = dict(original_width=120, original_height=80, resized_width=42, resized_height=28,
                  left=0, top=7, long_edge=42)
        pred = np.random.default_rng(0).uniform(1, 10, (42, 42))
        _, z = predicted_samples(pred, tr, gt['uv_native'], view['K'], view['w2c'])
        p, g = depth_on_common_grid(pred, truth, tr, 70)
        valid = np.isfinite(g) & (g > 0)
        np.testing.assert_array_equal(gt['valid_flat'], np.flatnonzero(valid))
        np.testing.assert_allclose(z, p[valid], atol=1e-12)
        np.testing.assert_array_equal(gt['depth'], g[valid])

    def test_half_pixel_and_resizing_preserve_plane_geometry(self):
        k = np.array([[80., 0, 61], [0, 90, 39], [0, 0, 1]])
        pose = np.column_stack((np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]]), [1, 2, 3]))
        view = dict(width=120, height=80, K=k, w2c=pose)
        gt = truth_samples(np.full((80, 120), 5.), view, 70)
        for edge in [28, 56, 84]:
            rw, rh = edge, round(edge*80/120)
            left, top = 0, (edge-rh)//2
            tr = dict(original_width=120, original_height=80, resized_width=rw, resized_height=rh,
                      left=left, top=top, long_edge=edge)
            a = np.array([[rw/120, 0, left-.5], [0, rh/80, top-.5], [0, 0, 1]])
            p, _ = predicted_samples(np.full((edge, edge), 5.), tr, gt['uv_native'], a@k, pose)
            np.testing.assert_allclose(p, gt['points'], atol=1e-12)

    def test_invalid_prediction_is_not_silently_removed(self):
        with self.assertRaises(ValueError):
            unproject([[0, 0]], [np.nan], np.eye(3), np.eye(4)[:3])
        with self.assertRaises(ValueError):
            align_similarity(np.ones((4, 3)), np.ones((4, 3)))


if __name__ == '__main__':
    unittest.main()
