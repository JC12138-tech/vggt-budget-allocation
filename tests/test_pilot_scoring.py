import unittest
import torch
import torch.nn.functional as F
from pilot.scoring import feature_scores, retained_indices


class ScoringTests(unittest.TestCase):
    def test_matches_all_patch_pairs_not_diagonal_only(self):
        torch.manual_seed(73)
        features = torch.randn(4, 11, 8)
        unit = F.normalize(features, dim=-1)
        expected = torch.stack([(x @ unit[2].T).mean() for x in unit])
        torch.testing.assert_close(feature_scores(features, anchor=2), expected)

    def test_mean_vectors_must_not_be_renormalized(self):
        features = torch.tensor([[[1., 0.], [0., 1.]], [[1., 0.], [0., 1.]]])
        torch.testing.assert_close(feature_scores(features), torch.tensor([0.5, 0.5]))

    def test_force_anchor_keep_and_inclusive_threshold(self):
        scores = torch.tensor([0.1, 0.65, 0.64, 0.8])
        self.assertEqual(retained_indices(scores, 0.65), [0, 1, 3])

    def test_bad_features_fail_instead_of_hiding_nan(self):
        with self.assertRaises(ValueError):
            feature_scores(torch.full((2, 3, 4), float("nan")))
        with self.assertRaises(ValueError):
            feature_scores(torch.empty(2, 0, 4))


if __name__ == "__main__":
    unittest.main()
