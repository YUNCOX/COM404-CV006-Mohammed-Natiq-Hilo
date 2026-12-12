import unittest

import numpy as np

from src.model import classifier, select


class ModelTests(unittest.TestCase):
    def test_ties_prefer_low_c_then_short_descriptor(self):
        rows = [
            dict(variant="grid_r1", length=236, C=10, val_correct=120),
            dict(variant="global_r1", length=59, C=10, val_correct=120),
            dict(variant="global_r1", length=59, C=1, val_correct=120),
            dict(variant="grid_r123", length=708, C=1, val_correct=119),
        ]
        best, winner = select(rows)
        self.assertEqual(winner, "global_r1")
        self.assertEqual(best[winner]["C"], 1)

    def test_prediction_does_not_refit_pca(self):
        x = np.random.default_rng(404).normal(size=(20, 8))
        pipeline = classifier(1).fit(x, [0, 1] * 10)
        pipeline.predict(np.full((5, 8), 999))
        np.testing.assert_allclose(pipeline.named_steps["pca"].mean_, x.mean(axis=0))


if __name__ == "__main__":
    unittest.main()
