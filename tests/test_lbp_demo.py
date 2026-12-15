"""Check the classroom figure without downloading DTD."""

import unittest
from unittest.mock import patch

import numpy as np
from skimage.feature import local_binary_pattern

from src import lbp_demo
from src.features import describe


class DemoTests(unittest.TestCase):
    def test_example_must_be_in_training_list(self):
        with patch.object(lbp_demo, "read_split", return_value=[]) as read:
            with self.assertRaisesRegex(ValueError, "train1"):
                lbp_demo.main()
            read.assert_called_once_with("train")

    def test_maps_and_plotted_features_match_extraction(self):
        gray = np.random.default_rng(404).integers(0, 256, (32, 32), dtype=np.uint8)
        with patch.object(lbp_demo, "save") as save:
            lbp_demo.draw_demo(gray)
        fig, name = save.call_args.args
        self.addCleanup(lbp_demo.plt.close, fig)
        self.assertEqual(name, "lbp_demo.png")
        crop, r1, r2, r3, grid, chart = fig.axes
        np.testing.assert_array_equal(crop.images[0].get_array(), gray)
        for r, panel in enumerate((r1, r2, r3), start=1):
            codes = local_binary_pattern(gray, 8, r, method="nri_uniform")
            np.testing.assert_array_equal(panel.images[0].get_array(), codes[r:-r, r:-r])
        np.testing.assert_array_equal(grid.images[0].get_array(), r3.images[0].get_array())
        heights = [bar.get_height() for bar in chart.patches]
        np.testing.assert_allclose(heights, describe(gray)[2, 1])
