import unittest

import numpy as np
from skimage.feature import local_binary_pattern

from data.download import CLASSES, SPLITS
from src.features import describe, design_matrix, variants
from src.prepare_data import check_pixels, check_splits


class FeatureTests(unittest.TestCase):
    def test_u2_separates_rotations_and_pools_nonuniform_patterns(self):
        # Exercise all 256 eight-bit words. At R=3 each sample lands in
        # its own patch, including the bilinearly interpolated diagonals.
        image = np.full((16 * 9, 16 * 9), 128, dtype=np.uint8)
        for word in range(256):
            y, x = np.array(divmod(word, 16)) * 9 + 4
            for bit in range(8):
                angle = bit * np.pi / 4
                row = y - round(3 * np.sin(angle))
                col = x + round(3 * np.cos(angle))
                image[row, col] = 255 if word & (1 << bit) else 0
        codes = local_binary_pattern(image, 8, 3, "nri_uniform")[4::9, 4::9].ravel()
        uniform = []
        for word, code in enumerate(codes):
            bits = f"{word:08b}"
            changes = sum(bits[i] != bits[i - 1] for i in range(8))
            if changes <= 2:
                uniform.append(code)
            else:
                self.assertEqual(code, 58)
        self.assertEqual(sorted(uniform), list(range(58)))

    def test_constant_image_has_one_pattern_in_every_region(self):
        blocks = describe(np.full((32, 32), 80, dtype=np.uint8))
        self.assertEqual(blocks.shape, (3, 5, 59))
        np.testing.assert_allclose(blocks[:, :, 57], 1.0)

    def test_histogram_mass_and_pooling(self):
        image = np.random.default_rng(404).integers(0, 256, (32, 32), dtype=np.uint8)
        probabilities = describe(image) ** 2
        np.testing.assert_allclose(probabilities.sum(axis=2), 1.0)
        # All four quadrants have the same area.
        np.testing.assert_allclose(probabilities[:, 0], probabilities[:, 1:].mean(axis=1))

    def test_eight_descriptor_shapes_and_region_order(self):
        blocks = np.arange(2 * 3 * 5 * 59).reshape(2, 3, 5, 59)
        lengths = [design_matrix(blocks, name).shape[1] for name in variants()]
        self.assertEqual(lengths, [59, 59, 59, 177, 236, 236, 236, 708])
        grid = design_matrix(blocks, "grid_r2")
        np.testing.assert_array_equal(grid, blocks[:, 1, 1:].reshape(2, -1))

    def test_split_overlap_is_rejected_even_when_balanced(self):
        splits = {
            split: [f"{c}/{split}_{i}.jpg" for c in CLASSES for i in range(40)]
            for split in SPLITS
        }
        check_splits(splits)
        splits["test"][0] = splits["train"][0]
        with self.assertRaises(ValueError):
            check_splits(splits)

    def test_identical_pixels_under_different_names_are_rejected(self):
        seen = {}
        check_pixels(["train_a.jpg"], [b"same"], seen)
        with self.assertRaises(ValueError):
            check_pixels(["test_b.jpg"], [b"same"], seen)


if __name__ == "__main__":
    unittest.main()
