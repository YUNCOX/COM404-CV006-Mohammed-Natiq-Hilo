"""Texture descriptors for one image. No fitting or labels are needed here."""

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import local_binary_pattern

SIZE = 256
P = 8
RADII = (1, 2, 3)
BINS = P * (P - 1) + 3  # 58 uniform patterns and one bin for all others


def grayscale(path):
    with Image.open(path) as image:
        gray = image.convert("L")
        square = ImageOps.fit(gray, (SIZE, SIZE), method=Image.Resampling.BILINEAR)
        return np.asarray(square)


def histogram(codes):
    counts = np.bincount(codes.ravel(), minlength=BINS)
    return np.sqrt(counts / counts.sum())


def describe(gray):
    """Return 3 scales x 5 regions x 59 bins. Region 0 is the whole map."""
    scales = []
    for radius in RADII:
        # u2 retains orientation, unlike scikit-image's 'uniform' (riu2).
        codes = local_binary_pattern(gray, P, radius, method="nri_uniform")
        # Keep only centres whose full sampling circle lies inside the image.
        valid = codes[radius:-radius, radius:-radius].astype(np.uint8)
        regions = [histogram(valid)]
        for row in np.vsplit(valid, 2):
            for cell in np.hsplit(row, 2):
                regions.append(histogram(cell))
        scales.append(regions)
    return np.asarray(scales)


def variants():
    for layout in ("global", "grid"):
        for radii in ("1", "2", "3", "123"):
            yield f"{layout}_r{radii}"


def design_matrix(features, variant):
    """Select one layout and one or all scales, preserving sample order."""
    layout, radii = variant.split("_r")
    indices = [RADII.index(int(r)) for r in radii]
    regions = slice(0, 1) if layout == "global" else slice(1, 5)
    return features[:, indices, regions, :].reshape(len(features), -1)
