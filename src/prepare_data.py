"""Validate the official split and compute the LBP maps once per image."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from data.download import CLASSES, DATA, SPLITS
from src.features import describe, grayscale

ROOT = DATA.parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
IMAGES = DATA / "dtd" / "images"


def read_split(split):
    path = DATA / "dtd" / "labels" / f"{split}1.txt"
    names = path.read_text(encoding="utf-8").splitlines()
    return [name for name in names if name.split("/")[0] in CLASSES]


def check_splits(splits):
    seen = set()
    for split in SPLITS:
        names = splits[split]
        counts = Counter(name.split("/")[0] for name in names)
        if counts != {label: 40 for label in CLASSES}:
            raise ValueError(f"Expected 40 per class in {split}, got {counts}")
        if len(set(names)) != len(names) or seen.intersection(names):
            raise ValueError(f"Duplicate image within or across splits at {split}")
        seen.update(names)


def extract_one(name):
    return describe(grayscale(IMAGES / name))


def load(split):
    with np.load(CACHE / f"{split}.npz") as data:
        return data["features"], data["labels"], data["names"]


def main():
    splits = {key: read_split(key) for key in SPLITS}
    check_splits(splits)
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for split, names in splits.items():
            labels = [name.split("/")[0] for name in names]
            features = np.stack(list(pool.map(extract_one, names)))
            np.savez(CACHE / f"{split}.npz", features=features, labels=labels, names=names)
            print(f"{split:5}  {features.shape}  (images, radii, regions, bins)")


if __name__ == "__main__":
    main()
