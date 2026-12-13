"""Validate the official split and compute the LBP maps once per image."""

import shlex
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from zipfile import BadZipFile

import numpy as np

from data.download import CLASSES, DATA, SPLITS
from src.features import describe, grayscale

ROOT = DATA.parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
IMAGES = DATA / "dtd" / "images"


def recovery_command(module):
    """Use the running interpreter, even if the environment isn't activated."""
    if sys.platform == "win32":
        return f'& "{sys.executable}" -m {module}'
    return f"{shlex.quote(sys.executable)} -m {module}"


@contextmanager
def dtd_input(path):
    """Keep the original read error and add the command to restore the file."""
    try:
        yield path
    except (OSError, UnicodeError) as error:
        error.add_note(f"Cannot read DTD input {path}. From the repository root, run\n"
                       f"{recovery_command('data.download')}\nThen retry the failed step.")
        raise


def read_split(split):
    path = DATA / "dtd" / "labels" / f"{split}1.txt"
    with dtd_input(path):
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
    with dtd_input(IMAGES / name) as path:
        gray = grayscale(path)
    return describe(gray), sha256(gray.tobytes()).digest()


def check_pixels(names, digests, seen):
    # DTD can contain the same photograph under two different filenames.
    for name, digest in zip(names, digests):
        if digest in seen:
            raise ValueError(f"Identical image inputs: {seen[digest]} and {name}")
        seen[digest] = name


def load(split):
    path = CACHE / f"{split}.npz"
    try:
        with np.load(path) as data:
            return data["features"], data["labels"], data["names"]
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
        error.add_note(f"Cannot read feature cache {path}. From the repository root, run\n"
                       f"{recovery_command('src.prepare_data')}\nThen retry the failed step.")
        raise


def main():
    splits = {key: read_split(key) for key in SPLITS}
    check_splits(splits)
    CACHE.mkdir(exist_ok=True)
    seen = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for split, names in splits.items():
            labels = [name.split("/")[0] for name in names]
            blocks, digests = zip(*pool.map(extract_one, names))
            check_pixels(names, digests, seen)
            features = np.stack(blocks)
            np.savez(CACHE / f"{split}.npz", features=features, labels=labels, names=names)
            print(f"{split:5}  {features.shape}  (images, radii, regions, bins)")
    print(f"Checked {len(seen)} distinct grayscale inputs.")


if __name__ == "__main__":
    main()
