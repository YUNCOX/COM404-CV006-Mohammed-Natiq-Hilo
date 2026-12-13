"""Optional sensitivity check. Leave the official split-1 files and scores intact."""

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from src.features import design_matrix
from src.model import refit, save_table, select
from src.prepare_data import IMAGES, dtd_input, load
from src.train import validation_trials


def thumbnails(names):
    """Centre and normalise 64 x 64 grayscale previews of the full photos."""
    pixels = []
    for name in names:
        with dtd_input(IMAGES / name) as path, Image.open(path) as image:
            preview = image.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
            pixels.append(np.asarray(preview, dtype=float).ravel())
    x = np.stack(pixels)
    x -= x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norm == 0, 1, norm)


def screen(earlier, later, stage, threshold=0.98):
    # The dot product of two centred unit vectors is their Pearson correlation.
    left, left_names = earlier
    right, right_names = later
    similarity = right @ left.T
    matches = similarity >= threshold
    pairs = [
        dict(stage=stage, earlier=left_names[j], later=right_names[i],
             correlation=round(float(similarity[i, j]), 6))
        for i, j in zip(*np.where(matches))
    ]
    return ~matches.any(axis=1), pairs


def main():
    train, y_train, a = load("train")
    val, y_val, b = load("val")
    test, y_test, c = load("test")
    ta, tb, tc = thumbnails(a), thumbnails(b), thumbnails(c)
    keep_val, val_pairs = screen((ta, a), (tb, b), "validation")
    earlier = (np.vstack([ta, tb]), np.concatenate([a, b]))
    keep_test, test_pairs = screen(earlier, (tc, c), "test")
    save_table("overlap.csv", val_pairs + test_pairs,
               fields=["stage", "earlier", "later", "correlation"])
    print(f"Retained {len(train)} train, {keep_val.sum()} validation and {keep_test.sum()} test.")

    # Repeat model selection using only the remaining validation photographs.
    val, y_val = val[keep_val], y_val[keep_val]
    choices, winner = select(validation_trials(train, y_train, val, y_val))
    dev = np.concatenate([train, val])
    labels = np.concatenate([y_train, y_val])
    rows = []
    for name, choice in choices.items():
        model = refit(dev, labels, choice)
        pred = model.predict(design_matrix(test[keep_test], name))
        hits = int((pred == y_test[keep_test]).sum())
        rows.append(dict(**choice, test_correct=hits,
                         test_total=len(pred), test_pct=round(100 * hits / len(pred), 2),
                         selected=int(name == winner)))
        print(f"{name:12} {hits}/{len(pred)}  {100 * hits / len(pred):.2f}%")
    print("Selected on filtered validation:", winner)
    save_table("sensitivity.csv", rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
