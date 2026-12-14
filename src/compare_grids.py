"""Compare the R=2 and multi-scale grids on the same DTD test photographs."""

import csv
from collections import Counter

from data.download import CLASSES
from src.model import save_table
from src.prepare_data import RESULTS


def compare(rows):
    """Count each photo once, grouping the four outcomes by its true label."""
    counts = {label: Counter() for label in CLASSES}
    seen = set()
    for row in rows:
        image, truth = row["image"], row["truth"]
        if not image or image in seen:
            raise ValueError(f"Missing or duplicate image name: {image!r}")
        seen.add(image)
        if any(row[key] not in CLASSES for key in ("truth", "grid_r2", "grid_r123")):
            raise ValueError(f"Unknown or missing texture label for {image}")
        r2 = row["grid_r2"] == truth
        multi = row["grid_r123"] == truth
        counts[truth][r2, multi] += 1

    summary = []
    for label, outcomes in counts.items():
        if not outcomes:
            continue
        lost = outcomes[True, False]
        gained = outcomes[False, True]
        summary.append(dict(label=label, both_correct=outcomes[True, True],
                            r2_only_correct=lost, multiscale_only_correct=gained,
                            both_wrong=outcomes[False, False], net_correct=gained - lost))
    return summary


def main():
    with (RESULTS / "predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if Counter(row["truth"] for row in rows) != {label: 40 for label in CLASSES}:
        raise ValueError("Expected 40 test photos per class. Run python -m src.evaluate again.")
    summary = compare(rows)
    save_table("grid_comparison.csv", summary)
    gained = sum(row["multiscale_only_correct"] for row in summary)
    lost = sum(row["r2_only_correct"] for row in summary)
    print(f"Multi-scale vs R=2 over {len(rows)} photos: {gained} corrections, "
          f"{lost} new errors, {gained - lost:+d} correct overall.")


if __name__ == "__main__":
    main()
