"""Verify the paired comparison without fitting either model."""

import csv
import unittest

from data.download import CLASSES
from src.compare_grids import compare
from src.prepare_data import RESULTS


def read_table(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class GridComparisonTests(unittest.TestCase):
    def test_outcomes_include_two_different_wrong_labels(self):
        pairs = [("striped", "striped"), ("striped", "knitted"),
                 ("cracked", "striped"), ("bubbly", "striped"), ("knitted", "bubbly")]
        rows = [dict(image=f"{i}.jpg", truth="striped", grid_r2=a, grid_r123=b)
                for i, (a, b) in enumerate(pairs)]
        self.assertEqual(compare(rows), [
            dict(label="striped", both_correct=1, r2_only_correct=1,
                 multiscale_only_correct=2, both_wrong=1, net_correct=1)
        ])

    def test_duplicate_photo_is_rejected(self):
        row = dict(image="one.jpg", truth="bubbly", grid_r2="bubbly", grid_r123="cracked")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare([row, row])

    def test_invalid_prediction_is_not_counted_as_a_mistake(self):
        row = dict(image="one.jpg", truth="bubbly", grid_r2="", grid_r123="cracked")
        with self.assertRaisesRegex(ValueError, "one.jpg"):
            compare([row])

    def test_published_comparison_matches_predictions_and_metrics(self):
        summary = compare(read_table("predictions.csv"))
        published = read_table("grid_comparison.csv")
        self.assertEqual(published, [{k: str(v) for k, v in row.items()} for row in summary])
        self.assertEqual([row["label"] for row in summary], list(CLASSES))
        for row in summary:
            self.assertEqual(row["both_correct"] + row["r2_only_correct"] +
                             row["multiscale_only_correct"] + row["both_wrong"], 40)
        scores = {r["variant"]: int(r["test_correct"]) for r in read_table("metrics.csv")}
        both = sum(r["both_correct"] for r in summary)
        lost = sum(r["r2_only_correct"] for r in summary)
        gained = sum(r["multiscale_only_correct"] for r in summary)
        self.assertEqual((gained, lost), (22, 18))
        self.assertEqual(both + lost, scores["grid_r2"])
        self.assertEqual(both + gained, scores["grid_r123"])
        self.assertEqual(sum(r["net_correct"] for r in summary), gained - lost)
