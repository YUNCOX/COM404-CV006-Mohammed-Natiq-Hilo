"""Cross-check the published tables without downloading the photographs."""

import csv
import unittest
from collections import Counter

import numpy as np

from data.download import CLASSES
from src.check_overlap import screen
from src.features import variants
from src.model import load_choices
from src.prepare_data import RESULTS


def read(name):
    with (RESULTS / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


@unittest.skipUnless((RESULTS / "metrics.csv").exists(), "Run src.evaluate first")
class ResultTests(unittest.TestCase):
    def test_earlier_matches_only_exclude_later_images_once(self):
        earlier = (np.array([[1, 0], [1, 0]]), ["a", "b"])
        later = (np.array([[1, 0], [0, 1], [-1, 0]]), ["c", "d", "e"])
        keep, pairs = screen(earlier, later, "test")
        self.assertEqual(keep.tolist(), [False, True, True])
        self.assertEqual([row["later"] for row in pairs], ["c", "c"])

    def test_sensitivity_check_uses_reduced_counts(self):
        pairs = read("overlap.csv")
        self.assertTrue(all(float(r["correlation"]) >= 0.98 for r in pairs))
        val = 400 - len({r["later"] for r in pairs if r["stage"] == "validation"})
        test = 400 - len({r["later"] for r in pairs if r["stage"] == "test"})
        rows = read("sensitivity.csv")
        self.assertEqual([r["variant"] for r in rows], list(variants()))
        for r in rows:
            self.assertEqual(int(r["val_total"]), val)
            self.assertEqual(int(r["test_total"]), test)
            self.assertEqual(float(r["test_pct"]), round(100 * int(r["test_correct"]) / test, 2))
        selected = [r for r in rows if int(r["selected"])]
        self.assertEqual(len(selected), 1)
        self.assertEqual(int(selected[0]["val_correct"]), max(int(r["val_correct"]) for r in rows))

    def test_accuracies_follow_from_predictions(self):
        choices, winner = load_choices()
        metrics = read("metrics.csv")
        predictions = read("predictions.csv")
        self.assertEqual(len(predictions), 400)
        self.assertEqual(len({p["image"] for p in predictions}), 400)
        self.assertEqual([r["variant"] for r in metrics], list(variants()))
        for r in metrics:
            name = r["variant"]
            hits = sum(p["truth"] == p[name] for p in predictions)
            self.assertEqual(int(r["C"]), choices[name]["C"])
            self.assertEqual(int(r["test_correct"]), hits)
            self.assertEqual(float(r["test_pct"]), hits / 4)
            self.assertEqual(int(r["selected"]), int(name == winner))

    def test_confusion_and_examples_match_selected_model(self):
        _, winner = load_choices()
        predictions = {p["image"]: p for p in read("predictions.csv")}
        counts = Counter((p["truth"], p[winner]) for p in predictions.values())
        for row in read("confusion.csv"):
            self.assertEqual(sum(int(row[label]) for label in CLASSES), 40)
            for label in CLASSES:
                self.assertEqual(int(row[label]), counts[row["actual"], label])
        for row in read("per_class.csv"):
            label = row["label"]
            self.assertEqual(int(row["correct"]), counts[label, label])
            self.assertEqual(int(row["total"]), 40)
            self.assertEqual(float(row["recall_pct"]), 100 * counts[label, label] / 40)
        for row in read("examples.csv"):
            photo = predictions[row["image"]]
            self.assertEqual(row["truth"], photo["truth"])
            self.assertEqual(row["predicted"], photo[winner])
