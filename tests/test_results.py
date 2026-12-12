"""Cross-check the published tables without downloading the photographs."""

import csv
import unittest
from collections import Counter

from data.download import CLASSES
from src.features import variants
from src.model import load_choices
from src.prepare_data import RESULTS


def read(name):
    with (RESULTS / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


@unittest.skipUnless((RESULTS / "metrics.csv").exists(), "Run src.evaluate first")
class ResultTests(unittest.TestCase):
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
        for row in read("examples.csv"):
            photo = predictions[row["image"]]
            self.assertEqual(row["truth"], photo["truth"])
            self.assertEqual(row["predicted"], photo[winner])
