"""One classifier shared by every descriptor, with PCA fitted inside the pipeline."""

import csv

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from src.features import design_matrix
from src.prepare_data import RESULTS, load

SEED = 404
C_VALUES = (1, 10, 100)


def classifier(c):
    return make_pipeline(
        PCA(n_components=0.95, svd_solver="full", random_state=SEED),
        SVC(C=c, kernel="rbf", gamma="scale", random_state=SEED),
    )


def save_table(filename, rows, fields=None):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def select(rows):
    """Choose C for each variant, then the variant, using validation counts only."""
    best = {}
    for row in rows:
        key = row["variant"]
        if key not in best or (row["val_correct"], -row["C"]) > (
            best[key]["val_correct"], -best[key]["C"]
        ):
            best[key] = row
    # Max keeps the first entry on a complete tie (fixed variant order).
    winner = max(best.values(), key=lambda r: (r["val_correct"], -r["length"]))
    return best, winner["variant"]


def load_choices():
    with (RESULTS / "validation.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in ("length", "C", "val_correct"):
            row[key] = int(row[key])
    return select(rows)


def development_data():
    train, y_train, _ = load("train")
    val, y_val, _ = load("val")
    return np.concatenate([train, val]), np.concatenate([y_train, y_val])


def refit(features, labels, choice):
    x = design_matrix(features, choice["variant"])
    return classifier(choice["C"]).fit(x, labels)
