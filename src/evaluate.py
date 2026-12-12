"""Refit the eight validated configurations, score test1 and draw the figures."""

import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from data.download import CLASSES
from src.features import design_matrix
from src.figures import comparison, confusion_plot, examples
from src.model import development_data, load_choices, refit, save_table
from src.prepare_data import load


def main():
    choices, winner = load_choices()
    dev, y_dev = development_data()
    test, truth, names = load("test")
    rows, predictions = [], {}
    print("Variant       Bins  PCs    C   Validation   Test")
    for name, row in choices.items():
        model = refit(dev, y_dev, row)
        predictions[name] = model.predict(design_matrix(test, name))
        hits = int((predictions[name] == truth).sum())
        pcs = model.named_steps["pca"].n_components_
        val_pct = 100 * row["val_correct"] / int(row["val_total"])
        test_pct = 100 * hits / len(truth)
        rows.append(dict(variant=name, length=row["length"], final_pcs=pcs, C=row["C"],
                         val_pct=val_pct, test_correct=hits, test_total=len(truth),
                         test_pct=test_pct, selected=int(name == winner)))
        print(f"{name:12} {row['length']:5} {pcs:4} {row['C']:4} "
              f"{val_pct:10.2f}% {test_pct:7.2f}%")
    save_table("metrics.csv", rows)
    save_table("predictions.csv", [
        {"image": file, "truth": truth[i], **{k: v[i] for k, v in predictions.items()}}
        for i, file in enumerate(names)
    ])

    pred = predictions[winner]
    matrix = confusion_matrix(truth, pred, labels=CLASSES)
    save_table("confusion.csv", [
        {"actual": label, **dict(zip(CLASSES, counts))}
        for label, counts in zip(CLASSES, matrix)
    ])
    recall = matrix.diagonal() / matrix.sum(axis=1)
    save_table("per_class.csv", [
        dict(label=label, correct=matrix[i, i], total=matrix[i].sum(),
             recall_pct=round(100 * recall[i], 2))
        for i, label in enumerate(CLASSES)
    ])
    best = [label for label, score in zip(CLASSES, recall) if score == recall.max()]
    worst = CLASSES[np.argmin(recall)]
    print(f"Validation choice: {winner}. Highest recall: {', '.join(best)}. Lowest: {worst}.")
    comparison(rows)
    confusion_plot(matrix, winner)
    shown = examples(names, truth, pred, best, worst)
    save_table("examples.csv", shown)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
