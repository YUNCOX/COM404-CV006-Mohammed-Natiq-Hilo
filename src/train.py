"""Select the SVM penalty and descriptor using train1 and val1 only."""

from threadpoolctl import threadpool_limits

from src.features import design_matrix, variants
from src.model import C_VALUES, classifier, save_table, select
from src.prepare_data import load


def validation_trials(train, y_train, val, y_val):
    """Use the same search for the official run and the optional overlap check."""
    rows = []
    for name in variants():
        x_train = design_matrix(train, name)
        x_val = design_matrix(val, name)
        for c in C_VALUES:
            model = classifier(c).fit(x_train, y_train)
            correct = int((model.predict(x_val) == y_val).sum())
            rows.append(dict(variant=name, length=x_train.shape[1], C=c,
                             val_correct=correct, val_total=len(y_val)))
    return rows


def main():
    train, y_train, _ = load("train")
    val, y_val, _ = load("val")
    rows = validation_trials(train, y_train, val, y_val)
    save_table("validation.csv", rows)
    choices, winner = select(rows)
    for name, row in choices.items():
        print(f"{name:12} C={row['C']:3}   {row['val_correct']}/{len(y_val)} validation")
    print(f"Selected before testing: {winner}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
