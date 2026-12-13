"""Run the validation-selected classifier on a single photograph."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from src.features import describe, design_matrix, grayscale
from src.model import development_data, load_choices, refit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    try:
        gray = grayscale(args.image)
    except OSError as error:
        reason = error.strerror or "unreadable image"
        parser.error(f"Cannot read '{args.image}' ({reason}). Check the path or use a valid image.")
    choices, winner = load_choices()
    features, labels = development_data()
    model = refit(features, labels, choices[winner])
    blocks = describe(gray)
    vector = design_matrix(blocks[None, ...], winner)
    print(f"{winner} | {vector.shape[1]} bins -> {model.named_steps['pca'].n_components_} PCs")
    print(f"Predicted texture: {model.predict(vector)[0]}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
