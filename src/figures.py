"""Figures use the same predictions as the CSV tables."""

from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageOps

from data.download import CLASSES
from src.features import SIZE
from src.prepare_data import IMAGES, RESULTS, dtd_input

INK = "#142E43"
TEAL = "#00796F"
RUST = "#AF4825"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "font.size": 11})


def save(fig, name):
    fig.savefig(RESULTS / name, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def comparison(rows):
    fig, ax = plt.subplots(figsize=(9.3, 4.6))
    x = np.arange(4)
    for layout, offset, label, color in [
        ("global", -0.18, "Global", TEAL), ("grid", 0.18, "2 × 2 grid", INK)
    ]:
        scores = [r["test_pct"] for r in rows if r["variant"].startswith(layout)]
        bars = ax.bar(x + offset, scores, 0.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=10,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_xticks(x, ["R = 1", "R = 2", "R = 3", "R = 1 + 2 + 3"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy (%)", labelpad=10)
    ax.set_title("Texture recognition on DTD split 1", loc="left", pad=20,
                 fontsize=16, weight="bold")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DBE4E6")
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    save(fig, "accuracy.png")


def confusion_plot(matrix, winner):
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = LinearSegmentedColormap.from_list("counts", ["#F4F8F7", "#62BBB0", "#004946"])
    ax.imshow(matrix, cmap=colors, vmin=0, vmax=40)
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(j, i, str(n), ha="center", va="center", color="white" if n > 25 else INK,
                weight="bold" if i == j else "normal")
    ticks = np.arange(len(CLASSES))
    ax.set_xticks(ticks, CLASSES, rotation=45, ha="right")
    ax.set_yticks(ticks, CLASSES)
    ax.set_xlabel("Predicted attribute", labelpad=12)
    ax.set_ylabel("True attribute", labelpad=12)
    ax.set_title(f"Test counts for {winner}   /   40 images per row", pad=15, weight="bold")
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    save(fig, "confusion.png")


def examples(names, truth, pred, best, worst):
    # Show successes and, where available, two different mistakes for the weakest label.
    good = [np.flatnonzero((truth == label) & (pred == label))[0] for label in best]
    errors = np.flatnonzero((truth == worst) & (pred != truth))
    common = Counter(pred[errors]).most_common(2)
    bad = [next(i for i in errors if pred[i] == label) for label, _ in common]
    if len(bad) < 2:
        bad.extend(i for i in np.flatnonzero(truth == worst) if i not in bad)
    chosen = [*good, *bad[:2]]
    fig, axes = plt.subplots(1, len(chosen), figsize=(3.15 * len(chosen), 3.4))
    fig.subplots_adjust(wspace=0.09)
    shown = []
    for ax, i in zip(axes, chosen):
        with dtd_input(IMAGES / names[i]) as path, Image.open(path) as image:
            ax.imshow(ImageOps.fit(image.convert("RGB"), (SIZE, SIZE)))
        ax.set_title(f"True: {truth[i]}", weight="bold", pad=9)
        color = TEAL if truth[i] == pred[i] else RUST
        ax.set_xlabel(f"Predicted: {pred[i]}", fontsize=10.5, color=color, labelpad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        shown.append(dict(image=names[i], truth=truth[i], predicted=pred[i]))
    save(fig, "examples.png")
    return shown
