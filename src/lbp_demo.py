"""Show how a DTD training crop becomes the multi-scale grid descriptor."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from src.features import BINS, P, RADII, grayscale, grid_cells, histogram, valid_codes
from src.figures import INK, RUST, TEAL, plt, save
from src.prepare_data import IMAGES, RESULTS, dtd_input, read_split

EXAMPLE = "zigzagged/zigzagged_0088.jpg"
OTHER = BINS - 1  # The last u2 bin collects every non-uniform pattern.


def draw_demo(gray):
    fig = plt.figure(figsize=(12, 8))
    layout = fig.add_gridspec(2, 4, left=0.04, right=0.96, top=0.80, bottom=0.13,
                              hspace=0.42, wspace=0.29)
    fig.text(0.04, 0.93, "Local binary patterns at three scales", fontsize=21, weight="bold")
    fig.text(0.04, 0.88, f"DTD training split 1   /   {EXAMPLE.split('/')[-1]}   /   "
             f"{P} neighbours per centre pixel")
    fig.text(0.96, 0.88, f"Orange marks non-uniform patterns (code {OTHER})",
             color=RUST, ha="right")

    # Code numbers are category labels. Give the pooled bin a distinct colour.
    palette = LinearSegmentedColormap.from_list("u2", [INK, "#DBF5ED"], N=OTHER)
    palette = palette.with_extremes(over="#EF783B")
    maps = [valid_codes(gray, r) for r in RADII]
    images = [gray, *maps]
    titles = ["Grayscale crop", *(f"Radius {r} px" for r in RADII)]
    for i, (image, title) in enumerate(zip(images, titles)):
        ax = fig.add_subplot(layout[0, i])
        if i == 0:
            ax.imshow(gray, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            caption = "Centred input"
        else:
            ax.imshow(image, cmap=palette, vmin=0, vmax=OTHER - 1, interpolation="nearest")
            caption = f"{np.mean(image == OTHER):.1%} non-uniform"
        ax.set_title(title, weight="bold", loc="left", pad=9)
        ax.set_xlabel(f"{image.shape[1]} × {image.shape[0]}   ·   {caption}",
                      labelpad=8, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)

    cells = grid_cells(maps[-1])
    draw_grid(fig.add_subplot(layout[1, 0]), maps[-1], palette, cells[0].shape[0])
    draw_histogram(fig.add_subplot(layout[1, 1:]), cells[0])

    length = len(RADII) * len(cells) * BINS
    fig.text(0.04, 0.015, f"{len(RADII)} radii  ×  {len(cells)} cells  ×  {BINS} bins"
             f"  =  {length} features before PCA", weight="bold", fontsize=15)
    save(fig, "lbp_demo.png")


def draw_grid(grid, codes, palette, side):
    grid.set_title(f"2 × 2 grid at R = {RADII[-1]}", weight="bold", loc="left", pad=9)
    grid.imshow(codes, cmap=palette, vmin=0, vmax=OTHER - 1, interpolation="nearest")
    for i in range(4):
        row, col = divmod(i, 2)
        x, y = col * side - 0.5, row * side - 0.5
        grid.add_patch(Rectangle((x, y), side, side, fill=False, edgecolor="white", lw=2))
        grid.text(x + side / 2, y + side / 2, str(i + 1), ha="center", va="center",
                  color="white", weight="bold", fontsize=14,
                  bbox=dict(boxstyle="circle", fc=TEAL if i == 0 else INK, ec="white"))
    grid.set_axis_off()


def draw_histogram(ax, cell):
    side = cell.shape[0]
    ax.set_title(f"Cell 1   /   {BINS} features from {side} × {side} pixels",
                 weight="bold", color=TEAL, loc="left", pad=9)
    values = histogram(cell)
    bars = ax.bar(np.arange(BINS), values, color=TEAL)
    bars[OTHER].set_color(RUST)
    count = np.count_nonzero(cell == OTHER)
    ax.annotate(f"Code {OTHER}     √({count:,} / {cell.size:,}) = {values[OTHER]:.3f}",
                xy=(OTHER, values[OTHER]), xytext=(-34, 0), textcoords="offset points",
                ha="right", va="center", color=RUST, weight="bold",
                arrowprops=dict(arrowstyle="->", color=RUST))
    ax.set_ylabel("√(relative frequency)")
    ax.set_xticks([0, 10, 20, 30, 40, 50, OTHER])
    ax.set_xlabel("LBP code", labelpad=5)
    ax.margins(x=0.01, y=0.15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DBE4E6")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)


def main():
    if EXAMPLE not in read_split("train"):
        raise ValueError(f"{EXAMPLE} must belong to DTD train1.txt")
    with dtd_input(IMAGES / EXAMPLE) as path:
        gray = grayscale(path)
    RESULTS.mkdir(exist_ok=True)
    draw_demo(gray)


if __name__ == "__main__":
    main()
