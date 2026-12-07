#!/usr/bin/env python3
"""Render separate black-slide-compatible full OCT4 cosine heatmaps."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

OUT = Path("results/oct4_selected_filter_correlations")
FULL = pd.read_csv(OUT / "full_motif_correlations.csv")
CHANNEL_ORDER = {"old BPNet": [17, 60, 33, 8], "new BPNet": [1, 13, 57, 63, 8]}
LABELS = {"forward": "OCT4\nATGCAAAT",
          "reverse_complement": "OCT4 reverse complement\nATTTGCAT"}
cmap = LinearSegmentedColormap.from_list(
    "blue_black_orange", ["#2166AC", "#67A9CF", "#000000", "#EF8A62", "#B2182B"])

for model, channels in CHANNEL_ORDER.items():
    matrix = (FULL.loc[FULL.model.eq(model)]
              .pivot(index="channel", columns="orientation", values="centered_cosine")
              .reindex(index=channels, columns=["forward", "reverse_complement"]))
    fig, ax = plt.subplots(figsize=(8.2, 1.05 * len(channels) + 2.2), constrained_layout=True)
    image = ax.imshow(matrix.to_numpy(), aspect="auto", interpolation="nearest",
                      cmap=cmap, vmin=-1, vmax=1)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, f"{matrix.iloc[row, column]:.3f}", ha="center", va="center",
                    color="white", fontsize=13, weight="bold")
    ax.set_xticks(range(matrix.shape[1]), [LABELS[x] for x in matrix.columns])
    ax.set_yticks(range(matrix.shape[0]), [f"channel {x}" for x in matrix.index])
    ax.tick_params(colors="white", length=0, labelsize=11)
    ax.set_ylabel("first-layer filter", color="white", fontsize=12)
    ax.set_title(f"{model}: first-layer filter correlation with OCT4",
                 color="white", fontsize=16, weight="bold", pad=14)
    ax.set_facecolor("black"); ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color("white"); spine.set_linewidth(1.0)
    colorbar = fig.colorbar(image, ax=ax, pad=0.035, shrink=0.85,
                            ticks=[-1, -0.5, 0, 0.5, 1])
    colorbar.set_label("centered cosine similarity", color="white", fontsize=11)
    colorbar.ax.tick_params(colors="white"); colorbar.outline.set_edgecolor("white")
    fig.patch.set_alpha(0)
    stem = model.lower().replace(" ", "_") + "_full_motif_centered_cosine"
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)

print("Wrote separate old/new full-motif cosine figures to", OUT)
