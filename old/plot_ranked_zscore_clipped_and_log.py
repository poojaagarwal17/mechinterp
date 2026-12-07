#!/usr/bin/env python3
"""Alternative color scales for original-layout ranked channel z-score heatmaps."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
import numpy as np
import pandas as pd


SOURCE = Path(
    "results/bpnet_background_normalized_zscores_controls100/"
    "background_normalized_channel_scores.csv"
)
OUT = Path("results/bpnet_background_normalized_zscores_controls100/original_plot_style")
TOP_K = 20
CMAP_LOG = LinearSegmentedColormap.from_list(
    "blue_black_orange",
    ["#2166AC", "#67A9CF", "#000000", "#EF8A62", "#B2182B"],
)


def ranked_matrix(frame):
    layers = frame.sort_values("layer_index").layer.drop_duplicates().tolist()
    matrix = np.full((len(layers), TOP_K), np.nan, dtype=float)
    for row, layer in enumerate(layers):
        values = (
            frame.loc[frame.layer.eq(layer), "z_sd_plus_1e_6"]
            .sort_values(ascending=False).head(TOP_K).to_numpy()
        )
        matrix[row, :len(values)] = values
    return layers, matrix


def decorate(ax, layers, model, subtitle):
    ax.set_yticks(np.arange(len(layers)), layers, fontsize=7)
    ax.set_xticks(np.arange(TOP_K), np.arange(1, TOP_K + 1))
    ax.set_xlabel("responsive-channel rank within layer")
    ax.set_ylabel("layer")
    ax.set_title(
        f"{model}: layerwise OCT4 responsiveness\n"
        "100 paired backgrounds; mean of 100 Hamming-distance >3 scrambles\n"
        + subtitle
    )


def render(frame, model, stem):
    layers, matrix = ranked_matrix(frame)
    finite = matrix[np.isfinite(matrix)]
    height = max(4, 0.35 * len(layers))

    # Linear scale with the upper tail clipped only for color display.
    clip = float(np.quantile(finite, 0.99))
    fig, ax = plt.subplots(figsize=(10, height))
    image = ax.imshow(np.minimum(matrix, clip), aspect="auto", cmap="viridis",
                      vmin=min(0.0, float(np.nanmin(matrix))), vmax=clip)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("channel-wise z-score (colors clipped at 99th percentile)")
    decorate(ax, layers, model, f"linear color scale; upper color limit = {clip:.3g}")
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}_clipped99.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}_clipped99.svg", bbox_inches="tight")
    plt.close(fig)

    # Signed logarithmic scale: no values are clipped or replaced.
    limit = float(np.max(np.abs(finite)))
    fig, ax = plt.subplots(figsize=(10, height))
    norm = SymLogNorm(linthresh=1.0, linscale=1.0, vmin=-limit, vmax=limit, base=10)
    image = ax.imshow(matrix, aspect="auto", cmap=CMAP_LOG, norm=norm)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("channel-wise z-score (signed symmetric-log color scale)")
    decorate(ax, layers, model, "all values retained; symmetric-log color scale")
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}_symlog.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}_symlog.svg", bbox_inches="tight")
    plt.close(fig)


scores = pd.read_csv(SOURCE)
render(
    scores.loc[scores.model.eq("old BPNet") & scores.analysis.eq("conv_add")],
    "Old BPNet", "old_bpnet_layerwise_top20_zscore_new_controls",
)
render(
    scores.loc[scores.model.eq("new BPNet") & scores.analysis.eq("pre_relu_conv_add")],
    "New BPNet", "new_bpnet_layerwise_top20_zscore_new_controls",
)
print("Wrote clipped and symmetric-log ranked heatmaps to", OUT)
