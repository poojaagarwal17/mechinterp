#!/usr/bin/env python3
"""Recreate original top-20-per-layer z-score plots with new controls."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SOURCE = Path(
    "results/bpnet_background_normalized_zscores_controls100/"
    "background_normalized_channel_scores.csv"
)
OUT = Path("results/bpnet_background_normalized_zscores_controls100/original_plot_style")
OUT.mkdir(parents=True, exist_ok=True)
TOP_K = 20


def recreate(frame, model_label, stem):
    layer_order = frame.sort_values("layer_index").layer.drop_duplicates().tolist()
    matrix = np.full((len(layer_order), TOP_K), np.nan, dtype=np.float64)
    rank_rows = []

    for layer_index, layer in enumerate(layer_order):
        layer_frame = frame.loc[frame.layer.eq(layer)].sort_values(
            "z_sd_plus_1e_6", ascending=False
        ).head(TOP_K)
        matrix[layer_index, :len(layer_frame)] = layer_frame.z_sd_plus_1e_6.to_numpy()
        for rank, row in enumerate(layer_frame.itertuples(index=False), start=1):
            rank_rows.append({
                "model": model_label,
                "layer_index": layer_index,
                "layer": layer,
                "responsive_channel_rank": rank,
                "channel": int(row.channel),
                "z_sd_plus_1e_6": float(row.z_sd_plus_1e_6),
                "mean_motif_minus_mean_scramble": float(row.mean_motif_minus_mean_scramble),
                "background_sd_ddof0": float(row.background_sd_ddof0),
            })

    pd.DataFrame(rank_rows).to_csv(OUT / f"{stem}_ranked_channels.csv", index=False)

    figure_height = max(4, 0.35 * len(layer_order))
    plt.figure(figsize=(10, figure_height))
    image = plt.imshow(matrix, aspect="auto")
    plt.colorbar(image, label="motif vs mean of 100 scrambles activation z-score")
    plt.yticks(np.arange(len(layer_order)), layer_order, fontsize=7)
    plt.xticks(np.arange(TOP_K), np.arange(1, TOP_K + 1))
    plt.xlabel("responsive-channel rank within layer")
    plt.ylabel("layer")
    plt.title(
        f"{model_label}: layerwise OCT4 responsiveness\n"
        "100 paired backgrounds; mean of 100 Hamming-distance >3 scrambles"
    )
    plt.tight_layout()
    plt.savefig(OUT / f"{stem}.png", dpi=200)
    plt.savefig(OUT / f"{stem}.svg")
    plt.close()


scores = pd.read_csv(SOURCE)
recreate(
    scores.loc[scores.model.eq("old BPNet") & scores.analysis.eq("conv_add")],
    "Old BPNet",
    "old_bpnet_layerwise_top20_zscore_new_controls",
)
recreate(
    scores.loc[
        scores.model.eq("new BPNet") & scores.analysis.eq("pre_relu_conv_add")
    ],
    "New BPNet",
    "new_bpnet_layerwise_top20_zscore_new_controls",
)
print("Wrote recreated plots to", OUT)
