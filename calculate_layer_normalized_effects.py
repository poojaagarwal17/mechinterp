#!/usr/bin/env python3
"""Normalize OCT4-minus-scramble effects by one shared background scale per layer."""

from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


SOURCE = Path(
    "results/bpnet_background_normalized_zscores_controls100/"
    "background_normalized_channel_scores.csv"
)
OUT = Path("results/bpnet_layer_normalized_effects_controls100")
OUT.mkdir(parents=True, exist_ok=True)


def layer_scale(values):
    """RMS background SD after each channel has been centered by its own mean."""
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values ** 2)))


scores = pd.read_csv(SOURCE)
scales = (
    scores.groupby(["model", "analysis", "layer_index", "layer"], sort=False)
    .agg(
        layer_background_scale_rms_sd=("background_sd_ddof0", layer_scale),
        layer_median_channel_sd=("background_sd_ddof0", "median"),
        layer_min_channel_sd=("background_sd_ddof0", "min"),
        channels_sd_le_1e_5=("sd_le_1e_5", "sum"),
    )
    .reset_index()
)
scores = scores.merge(
    scales,
    on=["model", "analysis", "layer_index", "layer"],
    validate="many_to_one",
)
scores["layer_normalized_oct4_minus_scramble"] = (
    scores["mean_motif_minus_mean_scramble"] / scores["layer_background_scale_rms_sd"]
)
scores.to_csv(OUT / "layer_normalized_channel_scores.csv", index=False)


def top_positive_mean(values, n=5):
    positive = np.sort(np.asarray(values, dtype=float)[np.asarray(values) > 0])[::-1]
    return float(positive[:n].mean()) if len(positive) else np.nan


summary = (
    scores.groupby(["model", "analysis", "layer_index", "layer"], sort=False)
    .agg(
        layer_background_scale_rms_sd=("layer_background_scale_rms_sd", "first"),
        max_positive_layer_normalized_effect=("layer_normalized_oct4_minus_scramble", "max"),
        top5_positive_mean_layer_normalized_effect=(
            "layer_normalized_oct4_minus_scramble", top_positive_mean
        ),
        rms_layer_normalized_effect=(
            "layer_normalized_oct4_minus_scramble",
            lambda x: float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2))),
        ),
        mean_positive_layer_normalized_effect=(
            "layer_normalized_oct4_minus_scramble",
            lambda x: float(np.mean(np.asarray(x)[np.asarray(x) > 0]))
            if np.any(np.asarray(x) > 0) else np.nan,
        ),
        channels_positive=("mean_motif_minus_mean_scramble", lambda x: int(np.sum(np.asarray(x) > 0))),
    )
    .reset_index()
)
summary.to_csv(OUT / "layer_signal_summary.csv", index=False)


def number(name):
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else 0


def old_order(frame):
    return frame.sort_values("layer_index").layer.drop_duplicates().tolist()


def new_combined_order(frame):
    names = set(frame.layer)
    result = []
    if "main_conv_0" in names:
        result.append("main_conv_0")
    if "main_conv_0_relu" in names:
        result.append("main_conv_0_relu")
    stages = sorted(
        {number(name) for name in names if name.startswith("main_dil_conv_")}
        | {number(name) for name in names if name.startswith("main_add_")}
    )
    for stage in stages:
        for name in (
            f"main_dil_conv_{stage}", f"main_add_{stage}", f"main_add_{stage}_relu"
        ):
            if name in names:
                result.append(name)
    return result


cmap = LinearSegmentedColormap.from_list(
    "blue_black_orange",
    ["#2166AC", "#67A9CF", "#000000", "#EF8A62", "#B2182B"],
)
all_values = np.abs(scores["layer_normalized_oct4_minus_scramble"].to_numpy(dtype=float))
COMMON_LIMIT = max(float(np.quantile(all_values[np.isfinite(all_values)], 0.99)), 0.1)


def plot_heatmap(frame, order, title, stem):
    matrix = (
        frame.pivot(index="layer", columns="channel",
                    values="layer_normalized_oct4_minus_scramble")
        .reindex(order)
    )
    fig, ax = plt.subplots(
        figsize=(18, max(3.5, 0.43 * len(order) + 2.5)), constrained_layout=True
    )
    image = ax.imshow(
        np.clip(matrix.to_numpy(), -COMMON_LIMIT, COMMON_LIMIT),
        aspect="auto", interpolation="nearest", cmap=cmap,
        vmin=-COMMON_LIMIT, vmax=COMMON_LIMIT,
    )
    ax.set_yticks(range(len(order)), order, color="white", fontsize=9)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, color="white", fontsize=7, rotation=90)
    ax.set_xlabel("channel", color="white"); ax.set_ylabel("layer", color="white")
    ax.set_title(title + " (common color scale; 99th-percentile clipping)",
                 color="white", fontsize=16, weight="bold")
    ax.tick_params(colors="white", length=2); ax.grid(False); ax.set_facecolor("black")
    for spine in ax.spines.values(): spine.set_color("white")
    colorbar = fig.colorbar(image, ax=ax, pad=0.012)
    colorbar.set_label(
        "mean(OCT4 - mean scramble) / layer RMS background SD", color="white"
    )
    colorbar.ax.tick_params(colors="white"); colorbar.outline.set_edgecolor("white")
    fig.patch.set_alpha(0)
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)


old = scores.loc[scores.model.eq("old BPNet")].copy()
new = scores.loc[scores.model.eq("new BPNet")].copy()
plot_heatmap(old, old_order(old), "Old BPNet: layer-normalized OCT4 effect",
             "old_bpnet_layer_normalized_effect")
plot_heatmap(new, new_combined_order(new), "New BPNet: layer-normalized OCT4 effect",
             "new_bpnet_layer_normalized_effect")


def plot_layer_summary(frame, order, title, stem):
    indexed = frame.set_index("layer").reindex(order)
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(max(10, 0.55 * len(order)), 5.2), constrained_layout=True)
    ax.plot(x, indexed.top5_positive_mean_layer_normalized_effect,
            color="#EEAA33", marker="o", linewidth=2.5, label="mean of top 5 positive channels")
    ax.plot(x, indexed.rms_layer_normalized_effect,
            color="#66CCEE", marker="o", linewidth=2.0, label="RMS across all channels")
    ax.set_xticks(x, order, rotation=70, ha="right", color="white", fontsize=9)
    ax.set_ylabel("layer-normalized signal", color="white")
    ax.set_title(title, color="white", fontsize=16, weight="bold")
    ax.tick_params(colors="white"); ax.grid(axis="y", color="white", alpha=0.18)
    ax.set_facecolor("black")
    for spine in ax.spines.values(): spine.set_color("white")
    legend = ax.legend(frameon=False)
    for text in legend.get_texts(): text.set_color("white")
    fig.patch.set_alpha(0)
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)


old_summary = summary.loc[summary.model.eq("old BPNet")]
new_summary = summary.loc[summary.model.eq("new BPNet")]
plot_layer_summary(old_summary, old_order(old), "Old BPNet signal across layers",
                   "old_bpnet_layer_signal_summary")
plot_layer_summary(new_summary, new_combined_order(new), "New BPNet signal across layers",
                   "new_bpnet_layer_signal_summary")

print("Common absolute color limit:", COMMON_LIMIT)
print(summary.to_string(index=False))
print("Wrote", OUT)
