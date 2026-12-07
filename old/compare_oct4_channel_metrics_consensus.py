#!/usr/bin/env python3
"""Find layer/channel cells consistently highlighted by four OCT4 metrics."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ZSCORE_PATH = Path(
    "results/bpnet_background_normalized_zscores_controls100/"
    "background_normalized_channel_scores.csv"
)
LAYER_NORM_PATH = Path(
    "results/bpnet_layer_normalized_effects_controls100/"
    "layer_normalized_channel_scores.csv"
)
OUT = Path("results/oct4_channel_metric_consensus")
OUT.mkdir(parents=True, exist_ok=True)
TOP_FRACTION = 0.10
SCRAMBLE_PERCENTILE_CUTOFF = 95.0

RAW_CONFIGS = [
    ("old BPNet", "conv_add",
     "results/bpnet_raw_effect_controls100_old/raw_effect_bootstrap_channel_scores.csv"),
    ("new BPNet", "pre_relu_conv_add",
     "results/bpnet_raw_effect_controls100_new/raw_effect_bootstrap_channel_scores.csv"),
    ("new BPNet", "post_relu",
     "results/bpnet_raw_effect_controls100_new_postrelu/raw_effect_bootstrap_channel_scores.csv"),
]


z = pd.read_csv(ZSCORE_PATH)
layer_norm = pd.read_csv(LAYER_NORM_PATH)[
    ["model", "analysis", "layer", "channel",
     "layer_normalized_oct4_minus_scramble", "layer_background_scale_rms_sd"]
]
raw_parts = []
for model, analysis, path in RAW_CONFIGS:
    frame = pd.read_csv(path)
    frame["model"] = model
    frame["analysis"] = analysis
    raw_parts.append(frame[
        ["model", "analysis", "layer", "channel", "raw_oct4_minus_far_mean",
         "oct4_percentile_mean", "raw_oct4_minus_far_ci_low",
         "raw_oct4_minus_far_ci_high", "positive_ci"]
    ])
raw = pd.concat(raw_parts, ignore_index=True)

keys = ["model", "analysis", "layer", "channel"]
scores = (
    z.merge(layer_norm, on=keys, validate="one_to_one")
     .merge(raw, on=keys, validate="one_to_one")
)

# Confirm that the independently saved raw-effect numerator is identical.
if not np.allclose(
    scores.mean_motif_minus_mean_scramble,
    scores.raw_oct4_minus_far_mean,
    rtol=1e-5, atol=1e-7,
):
    raise ValueError("Raw-effect numerator differs between source tables")


def positive_percentile_rank(series):
    """Global rank within one model/stage; larger positive values rank higher."""
    return series.rank(method="average", pct=True)


groups = scores.groupby(["model", "analysis"], sort=False)
scores["neuron_z_global_rank"] = groups.z_sd_plus_1e_6.transform(positive_percentile_rank)
scores["layer_z_global_rank"] = groups.layer_normalized_oct4_minus_scramble.transform(
    positive_percentile_rank
)
scores["raw_effect_global_rank"] = groups.raw_oct4_minus_far_mean.transform(
    positive_percentile_rank
)
scores["scramble_percentile_scaled"] = scores.oct4_percentile_mean / 100.0

rank_cutoff = 1.0 - TOP_FRACTION
scores["top_neuron_z"] = (
    (scores.neuron_z_global_rank > rank_cutoff) & (scores.z_sd_plus_1e_6 > 0)
)
scores["top_layer_z"] = (
    (scores.layer_z_global_rank > rank_cutoff)
    & (scores.layer_normalized_oct4_minus_scramble > 0)
)
scores["top_raw_effect"] = (
    (scores.raw_effect_global_rank > rank_cutoff) & (scores.raw_oct4_minus_far_mean > 0)
)
scores["high_scramble_percentile"] = (
    scores.oct4_percentile_mean >= SCRAMBLE_PERCENTILE_CUTOFF
)
scores["neuron_z_has_stable_denominator"] = scores.background_sd_ddof0 > 1e-5
scores["top_neuron_z_but_unstable"] = (
    scores.top_neuron_z & ~scores.neuron_z_has_stable_denominator
)

flag_columns = [
    "top_neuron_z", "top_layer_z", "top_raw_effect", "high_scramble_percentile"
]
scores["consensus_count_all4"] = scores[flag_columns].sum(axis=1).astype(int)
scores["consensus_count_stability_aware"] = (
    scores.top_layer_z.astype(int)
    + scores.top_raw_effect.astype(int)
    + scores.high_scramble_percentile.astype(int)
    + (scores.top_neuron_z & scores.neuron_z_has_stable_denominator).astype(int)
)
scores["mean_metric_score"] = scores[
    ["neuron_z_global_rank", "layer_z_global_rank", "raw_effect_global_rank",
     "scramble_percentile_scaled"]
].mean(axis=1)
scores["all_effects_positive"] = (
    (scores.z_sd_plus_1e_6 > 0)
    & (scores.layer_normalized_oct4_minus_scramble > 0)
    & (scores.raw_oct4_minus_far_mean > 0)
)

scores = scores.sort_values(
    ["model", "analysis", "consensus_count_stability_aware", "mean_metric_score"],
    ascending=[True, True, False, False],
)
scores.to_csv(OUT / "metric_consensus_all_layer_channels.csv", index=False)
scores.loc[
    (scores.consensus_count_stability_aware >= 3) & scores.all_effects_positive
].to_csv(OUT / "metric_consensus_candidates_3of4.csv", index=False)


def layer_order(frame):
    return frame.sort_values("layer_index").layer.drop_duplicates().tolist()


consensus_cmap = ListedColormap(["#000000", "#333333", "#2166AC", "#EEAA33", "#CC3311"])
consensus_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], consensus_cmap.N)


def plot_consensus_heatmap(frame, title, stem):
    layers = layer_order(frame)
    matrix = frame.pivot(index="layer", columns="channel",
                         values="consensus_count_stability_aware").reindex(layers)
    unstable = frame.pivot(index="layer", columns="channel",
                           values="top_neuron_z_but_unstable").reindex(layers)
    fig, ax = plt.subplots(
        figsize=(18, max(3.5, 0.43 * len(layers) + 2.5)), constrained_layout=True
    )
    image = ax.imshow(matrix.to_numpy(), aspect="auto", interpolation="nearest",
                      cmap=consensus_cmap, norm=consensus_norm)
    for row, col in np.argwhere(unstable.fillna(False).to_numpy(dtype=bool)):
        ax.plot(col, row, marker="x", color="white", markersize=4, markeredgewidth=0.8)
    ax.set_yticks(range(len(layers)), layers, color="white", fontsize=9)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, color="white", fontsize=7, rotation=90)
    ax.set_xlabel("channel", color="white"); ax.set_ylabel("layer", color="white")
    ax.set_title(title + "\nwhite x = top neuron-z hit with background SD <= 1e-5",
                 color="white", fontsize=15, weight="bold")
    ax.tick_params(colors="white", length=2); ax.grid(False); ax.set_facecolor("black")
    for spine in ax.spines.values(): spine.set_color("white")
    colorbar = fig.colorbar(image, ax=ax, pad=0.012, ticks=[0, 1, 2, 3, 4])
    colorbar.set_label("number of agreeing criteria (stability-aware)", color="white")
    colorbar.ax.tick_params(colors="white"); colorbar.outline.set_edgecolor("white")
    fig.patch.set_alpha(0)
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)


metric_columns = [
    "neuron_z_global_rank", "layer_z_global_rank", "raw_effect_global_rank",
    "scramble_percentile_scaled",
]
metric_labels = ["neuron-wise z", "layer-wise z", "raw mean difference", "scramble percentile"]
metric_flags = flag_columns
rank_cmap = LinearSegmentedColormap.from_list(
    "black_orange", ["#000000", "#663300", "#EEAA33", "#FFFFFF"]
)


def plot_top_metric_matrix(frame, title, stem, n=30):
    chosen = frame.loc[frame.all_effects_positive].sort_values(
        ["consensus_count_stability_aware", "mean_metric_score"], ascending=False
    ).head(n).copy()
    values = chosen[metric_columns].to_numpy(dtype=float)
    flags = chosen[metric_flags].to_numpy(dtype=bool)
    labels = [f"{row.layer} ch{int(row.channel)}" for row in chosen.itertuples()]
    fig, ax = plt.subplots(figsize=(9, max(5, 0.36 * len(chosen) + 2.2)), constrained_layout=True)
    image = ax.imshow(values, aspect="auto", interpolation="nearest", cmap=rank_cmap,
                      vmin=0, vmax=1)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                    color="white" if values[i, j] < .78 else "black", fontsize=8)
            if flags[i, j]:
                ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False,
                                       edgecolor="white", linewidth=2.2))
    ax.set_xticks(range(4), metric_labels, rotation=25, ha="right", color="white")
    ax.set_yticks(range(len(labels)), labels, color="white", fontsize=8)
    ax.set_title(title + "\nthick border = criterion passed", color="white",
                 fontsize=14, weight="bold")
    ax.tick_params(colors="white", length=0); ax.grid(False); ax.set_facecolor("black")
    for spine in ax.spines.values(): spine.set_color("white")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("normalized metric score", color="white")
    colorbar.ax.tick_params(colors="white"); colorbar.outline.set_edgecolor("white")
    fig.patch.set_alpha(0)
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)


plot_order = [
    ("old BPNet", "conv_add"),
    ("new BPNet", "pre_relu_conv_add"),
    ("new BPNet", "post_relu"),
]
for model, analysis in plot_order:
    frame = scores.loc[scores.model.eq(model) & scores.analysis.eq(analysis)]
    stem = f"{model.lower().replace(' ', '_')}_{analysis}"
    label = f"{model} {analysis}"
    consensus_stem = stem + "_consensus_count"
    focused_stem = stem + "_top_consensus_metrics"
    if not (OUT / f"{consensus_stem}.png").exists():
        plot_consensus_heatmap(frame, label + ": OCT4 metric consensus", consensus_stem)
    if not (OUT / f"{focused_stem}.png").exists():
        plot_top_metric_matrix(frame, label + ": strongest consensus cells", focused_stem)

layer_summary = (
    scores.groupby(["model", "analysis", "layer_index", "layer"], sort=False)
    .agg(
        cells_agreeing_4of4=("consensus_count_stability_aware", lambda x: int(np.sum(x == 4))),
        cells_agreeing_at_least_3=("consensus_count_stability_aware", lambda x: int(np.sum(x >= 3))),
        cells_agreeing_at_least_2=("consensus_count_stability_aware", lambda x: int(np.sum(x >= 2))),
        max_consensus=("consensus_count_stability_aware", "max"),
        max_mean_metric_score=("mean_metric_score", "max"),
    ).reset_index()
)
layer_summary.to_csv(OUT / "metric_consensus_layer_summary.csv", index=False)

print("Candidate counts by model/stage:")
print(scores.loc[(scores.consensus_count_stability_aware >= 3) & scores.all_effects_positive]
      .groupby(["model", "analysis"]).size().to_string())
print("Wrote", OUT)
