#!/usr/bin/env python3
"""Calculate OCT4-vs-background AUROC and collate OCT4-vs-scramble AUROC."""

from pathlib import Path
import gc

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from tensorflow import keras

from calculate_background_normalized_zscores import (
    CONFIGS, background_windows, metric_layers, load_model_compat,
)


OUT = Path("results/bpnet_activation_aurocs_controls100")
OUT.mkdir(parents=True, exist_ok=True)

SCORE_PATHS = {
    ("old BPNet", "conv_add"): Path(
        "results/bpnet_raw_effect_controls100_old/raw_effect_bootstrap_channel_scores.csv"),
    ("new BPNet", "pre_relu_conv_add"): Path(
        "results/bpnet_raw_effect_controls100_new/raw_effect_bootstrap_channel_scores.csv"),
    ("new BPNet", "post_relu"): Path(
        "results/bpnet_raw_effect_controls100_new_postrelu/raw_effect_bootstrap_channel_scores.csv"),
}


def pooled_auc(positive, negative):
    """Mann-Whitney AUROC with half credit for ties, independently by channel."""
    greater = positive[:, None, :] > negative[None, :, :]
    ties = positive[:, None, :] == negative[None, :, :]
    return (greater.mean(axis=(0, 1)) + 0.5 * ties.mean(axis=(0, 1)))


def paired_superiority(positive, negative):
    """Probability OCT4 beats its exact matched unmodified background."""
    return ((positive > negative).mean(axis=0)
            + 0.5 * (positive == negative).mean(axis=0))


def score_config(config, model, background, motif):
    layers = metric_layers(config["metric_path"])
    bg_windows = background_windows(model, layers, background)
    motif_windows = background_windows(model, layers, motif)
    screen = pd.read_csv(SCORE_PATHS[(config["model"], config["analysis"])])
    rows = []
    for layer_index, (layer, bg, oct4) in enumerate(zip(layers, bg_windows, motif_windows)):
        auc = pooled_auc(oct4, bg)
        paired = paired_superiority(oct4, bg)
        layer_screen = screen.loc[screen.layer.eq(layer)].set_index("channel")
        for channel in range(bg.shape[1]):
            rows.append(dict(
                model=config["model"], analysis=config["analysis"],
                layer_index=layer_index, layer=layer, channel=channel,
                n_oct4=len(oct4), n_background=len(bg),
                oct4_vs_background_pooled_auroc=auc[channel],
                oct4_vs_matched_background_superiority=paired[channel],
                oct4_vs_scramble_grouped_auroc=(
                    layer_screen.loc[channel, "oct4_percentile_mean"] / 100.0),
                mean_oct4_minus_background=(oct4[:, channel] - bg[:, channel]).mean(),
            ))
    return pd.DataFrame(rows)


CMAP = LinearSegmentedColormap.from_list(
    "blue_black_orange", ["#2166AC", "#67A9CF", "#000000", "#EF8A62", "#B2182B"])


def plot_metric(frame, metric, stem, label):
    layers = frame.sort_values("layer_index").layer.drop_duplicates().tolist()
    matrix = frame.pivot(index="layer", columns="channel", values=metric).reindex(layers)
    fig, ax = plt.subplots(figsize=(18, max(3.5, 0.42 * len(layers) + 2.4)), constrained_layout=True)
    image = ax.imshow(matrix.to_numpy(), aspect="auto", interpolation="nearest",
                      cmap=CMAP, vmin=0, vmax=1)
    ax.set_yticks(range(len(layers)), layers, color="white", fontsize=9)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, color="white", fontsize=7, rotation=90)
    ax.set_xlabel("channel", color="white"); ax.set_ylabel("layer", color="white")
    ax.set_title(stem.replace("_", " "), color="white", fontsize=16, weight="bold")
    ax.tick_params(colors="white", length=2); ax.grid(False); ax.set_facecolor("black")
    for spine in ax.spines.values(): spine.set_color("white")
    colorbar = fig.colorbar(image, ax=ax, pad=0.012, ticks=[0, .25, .5, .75, 1])
    colorbar.set_label(label, color="white")
    colorbar.ax.tick_params(colors="white"); colorbar.outline.set_edgecolor("white")
    fig.patch.set_alpha(0)
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)


def main():
    results = []
    for model_name in ("old BPNet", "new BPNet"):
        configs = [config for config in CONFIGS if config["model"] == model_name]
        model = load_model_compat(configs[0]["model_path"])
        with np.load(configs[0]["sequence_path"], allow_pickle=False) as sequences:
            background = np.asarray(sequences["background"])
            motif = np.asarray(sequences["motif"])
        for config in configs:
            print("Scoring", model_name, config["analysis"])
            results.append(score_config(config, model, background, motif))
        del model, background, motif
        keras.backend.clear_session(); gc.collect()

    scores = pd.concat(results, ignore_index=True)
    scores.to_csv(OUT / "activation_auroc_channel_scores.csv", index=False)
    for (model, analysis), frame in scores.groupby(["model", "analysis"], sort=False):
        prefix = f"{model.lower().replace(' ', '_')}_{analysis}"
        plot_metric(frame, "oct4_vs_background_pooled_auroc",
                    prefix + "_oct4_vs_background_pooled_auroc",
                    "AUROC: OCT4 versus unmodified backgrounds")
        plot_metric(frame, "oct4_vs_scramble_grouped_auroc",
                    prefix + "_oct4_vs_scramble_grouped_auroc",
                    "grouped AUROC: OCT4 versus 100 scrambles")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
