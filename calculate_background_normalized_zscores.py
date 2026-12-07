#!/usr/bin/env python3
"""Compute background-SD-normalized OCT4-minus-scramble activation effects."""

from pathlib import Path
import gc

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from correlate_oct4_first_layer_filters import load_model_compat


ROOT = Path("results")
OUT = ROOT / "bpnet_background_normalized_zscores_controls100"
OUT.mkdir(parents=True, exist_ok=True)
MOTIF_LENGTH = 8
EPSILON = 1e-6
BATCH_SIZE = 10

CONFIGS = [
    dict(
        model="old BPNet", analysis="conv_add", model_path=Path("bpnet.model.h5"),
        sequence_path=ROOT / "bpnet_raw_effect_controls100_old/sequence_conditions.npz",
        metric_path=ROOT / "bpnet_raw_effect_controls100_old/raw_effect_background_metrics.npz",
    ),
    dict(
        model="new BPNet", analysis="pre_relu_conv_add",
        model_path=Path("models/oct4_encsr392dga/ENCSR392DGA_split000"),
        sequence_path=ROOT / "bpnet_raw_effect_controls100_new/sequence_conditions.npz",
        metric_path=ROOT / "bpnet_raw_effect_controls100_new/raw_effect_background_metrics.npz",
    ),
    dict(
        model="new BPNet", analysis="post_relu",
        model_path=Path("models/oct4_encsr392dga/ENCSR392DGA_split000"),
        sequence_path=ROOT / "bpnet_raw_effect_controls100_new/sequence_conditions.npz",
        metric_path=ROOT / "bpnet_raw_effect_controls100_new_postrelu/raw_effect_background_metrics.npz",
    ),
]


def normalize_model_input(x, model):
    if len(model.inputs) == 1:
        return x
    adapted = [x]
    for inp in model.inputs[1:]:
        shape = [x.shape[0]]
        for axis, dim in enumerate(inp.shape[1:], start=1):
            if dim is not None:
                shape.append(int(dim))
            elif axis == 1 and len(inp.shape) == 3:
                shape.append(x.shape[1])
            else:
                raise ValueError(f"Cannot infer input shape for {inp.name}: {inp.shape}")
        adapted.append(np.zeros(shape, dtype=inp.dtype.as_numpy_dtype))
    return adapted


def positional_window_mean(activation, center_input, input_length, motif_length=8, flank=1):
    positions = activation.shape[1]
    center = int(round(center_input / input_length * positions))
    half = max(1, int(round((motif_length / input_length) * positions / 2))) + flank
    lo = max(0, center - half)
    hi = min(positions, center + half + 1)
    return activation[:, lo:hi, :].mean(axis=1)


def metric_layers(metric_path):
    with np.load(metric_path, allow_pickle=False) as metrics:
        return [key.split("delta__", 1)[1] for key in metrics.files if key.startswith("delta__")]


def background_windows(model, layer_names, backgrounds):
    layers = [model.get_layer(name) for name in layer_names]
    extractor = keras.Model(model.inputs, [layer.output for layer in layers])
    input_length = backgrounds.shape[1]
    center = input_length // 2
    collected = [[] for _ in layers]
    for start in range(0, len(backgrounds), BATCH_SIZE):
        batch = backgrounds[start:start + BATCH_SIZE]
        outputs = extractor.predict(normalize_model_input(batch, model), verbose=0)
        if not isinstance(outputs, list):
            outputs = [outputs]
        for index, activation in enumerate(outputs):
            collected[index].append(
                positional_window_mean(np.asarray(activation), center, input_length,
                                       MOTIF_LENGTH, flank=1)
            )
    return [np.concatenate(parts, axis=0) for parts in collected]


def score_config(config, model, backgrounds):
    layer_names = metric_layers(config["metric_path"])
    windows = background_windows(model, layer_names, backgrounds)
    rows = []
    with np.load(config["metric_path"], allow_pickle=False) as metrics:
        for layer_index, (layer, bg) in enumerate(zip(layer_names, windows)):
            delta = np.asarray(metrics[f"delta__{layer}"], dtype=np.float64)
            if delta.shape != bg.shape:
                raise ValueError(f"{layer}: delta {delta.shape} != background {bg.shape}")
            mean_delta = delta.mean(axis=0)
            bg_mean = bg.mean(axis=0)
            bg_sd = bg.std(axis=0, ddof=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                z_unfloored = mean_delta / bg_sd
            z_epsilon = mean_delta / (bg_sd + EPSILON)
            for channel in range(bg.shape[1]):
                rows.append(dict(
                    model=config["model"], analysis=config["analysis"],
                    layer_index=layer_index, layer=layer, channel=channel,
                    n_backgrounds=bg.shape[0], mean_motif_minus_mean_scramble=mean_delta[channel],
                    background_mean=bg_mean[channel], background_sd_ddof0=bg_sd[channel],
                    z_unfloored=z_unfloored[channel], z_sd_plus_1e_6=z_epsilon[channel],
                    sd_le_1e_5=bg_sd[channel] <= 1e-5,
                    sd_exactly_zero=bg_sd[channel] == 0,
                ))
    return pd.DataFrame(rows)


CMAP = LinearSegmentedColormap.from_list(
    "blue_black_orange", ["#2166AC", "#67A9CF", "#000000", "#EF8A62", "#B2182B"])
CMAP.set_bad("#444444")


def plot_heatmap(frame, stem, title, robust=False):
    layer_order = frame.sort_values("layer_index").layer.drop_duplicates().tolist()
    matrix = frame.pivot(index="layer", columns="channel", values="z_sd_plus_1e_6").reindex(layer_order)
    values = matrix.to_numpy(dtype=float)
    finite = np.abs(values[np.isfinite(values)])
    limit = float(np.quantile(finite, 0.99)) if robust else float(finite.max())
    limit = max(limit, 1.0)
    shown = np.clip(values, -limit, limit) if robust else values
    norm = SymLogNorm(linthresh=1.0, linscale=1.0, vmin=-limit, vmax=limit, base=10)
    fig, ax = plt.subplots(figsize=(18, max(3.5, 0.42 * len(layer_order) + 2.4)), constrained_layout=True)
    image = ax.imshow(shown, aspect="auto", interpolation="nearest", cmap=CMAP, norm=norm)
    ax.set_yticks(range(len(layer_order)), layer_order, color="white", fontsize=9)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, color="white", fontsize=7, rotation=90)
    ax.set_xlabel("channel", color="white"); ax.set_ylabel("layer", color="white")
    suffix = " (colors clipped at 99th percentile)" if robust else " (unclipped)"
    ax.set_title(title + suffix, color="white", fontsize=16, weight="bold")
    ax.tick_params(colors="white", length=2); ax.grid(False); ax.set_facecolor("black")
    for spine in ax.spines.values(): spine.set_color("white")
    colorbar = fig.colorbar(image, ax=ax, pad=0.012)
    colorbar.set_label("mean(OCT4 - mean scramble) / (background SD + 1e-6)", color="white")
    colorbar.ax.tick_params(colors="white"); colorbar.outline.set_edgecolor("white")
    fig.patch.set_alpha(0)
    tag = "robust99" if robust else "unclipped"
    fig.savefig(OUT / f"{stem}_{tag}.png", dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"{stem}_{tag}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)


def main():
    all_scores = []
    for model_name in ("old BPNet", "new BPNet"):
        relevant = [config for config in CONFIGS if config["model"] == model_name]
        print("Loading", model_name)
        model = load_model_compat(relevant[0]["model_path"])
        backgrounds = np.load(relevant[0]["sequence_path"], allow_pickle=False)["background"]
        for config in relevant:
            print("Scoring", config["analysis"])
            all_scores.append(score_config(config, model, backgrounds))
        del model, backgrounds
        keras.backend.clear_session(); gc.collect()

    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(OUT / "background_normalized_channel_scores.csv", index=False)
    audit = (scores.groupby(["model", "analysis"], sort=False)
             .agg(max_abs_z_sd_plus_1e_6=("z_sd_plus_1e_6", lambda x: np.max(np.abs(x))),
                  min_background_sd=("background_sd_ddof0", "min"),
                  median_background_sd=("background_sd_ddof0", "median"),
                  channels_sd_le_1e_5=("sd_le_1e_5", "sum"),
                  channels_sd_exactly_zero=("sd_exactly_zero", "sum"))
             .reset_index())
    audit.to_csv(OUT / "zscore_stability_audit.csv", index=False)

    for (model, analysis), frame in scores.groupby(["model", "analysis"], sort=False):
        stem = f"{model.lower().replace(' ', '_')}_{analysis}_background_normalized_z"
        title = f"{model} {analysis}: background-normalized OCT4 effect"
        plot_heatmap(frame, stem, title, robust=False)
        plot_heatmap(frame, stem, title, robust=True)
    print(audit.to_string(index=False))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
