#!/usr/bin/env python3
"""Repeat the motif-vs-scramble activation analysis for ENCODE MYC BPNet."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras


BASES = "ACGT"
MOTIF = "CACGTG"


def read_fasta(path: Path) -> list[str]:
    sequences, current = [], []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    sequences.append("".join(current).upper())
                    current = []
            else:
                current.append(line)
        if current:
            sequences.append("".join(current).upper())
    return sequences


def one_hot(sequences: list[str]) -> np.ndarray:
    lookup = {base: index for index, base in enumerate(BASES)}
    result = np.zeros((len(sequences), len(sequences[0]), 4), dtype=np.float32)
    for i, sequence in enumerate(sequences):
        for j, base in enumerate(sequence):
            if base in lookup:
                result[i, j, lookup[base]] = 1.0
    return result


def insert(background: str, sequence: str) -> str:
    start = len(background) // 2 - len(sequence) // 2
    return background[:start] + sequence + background[start + len(sequence):]


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def make_controls(motif: str, n: int, seed: int) -> list[str]:
    valid = sorted({"".join(p) for p in itertools.permutations(motif)
                    if "".join(p) != motif and hamming("".join(p), motif) > 3})
    if len(valid) < n:
        raise ValueError(f"Only {len(valid)} valid unique scrambles for {motif}; requested {n}")
    rng = np.random.default_rng(seed)
    return [valid[index] for index in rng.choice(len(valid), size=n, replace=False)]


def model_inputs(sequences: np.ndarray, model: keras.Model):
    values = []
    for tensor in model.inputs:
        name = tensor.name.split(":")[0]
        if name == "sequence":
            values.append(sequences)
            continue
        shape = [len(sequences)] + [int(x) for x in tensor.shape[1:]]
        values.append(np.zeros(shape, dtype=np.float32))
    return values


def layer_names(model: keras.Model) -> list[str]:
    ordered = ["main_conv_0", "main_conv_0_relu"]
    for index in range(1, 9):
        ordered.extend([f"main_dil_conv_{index}", f"main_add_{index}",
                        f"main_add_{index}_relu"])
    available = {layer.name for layer in model.layers}
    missing = [name for name in ordered if name not in available]
    if missing:
        raise ValueError(f"Expected BPNet layers are missing: {missing}")
    return ordered


def predict_windows(extractor, model, encoded, motif_length, batch_size):
    collected = None
    input_length = encoded.shape[1]
    center_input = input_length // 2
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start:start + batch_size]
        outputs = extractor.predict(model_inputs(batch, model), verbose=0)
        if not isinstance(outputs, list):
            outputs = [outputs]
        if collected is None:
            collected = [[] for _ in outputs]
        for index, activation in enumerate(outputs):
            activation = np.asarray(activation)
            positions = activation.shape[1]
            center = int(round(center_input / input_length * positions))
            half = max(1, int(round((motif_length / input_length) * positions / 2))) + 1
            lo, hi = max(0, center - half), min(positions, center + half + 1)
            collected[index].append(activation[:, lo:hi].mean(axis=1))
    return [np.concatenate(parts, axis=0) for parts in collected]


def percentile_rank(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True)


def save_heatmaps(scores: pd.DataFrame, layers: list[str], out: Path):
    cmap = LinearSegmentedColormap.from_list(
        "blue_black_orange", ["#2166AC", "#67A9CF", "#000000", "#EF8A62", "#B2182B"])
    panels = [
        ("raw_motif_minus_scramble", 0.0, "MYC − mean scramble activation"),
        ("motif_percentile", 50.0, "MYC percentile among 100 scrambles"),
        ("neuron_z", 0.0, "Channel-wise background-normalized effect"),
        ("layer_z", 0.0, "Layer-wise background-normalized effect"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(19, 14), constrained_layout=True)
    for ax, (metric, center, title) in zip(axes, panels):
        matrix = scores.pivot(index="layer", columns="channel", values=metric).reindex(layers)
        values = matrix.to_numpy(float)
        low, high = np.nanquantile(values, [0.01, 0.99])
        low, high = min(low, center - 1e-9), max(high, center + 1e-9)
        norm = TwoSlopeNorm(vmin=low, vcenter=center, vmax=high)
        image = ax.imshow(values, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
        ax.set_yticks(range(len(layers)), layers, fontsize=7, color="white")
        ax.set_xticks(range(64), range(64), fontsize=6, rotation=90, color="white")
        ax.set_title(title, color="white", weight="bold")
        ax.set_ylabel("layer", color="white")
        ax.tick_params(colors="white"); ax.grid(False); ax.set_facecolor("black")
        for spine in ax.spines.values():
            spine.set_color("white")
        colorbar = fig.colorbar(image, ax=ax, pad=0.01)
        colorbar.ax.tick_params(colors="white")
    axes[-1].set_xlabel("channel", color="white")
    fig.patch.set_alpha(0)
    fig.savefig(out / "myc_four_metric_heatmaps.png", dpi=400, transparent=True,
                bbox_inches="tight")
    fig.savefig(out / "myc_four_metric_heatmaps.svg", transparent=True,
                bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backgrounds", type=Path,
                        default=Path("data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa"))
    parser.add_argument("--out", type=Path,
                        default=Path("results/encode_myc_enсsr000dlz_fold0"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    controls = make_controls(MOTIF, 100, args.seed)
    (args.out / "myc_scrambles_100.txt").write_text("\n".join(controls) + "\n")
    backgrounds = read_fasta(args.backgrounds)[:100]
    if len(backgrounds) != 100 or {len(x) for x in backgrounds} != {2114}:
        raise ValueError("Expected exactly 100 backgrounds of length 2114")

    model = keras.models.load_model(str(args.model), custom_objects={"tf": tf}, compile=False)
    names = layer_names(model)
    extractor = keras.Model(model.inputs, [model.get_layer(name).output for name in names])

    background_x = one_hot(backgrounds)
    motif_x = one_hot([insert(bg, MOTIF) for bg in backgrounds])
    background_windows = predict_windows(extractor, model, background_x, len(MOTIF), args.batch_size)
    motif_windows = predict_windows(extractor, model, motif_x, len(MOTIF), args.batch_size)
    sums = [np.zeros_like(x, dtype=np.float64) for x in motif_windows]
    less = [np.zeros_like(x, dtype=np.float64) for x in motif_windows]
    ties = [np.zeros_like(x, dtype=np.float64) for x in motif_windows]
    for control_index, control in enumerate(controls):
        encoded = one_hot([insert(bg, control) for bg in backgrounds])
        windows = predict_windows(extractor, model, encoded, len(MOTIF), args.batch_size)
        for layer_index, window in enumerate(windows):
            sums[layer_index] += window
            less[layer_index] += window < motif_windows[layer_index]
            ties[layer_index] += window == motif_windows[layer_index]
        print(f"control {control_index + 1}/100", flush=True)

    rng = np.random.default_rng(args.seed + 1)
    bootstrap_indices = rng.integers(0, 100, size=(args.n_bootstrap, 100))
    rows, arrays = [], {"controls": np.asarray(controls)}
    for layer_index, name in enumerate(names):
        scramble_mean = sums[layer_index] / 100.0
        delta = motif_windows[layer_index] - scramble_mean
        percentile = 100.0 * (less[layer_index] + 0.5 * ties[layer_index]) / 100.0
        background_sd = background_windows[layer_index].std(axis=0, ddof=0)
        layer_scale = float(np.sqrt(np.mean(np.square(background_sd))))
        boot = delta[bootstrap_indices].mean(axis=1)
        ci_low, ci_high = np.quantile(boot, [0.025, 0.975], axis=0)
        mean_delta = delta.mean(axis=0)
        motif_minus_background = (motif_windows[layer_index] - background_windows[layer_index]).mean(axis=0)
        for channel in range(delta.shape[1]):
            rows.append({
                "layer_index": layer_index, "layer": name, "channel": channel,
                "raw_motif_minus_scramble": mean_delta[channel],
                "raw_ci_low": ci_low[channel], "raw_ci_high": ci_high[channel],
                "motif_minus_background": motif_minus_background[channel],
                "motif_percentile": percentile[:, channel].mean(),
                "background_sd": background_sd[channel],
                "neuron_z": mean_delta[channel] / (background_sd[channel] + 1e-6),
                "layer_rms_background_sd": layer_scale,
                "layer_z": mean_delta[channel] / (layer_scale + 1e-6),
            })
        arrays[f"delta__{name}"] = delta.astype(np.float32)
        arrays[f"percentile__{name}"] = percentile.astype(np.float32)

    scores = pd.DataFrame(rows)
    for metric in ("raw_motif_minus_scramble", "motif_percentile", "neuron_z", "layer_z"):
        scores[f"{metric}_rank_fraction"] = percentile_rank(scores[metric])
    rank_columns = [x for x in scores if x.endswith("_rank_fraction")]
    scores["consensus_mean_rank_fraction"] = scores[rank_columns].mean(axis=1)
    scores["n_metrics_top_5pct"] = (scores[rank_columns] >= 0.95).sum(axis=1)
    scores["n_metrics_top_10pct"] = (scores[rank_columns] >= 0.90).sum(axis=1)
    scores["positive_bootstrap_ci"] = scores.raw_ci_low > 0
    scores.to_csv(args.out / "myc_channel_scores_all_metrics.csv", index=False)
    np.savez_compressed(args.out / "myc_background_level_metrics.npz", **arrays)
    scores.sort_values(["n_metrics_top_5pct", "consensus_mean_rank_fraction"], ascending=False).head(100).to_csv(
        args.out / "myc_consensus_top100.csv", index=False)
    first = scores[scores.layer.isin(["main_conv_0", "main_conv_0_relu"])].copy()
    first.sort_values(["n_metrics_top_5pct", "consensus_mean_rank_fraction"], ascending=False).to_csv(
        args.out / "myc_first_layer_consensus.csv", index=False)
    save_heatmaps(scores, names, args.out)

    metadata = {
        "experiment": "ENCSR000DLZ", "annotation": "ENCSR490UCL", "fold": 0,
        "motif": MOTIF, "n_backgrounds": 100, "n_scrambles": 100,
        "scramble_rule": "unique composition-matched permutations with Hamming distance >3",
        "n_bootstrap": args.n_bootstrap, "model": str(args.model),
        "backgrounds": str(args.backgrounds), "activation_summary": "center-aligned motif window plus one activation position per flank",
    }
    (args.out / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(scores.sort_values("consensus_mean_rank_fraction", ascending=False).head(20).to_string(index=False))


if __name__ == "__main__":
    main()
