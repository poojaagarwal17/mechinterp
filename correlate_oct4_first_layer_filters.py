#!/usr/bin/env python3
"""Correlate selected old/new BPNet first-layer filters with OCT4 features.

This script scores:
  1. full OCT4 (ATGCAAAT) and its reverse complement (ATTTGCAT),
  2. every contiguous 3--7 bp substring in each orientation, and
  3. every gapped subset of 3--7 positions in the 8 bp motif frame.

Each query is scanned over every valid filter offset. Similarity is centered
cosine: the mean across A/C/G/T is removed independently at every position.
The analysis concerns the linear convolutional kernels, not model outputs.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras


BASES = "ACGT"
BASE_TO_INDEX = {base: i for i, base in enumerate(BASES)}
DEFAULT_MOTIF = "ATGCAAAT"
DEFAULT_OLD_CHANNELS = (17, 60, 33, 8)
DEFAULT_NEW_CHANNELS = (1, 13, 57, 63, 8)


def parse_channels(value: str) -> tuple[int, ...]:
    channels = tuple(int(x.strip()) for x in value.split(",") if x.strip())
    if not channels:
        raise argparse.ArgumentTypeError("channel list cannot be empty")
    return channels


def reverse_complement(seq: str) -> str:
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def one_hot(seq: str) -> np.ndarray:
    result = np.zeros((len(seq), 4), dtype=np.float64)
    result[np.arange(len(seq)), [BASE_TO_INDEX[b] for b in seq]] = 1.0
    return result


def center_rows(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float64)
    return array - array.mean(axis=1, keepdims=True)


def centered_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = center_rows(a)
    b = center_rows(b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / denominator) if denominator else np.nan


def best_contiguous_scan(filter_weights: np.ndarray, sequence: str) -> dict:
    """Scan a contiguous sequence across a [width, 4] filter."""
    target = one_hot(sequence)
    if len(sequence) > filter_weights.shape[0]:
        raise ValueError("query is wider than filter")
    scores = [
        centered_cosine(filter_weights[offset : offset + len(sequence)], target)
        for offset in range(filter_weights.shape[0] - len(sequence) + 1)
    ]
    best_offset = int(np.nanargmax(scores))
    return {"best_offset": best_offset, "centered_cosine": scores[best_offset]}


def best_gapped_scan(
    filter_weights: np.ndarray, oriented_motif: str, positions: tuple[int, ...]
) -> dict:
    """Scan an 8-bp frame while scoring only selected, spacing-preserving positions."""
    motif_width = len(oriented_motif)
    target = one_hot("".join(oriented_motif[p] for p in positions))
    scores = []
    for offset in range(filter_weights.shape[0] - motif_width + 1):
        selected = filter_weights[offset + np.asarray(positions), :]
        scores.append(centered_cosine(selected, target))
    best_offset = int(np.nanargmax(scores))
    return {"best_offset": best_offset, "centered_cosine": scores[best_offset]}


def load_model_compat(path: Path):
    """Load current SavedModels and the legacy old-BPNet HDF5 checkpoint."""
    try:
        return keras.models.load_model(str(path), custom_objects={"tf": tf}, compile=False)
    except ValueError as exc:
        if "bad marshal data" not in str(exc):
            raise
        import h5py

        with h5py.File(path, "r") as handle:
            model_config = handle.attrs["model_config"]
        if isinstance(model_config, bytes):
            model_config = model_config.decode("utf-8")
        config = json.loads(model_config)
        expected = {
            f"{factor}/{head}"
            for factor in ("Oct4", "Sox2", "Nanog", "Klf4")
            for head in ("profile", "counts")
        }
        replaced = []
        for layer in config["config"]["layers"]:
            if layer["class_name"] == "Lambda":
                name = layer["config"]["name"]
                if name not in expected:
                    raise ValueError(f"Unexpected legacy Lambda layer: {name}")
                layer["class_name"] = "Activation"
                layer["config"] = {
                    "name": name,
                    "trainable": True,
                    "dtype": "float32",
                    "activation": "linear",
                }
                replaced.append(name)
        if set(replaced) != expected:
            raise ValueError(f"Expected eight legacy output Lambdas; found {replaced}")
        model = keras.models.model_from_json(json.dumps(config))
        model.load_weights(str(path), by_name=True)
        return model


def extract_kernel(model_path: Path, layer_name: str) -> np.ndarray:
    print(f"Loading {model_path} and extracting {layer_name}")
    model = load_model_compat(model_path)
    kernel = model.get_layer(layer_name).get_weights()[0]
    if kernel.ndim != 3 or kernel.shape[1] != 4:
        raise ValueError(f"Expected [width, 4, channels], found {kernel.shape}")
    result = np.asarray(kernel, dtype=np.float64).copy()
    del model, kernel
    keras.backend.clear_session()
    gc.collect()
    return result


def score_model(
    model_name: str,
    layer_name: str,
    kernel: np.ndarray,
    channels: tuple[int, ...],
    motif: str,
    min_submotif: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for channel in channels:
        if channel < 0 or channel >= kernel.shape[2]:
            raise ValueError(f"{model_name}: channel {channel} outside 0..{kernel.shape[2]-1}")

    orientations = (("forward", motif), ("reverse_complement", reverse_complement(motif)))
    full_rows, contiguous_rows, gapped_rows = [], [], []

    for channel in channels:
        weights = kernel[:, :, channel]
        for orientation, sequence in orientations:
            full_rows.append(
                {
                    "model": model_name,
                    "layer": layer_name,
                    "channel": channel,
                    "orientation": orientation,
                    "sequence": sequence,
                    "length": len(sequence),
                    **best_contiguous_scan(weights, sequence),
                }
            )

            # Contiguous substrings retain their coordinates in the oriented motif.
            for length in range(min_submotif, len(sequence)):
                for start in range(len(sequence) - length + 1):
                    subsequence = sequence[start : start + length]
                    contiguous_rows.append(
                        {
                            "model": model_name,
                            "layer": layer_name,
                            "channel": channel,
                            "orientation": orientation,
                            "motif_start": start,
                            "motif_end_exclusive": start + length,
                            "positions_0based": ",".join(map(str, range(start, start + length))),
                            "sequence": subsequence,
                            "length": length,
                            **best_contiguous_scan(weights, subsequence),
                        }
                    )

            # Non-contiguous subsets keep the original spacing inside the 8-bp frame.
            for size in range(min_submotif, len(sequence)):
                for positions in itertools.combinations(range(len(sequence)), size):
                    pattern = "".join(sequence[p] if p in positions else "." for p in range(len(sequence)))
                    gapped_rows.append(
                        {
                            "model": model_name,
                            "layer": layer_name,
                            "channel": channel,
                            "orientation": orientation,
                            "positions_0based": ",".join(map(str, positions)),
                            "pattern": pattern,
                            "selected_bases": "".join(sequence[p] for p in positions),
                            "n_selected_positions": size,
                            **best_gapped_scan(weights, sequence, positions),
                        }
                    )

    return pd.DataFrame(full_rows), pd.DataFrame(contiguous_rows), pd.DataFrame(gapped_rows)


def save_summary_plots(full: pd.DataFrame, contiguous: pd.DataFrame, gapped: pd.DataFrame, out: Path):
    channel_order = [
        *(f"old BPNet ch{c}" for c in DEFAULT_OLD_CHANNELS if c in set(full.loc[full.model == "old BPNet", "channel"])),
        *(f"new BPNet ch{c}" for c in DEFAULT_NEW_CHANNELS if c in set(full.loc[full.model == "new BPNet", "channel"])),
    ]

    def row_label(frame):
        return frame["model"] + " ch" + frame["channel"].astype(str)

    full = full.copy()
    full["filter"] = row_label(full)
    full_matrix = full.pivot(index="filter", columns="orientation", values="centered_cosine").reindex(channel_order)

    cont_best = contiguous.loc[contiguous.groupby(["model", "channel", "length"])["centered_cosine"].idxmax()].copy()
    cont_best["filter"] = row_label(cont_best)
    cont_matrix = cont_best.pivot(index="filter", columns="length", values="centered_cosine").reindex(channel_order)

    gap_best = gapped.loc[gapped.groupby(["model", "channel", "n_selected_positions"])["centered_cosine"].idxmax()].copy()
    gap_best["filter"] = row_label(gap_best)
    gap_matrix = gap_best.pivot(index="filter", columns="n_selected_positions", values="centered_cosine").reindex(channel_order)

    for matrix, title, xlabel, stem in (
        (full_matrix, "Selected first-layer filters vs OCT4", "orientation", "full_motif_centered_cosine"),
        (cont_matrix, "Best contiguous OCT4 submotif match", "submotif length", "best_contiguous_submotif_centered_cosine"),
        (gap_matrix, "Best spacing-preserving OCT4 position subset", "number of selected positions", "best_gapped_submotif_centered_cosine"),
    ):
        fig, ax = plt.subplots(figsize=(max(5, 1.15 * matrix.shape[1]), 0.55 * matrix.shape[0] + 2.2))
        image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="magma", vmin=-1, vmax=1)
        ax.set_xticks(range(matrix.shape[1]), matrix.columns)
        ax.set_yticks(range(matrix.shape[0]), matrix.index)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(image, ax=ax, label="centered cosine")
        fig.tight_layout()
        fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(out / f"{stem}.svg", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-model", type=Path, default=Path("bpnet.model.h5"))
    parser.add_argument(
        "--new-model", type=Path, default=Path("models/oct4_encsr392dga/ENCSR392DGA_split000")
    )
    parser.add_argument("--old-layer", default="conv1d_1")
    parser.add_argument("--new-layer", default="main_conv_0")
    parser.add_argument("--old-channels", type=parse_channels, default=DEFAULT_OLD_CHANNELS)
    parser.add_argument("--new-channels", type=parse_channels, default=DEFAULT_NEW_CHANNELS)
    parser.add_argument("--motif", default=DEFAULT_MOTIF)
    parser.add_argument("--min-submotif-length", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results/oct4_selected_filter_correlations"))
    args = parser.parse_args()

    args.motif = args.motif.upper()
    if any(base not in BASES for base in args.motif):
        raise ValueError("motif must contain only A/C/G/T")
    if not 1 <= args.min_submotif_length < len(args.motif):
        raise ValueError("min-submotif-length must be between 1 and motif length - 1")
    args.out.mkdir(parents=True, exist_ok=True)

    all_full, all_contiguous, all_gapped = [], [], []
    for model_name, model_path, layer, channels in (
        ("old BPNet", args.old_model, args.old_layer, args.old_channels),
        ("new BPNet", args.new_model, args.new_layer, args.new_channels),
    ):
        kernel = extract_kernel(model_path, layer)
        full, contiguous, gapped = score_model(
            model_name, layer, kernel, channels, args.motif, args.min_submotif_length
        )
        all_full.append(full)
        all_contiguous.append(contiguous)
        all_gapped.append(gapped)
        del kernel
        gc.collect()

    full = pd.concat(all_full, ignore_index=True)
    contiguous = pd.concat(all_contiguous, ignore_index=True)
    gapped = pd.concat(all_gapped, ignore_index=True)
    full.to_csv(args.out / "full_motif_correlations.csv", index=False)
    contiguous.to_csv(args.out / "all_contiguous_submotif_correlations.csv", index=False)
    gapped.to_csv(args.out / "all_gapped_submotif_correlations.csv", index=False)

    best_contiguous = contiguous.loc[
        contiguous.groupby(["model", "channel", "length"])["centered_cosine"].idxmax()
    ].sort_values(["model", "channel", "length"])
    best_gapped = gapped.loc[
        gapped.groupby(["model", "channel", "n_selected_positions"])["centered_cosine"].idxmax()
    ].sort_values(["model", "channel", "n_selected_positions"])
    best_contiguous.to_csv(args.out / "best_contiguous_submotif_by_length.csv", index=False)
    best_gapped.to_csv(args.out / "best_gapped_submotif_by_size.csv", index=False)
    save_summary_plots(full, contiguous, gapped, args.out)

    metadata = {
        "motif": args.motif,
        "reverse_complement": reverse_complement(args.motif),
        "old_model": str(args.old_model),
        "new_model": str(args.new_model),
        "old_layer": args.old_layer,
        "new_layer": args.new_layer,
        "old_channels": list(args.old_channels),
        "new_channels": list(args.new_channels),
        "minimum_submotif_length": args.min_submotif_length,
        "metric": "per-position base-centered cosine, maximized across valid filter offsets",
    }
    (args.out / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote results to {args.out}")


if __name__ == "__main__":
    main()
